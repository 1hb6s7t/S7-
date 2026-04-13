"""
测试 axis_size=0 的边界情况
"""

import torch
import torch_npu
import sys

torch.npu.config.allow_internal_format = False

try:
    import custom_ops_lib
    HAS_CUSTOM_OPS = True
except ImportError:
    HAS_CUSTOM_OPS = False
    print("[WARNING] custom_ops_lib not found")


def test_axis_zero():
    print("Testing axis_size=0 edge case...")
    
    # 创建 axis_size=0 的数据：shape=[2, 0, 3]，axis=1
    data = torch.empty(2, 0, 3, dtype=torch.float32)
    # lengths 的 sum 应该等于 axis_size=0，所以全为 0
    lengths = torch.tensor([[0, 0, 0], [0, 0, 0]], dtype=torch.int64)  # shape=[2, 3]
    
    print(f"  data.shape: {data.shape}")
    print(f"  lengths.shape: {lengths.shape}")
    
    # PyTorch golden
    print("\nComputing golden...")
    try:
        golden = torch.segment_reduce(
            data,
            lengths=lengths,
            reduce='mean',
            axis=1,
            unsafe=False,
        )
        print(f"  golden.shape: {golden.shape}")
        print(f"  golden:\n{golden}")
    except Exception as e:
        print(f"  [ERROR] golden failed: {e}")
        return
    
    if not HAS_CUSTOM_OPS:
        print("\n[SKIP] custom_ops_lib not available")
        return
    
    # NPU
    print("\nRunning NPU...")
    try:
        data_npu = data.npu()
        lengths_npu = lengths.npu()
        
        result = custom_ops_lib.custom_op(
            data_npu,
            lengths_npu,
            None,  # offsets
            None,  # initial
            'mean',
            1,  # axis
            False,  # unsafe
            golden,
        )
        result_cpu = result.cpu()
        print(f"  result.shape: {result_cpu.shape}")
        print(f"  result:\n{result_cpu}")
        
        # 验证
        close = torch.isclose(result_cpu, golden, atol=1e-4, rtol=1e-4)
        both_nan = torch.isnan(result_cpu) & torch.isnan(golden)
        close = close | both_nan
        err_count = (~close).sum().item()
        
        if err_count == 0:
            print("\n[PASS]")
        else:
            print(f"\n[FAIL] {err_count}/{golden.numel()} mismatches")
            
    except Exception as e:
        print(f"\n[ERROR] NPU failed: {e}")
        import traceback
        traceback.print_exc()


def test_simple_empty_segment():
    """测试更简单的空段情况"""
    print("\n" + "="*60)
    print("Testing simple empty segment...")
    
    # 1D 数据，包含空段
    data = torch.rand(16, dtype=torch.float32)
    lengths = torch.tensor([0, 8, 0, 8], dtype=torch.int64)  # 包含空段
    
    print(f"  data.shape: {data.shape}")
    print(f"  lengths: {lengths}")
    
    # PyTorch golden
    print("\nComputing golden...")
    try:
        golden = torch.segment_reduce(
            data,
            lengths=lengths,
            reduce='mean',
            axis=0,
            unsafe=False,
        )
        print(f"  golden: {golden}")
    except Exception as e:
        print(f"  [ERROR] golden failed: {e}")
        return
    
    if not HAS_CUSTOM_OPS:
        print("\n[SKIP] custom_ops_lib not available")
        return
    
    # NPU
    print("\nRunning NPU...")
    try:
        result = custom_ops_lib.custom_op(
            data.npu(),
            lengths.npu(),
            None,
            None,
            'mean',
            0,
            False,
            golden,
        )
        result_cpu = result.cpu()
        print(f"  result: {result_cpu}")
        
        # 验证
        close = torch.isclose(result_cpu, golden, atol=1e-4, rtol=1e-4)
        both_nan = torch.isnan(result_cpu) & torch.isnan(golden)
        close = close | both_nan
        err_count = (~close).sum().item()
        
        if err_count == 0:
            print("\n[PASS]")
        else:
            print(f"\n[FAIL] {err_count}/{golden.numel()} mismatches")
            
    except Exception as e:
        print(f"\n[ERROR] NPU failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_simple_empty_segment()
    test_axis_zero()
