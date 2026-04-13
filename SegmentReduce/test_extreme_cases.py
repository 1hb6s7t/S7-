#!/usr/bin/env python3
"""
SegmentReduce 极端边界测试
专门测试可能在 Case2 中出现的极端情况
"""

import torch
import sys

try:
    import custom_ops_lib
    HAS_CUSTOM_OPS = True
except ImportError:
    HAS_CUSTOM_OPS = False
    print("WARNING: custom_ops_lib not available, tests will be skipped")

def run_test(name, data, lengths=None, offsets=None, initial=None, reduce='sum', axis=0):
    """运行单个测试"""
    print(f"\n{'='*60}")
    print(f"测试: {name}")
    print(f"{'='*60}")
    print(f"  data.shape: {data.shape}, dtype: {data.dtype}")
    print(f"  lengths: {lengths.shape if lengths is not None else None}")
    print(f"  offsets: {offsets.shape if offsets is not None else None}")
    print(f"  reduce: {reduce}, axis: {axis}")
    
    # PyTorch golden
    try:
        golden = torch.segment_reduce(
            data, reduce=reduce, lengths=lengths, offsets=offsets,
            axis=axis, unsafe=False, initial=initial
        )
        print(f"  golden.shape: {golden.shape}")
        print(f"  golden min/max/mean: {golden.min():.4f}/{golden.max():.4f}/{golden.mean():.4f}")
    except Exception as e:
        print(f"  [SKIP] PyTorch failed: {e}")
        return
    
    if not HAS_CUSTOM_OPS:
        print("  [SKIP] custom_ops_lib not available")
        return
    
    # NPU
    try:
        data_npu = data.npu()
        lengths_npu = lengths.npu() if lengths is not None else None
        offsets_npu = offsets.npu() if offsets is not None else None
        initial_npu = initial.npu() if initial is not None else None
        
        result = custom_ops_lib.custom_op(
            data_npu, lengths_npu, offsets_npu, initial_npu,
            reduce, axis, False, golden
        )
        result_cpu = result.cpu()
        
        print(f"  result.shape: {result_cpu.shape}")
        print(f"  result min/max/mean: {result_cpu.min():.4f}/{result_cpu.max():.4f}/{result_cpu.mean():.4f}")
        
        # 验证
        close = torch.isclose(result_cpu, golden, rtol=1e-3, atol=1e-4)
        both_nan = torch.isnan(result_cpu) & torch.isnan(golden)
        close = close | both_nan
        err_count = (~close).sum().item()
        
        if err_count == 0:
            print("  [PASS]")
        else:
            print(f"  [FAIL] {err_count}/{golden.numel()} mismatches")
            # 显示第一个错误
            first_err_idx = (~close).nonzero()[0].item()
            print(f"    First error at {first_err_idx}: expected {golden.flatten()[first_err_idx]}, got {result_cpu.flatten()[first_err_idx]}")
    except Exception as e:
        print(f"  [ERROR] {e}")
        import traceback
        traceback.print_exc()

def main():
    """运行所有极端测试"""
    print("="*60)
    print("SegmentReduce 极端边界测试")
    print("="*60)
    
    # ============================================================
    # 1. segmentCount >> axisSize（大量空段）
    # ============================================================
    run_test(
        "huge_segmentCount_mostly_empty",
        data=torch.rand(100, dtype=torch.float32),
        lengths=torch.cat([torch.tensor([10, 20, 30, 40]), torch.zeros(1000, dtype=torch.int64)]),
        reduce='sum',
        axis=0
    )
    
    # ============================================================
    # 2. 非常大的 outerNum（触发多核分配边界）
    # ============================================================
    run_test(
        "large_outerNum_batched",
        data=torch.rand(100, 50, 4, dtype=torch.float32),  # outerNum=100 > MAX_BLOCK_DIM=40
        lengths=torch.tensor([10, 20, 10, 10], dtype=torch.int64),
        reduce='mean',
        axis=1
    )
    
    # ============================================================
    # 3. 非常大的 innerNum（stride 计算）
    # ============================================================
    run_test(
        "large_innerNum_stride",
        data=torch.rand(2, 20, 5000, dtype=torch.float32),  # innerNum=5000
        lengths=torch.tensor([5, 10, 5], dtype=torch.int64),
        reduce='sum',
        axis=1
    )
    
    # ============================================================
    # 4. segmentCount 接近 axisSize（几乎所有段都是单元素）
    # ============================================================
    run_test(
        "many_single_element_segments",
        data=torch.rand(1000, dtype=torch.float32),
        lengths=torch.ones(999, dtype=torch.int64),  # 999 个段，每个长度=1
        reduce='max',
        axis=0
    )
    
    # ============================================================
    # 5. batched offsets + 多维
    # ============================================================
    run_test(
        "batched_offsets_3d",
        data=torch.rand(10, 100, 8, dtype=torch.float32),
        offsets=torch.tensor([[0, 20, 50, 100]] * 10, dtype=torch.int64),  # shape: [10, 4]
        reduce='mean',
        axis=1
    )
    
    # ============================================================
    # 6. 全是空段
    # ============================================================
    run_test(
        "all_empty_segments",
        data=torch.rand(100, dtype=torch.float32),
        lengths=torch.zeros(50, dtype=torch.int64),  # 50 个空段
        reduce='mean',
        axis=0
    )
    
    # ============================================================
    # 7. lengths 总和 >> axisSize（会被 clamp）
    # ============================================================
    run_test(
        "lengths_sum_exceeds_axisSize",
        data=torch.rand(100, dtype=torch.float32),
        lengths=torch.tensor([50, 60, 70], dtype=torch.int64),  # sum=180 > axisSize=100
        reduce='sum',
        axis=0
    )
    
    # ============================================================
    # 8. offsets 超出 axisSize
    # ============================================================
    run_test(
        "offsets_exceed_axisSize",
        data=torch.rand(100, dtype=torch.float32),
        offsets=torch.tensor([0, 50, 120, 200], dtype=torch.int64),  # 120, 200 > axisSize=100
        reduce='sum',
        axis=0
    )
    
    # ============================================================
    # 9. axis=0 + 很小的 axisSize
    # ============================================================
    run_test(
        "axis0_small_axisSize",
        data=torch.rand(2, 1000, dtype=torch.float32),  # axisSize=2
        lengths=torch.tensor([1, 1], dtype=torch.int64),
        reduce='mean',
        axis=0
    )
    
    # ============================================================
    # 10. 4D 数据 + batched lengths
    # ============================================================
    run_test(
        "4d_batched_lengths",
        data=torch.rand(5, 3, 20, 8, dtype=torch.float32),
        lengths=torch.tensor([[5, 10, 5]] * 15, dtype=torch.int64).reshape(5, 3, 3),  # shape: [5, 3, 3]
        reduce='sum',
        axis=2
    )
    
    # ============================================================
    # 11. 混合：部分段很长，部分段很短
    # ============================================================
    run_test(
        "mixed_segment_lengths",
        data=torch.rand(10000, dtype=torch.float32),
        lengths=torch.tensor([1, 5000, 1, 4000, 1, 996], dtype=torch.int64),
        reduce='mean',
        axis=0
    )
    
    # ============================================================
    # 12. prod 归约 + 空段
    # ============================================================
    run_test(
        "prod_with_empty_segments",
        data=torch.rand(100, dtype=torch.float32),
        lengths=torch.tensor([10, 0, 20, 0, 30, 40], dtype=torch.int64),
        reduce='prod',
        axis=0
    )
    
    # ============================================================
    # 13. 负 axis
    # ============================================================
    run_test(
        "negative_axis",
        data=torch.rand(10, 20, 30, dtype=torch.float32),
        lengths=torch.tensor([10, 10], dtype=torch.int64),
        reduce='sum',
        axis=-2  # 相当于 axis=1
    )
    
    # ============================================================
    # 14. fp16 + 大量段
    # ============================================================
    run_test(
        "fp16_many_segments",
        data=torch.rand(1000, dtype=torch.float16),
        lengths=torch.tensor([10] * 100, dtype=torch.int64),  # 100 个段
        reduce='mean',
        axis=0
    )
    
    # ============================================================
    # 15. segmentCount = 1（单段）
    # ============================================================
    run_test(
        "single_segment_large_data",
        data=torch.rand(10000, dtype=torch.float32),
        lengths=torch.tensor([10000], dtype=torch.int64),
        reduce='sum',
        axis=0
    )
    
    print(f"\n{'='*60}")
    print("极端测试完成")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
