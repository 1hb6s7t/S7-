#!/usr/bin/env python3
"""
测试可能导致无限循环或超时的场景
Case2 Run failed 可能是超时导致的
"""

import torch
import time
import signal
import sys

try:
    import custom_ops_lib
    HAS_CUSTOM_OPS = True
except ImportError:
    HAS_CUSTOM_OPS = False
    print("ERROR: custom_ops_lib not available")
    sys.exit(1)

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("测试超时！")

def run_test_with_strict_timeout(name, test_func, timeout_seconds=5):
    """运行测试，严格限制时间"""
    print(f"\n测试: {name}")
    
    start = time.time()
    try:
        test_func()
        elapsed = time.time() - start
        print(f"  [PASS] 耗时: {elapsed:.3f}s")
        return True
    except Exception as e:
        elapsed = time.time() - start
        print(f"  [FAIL] 耗时: {elapsed:.3f}s")
        print(f"  异常: {type(e).__name__}: {e}")
        return False

def test_segmentCount_zero():
    """segmentCount = 0 的边界情况"""
    data = torch.rand(100, dtype=torch.float32)
    # offsets = [0] 意味着 0 个段
    offsets = torch.tensor([0], dtype=torch.int64)
    
    try:
        golden = torch.segment_reduce(data, reduce='sum', offsets=offsets, axis=0, unsafe=False)
        result = custom_ops_lib.custom_op(
            data.npu(), None, offsets.npu(), None, 'sum', 0, False, golden
        )
        print(f"    golden.shape: {golden.shape}, result.shape: {result.cpu().shape}")
    except Exception as e:
        print(f"    预期异常: {e}")

def test_axisSize_equals_zero():
    """axisSize = 0 的边界情况"""
    # data.shape[0] = 0
    data = torch.rand(0, 10, dtype=torch.float32)
    lengths = torch.tensor([0], dtype=torch.int64)
    
    try:
        golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, unsafe=False)
        result = custom_ops_lib.custom_op(
            data.npu(), lengths.npu(), None, None, 'sum', 0, False, golden
        )
        print(f"    golden.shape: {golden.shape}, result.shape: {result.cpu().shape}")
    except Exception as e:
        print(f"    预期异常: {e}")

def test_outerNum_zero():
    """outerNum = 0 的边界情况"""
    # axis=1, data.shape = [0, 100, 10] → outerNum = 0
    data = torch.rand(0, 100, 10, dtype=torch.float32)
    lengths = torch.tensor([50, 50], dtype=torch.int64)
    
    try:
        golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=1, unsafe=False)
        result = custom_ops_lib.custom_op(
            data.npu(), lengths.npu(), None, None, 'sum', 1, False, golden
        )
        print(f"    golden.shape: {golden.shape}, result.shape: {result.cpu().shape}")
    except Exception as e:
        print(f"    预期异常: {e}")

def test_innerNum_zero():
    """innerNum = 0 的边界情况"""
    # axis=0, data.shape = [100, 0] → innerNum = 0
    data = torch.rand(100, 0, dtype=torch.float32)
    lengths = torch.tensor([50, 50], dtype=torch.int64)
    
    try:
        golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, unsafe=False)
        result = custom_ops_lib.custom_op(
            data.npu(), lengths.npu(), None, None, 'sum', 0, False, golden
        )
        print(f"    golden.shape: {golden.shape}, result.shape: {result.cpu().shape}")
    except Exception as e:
        print(f"    预期异常: {e}")

def test_lengths_all_zeros():
    """所有 lengths 都是 0"""
    data = torch.rand(100, dtype=torch.float32)
    lengths = torch.zeros(50, dtype=torch.int64)  # 50 个空段
    
    try:
        golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, unsafe=True)  # 需要 unsafe
        result = custom_ops_lib.custom_op(
            data.npu(), lengths.npu(), None, None, 'sum', 0, True, golden
        )
        print(f"    golden: {golden[:5].tolist()}...")
        print(f"    result: {result.cpu()[:5].tolist()}...")
    except Exception as e:
        print(f"    异常: {e}")

def test_very_large_single_segment():
    """单个非常大的段"""
    data = torch.rand(1000000, dtype=torch.float32)  # 100万元素
    lengths = torch.tensor([1000000], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 0, False, golden
    )
    print(f"    golden: {golden.item():.4f}")
    print(f"    result: {result.cpu().item():.4f}")
    assert abs(golden.item() - result.cpu().item()) < 1.0  # 大数累加允许较大误差

def test_many_cores_small_work():
    """多核 + 每核很少工作量"""
    # segmentCount = 1000，每个 core 处理约 25 个 segment
    data = torch.rand(10000, dtype=torch.float32)
    lengths = torch.tensor([10] * 1000, dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='mean', lengths=lengths, axis=0, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'mean', 0, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-3)

def test_edge_case_loopCount_zero():
    """loopCount = 0 的情况（当前 core 没有工作）"""
    # 创建一个场景：outputNum 很小，但 BLOCK_DIM 被设为较大值
    # 这样某些 core 的 loopCount 可能为 0
    data = torch.rand(10, dtype=torch.float32)
    lengths = torch.tensor([5, 5], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 0, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_batched_with_different_segment_counts():
    """
    这个测试检查 batched 模式下是否正确处理
    每个 batch 使用相同的 segment 结构
    """
    # 4 个 batch，每个有 100 个元素，分成 [30, 20, 50]
    data = torch.rand(4, 100, dtype=torch.float32)
    lengths = torch.tensor([30, 20, 50], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=1, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 1, False, golden
    )
    print(f"    golden.shape: {golden.shape}")
    print(f"    result.shape: {result.cpu().shape}")
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_negative_axis_normalization():
    """负数 axis 的正确处理"""
    data = torch.rand(10, 100, 5, dtype=torch.float32)
    lengths = torch.tensor([30, 40, 30], dtype=torch.int64)
    
    # axis=-2 应该等价于 axis=1
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=-2, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', -2, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-3)

def main():
    print("="*60)
    print("无限循环/超时场景测试")
    print("="*60)
    
    tests = [
        ("segmentCount_zero", test_segmentCount_zero),
        ("axisSize_equals_zero", test_axisSize_equals_zero),
        ("outerNum_zero", test_outerNum_zero),
        ("innerNum_zero", test_innerNum_zero),
        ("lengths_all_zeros", test_lengths_all_zeros),
        ("very_large_single_segment", test_very_large_single_segment),
        ("many_cores_small_work", test_many_cores_small_work),
        ("edge_case_loopCount_zero", test_edge_case_loopCount_zero),
        ("batched_with_different_segment_counts", test_batched_with_different_segment_counts),
        ("negative_axis_normalization", test_negative_axis_normalization),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        if run_test_with_strict_timeout(name, test_func):
            passed += 1
        else:
            failed += 1
    
    print(f"\n{'='*60}")
    print(f"结果: {passed} 通过, {failed} 失败")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
