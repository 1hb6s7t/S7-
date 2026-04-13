#!/usr/bin/env python3
"""
SegmentReduce 崩溃边界测试

专门测试可能导致 "Run failed" 的边界情况
"""

import torch
import torch_npu
import sys
import traceback

try:
    import custom_ops_lib
    CUSTOM_OPS_AVAILABLE = True
except ImportError:
    CUSTOM_OPS_AVAILABLE = False
    print("[ERROR] custom_ops_lib not available")
    sys.exit(1)

torch.npu.config.allow_internal_format = False


def safe_test(name, test_func):
    """安全执行测试，捕获所有异常"""
    print(f"\n{'='*60}")
    print(f"测试: {name}")
    print('='*60)
    try:
        result = test_func()
        if result:
            print(f"[PASS] {name}")
            return True
        else:
            print(f"[FAIL] {name}")
            return False
    except Exception as e:
        print(f"[ERROR] {name}")
        print(f"  异常: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def run_op(data, lengths=None, offsets=None, initial=None, reduce='sum', axis=0):
    """运行算子"""
    # 计算 golden
    initial_for_golden = None
    initial_tensor = None
    if initial is not None:
        initial_for_golden = float(initial)
        initial_tensor = torch.tensor([initial], dtype=data.dtype)
    
    golden = torch.segment_reduce(
        data, lengths=lengths, offsets=offsets, 
        initial=initial_for_golden, reduce=reduce, axis=axis, unsafe=False
    )
    
    # NPU
    data_npu = data.npu()
    lengths_npu = lengths.npu() if lengths is not None else None
    offsets_npu = offsets.npu() if offsets is not None else None
    initial_npu = initial_tensor.npu() if initial_tensor is not None else None
    
    result = custom_ops_lib.custom_op(
        data_npu, lengths_npu, offsets_npu, initial_npu,
        reduce, axis, False, golden
    )
    
    return result.cpu(), golden


def compare(actual, expected, rtol=1e-3, atol=1e-5):
    """比较结果"""
    if actual.shape != expected.shape:
        print(f"  Shape mismatch: {actual.shape} vs {expected.shape}")
        return False
    
    # 处理 NaN
    actual_nan = torch.isnan(actual)
    expected_nan = torch.isnan(expected)
    if not torch.equal(actual_nan, expected_nan):
        print(f"  NaN pattern mismatch")
        return False
    
    # 比较非 NaN 值
    mask = ~actual_nan
    if mask.any():
        if not torch.allclose(actual[mask], expected[mask], rtol=rtol, atol=atol):
            diff = (actual[mask] - expected[mask]).abs()
            print(f"  Max diff: {diff.max().item()}")
            return False
    
    return True


# ============================================================
# 测试用例
# ============================================================

def test_basic_lengths():
    """基本 lengths 模式"""
    data = torch.rand(32, dtype=torch.float32)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='sum')
    return compare(actual, expected)


def test_basic_offsets():
    """基本 offsets 模式"""
    data = torch.rand(32, dtype=torch.float32)
    offsets = torch.tensor([0, 10, 22, 32], dtype=torch.int64)
    actual, expected = run_op(data, offsets=offsets, reduce='sum')
    return compare(actual, expected)


def test_mean_lengths():
    """Mean + lengths"""
    data = torch.rand(32, dtype=torch.float32)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean')
    return compare(actual, expected)


def test_mean_offsets():
    """Mean + offsets"""
    data = torch.rand(32, dtype=torch.float32)
    offsets = torch.tensor([0, 10, 22, 32], dtype=torch.int64)
    actual, expected = run_op(data, offsets=offsets, reduce='mean')
    return compare(actual, expected)


def test_offsets_zero_segments():
    """offsets=[0] -> segmentCount=0（输出应为空；这是常见占位/边界，容易导致越界崩溃）"""
    data = torch.rand(32, dtype=torch.float32)
    offsets = torch.tensor([0], dtype=torch.int64)
    actual, expected = run_op(data, offsets=offsets, reduce='mean')
    return compare(actual, expected)


def test_empty_segments_lengths():
    """空段 - lengths 模式"""
    data = torch.rand(32, dtype=torch.float32)
    lengths = torch.tensor([10, 0, 12, 0, 10], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='sum')
    return compare(actual, expected)


def test_empty_segments_offsets():
    """空段 - offsets 模式"""
    data = torch.rand(32, dtype=torch.float32)
    offsets = torch.tensor([0, 10, 10, 22, 22, 32], dtype=torch.int64)
    actual, expected = run_op(data, offsets=offsets, reduce='sum')
    return compare(actual, expected)


def test_empty_segments_mean():
    """空段 - mean（应返回 NaN）"""
    data = torch.rand(32, dtype=torch.float32)
    lengths = torch.tensor([10, 0, 12, 0, 10], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean')
    return compare(actual, expected)


def test_axis_size_zero_mean():
    """axis_size=0 + mean：应返回 NaN（每个 segment 为空）"""
    data = torch.rand(0, dtype=torch.float32)
    lengths = torch.tensor([0, 0, 0], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean')
    return compare(actual, expected)


def test_single_segment():
    """单个 segment"""
    data = torch.rand(100, dtype=torch.float32)
    lengths = torch.tensor([100], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean')
    return compare(actual, expected)


def test_single_element():
    """单元素数据"""
    data = torch.rand(1, dtype=torch.float32)
    lengths = torch.tensor([1], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean')
    return compare(actual, expected)


def test_many_segments():
    """大量 segments"""
    data = torch.rand(1000, dtype=torch.float32)
    lengths = torch.tensor([10] * 100, dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean')
    return compare(actual, expected)


def test_2d_axis0():
    """2D 数据，axis=0"""
    data = torch.rand(32, 16, dtype=torch.float32)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean', axis=0)
    return compare(actual, expected)


def test_2d_axis1_batched():
    """2D 数据，axis=1，batched lengths"""
    data = torch.rand(4, 32, dtype=torch.float32)
    lengths = torch.tensor([[10, 12, 10]] * 4, dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean', axis=1)
    return compare(actual, expected)


def test_3d_axis1_batched():
    """3D 数据，axis=1，batched lengths"""
    data = torch.rand(4, 32, 8, dtype=torch.float32)
    lengths = torch.tensor([[10, 12, 10]] * 4, dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean', axis=1)
    return compare(actual, expected)


def test_with_initial():
    """带 initial 值"""
    data = torch.rand(32, dtype=torch.float32)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='sum', initial=1.0)
    return compare(actual, expected)


def test_empty_segment_with_initial():
    """空段 + initial"""
    data = torch.rand(32, dtype=torch.float32)
    lengths = torch.tensor([10, 0, 12, 0, 10], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean', initial=999.0)
    return compare(actual, expected)


def test_fp16():
    """float16 数据"""
    data = torch.rand(32, dtype=torch.float16)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean')
    return compare(actual, expected, rtol=1e-2, atol=1e-3)


def test_bf16():
    """bfloat16 数据（官方 Case2 很可能覆盖 bf16）"""
    data = torch.rand(32, dtype=torch.bfloat16)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean')
    return compare(actual, expected, rtol=1e-2, atol=1e-2)


def test_large_data():
    """大数据量"""
    data = torch.rand(100000, dtype=torch.float32)
    lengths = torch.tensor([10000, 20000, 30000, 40000], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean')
    return compare(actual, expected)


def test_uneven_segments():
    """非常不均匀的 segments"""
    data = torch.rand(101, dtype=torch.float32)
    lengths = torch.tensor([1, 100], dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean')
    return compare(actual, expected)


def test_all_reduces_lengths():
    """所有 reduce 类型 - lengths"""
    data = torch.rand(32, dtype=torch.float32)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    
    for reduce in ['sum', 'mean', 'max', 'min', 'prod']:
        print(f"  Testing reduce={reduce}...")
        actual, expected = run_op(data, lengths=lengths, reduce=reduce)
        if not compare(actual, expected):
            print(f"  FAIL: reduce={reduce}")
            return False
    return True


def test_all_reduces_offsets():
    """所有 reduce 类型 - offsets"""
    data = torch.rand(32, dtype=torch.float32)
    offsets = torch.tensor([0, 10, 22, 32], dtype=torch.int64)
    
    for reduce in ['sum', 'mean', 'max', 'min', 'prod']:
        print(f"  Testing reduce={reduce}...")
        actual, expected = run_op(data, offsets=offsets, reduce=reduce)
        if not compare(actual, expected):
            print(f"  FAIL: reduce={reduce}")
            return False
    return True


def test_negative_axis():
    """负数 axis"""
    data = torch.rand(4, 32, dtype=torch.float32)
    lengths = torch.tensor([[10, 12, 10]] * 4, dtype=torch.int64)
    actual, expected = run_op(data, lengths=lengths, reduce='mean', axis=-1)
    return compare(actual, expected)


def test_offsets_with_initial():
    """Offsets + initial"""
    data = torch.rand(32, dtype=torch.float32)
    offsets = torch.tensor([0, 10, 22, 32], dtype=torch.int64)
    actual, expected = run_op(data, offsets=offsets, reduce='sum', initial=5.0)
    return compare(actual, expected)


def test_offsets_empty_segment():
    """Offsets 空段"""
    data = torch.rand(32, dtype=torch.float32)
    # offsets: [0, 0, 10, 10, 22, 32] -> segments: [0:0], [0:10], [10:10], [10:22], [22:32]
    offsets = torch.tensor([0, 0, 10, 10, 22, 32], dtype=torch.int64)
    actual, expected = run_op(data, offsets=offsets, reduce='mean')
    return compare(actual, expected)


def test_2d_offsets():
    """2D 数据 + offsets"""
    data = torch.rand(32, 16, dtype=torch.float32)
    offsets = torch.tensor([0, 10, 22, 32], dtype=torch.int64)
    actual, expected = run_op(data, offsets=offsets, reduce='mean', axis=0)
    return compare(actual, expected)


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    tests = [
        ("basic_lengths", test_basic_lengths),
        ("basic_offsets", test_basic_offsets),
        ("mean_lengths", test_mean_lengths),
        ("mean_offsets", test_mean_offsets),
        ("offsets_zero_segments", test_offsets_zero_segments),
        ("empty_segments_lengths", test_empty_segments_lengths),
        ("empty_segments_offsets", test_empty_segments_offsets),
        ("empty_segments_mean", test_empty_segments_mean),
        ("axis_size_zero_mean", test_axis_size_zero_mean),
        ("single_segment", test_single_segment),
        ("single_element", test_single_element),
        ("many_segments", test_many_segments),
        ("2d_axis0", test_2d_axis0),
        ("2d_axis1_batched", test_2d_axis1_batched),
        ("3d_axis1_batched", test_3d_axis1_batched),
        ("with_initial", test_with_initial),
        ("empty_segment_with_initial", test_empty_segment_with_initial),
        ("fp16", test_fp16),
        ("bf16", test_bf16),
        ("large_data", test_large_data),
        ("uneven_segments", test_uneven_segments),
        ("all_reduces_lengths", test_all_reduces_lengths),
        ("all_reduces_offsets", test_all_reduces_offsets),
        ("negative_axis", test_negative_axis),
        ("offsets_with_initial", test_offsets_with_initial),
        ("offsets_empty_segment", test_offsets_empty_segment),
        ("2d_offsets", test_2d_offsets),
    ]
    
    print("=" * 60)
    print("SegmentReduce 崩溃边界测试")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        if safe_test(name, test_func):
            passed += 1
        else:
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"结果: {passed} 通过, {failed} 失败")
    print("=" * 60)
    
    sys.exit(0 if failed == 0 else 1)
