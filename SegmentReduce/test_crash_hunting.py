#!/usr/bin/env python3
"""
专门寻找可能导致 Case2 崩溃的场景
"""

import torch
import time
import sys

try:
    import custom_ops_lib
    HAS_CUSTOM_OPS = True
except ImportError:
    HAS_CUSTOM_OPS = False
    print("ERROR: custom_ops_lib not available")
    sys.exit(1)

def run_with_timeout(name, func, timeout=10):
    """运行测试并检测超时/崩溃"""
    print(f"\n{'='*60}")
    print(f"测试: {name}")
    print(f"{'='*60}")
    
    start = time.time()
    try:
        result = func()
        elapsed = time.time() - start
        print(f"  [PASS] 耗时: {elapsed:.3f}s")
        return True
    except Exception as e:
        elapsed = time.time() - start
        print(f"  [ERROR] 耗时: {elapsed:.3f}s")
        print(f"  异常: {e}")
        return False

def test_very_large_segmentCount():
    """非常大的 segmentCount（可能导致多核分配问题）"""
    data = torch.rand(100, dtype=torch.float32)
    # 10000 个空段 + 少量有效段
    lengths = torch.zeros(10000, dtype=torch.int64)
    lengths[0] = 50
    lengths[5000] = 50
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 0, False, golden
    )
    assert result.shape == golden.shape

def test_very_large_outputNum():
    """非常大的输出数量（多核调度边界）"""
    # outerNum * segmentCount * innerNum = 100 * 100 * 10 = 100000
    data = torch.rand(100, 1000, 10, dtype=torch.float32)
    lengths = torch.tensor([100] * 10, dtype=torch.int64)  # 10 个段，每段100
    
    golden = torch.segment_reduce(data, reduce='mean', lengths=lengths, axis=1, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'mean', 1, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-3)

def test_outerNum_equals_blockDim():
    """outerNum 正好等于 MAX_BLOCK_DIM=40"""
    data = torch.rand(40, 100, dtype=torch.float32)
    lengths = torch.tensor([50, 50], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=1, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 1, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_outerNum_slightly_over_blockDim():
    """outerNum 略大于 MAX_BLOCK_DIM=40（触发任务分配边界）"""
    data = torch.rand(41, 100, dtype=torch.float32)
    lengths = torch.tensor([50, 50], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=1, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 1, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_innerNum_very_large():
    """innerNum 非常大（stride 计算）"""
    # axis=0, innerNum = prod(dims[1:]) = 1000
    data = torch.rand(100, 1000, dtype=torch.float32)
    lengths = torch.tensor([50, 50], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 0, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-3)

def test_axis_middle_dim():
    """axis 在中间维度（复杂的 stride 计算）"""
    # data: [5, 20, 10], axis=1
    # outerNum=5, axisSize=20, innerNum=10
    data = torch.rand(5, 20, 10, dtype=torch.float32)
    lengths = torch.tensor([5, 10, 5], dtype=torch.int64)  # 3 个段
    
    golden = torch.segment_reduce(data, reduce='mean', lengths=lengths, axis=1, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'mean', 1, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_batched_lengths_complex():
    """复杂的 batched lengths"""
    # data: [8, 100, 4], axis=1
    # lengths: [8, 5] - 每个 outer 有不同的 lengths
    data = torch.rand(8, 100, 4, dtype=torch.float32)
    lengths = torch.tensor([
        [10, 20, 30, 25, 15],
        [20, 10, 30, 20, 20],
        [15, 25, 20, 30, 10],
        [30, 10, 20, 25, 15],
        [10, 30, 20, 15, 25],
        [25, 15, 30, 10, 20],
        [20, 20, 20, 20, 20],
        [5, 35, 25, 20, 15],
    ], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=1, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 1, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-3)

def test_single_element_per_segment():
    """每段只有一个元素"""
    data = torch.rand(100, dtype=torch.float32)
    lengths = torch.ones(100, dtype=torch.int64)  # 100 个段，每段 1 元素
    
    golden = torch.segment_reduce(data, reduce='mean', lengths=lengths, axis=0, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'mean', 0, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_all_reduce_types_with_edge_values():
    """所有 reduce 类型 + 边界值"""
    # 包含 0, inf, -inf, nan 的数据
    data = torch.tensor([0.0, 1.0, float('inf'), float('-inf'), float('nan'), 
                        2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32)
    lengths = torch.tensor([5, 5], dtype=torch.int64)
    
    for reduce_type in ['sum', 'mean', 'max', 'min', 'prod']:
        print(f"    Testing reduce={reduce_type}...")
        try:
            golden = torch.segment_reduce(data, reduce=reduce_type, lengths=lengths, axis=0, unsafe=False)
            result = custom_ops_lib.custom_op(
                data.npu(), lengths.npu(), None, None, reduce_type, 0, False, golden
            )
            # 对于包含 nan/inf 的情况，只检查形状
            assert result.shape == golden.shape
        except Exception as e:
            print(f"      reduce={reduce_type} failed: {e}")

def test_zero_length_in_middle():
    """中间有 0 长度的段"""
    data = torch.rand(100, dtype=torch.float32)
    lengths = torch.tensor([30, 0, 0, 0, 70], dtype=torch.int64)  # 中间多个空段
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 0, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_offsets_mode_basic():
    """offsets 模式基本测试"""
    data = torch.rand(100, dtype=torch.float32)
    offsets = torch.tensor([0, 30, 70, 100], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='sum', offsets=offsets, axis=0, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), None, offsets.npu(), None, 'sum', 0, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_offsets_batched():
    """batched offsets 模式"""
    data = torch.rand(4, 100, dtype=torch.float32)
    offsets = torch.tensor([
        [0, 25, 50, 75, 100],
        [0, 30, 60, 80, 100],
        [0, 10, 40, 70, 100],
        [0, 50, 60, 90, 100],
    ], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='mean', offsets=offsets, axis=1, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), None, offsets.npu(), None, 'mean', 1, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_fp16_accumulation():
    """fp16 累加精度测试"""
    data = torch.rand(10000, dtype=torch.float16)
    lengths = torch.tensor([2000, 3000, 2500, 2500], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 0, False, golden
    )
    # fp16 允许更大的误差
    assert torch.allclose(result.cpu().float(), golden.float(), rtol=1e-2, atol=1e-2)

def test_with_initial_value():
    """带初始值的测试"""
    data = torch.rand(100, dtype=torch.float32)
    lengths = torch.tensor([30, 0, 70], dtype=torch.int64)  # 包含空段
    initial = torch.tensor([5.0], dtype=torch.float32)
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, 
                                  unsafe=False, initial=initial.item())
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, initial.npu(), 'sum', 0, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_3d_axis_1():
    """3D 数据，axis=1"""
    data = torch.rand(4, 50, 8, dtype=torch.float32)
    lengths = torch.tensor([10, 20, 20], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='mean', lengths=lengths, axis=1, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'mean', 1, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-4)

def test_4d_axis_2():
    """4D 数据，axis=2"""
    data = torch.rand(2, 3, 40, 5, dtype=torch.float32)
    lengths = torch.tensor([10, 15, 15], dtype=torch.int64)
    
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=2, unsafe=False)
    result = custom_ops_lib.custom_op(
        data.npu(), lengths.npu(), None, None, 'sum', 2, False, golden
    )
    assert torch.allclose(result.cpu(), golden, atol=1e-3)

def main():
    print("="*60)
    print("Case2 崩溃场景狩猎测试")
    print("="*60)
    
    tests = [
        ("very_large_segmentCount", test_very_large_segmentCount),
        ("very_large_outputNum", test_very_large_outputNum),
        ("outerNum_equals_blockDim", test_outerNum_equals_blockDim),
        ("outerNum_slightly_over_blockDim", test_outerNum_slightly_over_blockDim),
        ("innerNum_very_large", test_innerNum_very_large),
        ("axis_middle_dim", test_axis_middle_dim),
        ("batched_lengths_complex", test_batched_lengths_complex),
        ("single_element_per_segment", test_single_element_per_segment),
        ("all_reduce_types_with_edge_values", test_all_reduce_types_with_edge_values),
        ("zero_length_in_middle", test_zero_length_in_middle),
        ("offsets_mode_basic", test_offsets_mode_basic),
        ("offsets_batched", test_offsets_batched),
        ("fp16_accumulation", test_fp16_accumulation),
        ("with_initial_value", test_with_initial_value),
        ("3d_axis_1", test_3d_axis_1),
        ("4d_axis_2", test_4d_axis_2),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        if run_with_timeout(name, test_func):
            passed += 1
        else:
            failed += 1
    
    print(f"\n{'='*60}")
    print(f"结果: {passed} 通过, {failed} 失败")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
