#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速验证脚本 - 只测试几个核心用例
用于快速确认算子是否正常工作
"""

import torch
import sys


def has_npu():
    return hasattr(torch.Tensor, "npu") and callable(getattr(torch.Tensor, "npu", None))


def get_custom_op():
    import custom_ops_lib
    return custom_ops_lib


def run_test(name, data, lengths, offsets, initial, reduce_type, axis, expected_shape):
    """运行单个测试用例"""
    print(f"\n测试: {name}")
    print(f"  data shape: {data.shape}, dtype: {data.dtype}")
    print(f"  lengths: {lengths.shape if lengths is not None else None}")
    print(f"  offsets: {offsets.shape if offsets is not None else None}")
    print(f"  reduce: {reduce_type}, axis: {axis}")
    sys.stdout.flush()
    
    device = "npu:0"
    data_npu = data.to(device)
    lengths_npu = lengths.to(device) if lengths is not None else None
    offsets_npu = offsets.to(device) if offsets is not None else None
    initial_npu = initial.to(device) if initial is not None else None
    golden_npu = torch.zeros(expected_shape, dtype=data.dtype, device=device)
    
    custom_ops_lib = get_custom_op()
    
    try:
        result = custom_ops_lib.custom_op(
            data_npu, lengths_npu, offsets_npu, initial_npu,
            reduce_type, axis, False, golden_npu
        )
        print(f"  结果 shape: {result.shape}")
        print(f"  结果前5个值: {result.flatten()[:5].cpu()}")
        print(f"  [OK] 运行成功")
        return True
    except Exception as e:
        print(f"  [ERROR] {e}")
        return False


def main():
    if not has_npu():
        print("未检测到 NPU，退出")
        return 1
    
    print("=" * 60)
    print("SegmentReduce 快速验证")
    print("=" * 60)
    
    tests_passed = 0
    tests_total = 0
    
    # 测试1: 最简单的 sum - axis=0, float32（参考 test_op.py 使用 int64）
    print("\n" + "=" * 40)
    print("测试组1: 基本 sum 操作")
    tests_total += 1
    data = torch.randn(10, 5, dtype=torch.float32)
    lengths = torch.tensor([3, 3, 4], dtype=torch.int64)  # K=3 segments
    if run_test("sum_axis0_float32", data, lengths, None, None, "sum", 0, (3, 5)):
        tests_passed += 1
    
    # 测试2: 1D sum（参考 test_op.py case1）
    print("\n" + "=" * 40)
    print("测试组2: 1D sum")
    tests_total += 1
    data = torch.randn(32, dtype=torch.float32)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    if run_test("sum_1d_float32", data, lengths, None, None, "sum", 0, (3,)):
        tests_passed += 1
    
    # 测试3: offsets 模式（参考 test_op.py case9）
    print("\n" + "=" * 40)
    print("测试组3: offsets 模式")
    tests_total += 1
    data = torch.randn(32, dtype=torch.float32)
    offsets = torch.tensor([0, 10, 22, 32], dtype=torch.int64)  # 3 segments
    if run_test("sum_offsets_float32", data, None, offsets, None, "sum", 0, (3,)):
        tests_passed += 1
    
    # 测试4: float16（参考 test_op.py case1）
    print("\n" + "=" * 40)
    print("测试组4: float16")
    tests_total += 1
    data = torch.randn(32, dtype=torch.float16)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    if run_test("sum_fp16", data, lengths, None, None, "sum", 0, (3,)):
        tests_passed += 1
    
    # 测试5: max 操作（参考 test_op.py case3）
    print("\n" + "=" * 40)
    print("测试组5: max 操作")
    tests_total += 1
    data = torch.randn(32, dtype=torch.float32)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    if run_test("max_axis0", data, lengths, None, None, "max", 0, (3,)):
        tests_passed += 1
    
    # 测试6: 2D axis=0（参考 test_op.py case7）
    print("\n" + "=" * 40)
    print("测试组6: 2D axis=0")
    tests_total += 1
    data = torch.randn(32, 16, dtype=torch.float32)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)
    if run_test("sum_2d_axis0", data, lengths, None, None, "sum", 0, (3, 16)):
        tests_passed += 1
    
    print("\n" + "=" * 60)
    print(f"结果: {tests_passed}/{tests_total} 通过")
    print("=" * 60)
    
    return 0 if tests_passed == tests_total else 1


if __name__ == "__main__":
    sys.exit(main())
