#!/usr/bin/env python3
"""极端测试脚本 - 模拟 Case4/5 场景"""

import torch
import torch_npu
import numpy as np
import time

torch.npu.set_device("npu:0")

# 加载自定义算子
import custom_ops_lib


def test_mode(name, data, dim, keepdim=False, timeout=30):
    """测试单个模式计算"""
    try:
        dtype = data.dtype
        
        # CPU 参考结果
        cpu_values, cpu_indices = torch.mode(data, dim=dim, keepdim=keepdim)
        
        # NPU 计算
        npu_input = data.npu()
        npu_golden_values = cpu_values.npu()
        npu_golden_indices = cpu_indices.npu()
        
        start = time.time()
        npu_values, npu_indices = custom_ops_lib.custom_op(
            npu_input, dim, keepdim, npu_golden_values, npu_golden_indices
        )
        elapsed = time.time() - start
        
        npu_values_cpu = npu_values.cpu()
        
        # 验证 values
        values_match = torch.equal(cpu_values, npu_values_cpu)
        
        if values_match:
            print(f"✓ {name} ({elapsed*1000:.1f}ms)")
            return True
        else:
            diff_mask = cpu_values != npu_values_cpu
            diff_count = diff_mask.sum().item()
            print(f"✗ {name} - values 不匹配: {diff_count}/{cpu_values.numel()}")
            if diff_count <= 3:
                print(f"  CPU: {cpu_values[diff_mask][:3]}")
                print(f"  NPU: {npu_values_cpu[diff_mask][:3]}")
            return False
    except Exception as e:
        print(f"✗ {name} - 异常: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_tests():
    print("=" * 60)
    print("极端测试 - 模拟 Case4/5")
    print("=" * 60)
    
    results = {}
    
    # Case4 可能的场景：大 outputNum
    print("\n" + "=" * 60)
    print("1. 大 outputNum 场景 (Case4 候选)")
    print("=" * 60)
    case4_tests = []
    for output_num in [10000, 50000, 100000, 200000]:
        for reduce_len in [10, 50, 100, 200]:
            name = f"output={output_num}, reduce={reduce_len}"
            data = torch.randint(-100, 100, (output_num, reduce_len), dtype=torch.float32)
            case4_tests.append(test_mode(name, data, 1))
    results["Case4候选"] = f"{sum(case4_tests)}/{len(case4_tests)}"
    
    # Case5 可能的场景：超大数据
    print("\n" + "=" * 60)
    print("2. 超大数据场景 (Case5 候选)")
    print("=" * 60)
    case5_tests = []
    
    # 超大 reduceLen（使用较小的值范围以增加重复，保持唯一值 < 640）
    for reduce_len in [10000, 20000, 50000]:
        name = f"超大reduceLen={reduce_len}"
        # 使用 [-300, 300] 范围，最多 601 个唯一值
        data = torch.randint(-300, 300, (1, reduce_len), dtype=torch.float32)
        case5_tests.append(test_mode(name, data, 1))
    
    # 超大 outputNum + reduceLen
    for output_num, reduce_len in [(10000, 1000), (1000, 10000), (50000, 100)]:
        name = f"output={output_num}, reduce={reduce_len}"
        data = torch.randint(-100, 100, (output_num, reduce_len), dtype=torch.float32)
        case5_tests.append(test_mode(name, data, 1))
    
    results["Case5候选"] = f"{sum(case5_tests)}/{len(case5_tests)}"
    
    # 高唯一值场景（控制在 MAX_TRACK=640 范围内）
    print("\n" + "=" * 60)
    print("3. 高唯一值场景（MAX_TRACK=640）")
    print("=" * 60)
    unique_tests = []
    for reduce_len in [500, 600, 640, 700]:
        name = f"高唯一值 reduce={reduce_len}"
        # 生成几乎全是唯一值的数据
        data = torch.rand(1, reduce_len, dtype=torch.float32) * reduce_len
        unique_tests.append(test_mode(name, data, 1))
    results["高唯一值"] = f"{sum(unique_tests)}/{len(unique_tests)}"
    
    # 各种数据类型 + 大数据
    print("\n" + "=" * 60)
    print("4. 各种数据类型 + 大数据")
    print("=" * 60)
    dtype_tests = []
    for dtype in [torch.float32, torch.float16, torch.int32, torch.int64, torch.int16, torch.int8]:
        name = f"{dtype} large"
        if dtype in [torch.float32, torch.float16]:
            data = torch.randint(-100, 100, (1000, 500)).to(dtype)
        else:
            data = torch.randint(-100, 100, (1000, 500), dtype=dtype)
        dtype_tests.append(test_mode(name, data, 1))
    results["大数据各类型"] = f"{sum(dtype_tests)}/{len(dtype_tests)}"
    
    # 非最后维度 + 大数据
    print("\n" + "=" * 60)
    print("5. 非最后维度 + 大数据")
    print("=" * 60)
    dim_tests = []
    for shape, dim in [((500, 100, 10), 0), ((100, 500, 10), 1), ((10, 100, 500), 2)]:
        name = f"shape={shape}, dim={dim}"
        data = torch.randint(-100, 100, shape, dtype=torch.float32)
        dim_tests.append(test_mode(name, data, dim))
    results["非最后维度大数据"] = f"{sum(dim_tests)}/{len(dim_tests)}"
    
    # 汇总
    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)
    all_pass = True
    for category, result in results.items():
        passed, total = result.split("/")
        status = "✓" if passed == total else "✗"
        if passed != total:
            all_pass = False
        print(f"{status} {category}: {result}")
    
    return all_pass


if __name__ == "__main__":
    success = run_tests()
    print("\n" + "=" * 60)
    if success:
        print("全部测试通过！")
    else:
        print("存在失败测试，需要进一步调试")

