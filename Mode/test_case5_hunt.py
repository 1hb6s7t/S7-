#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Case5 问题猎杀脚本
专门针对可能导致 Run failed 的边界情况进行测试

Run failed 通常意味着:
1. 内核执行异常（内存越界、除零等）
2. API 使用不当
3. 资源分配失败

重点测试:
1. 超大 reduceLen（可能导致 UB 溢出）
2. 极端的 outputNum（0, 1, 非常大）
3. 特殊的维度组合
4. 边界对齐问题
5. 所有数据类型的极端情况
"""

import torch
import torch_npu
import numpy as np
import sys
import traceback

try:
    import custom_ops_lib
except ImportError:
    print("错误: 无法导入 custom_ops_lib")
    print("请确保已正确安装自定义算子")
    sys.exit(1)

# 设置设备
device = torch.device("npu:0")
torch.npu.set_device(device)
torch.npu.config.allow_internal_format = False

def get_dtype_name(dtype):
    dtype_names = {
        torch.float16: "float16",
        torch.float32: "float32",
        torch.int8: "int8",
        torch.int16: "int16",
        torch.int32: "int32",
        torch.int64: "int64",
        torch.uint8: "uint8",
    }
    return dtype_names.get(dtype, str(dtype))

def create_test_data(shape, dtype):
    """创建测试数据"""
    if dtype in [torch.float16, torch.float32]:
        return torch.randn(shape, dtype=dtype, device="cpu")
    elif dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=dtype, device="cpu")
    elif dtype == torch.int8:
        return torch.randint(-128, 128, shape, dtype=dtype, device="cpu")
    elif dtype == torch.int16:
        return torch.randint(-32768, 32767, shape, dtype=dtype, device="cpu")
    elif dtype == torch.int32:
        return torch.randint(-1000000, 1000000, shape, dtype=dtype, device="cpu")
    elif dtype == torch.int64:
        return torch.randint(-1000000, 1000000, shape, dtype=dtype, device="cpu")
    return torch.randn(shape, dtype=torch.float32, device="cpu")

def run_mode_test(shape, dim, dtype, keepdim=False, desc=""):
    """运行单个 Mode 测试"""
    try:
        # 生成测试数据
        x = create_test_data(shape, dtype)
        
        # CPU 参考结果
        cpu_values, cpu_indices = torch.mode(x, dim=dim, keepdim=keepdim)
        
        # NPU 计算
        x_npu = x.to(device)
        # 创建 NPU 上的输出 tensor
        npu_values_out = torch.empty_like(cpu_values).to(device)
        npu_indices_out = torch.empty_like(cpu_indices, dtype=torch.int64).to(device)
        
        # 调用算子并使用返回值
        npu_values, npu_indices = custom_ops_lib.custom_op(
            x_npu, dim, keepdim, npu_values_out, npu_indices_out
        )
        
        # 同步并获取结果
        torch.npu.synchronize()
        npu_values_cpu = npu_values.cpu()
        npu_indices_cpu = npu_indices.cpu()
        
        # 验证 values 是否匹配
        values_match = torch.equal(cpu_values, npu_values_cpu)
        if not values_match:
            return False, "values 不匹配"
        
        # 验证 indices 是否指向正确的值（不要求与 CPU indices 完全相等）
        try:
            if not keepdim:
                indices_for_gather = npu_indices_cpu.unsqueeze(dim).to(torch.int64)
            else:
                indices_for_gather = npu_indices_cpu.to(torch.int64)
            gathered = torch.gather(x, dim, indices_for_gather)
            gathered = gathered.squeeze(dim) if not keepdim else gathered
            indices_valid = torch.equal(gathered, npu_values_cpu)
            if not indices_valid:
                return False, "indices 无效"
        except Exception as e:
            return False, f"indices 验证失败: {e}"
        
        return True, None
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"

def test_category(category_name, tests):
    """运行一个测试类别"""
    print(f"\n{'='*60}")
    print(f"测试类别: {category_name}")
    print('='*60)
    
    passed = 0
    failed = 0
    
    for test_desc, shape, dim, dtype, keepdim in tests:
        full_desc = f"{test_desc} shape={shape}, dim={dim}, dtype={get_dtype_name(dtype)}, keepdim={keepdim}"
        result, error = run_mode_test(shape, dim, dtype, keepdim, test_desc)
        if result:
            print(f"✓ {full_desc}")
            passed += 1
        else:
            print(f"✗ {full_desc}")
            if error:
                print(f"  错误: {error}")
            failed += 1
    
    print(f"\n{category_name} 结果: 通过 {passed}/{passed+failed}")
    return passed, failed

def main():
    print("="*60)
    print("Case5 问题猎杀脚本")
    print("="*60)
    
    all_passed = 0
    all_failed = 0
    
    # ============================================================
    # 1. 超大 reduceLen 测试 - 可能导致 UB 内存溢出
    # ============================================================
    large_reduce_tests = [
        # (描述, shape, dim, dtype, keepdim)
        ("reduceLen=1000", (10, 1000), 1, torch.float32, False),
        ("reduceLen=2000", (5, 2000), 1, torch.float32, False),
        ("reduceLen=5000", (2, 5000), 1, torch.float32, False),
        ("reduceLen=10000", (1, 10000), 1, torch.float32, False),
        ("reduceLen=20000", (1, 20000), 1, torch.float32, False),
        # 不同数据类型的大 reduceLen
        ("reduceLen=10000 fp16", (1, 10000), 1, torch.float16, False),
        ("reduceLen=10000 int32", (1, 10000), 1, torch.int32, False),
        ("reduceLen=10000 int64", (1, 10000), 1, torch.int64, False),
        ("reduceLen=10000 int8", (1, 10000), 1, torch.int8, False),
        ("reduceLen=10000 uint8", (1, 10000), 1, torch.uint8, False),
    ]
    p, f = test_category("超大 reduceLen", large_reduce_tests)
    all_passed += p
    all_failed += f
    
    # ============================================================
    # 2. 超大 outputNum 测试
    # ============================================================
    large_output_tests = [
        ("outputNum=1000", (1000, 10), 1, torch.float32, False),
        ("outputNum=5000", (5000, 10), 1, torch.float32, False),
        ("outputNum=10000", (10000, 10), 1, torch.float32, False),
        # 2D 组合
        ("outputNum=10000 (100x100)", (100, 100, 10), 2, torch.float32, False),
        ("outputNum=10000 (1000x10)", (1000, 10, 5), 2, torch.float32, False),
    ]
    p, f = test_category("超大 outputNum", large_output_tests)
    all_passed += p
    all_failed += f
    
    # ============================================================
    # 3. 极端小的情况
    # ============================================================
    small_tests = [
        # 最小情况
        ("最小 1x1", (1, 1), 0, torch.float32, False),
        ("最小 1x1", (1, 1), 1, torch.float32, False),
        ("最小 1x1 keepdim", (1, 1), 0, torch.float32, True),
        # reduceLen=1
        ("reduceLen=1", (10, 1), 1, torch.float32, False),
        ("reduceLen=1 大output", (10000, 1), 1, torch.float32, False),
        # outputNum=1
        ("outputNum=1", (1, 10000), 0, torch.float32, False),
        # 单元素
        ("单元素", (1,), 0, torch.float32, False),
        ("单元素 keepdim", (1,), 0, torch.float32, True),
    ]
    p, f = test_category("极端小情况", small_tests)
    all_passed += p
    all_failed += f
    
    # ============================================================
    # 4. 非对齐尺寸测试 (非32倍数)
    # ============================================================
    unaligned_tests = [
        # 各种非对齐的 reduceLen
        ("reduceLen=31", (10, 31), 1, torch.float32, False),
        ("reduceLen=33", (10, 33), 1, torch.float32, False),
        ("reduceLen=63", (10, 63), 1, torch.float32, False),
        ("reduceLen=65", (10, 65), 1, torch.float32, False),
        ("reduceLen=127", (10, 127), 1, torch.float32, False),
        ("reduceLen=129", (10, 129), 1, torch.float32, False),
        ("reduceLen=255", (10, 255), 1, torch.float32, False),
        ("reduceLen=257", (10, 257), 1, torch.float32, False),
        ("reduceLen=1023", (10, 1023), 1, torch.float32, False),
        ("reduceLen=1025", (10, 1025), 1, torch.float32, False),
        # 非对齐的 outputNum
        ("outputNum=31", (31, 100), 1, torch.float32, False),
        ("outputNum=33", (33, 100), 1, torch.float32, False),
        ("outputNum=41", (41, 100), 1, torch.float32, False),  # 质数
        ("outputNum=43", (43, 100), 1, torch.float32, False),  # 质数
    ]
    p, f = test_category("非对齐尺寸", unaligned_tests)
    all_passed += p
    all_failed += f
    
    # ============================================================
    # 5. 高维张量测试
    # ============================================================
    high_dim_tests = [
        # 3D
        ("3D dim=0", (10, 20, 30), 0, torch.float32, False),
        ("3D dim=1", (10, 20, 30), 1, torch.float32, False),
        ("3D dim=2", (10, 20, 30), 2, torch.float32, False),
        ("3D dim=-1", (10, 20, 30), -1, torch.float32, False),
        ("3D dim=-2", (10, 20, 30), -2, torch.float32, False),
        ("3D dim=-3", (10, 20, 30), -3, torch.float32, False),
        # 4D
        ("4D dim=0", (5, 10, 15, 20), 0, torch.float32, False),
        ("4D dim=1", (5, 10, 15, 20), 1, torch.float32, False),
        ("4D dim=2", (5, 10, 15, 20), 2, torch.float32, False),
        ("4D dim=3", (5, 10, 15, 20), 3, torch.float32, False),
        # 5D
        ("5D dim=0", (2, 3, 4, 5, 6), 0, torch.float32, False),
        ("5D dim=2", (2, 3, 4, 5, 6), 2, torch.float32, False),
        ("5D dim=4", (2, 3, 4, 5, 6), 4, torch.float32, False),
        # 6D
        ("6D dim=0", (2, 3, 4, 5, 6, 7), 0, torch.float32, False),
        ("6D dim=3", (2, 3, 4, 5, 6, 7), 3, torch.float32, False),
        ("6D dim=5", (2, 3, 4, 5, 6, 7), 5, torch.float32, False),
    ]
    p, f = test_category("高维张量", high_dim_tests)
    all_passed += p
    all_failed += f
    
    # ============================================================
    # 6. 所有数据类型的全面测试
    # ============================================================
    all_dtypes = [torch.float16, torch.float32, torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8]
    dtype_tests = []
    for dtype in all_dtypes:
        dtype_tests.extend([
            (f"{get_dtype_name(dtype)} 小", (10, 100), 1, dtype, False),
            (f"{get_dtype_name(dtype)} 中", (100, 100), 1, dtype, False),
            (f"{get_dtype_name(dtype)} 大", (1000, 100), 1, dtype, False),
            (f"{get_dtype_name(dtype)} 非对齐", (37, 73), 1, dtype, False),
            (f"{get_dtype_name(dtype)} dim=0", (100, 50), 0, dtype, False),
            (f"{get_dtype_name(dtype)} keepdim", (100, 50), 1, dtype, True),
            (f"{get_dtype_name(dtype)} 3D", (10, 20, 30), 1, dtype, False),
        ])
    p, f = test_category("所有数据类型", dtype_tests)
    all_passed += p
    all_failed += f
    
    # ============================================================
    # 7. BLOCK_DIM 边界测试
    # ============================================================
    block_dim_tests = [
        # outputNum 接近 MAX_BLOCK_DIM (40)
        ("outputNum=39", (39, 100), 1, torch.float32, False),
        ("outputNum=40", (40, 100), 1, torch.float32, False),
        ("outputNum=41", (41, 100), 1, torch.float32, False),
        ("outputNum=79", (79, 100), 1, torch.float32, False),
        ("outputNum=80", (80, 100), 1, torch.float32, False),
        ("outputNum=81", (81, 100), 1, torch.float32, False),
        # 2D outputNum
        ("outputNum=40 (8x5)", (8, 5, 100), 2, torch.float32, False),
        ("outputNum=40 (5x8)", (5, 8, 100), 2, torch.float32, False),
        ("outputNum=40 (10x4)", (10, 4, 100), 2, torch.float32, False),
        ("outputNum=40 (4x10)", (4, 10, 100), 2, torch.float32, False),
    ]
    p, f = test_category("BLOCK_DIM 边界", block_dim_tests)
    all_passed += p
    all_failed += f
    
    # ============================================================
    # 8. 非最后维度的大规模测试 (TilingKey=2)
    # ============================================================
    general_kernel_tests = [
        # 非最后维度，数据不连续
        ("3D dim=0 大", (100, 50, 50), 0, torch.float32, False),
        ("3D dim=1 大", (50, 100, 50), 1, torch.float32, False),
        ("4D dim=0", (50, 20, 30, 40), 0, torch.float32, False),
        ("4D dim=1", (20, 50, 30, 40), 1, torch.float32, False),
        ("4D dim=2", (20, 30, 50, 40), 2, torch.float32, False),
        # 大 innerNum
        ("大 innerNum", (10, 100, 1000), 1, torch.float32, False),
    ]
    p, f = test_category("非最后维度 (TilingKey=2)", general_kernel_tests)
    all_passed += p
    all_failed += f
    
    # ============================================================
    # 最终结果
    # ============================================================
    print("\n" + "="*60)
    print("最终测试结果")
    print("="*60)
    print(f"总计: 通过 {all_passed}/{all_passed+all_failed}")
    print(f"失败: {all_failed}")
    
    if all_failed > 0:
        print("\n⚠️ 存在失败的测试用例，可能是 Case5 失败的原因!")
        return 1
    else:
        print("\n✓ 所有测试通过")
        return 0

if __name__ == "__main__":
    sys.exit(main())
