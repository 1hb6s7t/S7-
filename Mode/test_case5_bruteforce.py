#!/usr/bin/env python3
"""
Case5 暴力测试脚本
随机生成形状/维度/数据类型/keepdim 组合，对比 torch.mode 与自定义算子
用于定位 Run failed 或 Wrong answer 的具体场景
"""

import torch
import torch_npu
import custom_ops_lib
import numpy as np
import random
import sys
import traceback
import time

torch.npu.config.allow_internal_format = False

# 支持的数据类型
DTYPES = [
    torch.float16,
    torch.float32,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
]

# 数据类型名称映射
DTYPE_NAMES = {
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.int8: "int8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.uint8: "uint8",
}

# 精度标准
TOLERANCES = {
    torch.float16: {"rtol": 1e-3, "atol": 1e-3},
    torch.float32: {"rtol": 1e-4, "atol": 1e-4},
    torch.int8: {"rtol": 0, "atol": 0},
    torch.int16: {"rtol": 0, "atol": 0},
    torch.int32: {"rtol": 0, "atol": 0},
    torch.int64: {"rtol": 0, "atol": 0},
    torch.uint8: {"rtol": 0, "atol": 0},
}


def get_ele(a, dim, keepdim, mode_idx):
    """根据索引从原tensor中获取对应元素"""
    if keepdim:
        elem = torch.gather(a, dim=dim, index=mode_idx)
    else:
        new_shape = list(mode_idx.shape)
        new_shape.insert(dim, 1)
        mode_idx_expand = mode_idx.reshape(new_shape)
        elem = torch.gather(a, dim=dim, index=mode_idx_expand)
        elem = elem.squeeze(dim=dim)
    return elem


def verify_result(real_result, golden, dtype):
    """验证结果精度"""
    tol = TOLERANCES[dtype]
    rtol = tol["rtol"]
    atol = tol["atol"]
    
    if rtol == 0 and atol == 0:
        # 整数类型，要求完全一致
        return torch.equal(real_result, golden)
    
    # 浮点类型
    minimum = 1e-10
    golden_safe = torch.where(golden == 0, torch.tensor(minimum, dtype=golden.dtype), golden)
    real_safe = torch.where(real_result == 0, torch.tensor(minimum, dtype=real_result.dtype), real_result)
    
    abs_diff = torch.abs(real_safe - golden_safe)
    rel_diff = abs_diff / torch.max(torch.abs(real_safe), torch.abs(golden_safe))
    is_close = (abs_diff <= atol) | (rel_diff <= rtol)
    both_nan = torch.isnan(real_result) & torch.isnan(golden)
    is_close = is_close | both_nan
    
    err_num = torch.sum(~is_close).item()
    threshold = max(1, int(real_result.numel() * rtol))
    return err_num <= threshold


def generate_random_tensor(shape, dtype):
    """生成随机测试数据"""
    if dtype in [torch.float16, torch.float32]:
        # 浮点数：多种值域
        value_range = random.choice([
            (-1.0, 1.0),
            (-10.0, 10.0),
            (-1000.0, 1000.0),
            (0.0, 1.0),
        ])
        tensor = torch.empty(shape, dtype=torch.float32).uniform_(value_range[0], value_range[1])
        return tensor.to(dtype)
    elif dtype == torch.int8:
        return torch.randint(-128, 127, shape, dtype=dtype)
    elif dtype == torch.uint8:
        return torch.randint(0, 255, shape, dtype=dtype)
    elif dtype == torch.int16:
        return torch.randint(-1000, 1000, shape, dtype=dtype)
    elif dtype == torch.int32:
        return torch.randint(-100000, 100000, shape, dtype=dtype)
    elif dtype == torch.int64:
        return torch.randint(-100000, 100000, shape, dtype=dtype)
    else:
        return torch.randn(shape).to(dtype)


def generate_random_shape(max_dims=6, max_total_elements=1000000):
    """生成随机形状"""
    ndim = random.randint(1, max_dims)
    
    # 生成各维度大小
    shape = []
    remaining_elements = max_total_elements
    for i in range(ndim):
        if i == ndim - 1:
            # 最后一维，确保不超过总元素数
            max_dim = min(10000, remaining_elements)
        else:
            max_dim = min(500, int(remaining_elements ** (1.0 / (ndim - i))))
        
        dim_size = random.randint(1, max(1, max_dim))
        shape.append(dim_size)
        remaining_elements = remaining_elements // max(1, dim_size)
    
    return tuple(shape)


def run_single_test(shape, dim, keepdim, dtype, timeout=30):
    """运行单个测试用例"""
    try:
        # 生成输入
        input_tensor = generate_random_tensor(shape, dtype)
        
        # CPU参考结果
        golden_values, golden_indices = torch.mode(input_tensor, dim=dim, keepdim=keepdim)
        
        # NPU结果
        start_time = time.time()
        values_npu, indices_npu = custom_ops_lib.custom_op(
            input_tensor.npu(), dim, keepdim, golden_values, golden_indices
        )
        elapsed = time.time() - start_time
        
        if values_npu is None or indices_npu is None:
            return False, "Timeout or execution failed"
        
        # 验证值
        values_cpu = values_npu.cpu()
        indices_cpu = indices_npu.cpu()
        
        # 1. 验证值精度
        if not verify_result(values_cpu, golden_values, dtype):
            diff = (values_cpu - golden_values).abs()
            return False, f"Values mismatch: max_diff={diff.max().item()}"
        
        # 2. 验证索引对应的值
        rdim = dim % input_tensor.ndim
        elem = get_ele(input_tensor, rdim, keepdim, indices_cpu)
        if not torch.equal(values_cpu, elem):
            return False, "Index-value mismatch: gathered values don't match returned values"
        
        return True, f"Pass (time={elapsed:.3f}s)"
        
    except Exception as e:
        return False, f"Exception: {str(e)}\n{traceback.format_exc()}"


def run_bruteforce_tests(num_tests=100, seed=None):
    """运行暴力随机测试"""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    print(f"=" * 80)
    print(f"开始暴力测试: {num_tests} 个随机用例")
    print(f"=" * 80)
    
    passed = 0
    failed = 0
    failed_cases = []
    
    for i in range(num_tests):
        # 随机选择参数
        dtype = random.choice(DTYPES)
        shape = generate_random_shape()
        dim = random.randint(-len(shape), len(shape) - 1)
        keepdim = random.choice([True, False])
        
        desc = f"Test {i+1}/{num_tests}: shape={shape}, dim={dim}, keepdim={keepdim}, dtype={DTYPE_NAMES[dtype]}"
        
        success, msg = run_single_test(shape, dim, keepdim, dtype)
        
        if success:
            passed += 1
            print(f"[PASS] {desc} - {msg}")
        else:
            failed += 1
            print(f"[FAIL] {desc} - {msg}")
            failed_cases.append({
                "shape": shape,
                "dim": dim,
                "keepdim": keepdim,
                "dtype": DTYPE_NAMES[dtype],
                "error": msg,
            })
    
    print(f"\n" + "=" * 80)
    print(f"测试完成: {passed}/{num_tests} 通过, {failed}/{num_tests} 失败")
    print(f"=" * 80)
    
    if failed_cases:
        print(f"\n失败用例汇总:")
        for i, case in enumerate(failed_cases):
            print(f"  {i+1}. shape={case['shape']}, dim={case['dim']}, "
                  f"keepdim={case['keepdim']}, dtype={case['dtype']}")
            print(f"     Error: {case['error'][:200]}...")
    
    return passed, failed, failed_cases


def run_targeted_tests():
    """针对性测试：可能导致 Case5 失败的场景"""
    print(f"=" * 80)
    print("针对性测试：Case5 可能的失败场景")
    print(f"=" * 80)
    
    test_cases = [
        # 1. 单元素输出（大outputNum）
        {"shape": (100000,), "dim": -1, "keepdim": False, "dtype": torch.float16, "desc": "大1D tensor"},
        {"shape": (10000, 2), "dim": -1, "keepdim": False, "dtype": torch.float32, "desc": "reduceLen=2, 大outputNum"},
        {"shape": (50000, 1), "dim": -1, "keepdim": False, "dtype": torch.int32, "desc": "reduceLen=1, 大outputNum"},
        
        # 2. 非最后维度
        {"shape": (100, 200, 50), "dim": 1, "keepdim": False, "dtype": torch.float16, "desc": "非最后维度dim=1"},
        {"shape": (50, 100, 80), "dim": 0, "keepdim": True, "dtype": torch.float32, "desc": "第一维度dim=0"},
        
        # 3. 高维tensor
        {"shape": (2, 3, 4, 5, 6, 7), "dim": -1, "keepdim": False, "dtype": torch.float16, "desc": "6维tensor"},
        {"shape": (10, 10, 10, 10, 10), "dim": 2, "keepdim": True, "dtype": torch.int32, "desc": "5维tensor中间维度"},
        
        # 4. 边界reduceLen
        {"shape": (1000, 1), "dim": -1, "keepdim": False, "dtype": torch.float16, "desc": "reduceLen=1"},
        {"shape": (500, 2), "dim": -1, "keepdim": False, "dtype": torch.float32, "desc": "reduceLen=2"},
        {"shape": (100, 3), "dim": -1, "keepdim": False, "dtype": torch.int8, "desc": "reduceLen=3"},
        
        # 5. 大reduceLen
        {"shape": (10, 50000), "dim": -1, "keepdim": False, "dtype": torch.float16, "desc": "大reduceLen"},
        {"shape": (5, 100000), "dim": -1, "keepdim": True, "dtype": torch.float32, "desc": "超大reduceLen"},
        
        # 6. 特殊数据类型
        {"shape": (1000, 100), "dim": -1, "keepdim": False, "dtype": torch.int8, "desc": "int8类型"},
        {"shape": (1000, 100), "dim": -1, "keepdim": False, "dtype": torch.uint8, "desc": "uint8类型"},
        {"shape": (1000, 100), "dim": -1, "keepdim": False, "dtype": torch.int64, "desc": "int64类型"},
        
        # 7. keepdim变化
        {"shape": (500, 200), "dim": -1, "keepdim": True, "dtype": torch.float16, "desc": "keepdim=True"},
        {"shape": (500, 200), "dim": 0, "keepdim": True, "dtype": torch.float32, "desc": "dim=0, keepdim=True"},
        
        # 8. 负数dim
        {"shape": (100, 200, 50), "dim": -2, "keepdim": False, "dtype": torch.float16, "desc": "负数dim=-2"},
        {"shape": (50, 100, 80, 20), "dim": -3, "keepdim": True, "dtype": torch.int32, "desc": "负数dim=-3"},
        
        # 9. 单元素tensor
        {"shape": (1,), "dim": 0, "keepdim": False, "dtype": torch.float16, "desc": "单元素1D"},
        {"shape": (1, 1, 1), "dim": -1, "keepdim": True, "dtype": torch.float32, "desc": "单元素3D"},
        
        # 10. 非对齐形状
        {"shape": (13, 17, 19), "dim": -1, "keepdim": False, "dtype": torch.float16, "desc": "质数形状"},
        {"shape": (31, 37), "dim": 0, "keepdim": True, "dtype": torch.int32, "desc": "质数2D"},
    ]
    
    passed = 0
    failed = 0
    failed_cases = []
    
    for i, tc in enumerate(test_cases):
        shape = tc["shape"]
        dim = tc["dim"]
        keepdim = tc["keepdim"]
        dtype = tc["dtype"]
        desc = tc["desc"]
        
        print(f"\nTest {i+1}/{len(test_cases)}: {desc}")
        print(f"  shape={shape}, dim={dim}, keepdim={keepdim}, dtype={DTYPE_NAMES[dtype]}")
        
        success, msg = run_single_test(shape, dim, keepdim, dtype)
        
        if success:
            passed += 1
            print(f"  [PASS] {msg}")
        else:
            failed += 1
            print(f"  [FAIL] {msg}")
            failed_cases.append({
                "desc": desc,
                "shape": shape,
                "dim": dim,
                "keepdim": keepdim,
                "dtype": DTYPE_NAMES[dtype],
                "error": msg,
            })
    
    print(f"\n" + "=" * 80)
    print(f"针对性测试完成: {passed}/{len(test_cases)} 通过, {failed}/{len(test_cases)} 失败")
    print(f"=" * 80)
    
    if failed_cases:
        print(f"\n失败用例:")
        for i, case in enumerate(failed_cases):
            print(f"  {i+1}. {case['desc']}: shape={case['shape']}, dim={case['dim']}, "
                  f"keepdim={case['keepdim']}, dtype={case['dtype']}")
            print(f"     Error: {case['error'][:200]}...")
    
    return passed, failed, failed_cases


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "targeted":
            run_targeted_tests()
        elif sys.argv[1] == "random":
            num_tests = int(sys.argv[2]) if len(sys.argv) > 2 else 100
            seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
            run_bruteforce_tests(num_tests=num_tests, seed=seed)
        else:
            print(f"Usage: python {sys.argv[0]} [targeted|random [num_tests] [seed]]")
    else:
        # 默认：先运行针对性测试，再运行少量随机测试
        print("运行针对性测试...")
        run_targeted_tests()
        
        print("\n\n运行随机测试...")
        run_bruteforce_tests(num_tests=50, seed=42)
