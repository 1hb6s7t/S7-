"""
SegmentReduceGrad 性能基准测试
模拟各种可能的测试场景，找到性能瓶颈

官方测试结果分析：
- Case1: 4.541 us (小数据，axis=0, sum, lengths)
- Case2: 6.346 us
- Case3: 15.703 us
- Case4: 581.599 us (最大瓶颈！占总时间 85%)
- Case5: 71.264 us

可能的场景：
1. 不同数据形状（小/中/大）
2. 不同 reduce 类型（sum, mean, max, min, prod）
3. 不同 axis 值（0, 1, -1）
4. lengths vs offsets
5. 不同 segment 数量和长度
6. 不同数据类型（float16, float32, bfloat16）
"""

import torch
import torch.nn.functional as F
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
import custom_ops_lib
torch.npu.config.allow_internal_format = False
import numpy as np
import sys
import time

def verify_result(real_result, golden):
    """验证结果正确性"""
    if golden.dtype == torch.float32:
        rtol = 1e-4
        atol = 1e-4
    else:
        rtol = 1e-3
        atol = 1e-3

    minimum = 10e-10
    golden = torch.where(golden == 0, minimum, golden)
    real_result = torch.where(real_result == 0, minimum, real_result)

    abs_diff = torch.abs(real_result - golden)
    rel_diff = abs_diff / torch.max(torch.abs(real_result), torch.abs(golden))
    is_close = (abs_diff <= atol) | (rel_diff <= rtol)
    both_nan = torch.isnan(real_result) & torch.isnan(golden)
    is_close = is_close | both_nan
    err_num = torch.sum(~is_close).item()

    if real_result.numel() * rtol < err_num:
        return False
    return True

# 模拟测试用例 - 覆盖各种可能的场景
benchmark_cases = {
    # ========== Case1 类似（小数据，axis=0, sum） ==========
    'sim_case1': {
        'description': '类似Case1: 小数据，axis=0，sum，lengths',
        'data': torch.randn(32, 8).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([10, 12, 10]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(3, 8).to(torch.float16) * 0.1
    },
    
    # ========== Case2 猜测（可能是 mean） ==========
    'sim_case2_mean': {
        'description': '类似Case2: 小数据，axis=0，mean',
        'data': torch.randn(32, 8).to(torch.float16),
        'reduce': 'mean',
        'lengths': torch.tensor([10, 12, 10]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(3, 8).to(torch.float16) * 0.1
    },
    
    # ========== Case3 猜测（可能是 max/min） ==========
    'sim_case3_max': {
        'description': '类似Case3: 小数据，axis=0，max',
        'data': torch.randn(32, 8).to(torch.float16),
        'reduce': 'max',
        'lengths': torch.tensor([10, 12, 10]).to(torch.int32),
        'axis': 0,
        'initial': None,
        'grad_output': torch.randn(3, 8).to(torch.float16) * 0.1
    },
    
    # ========== Case4 猜测（大数据或复杂 reduce） ==========
    
    # 猜测1：大数据 + sum
    'sim_case4_large_sum': {
        'description': '猜测Case4: 大数据，axis=0，sum',
        'data': torch.randn(10000, 256).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([2000, 3000, 2500, 2500]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(4, 256).to(torch.float16) * 0.1
    },
    
    # 猜测2：大数据 + prod（最复杂）
    'sim_case4_large_prod': {
        'description': '猜测Case4: 大数据，axis=0，prod',
        'data': torch.randn(1000, 64).to(torch.float16).clamp(0.1, 2.0),
        'reduce': 'prod',
        'lengths': torch.tensor([200, 300, 250, 250]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(1.0).to(torch.float16),
        'grad_output': torch.randn(4, 64).to(torch.float16) * 0.1
    },
    
    # 猜测3：非 axis=0（axis=1）
    'sim_case4_axis1': {
        'description': '猜测Case4: 中等数据，axis=1',
        'data': torch.randn(64, 1000).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([200, 300, 250, 250]).to(torch.int32),
        'axis': 1,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(64, 4).to(torch.float16) * 0.1
    },
    
    # 猜测4：使用 offsets
    'sim_case4_offsets': {
        'description': '猜测Case4: 使用 offsets',
        'data': torch.randn(1000, 64).to(torch.float16),
        'reduce': 'sum',
        'offsets': torch.tensor([0, 200, 500, 750, 1000]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(4, 64).to(torch.float16) * 0.1
    },
    
    # 猜测5：大量 segment
    'sim_case4_many_segments': {
        'description': '猜测Case4: 大量 segment',
        'data': torch.randn(1000, 32).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([10] * 100).to(torch.int32),  # 100 个 segment
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(100, 32).to(torch.float16) * 0.1
    },
    
    # 猜测6：超大数据
    'sim_case4_huge': {
        'description': '猜测Case4: 超大数据',
        'data': torch.randn(50000, 128).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([10000, 15000, 12500, 12500]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(4, 128).to(torch.float16) * 0.1
    },
    
    # 猜测7：max + 大数据
    'sim_case4_large_max': {
        'description': '猜测Case4: 大数据，max',
        'data': torch.randn(5000, 64).to(torch.float16),
        'reduce': 'max',
        'lengths': torch.tensor([1000, 1500, 1250, 1250]).to(torch.int32),
        'axis': 0,
        'initial': None,
        'grad_output': torch.randn(4, 64).to(torch.float16) * 0.1
    },
    
    # ========== Case5 猜测 ==========
    'sim_case5_min': {
        'description': '类似Case5: 中等数据，min',
        'data': torch.randn(500, 32).to(torch.float16),
        'reduce': 'min',
        'lengths': torch.tensor([100, 150, 125, 125]).to(torch.int32),
        'axis': 0,
        'initial': None,
        'grad_output': torch.randn(4, 32).to(torch.float16) * 0.1
    },
    
    # ========== 额外测试场景 ==========
    
    # float32 数据类型
    'test_float32': {
        'description': 'float32 数据类型',
        'data': torch.randn(1000, 64).to(torch.float32),
        'reduce': 'sum',
        'lengths': torch.tensor([200, 300, 250, 250]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float32),
        'grad_output': torch.randn(4, 64).to(torch.float32) * 0.1
    },
    
    # 3D 数据
    'test_3d': {
        'description': '3D 数据，axis=1',
        'data': torch.randn(8, 100, 32).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([20, 30, 25, 25]).to(torch.int32),
        'axis': 1,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(8, 4, 32).to(torch.float16) * 0.1
    },
    
    # 极端：单元素 segment
    'test_single_element': {
        'description': '单元素 segment',
        'data': torch.randn(100, 16).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([1] * 100).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(100, 16).to(torch.float16) * 0.1
    },
    
    # 极端：超大 segment
    'test_huge_segment': {
        'description': '超大单 segment',
        'data': torch.randn(10000, 64).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([10000]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(1, 64).to(torch.float16) * 0.1
    },
    
    # innerNum = 1
    'test_inner1': {
        'description': 'innerNum = 1',
        'data': torch.randn(1000).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([200, 300, 250, 250]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(4).to(torch.float16) * 0.1
    },
}


def run_single_benchmark(case_name, case_data, verbose=True):
    """运行单个基准测试"""
    data = case_data["data"]
    grad_output = case_data["grad_output"]
    lengths = case_data.get("lengths", None)
    offsets = case_data.get("offsets", None)
    initial = case_data.get("initial", None)
    reduce = case_data["reduce"]
    axis = case_data["axis"]
    description = case_data.get("description", case_name)
    
    # 计算数据统计
    data_shape = tuple(data.shape)
    data_numel = data.numel()
    grad_shape = tuple(grad_output.shape)
    seg_count = len(lengths) if lengths is not None else (len(offsets) - 1)
    
    try:
        # CPU 计算参考结果
        data_cpu = data.clone()
        data_cpu.requires_grad_(True)
        if lengths is not None:
            output_cpu = torch.segment_reduce(data_cpu, reduce=reduce, lengths=lengths, initial=initial, axis=axis)
        elif offsets is not None:
            output_cpu = torch.segment_reduce(data_cpu, reduce=reduce, offsets=offsets, initial=initial, axis=axis)
        output_cpu.backward(grad_output)
        pytorch_grad = data_cpu.grad.clone()
        
        # NPU 计算
        lengths_npu = lengths.npu() if lengths is not None else None
        offsets_npu = offsets.npu() if offsets is not None else None
        initial_npu = initial.npu() if initial is not None else None
        
        # 预热
        for _ in range(3):
            output_npu = custom_ops_lib.custom_op(
                grad_output.npu(), output_cpu.detach().npu(), data.detach().npu(),
                lengths_npu, offsets_npu, initial_npu, reduce, axis, pytorch_grad
            )
        torch.npu.synchronize()
        
        # 计时
        start_time = time.time()
        for _ in range(10):
            output_npu = custom_ops_lib.custom_op(
                grad_output.npu(), output_cpu.detach().npu(), data.detach().npu(),
                lengths_npu, offsets_npu, initial_npu, reduce, axis, pytorch_grad
            )
        torch.npu.synchronize()
        end_time = time.time()
        
        avg_time_ms = (end_time - start_time) / 10 * 1000
        
        # 验证正确性
        is_correct = verify_result(output_npu.cpu(), pytorch_grad)
        
        if verbose:
            status = "✓ PASS" if is_correct else "✗ FAIL"
            print(f"\n{'='*60}")
            print(f"Case: {case_name}")
            print(f"Description: {description}")
            print(f"Data shape: {data_shape}, numel: {data_numel}")
            print(f"Grad shape: {grad_shape}")
            print(f"Segments: {seg_count}, reduce: {reduce}, axis: {axis}")
            print(f"dtype: {data.dtype}")
            print(f"Avg time: {avg_time_ms:.3f} ms")
            print(f"Status: {status}")
            
        return {
            'case_name': case_name,
            'description': description,
            'data_shape': data_shape,
            'data_numel': data_numel,
            'seg_count': seg_count,
            'reduce': reduce,
            'axis': axis,
            'dtype': str(data.dtype),
            'avg_time_ms': avg_time_ms,
            'is_correct': is_correct
        }
        
    except Exception as e:
        if verbose:
            print(f"\n{'='*60}")
            print(f"Case: {case_name} - ERROR: {e}")
        return {
            'case_name': case_name,
            'description': description,
            'error': str(e),
            'avg_time_ms': -1,
            'is_correct': False
        }


def run_all_benchmarks():
    """运行所有基准测试"""
    print("="*60)
    print("SegmentReduceGrad 性能基准测试")
    print("="*60)
    
    results = []
    for case_name, case_data in benchmark_cases.items():
        result = run_single_benchmark(case_name, case_data)
        results.append(result)
    
    # 汇总结果
    print("\n" + "="*60)
    print("测试结果汇总")
    print("="*60)
    print(f"{'Case':<25} {'Time(ms)':<12} {'Status':<10} {'Reduce':<8} {'Segments':<10}")
    print("-"*60)
    
    # 按时间排序
    results.sort(key=lambda x: x.get('avg_time_ms', 999999), reverse=True)
    
    for r in results:
        if 'error' in r:
            print(f"{r['case_name']:<25} {'ERROR':<12} {'FAIL':<10}")
        else:
            status = "PASS" if r['is_correct'] else "FAIL"
            print(f"{r['case_name']:<25} {r['avg_time_ms']:<12.3f} {status:<10} {r['reduce']:<8} {r['seg_count']:<10}")
    
    # 找出耗时最长的案例
    print("\n" + "="*60)
    print("性能瓶颈分析（按耗时排序）")
    print("="*60)
    for i, r in enumerate(results[:5]):
        if r.get('avg_time_ms', -1) > 0:
            print(f"{i+1}. {r['case_name']}: {r['avg_time_ms']:.3f} ms")
            print(f"   {r.get('description', '')}")
            print(f"   data_shape={r.get('data_shape')}, reduce={r.get('reduce')}, axis={r.get('axis')}")


def run_specific_case(case_name):
    """运行特定测试用例"""
    if case_name in benchmark_cases:
        run_single_benchmark(case_name, benchmark_cases[case_name])
    else:
        print(f"Unknown case: {case_name}")
        print(f"Available cases: {list(benchmark_cases.keys())}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        case_name = sys.argv[1]
        if case_name == "all":
            run_all_benchmarks()
        else:
            run_specific_case(case_name)
    else:
        print("Usage:")
        print("  python test_benchmark.py all           # 运行所有测试")
        print("  python test_benchmark.py <case_name>   # 运行特定测试")
        print("\nAvailable cases:")
        for name, data in benchmark_cases.items():
            print(f"  {name}: {data.get('description', '')}")
