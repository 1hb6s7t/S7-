"""
使用官方 profiler 分析 SegmentReduceGrad 性能

这个脚本会：
1. 运行单个测试用例
2. 使用 msprof 收集性能数据
3. 解析 op_summary.csv 获取详细耗时

用法：
    python profile_benchmark.py <case_name>
    
    case_name 可以是：
    - sim_case1, sim_case2_mean, sim_case3_max, ...
    - sim_case4_large_sum, sim_case4_large_prod, sim_case4_axis1, ...
"""

import torch
import torch.nn.functional as F
import torch_npu
import custom_ops_lib
torch.npu.config.allow_internal_format = False
import numpy as np
import sys
import csv
from pathlib import Path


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
        print(f"[ERROR] result error")
        return False
    print("test pass")
    return True


# 模拟测试用例
benchmark_cases = {
    # ========== 基础场景 ==========
    'sim_case1': {
        'description': '类似Case1: 小数据，axis=0，sum，lengths',
        'data': torch.randn(32, 8).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([10, 12, 10]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(3, 8).to(torch.float16) * 0.1
    },
    
    'sim_case2_mean': {
        'description': '类似Case2: 小数据，axis=0，mean',
        'data': torch.randn(32, 8).to(torch.float16),
        'reduce': 'mean',
        'lengths': torch.tensor([10, 12, 10]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(3, 8).to(torch.float16) * 0.1
    },
    
    'sim_case3_max': {
        'description': '类似Case3: 小数据，axis=0，max',
        'data': torch.randn(32, 8).to(torch.float16),
        'reduce': 'max',
        'lengths': torch.tensor([10, 12, 10]).to(torch.int32),
        'axis': 0,
        'initial': None,
        'grad_output': torch.randn(3, 8).to(torch.float16) * 0.1
    },
    
    # ========== Case4 猜测（大数据场景） ==========
    
    'sim_case4_large_sum': {
        'description': '猜测Case4: 大数据，axis=0，sum',
        'data': torch.randn(10000, 256).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([2000, 3000, 2500, 2500]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(4, 256).to(torch.float16) * 0.1
    },
    
    'sim_case4_large_prod': {
        'description': '猜测Case4: 大数据，axis=0，prod',
        'data': torch.randn(1000, 64).to(torch.float16).clamp(0.1, 2.0),
        'reduce': 'prod',
        'lengths': torch.tensor([200, 300, 250, 250]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(1.0).to(torch.float16),
        'grad_output': torch.randn(4, 64).to(torch.float16) * 0.1
    },
    
    'sim_case4_axis1': {
        'description': '猜测Case4: 中等数据，axis=1',
        'data': torch.randn(64, 1000).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([200, 300, 250, 250]).to(torch.int32),
        'axis': 1,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(64, 4).to(torch.float16) * 0.1
    },
    
    'sim_case4_offsets': {
        'description': '猜测Case4: 使用 offsets',
        'data': torch.randn(1000, 64).to(torch.float16),
        'reduce': 'sum',
        'offsets': torch.tensor([0, 200, 500, 750, 1000]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(4, 64).to(torch.float16) * 0.1
    },
    
    'sim_case4_many_segments': {
        'description': '猜测Case4: 大量 segment',
        'data': torch.randn(1000, 32).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([10] * 100).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(100, 32).to(torch.float16) * 0.1
    },
    
    'sim_case4_huge': {
        'description': '猜测Case4: 超大数据',
        'data': torch.randn(50000, 128).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([10000, 15000, 12500, 12500]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(4, 128).to(torch.float16) * 0.1
    },
    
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
    
    # ========== 额外测试 ==========
    'test_float32': {
        'description': 'float32 数据类型',
        'data': torch.randn(1000, 64).to(torch.float32),
        'reduce': 'sum',
        'lengths': torch.tensor([200, 300, 250, 250]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float32),
        'grad_output': torch.randn(4, 64).to(torch.float32) * 0.1
    },
    
    'test_3d': {
        'description': '3D 数据，axis=1',
        'data': torch.randn(8, 100, 32).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([20, 30, 25, 25]).to(torch.int32),
        'axis': 1,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(8, 4, 32).to(torch.float16) * 0.1
    },
    
    'test_single_element': {
        'description': '单元素 segment',
        'data': torch.randn(100, 16).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([1] * 100).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(100, 16).to(torch.float16) * 0.1
    },
    
    'test_huge_segment': {
        'description': '超大单 segment',
        'data': torch.randn(10000, 64).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([10000]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(1, 64).to(torch.float16) * 0.1
    },
    
    'test_inner1': {
        'description': 'innerNum = 1',
        'data': torch.randn(1000).to(torch.float16),
        'reduce': 'sum',
        'lengths': torch.tensor([200, 300, 250, 250]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(4).to(torch.float16) * 0.1
    },
    
    # ========== 针对 Case4 可能场景的更精确猜测 ==========
    
    # 581us 对应大约 5-6 million 元素的处理
    'case4_guess_a': {
        'description': 'Case4猜测A: 超大数据+sum',
        'data': torch.randn(100000, 64).to(torch.float16),  # 6.4M 元素
        'reduce': 'sum',
        'lengths': torch.tensor([20000, 30000, 25000, 25000]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(4, 64).to(torch.float16) * 0.1
    },
    
    'case4_guess_b': {
        'description': 'Case4猜测B: 大数据+max+大segment',
        'data': torch.randn(20000, 128).to(torch.float16),  # 2.56M 元素
        'reduce': 'max',
        'lengths': torch.tensor([4000, 6000, 5000, 5000]).to(torch.int32),
        'axis': 0,
        'initial': None,
        'grad_output': torch.randn(4, 128).to(torch.float16) * 0.1
    },
    
    'case4_guess_c': {
        'description': 'Case4猜测C: 大数据+prod',
        'data': torch.randn(5000, 256).to(torch.float16).clamp(0.5, 1.5),  # 1.28M 元素
        'reduce': 'prod',
        'lengths': torch.tensor([1000, 1500, 1250, 1250]).to(torch.int32),
        'axis': 0,
        'initial': torch.tensor(1.0).to(torch.float16),
        'grad_output': torch.randn(4, 256).to(torch.float16) * 0.1
    },
    
    'case4_guess_d': {
        'description': 'Case4猜测D: 3D大数据+axis=1',
        'data': torch.randn(32, 5000, 64).to(torch.float16),  # 10.24M 元素
        'reduce': 'sum',
        'lengths': torch.tensor([1000, 1500, 1250, 1250]).to(torch.int32),
        'axis': 1,
        'initial': torch.tensor(0.0).to(torch.float16),
        'grad_output': torch.randn(32, 4, 64).to(torch.float16) * 0.1
    },
}


def run_case(case_name):
    """运行测试用例（供 msprof 调用）"""
    if case_name not in benchmark_cases:
        print(f"Unknown case: {case_name}")
        print(f"Available cases: {list(benchmark_cases.keys())}")
        return
    
    case_data = benchmark_cases[case_name]
    
    data = case_data["data"]
    grad_output = case_data["grad_output"]
    lengths = case_data.get("lengths", None)
    offsets = case_data.get("offsets", None)
    initial = case_data.get("initial", None)
    reduce = case_data["reduce"]
    axis = case_data["axis"]
    description = case_data.get("description", case_name)
    
    print(f"\n{'='*60}")
    print(f"Case: {case_name}")
    print(f"Description: {description}")
    print(f"Data shape: {tuple(data.shape)}, numel: {data.numel()}")
    print(f"Grad shape: {tuple(grad_output.shape)}")
    seg_count = len(lengths) if lengths is not None else (len(offsets) - 1)
    print(f"Segments: {seg_count}, reduce: {reduce}, axis: {axis}")
    print(f"dtype: {data.dtype}")
    print("="*60)
    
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
    
    output_npu = custom_ops_lib.custom_op(
        grad_output.npu(), output_cpu.detach().npu(), data.detach().npu(),
        lengths_npu, offsets_npu, initial_npu, reduce, axis, pytorch_grad
    )
    
    # 验证正确性
    if verify_result(output_npu.cpu(), pytorch_grad):
        print(f"{case_name} verify result pass!")
    else:
        print(f"{case_name} verify result failed!")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        case_name = sys.argv[1]
        if case_name == "list":
            print("Available cases:")
            for name, data in benchmark_cases.items():
                print(f"  {name}: {data.get('description', '')}")
        else:
            run_case(case_name)
    else:
        print("Usage:")
        print("  python profile_benchmark.py <case_name>   # 运行特定测试")
        print("  python profile_benchmark.py list          # 列出所有测试")
        print("\nWith msprof:")
        print("  msprof --application=\"python profile_benchmark.py <case_name>\"")
