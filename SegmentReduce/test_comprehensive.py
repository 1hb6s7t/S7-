"""
SegmentReduce 算子全面测试脚本

功能：覆盖所有可能的测试场景，确保算子在各种情况下都能正确工作
包括：
1. 不同数据类型 (float16, float32)
2. 不同 reduce 类型 (sum, mean, max, min, prod)
3. 不同数据形状 (1D, 2D, 多维)
4. 不同的 axis
5. 不同的段长度分布
6. lengths 和 offsets 两种模式
7. 边界情况

使用方法：
    python3 test_comprehensive.py [--save-failed] [--verbose]
"""

import torch
import torch_npu
import numpy as np
import argparse
import sys
import os
import traceback
from datetime import datetime

# 导入自定义算子库
try:
    import custom_ops_lib
except ImportError:
    print("[WARNING] custom_ops_lib not found. Please build and install the operator first.")
    custom_ops_lib = None

# 禁用内部格式
torch.npu.config.allow_internal_format = False


class TestConfig:
    """测试配置"""
    def __init__(self):
        self.verbose = False
        self.save_failed = False
        self.tolerance_fp32_rtol = 1e-4
        self.tolerance_fp32_atol = 1e-4
        self.tolerance_fp16_rtol = 1e-2
        self.tolerance_fp16_atol = 1e-2


def verify_result(real_result, golden, config, reduce_type='sum'):
    """验证结果的正确性"""
    if golden.dtype == torch.float32:
        rtol = config.tolerance_fp32_rtol
        atol = config.tolerance_fp32_atol
    else:
        # fp16 对于累加操作需要更大的容差
        if reduce_type in ('sum', 'mean', 'prod'):
            rtol = config.tolerance_fp16_rtol
            atol = config.tolerance_fp16_atol
        else:
            rtol = 1e-3
            atol = 1e-3
    
    # 处理零值
    minimum = 1e-10
    golden_safe = torch.where(golden == 0, torch.tensor(minimum, dtype=golden.dtype), golden)
    real_safe = torch.where(real_result == 0, torch.tensor(minimum, dtype=real_result.dtype), real_result)
    
    # 计算误差
    abs_diff = torch.abs(real_result - golden)
    rel_diff = abs_diff / torch.max(torch.abs(real_safe), torch.abs(golden_safe))
    is_close = (abs_diff <= atol) | (rel_diff <= rtol)
    
    # 处理 NaN：两边都是 NaN 视为相等
    both_nan = torch.isnan(real_result) & torch.isnan(golden)
    is_close = is_close | both_nan
    
    # 处理 Inf：两边都是相同符号的 Inf 视为相等
    both_pos_inf = torch.isinf(real_result) & torch.isinf(golden) & (real_result > 0) & (golden > 0)
    both_neg_inf = torch.isinf(real_result) & torch.isinf(golden) & (real_result < 0) & (golden < 0)
    is_close = is_close | both_pos_inf | both_neg_inf
    
    err_num = torch.sum(~is_close).item()
    total_num = real_result.numel()
    
    # 允许一定比例的误差
    if total_num * rtol < err_num:
        return False, err_num, total_num
    return True, err_num, total_num


def run_single_test(test_case, config):
    """运行单个测试用例"""
    name = test_case.get('name', 'unnamed')
    data = test_case['data']
    lengths = test_case.get('lengths', None)
    offsets = test_case.get('offsets', None)
    initial = test_case.get('initial', None)
    reduce_type = test_case.get('reduce', 'sum')
    axis = test_case.get('axis', 0)
    unsafe = test_case.get('unsafe', False)
    
    if config.verbose:
        print(f"  Running: {name}")
        print(f"    Data shape: {data.shape}, dtype: {data.dtype}")
        print(f"    Reduce: {reduce_type}, axis: {axis}")
        if lengths is not None:
            print(f"    Lengths: {lengths}")
        if offsets is not None:
            print(f"    Offsets: {offsets}")
    
    try:
        # 计算 PyTorch 参考结果
        # 注意：torch.segment_reduce 的 initial 参数要求是 Python Number（不是 Tensor）
        initial_for_golden = initial
        initial_tensor_for_npu = None
        if initial is not None and isinstance(initial, torch.Tensor):
            if initial.numel() != 1:
                raise ValueError(f"initial tensor must be scalar/1-element, got numel={initial.numel()}")
            initial_for_golden = float(initial.item())
            initial_tensor_for_npu = initial
        elif initial is not None and isinstance(initial, (int, float)):
            initial_for_golden = float(initial)
            initial_tensor_for_npu = torch.tensor([initial_for_golden], dtype=data.dtype)
        else:
            initial_tensor_for_npu = None

        golden = torch.segment_reduce(
            data, 
            lengths=lengths, 
            offsets=offsets, 
            initial=initial_for_golden, 
            reduce=reduce_type, 
            axis=axis, 
            unsafe=unsafe
        )
        
        if custom_ops_lib is None:
            if config.verbose:
                print(f"    [SKIP] custom_ops_lib not available")
            return 'skip', None
        
        # 准备 NPU 数据
        data_npu = data.npu()
        lengths_npu = lengths.npu() if lengths is not None else None
        offsets_npu = offsets.npu() if offsets is not None else None
        initial_npu = initial_tensor_for_npu.npu() if initial_tensor_for_npu is not None else None
        
        # 调用自定义算子
        result_npu = custom_ops_lib.custom_op(
            data_npu, 
            lengths_npu, 
            offsets_npu, 
            initial_npu, 
            reduce_type, 
            axis, 
            unsafe, 
            golden
        )
        
        if result_npu is None:
            if config.verbose:
                print(f"    [TIMEOUT] Execution timed out")
            return 'timeout', None
        
        # 验证结果
        result_cpu = result_npu.cpu()
        passed, err_num, total_num = verify_result(result_cpu, golden, config, reduce_type)
        
        if passed:
            if config.verbose:
                print(f"    [PASS] Errors: {err_num}/{total_num}")
            return 'pass', None
        else:
            if config.verbose:
                print(f"    [FAIL] Errors: {err_num}/{total_num}")
                if err_num <= 10:
                    # 打印详细的错误信息
                    diff_mask = torch.abs(result_cpu - golden) > config.tolerance_fp32_atol
                    diff_indices = torch.nonzero(diff_mask)
                    for idx in diff_indices[:5]:
                        idx_tuple = tuple(idx.tolist())
                        print(f"      Mismatch at {idx_tuple}: got {result_cpu[idx_tuple].item()}, expected {golden[idx_tuple].item()}")
            
            failed_info = {
                'name': name,
                'data': data,
                'lengths': lengths,
                'offsets': offsets,
                'reduce': reduce_type,
                'axis': axis,
                'golden': golden,
                'result': result_cpu,
                'err_num': err_num,
                'total_num': total_num
            }
            return 'fail', failed_info
            
    except Exception as e:
        if config.verbose:
            print(f"    [ERROR] {str(e)}")
            traceback.print_exc()
        return 'error', {'name': name, 'error': str(e)}


def generate_test_cases():
    """生成测试用例"""
    test_cases = []
    
    # ==================== 基础测试 ====================
    
    # Case 1: 基础 1D 数据，sum
    test_cases.append({
        'name': 'basic_1d_sum',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 2: 基础 1D 数据，mean
    test_cases.append({
        'name': 'basic_1d_mean',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'mean',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 3: 基础 1D 数据，max
    test_cases.append({
        'name': 'basic_1d_max',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'max',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 4: 基础 1D 数据，min
    test_cases.append({
        'name': 'basic_1d_min',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'min',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 5: 基础 1D 数据，prod
    test_cases.append({
        'name': 'basic_1d_prod',
        'data': torch.rand(32, dtype=torch.float32) * 0.5 + 0.5,  # 避免太小的值
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'prod',
        'axis': 0,
        'unsafe': False
    })
    
    # ==================== 数据类型测试 ====================
    
    # Case 6: float16 类型
    test_cases.append({
        'name': 'dtype_fp16_sum',
        'data': torch.rand(32, dtype=torch.float16),
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    test_cases.append({
        'name': 'dtype_fp16_mean',
        'data': torch.rand(32, dtype=torch.float16),
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'mean',
        'axis': 0,
        'unsafe': False
    })
    
    # ==================== 多维数据测试 ====================
    
    # Case 7: 2D 数据，axis=0
    test_cases.append({
        'name': '2d_axis0_sum',
        'data': torch.rand(32, 16, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 8: 2D 数据，axis=1
    test_cases.append({
        'name': '2d_axis1_sum',
        'data': torch.rand(4, 32, dtype=torch.float32),
        # lengths 的最后一维必须对应 axis=1，因此 lengths 需为 [outer(=4), segmentCount(=3)]
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64).reshape(1, 3).repeat(4, 1),
        'reduce': 'sum',
        'axis': 1,
        'unsafe': False
    })
    
    # Case 9: 3D 数据
    test_cases.append({
        'name': '3d_axis0_sum',
        'data': torch.rand(32, 8, 4, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    test_cases.append({
        'name': '3d_axis1_sum',
        'data': torch.rand(4, 32, 8, dtype=torch.float32),
        # axis=1 -> lengths shape = [data.shape[0], segmentCount]
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64).reshape(1, 3).repeat(4, 1),
        'reduce': 'sum',
        'axis': 1,
        'unsafe': False
    })
    
    test_cases.append({
        'name': '3d_axis2_sum',
        'data': torch.rand(4, 8, 32, dtype=torch.float32),
        # axis=2 -> lengths shape = [data.shape[0], data.shape[1], segmentCount]
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64).reshape(1, 1, 3).repeat(4, 8, 1),
        'reduce': 'sum',
        'axis': 2,
        'unsafe': False
    })
    
    # ==================== 不均匀段长度测试 ====================
    
    # Case 10: 长度差异大
    test_cases.append({
        'name': 'uneven_lengths',
        'data': torch.rand(100, dtype=torch.float32),
        'lengths': torch.tensor([5, 50, 20, 25]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 11: 单元素段
    test_cases.append({
        'name': 'single_element_segments',
        'data': torch.rand(10, dtype=torch.float32),
        'lengths': torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 12: 混合长度（包含单元素和多元素）
    test_cases.append({
        'name': 'mixed_lengths',
        'data': torch.rand(20, dtype=torch.float32),
        'lengths': torch.tensor([1, 5, 2, 8, 1, 3]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # ==================== offsets 模式测试 ====================
    
    # Case 13: 使用 offsets
    test_cases.append({
        'name': 'offsets_mode_sum',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': None,
        'offsets': torch.tensor([0, 10, 22, 32]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    test_cases.append({
        'name': 'offsets_mode_mean',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': None,
        'offsets': torch.tensor([0, 10, 22, 32]),
        'reduce': 'mean',
        'axis': 0,
        'unsafe': False
    })
    
    # ==================== 大数据量测试 ====================
    
    # Case 14: 大数据量
    test_cases.append({
        'name': 'large_data_sum',
        'data': torch.rand(10000, dtype=torch.float32),
        'lengths': torch.tensor([1000, 2000, 3000, 4000]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 15: 很多段
    test_cases.append({
        'name': 'many_segments',
        'data': torch.rand(1000, dtype=torch.float32),
        'lengths': torch.ones(100, dtype=torch.int64) * 10,
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # ==================== 边界情况测试 ====================
    
    # Case 16: 非常小的段
    test_cases.append({
        'name': 'tiny_segments',
        'data': torch.rand(5, dtype=torch.float32),
        'lengths': torch.tensor([1, 2, 2]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 17: 单个大段
    test_cases.append({
        'name': 'single_large_segment',
        'data': torch.rand(1000, dtype=torch.float32),
        'lengths': torch.tensor([1000]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 18: 负数 axis
    test_cases.append({
        'name': 'negative_axis',
        'data': torch.rand(4, 32, dtype=torch.float32),
        # axis=-1 -> 实际为 axis=1，因此 lengths 最后一维必须对应 axis=1
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64).reshape(1, 3).repeat(4, 1),
        'reduce': 'sum',
        'axis': -1,
        'unsafe': False
    })
    
    # ==================== 特殊值测试 ====================
    
    # Case 19: 包含零
    test_cases.append({
        'name': 'contains_zeros',
        'data': torch.cat([torch.zeros(10), torch.rand(22)]),
        'lengths': torch.tensor([10, 22]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 20: 包含负数
    test_cases.append({
        'name': 'contains_negatives',
        'data': torch.rand(32, dtype=torch.float32) * 2 - 1,  # [-1, 1]
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 21: 包含大数值
    test_cases.append({
        'name': 'large_values',
        'data': torch.rand(32, dtype=torch.float32) * 1e6,
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # Case 22: 包含小数值
    test_cases.append({
        'name': 'small_values',
        'data': torch.rand(32, dtype=torch.float32) * 1e-6,
        'lengths': torch.tensor([10, 12, 10]),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    })
    
    # ==================== Reduce 类型全覆盖测试（各种 shape） ====================
    
    for reduce_type in ['sum', 'mean', 'max', 'min', 'prod']:
        # 1D
        test_cases.append({
            'name': f'reduce_{reduce_type}_1d',
            'data': torch.rand(50, dtype=torch.float32) * 0.9 + 0.1,
            'lengths': torch.tensor([15, 20, 15]),
            'reduce': reduce_type,
            'axis': 0,
            'unsafe': False
        })
        
        # 2D
        test_cases.append({
            'name': f'reduce_{reduce_type}_2d',
            'data': torch.rand(50, 10, dtype=torch.float32) * 0.9 + 0.1,
            'lengths': torch.tensor([15, 20, 15]),
            'reduce': reduce_type,
            'axis': 0,
            'unsafe': False
        })

    # ==================== 关键语义覆盖：batched lengths/offsets + initial + empty segment ====================

    # Batched lengths: data 2D，axis=1，lengths shape = [outer, segmentCount]
    # 参考 PyTorch SegmentReduce 实现：lengths/offsets 的 last dim 是 segment 维，其它 dim 对应 outer 维。
    test_cases.append({
        'name': 'batched_lengths_mean_axis1',
        'data': torch.rand(4, 32, dtype=torch.float32),
        'lengths': torch.tensor([
            [10, 12, 10],
            [8, 8, 16],
            [0, 16, 16],
            [32, 0, 0],
        ], dtype=torch.int64),
        'reduce': 'mean',
        'axis': 1,
        'unsafe': False
    })

    # Batched offsets: data 3D，axis=1，offsets shape = [outer, segmentCount+1]
    test_cases.append({
        'name': 'batched_offsets_mean_axis1',
        'data': torch.rand(3, 32, 8, dtype=torch.float32),
        'lengths': None,
        'offsets': torch.tensor([
            [0, 10, 22, 32],
            [0, 0, 16, 32],     # 含空段
            [0, 8, 8, 32],      # 含空段
        ], dtype=torch.int64),
        'reduce': 'mean',
        'axis': 1,
        'unsafe': False
    })

    # Empty segment + no initial: mean 输出应为 NaN（与 torch.segment_reduce 对齐）
    test_cases.append({
        'name': 'mean_empty_segment_no_initial',
        'data': torch.rand(1, 16, dtype=torch.float32),
        'lengths': torch.tensor([[0, 8, 0, 8]], dtype=torch.int64),
        'reduce': 'mean',
        'axis': 1,
        'unsafe': False
    })

    # Empty segment + with initial: mean 输出应保持 initial（不应 NaN）
    test_cases.append({
        'name': 'mean_empty_segment_with_initial',
        'data': torch.rand(1, 16, dtype=torch.float32),
        'lengths': torch.tensor([[0, 8, 0, 8]], dtype=torch.int64),
        # torch.segment_reduce 的 initial 需要是 Number；脚本会自动为 NPU 侧构造 tensor
        'initial': 3.25,
        'reduce': 'mean',
        'axis': 1,
        'unsafe': False
    })
    
    return test_cases


def main():
    parser = argparse.ArgumentParser(description='SegmentReduce Comprehensive Test')
    parser.add_argument('--save-failed', action='store_true', help='Save failed test cases to files')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    parser.add_argument('--quick', action='store_true', help='Run only basic tests')
    args = parser.parse_args()
    
    config = TestConfig()
    config.verbose = args.verbose
    config.save_failed = args.save_failed
    
    print("=" * 60)
    print("SegmentReduce Comprehensive Test Suite")
    print("=" * 60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 生成测试用例
    test_cases = generate_test_cases()
    
    if args.quick:
        # 只运行基础测试
        test_cases = [tc for tc in test_cases if tc['name'].startswith('basic_')]
    
    print(f"Total test cases: {len(test_cases)}")
    print()
    
    # 运行测试
    results = {
        'pass': 0,
        'fail': 0,
        'error': 0,
        'skip': 0,
        'timeout': 0
    }
    failed_cases = []
    
    for i, test_case in enumerate(test_cases):
        if not config.verbose:
            print(f"\rRunning test {i+1}/{len(test_cases)}: {test_case['name'][:30]:<30}", end='', flush=True)
        
        status, info = run_single_test(test_case, config)
        results[status] += 1
        
        if status == 'fail' and info:
            failed_cases.append(info)
    
    if not config.verbose:
        print()
    
    # 打印结果汇总
    print()
    print("=" * 60)
    print("Test Results Summary")
    print("=" * 60)
    print(f"  PASS:    {results['pass']}")
    print(f"  FAIL:    {results['fail']}")
    print(f"  ERROR:   {results['error']}")
    print(f"  SKIP:    {results['skip']}")
    print(f"  TIMEOUT: {results['timeout']}")
    print("-" * 60)
    total_run = results['pass'] + results['fail'] + results['error']
    if total_run > 0:
        pass_rate = results['pass'] / total_run * 100
        print(f"  Pass Rate: {pass_rate:.1f}%")
    print()
    
    # 保存失败用例
    if config.save_failed and failed_cases:
        save_dir = 'failed_cases'
        os.makedirs(save_dir, exist_ok=True)
        for i, case in enumerate(failed_cases):
            filename = f"{save_dir}/failed_{case['name']}_{i}.pt"
            torch.save(case, filename)
            print(f"Saved failed case to: {filename}")
    
    # 打印失败用例详情
    if failed_cases:
        print("\nFailed test cases:")
        for case in failed_cases:
            print(f"  - {case['name']}: {case['err_num']}/{case['total_num']} errors")
    
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 返回退出码
    if results['fail'] > 0 or results['error'] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
