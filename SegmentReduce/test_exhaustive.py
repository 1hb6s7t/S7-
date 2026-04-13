#!/usr/bin/env python3
"""
SegmentReduce 算子全面测试脚本

覆盖场景：
1. 所有数据类型：float16, float32
2. 所有 reduce 类型：sum, mean, max, min, prod
3. 各种维度：1D, 2D, 3D, 4D
4. 各种 axis 值
5. lengths 模式和 offsets 模式
6. 各种 segment 配置
7. 空段测试
8. initial 值测试
9. 边界情况
10. 特殊值测试
11. batched lengths/offsets 测试
12. 大数据量测试

使用方法：
    python3 test_exhaustive.py [--verbose] [--filter PATTERN] [--stop-on-fail]
"""

import torch
import torch_npu
import numpy as np
import argparse
import sys
import traceback
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple

# 尝试导入自定义算子库
try:
    import custom_ops_lib
    CUSTOM_OPS_AVAILABLE = True
except ImportError:
    CUSTOM_OPS_AVAILABLE = False
    print("[WARNING] custom_ops_lib not available, will only run golden tests")

# 禁用内部格式
torch.npu.config.allow_internal_format = False


class TestResult:
    """测试结果类"""
    def __init__(self, name: str):
        self.name = name
        self.status = "pending"  # pending, pass, fail, error, skip
        self.message = ""
        self.expected = None
        self.actual = None
        self.error_count = 0
        self.total_count = 0


def compare_tensors(actual: torch.Tensor, expected: torch.Tensor, 
                   rtol: float = 1e-3, atol: float = 1e-5) -> Tuple[bool, int, int]:
    """
    比较两个张量，返回 (是否全部匹配, 错误数, 总数)
    特殊处理 NaN 值：两边都是 NaN 视为匹配
    注意：numpy 不支持 bfloat16，这里使用 torch 进行比较
    """
    if actual.shape != expected.shape:
        return False, -1, -1

    a = actual.detach().cpu()
    e = expected.detach().cpu()

    # 统一转 float32 做比较（避免 bf16 -> numpy 的不支持问题）
    if a.dtype == torch.bfloat16 or e.dtype == torch.bfloat16:
        a = a.float()
        e = e.float()

    close = torch.isclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
    errors = int((~close).sum().item())
    total = close.numel()
    return errors == 0, errors, total


def run_npu_op(data: torch.Tensor, 
               lengths: Optional[torch.Tensor],
               offsets: Optional[torch.Tensor],
               initial: Optional[torch.Tensor],
               reduce: str,
               axis: int,
               golden_output: torch.Tensor) -> torch.Tensor:
    """运行 NPU 算子"""
    if not CUSTOM_OPS_AVAILABLE:
        raise RuntimeError("custom_ops_lib not available")
    
    # 准备数据
    data_npu = data.npu()
    lengths_npu = lengths.npu() if lengths is not None else None
    offsets_npu = offsets.npu() if offsets is not None else None
    initial_npu = initial.npu() if initial is not None else None
    
    # 调用算子
    result = custom_ops_lib.custom_op(
        data_npu,
        lengths_npu,
        offsets_npu,
        initial_npu,
        reduce,
        axis,
        False,  # unsafe
        golden_output
    )
    
    return result.cpu()


def run_golden(data: torch.Tensor,
               lengths: Optional[torch.Tensor],
               offsets: Optional[torch.Tensor],
               initial: Optional[float],
               reduce: str,
               axis: int) -> torch.Tensor:
    """运行 PyTorch 参考实现"""
    return torch.segment_reduce(
        data,
        lengths=lengths,
        offsets=offsets,
        initial=initial,
        reduce=reduce,
        axis=axis,
        unsafe=False
    )


def generate_test_cases() -> List[Dict[str, Any]]:
    """生成所有测试用例"""
    test_cases = []
    
    # ============================================================
    # 1. 基础功能测试 - 各种 reduce 类型
    # ============================================================
    for dtype in [torch.float16, torch.bfloat16, torch.float32]:
        for reduce in ['sum', 'mean', 'max', 'min', 'prod']:
            # 1D 基础测试
            test_cases.append({
                'name': f'basic_1d_{reduce}_{dtype}'.replace('torch.', ''),
                'data': torch.rand(32, dtype=dtype),
                'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
                'offsets': None,
                'initial': None,
                'reduce': reduce,
                'axis': 0,
                'category': 'basic'
            })
    
    # ============================================================
    # 2. Mean 专项测试（Case2 可能相关）
    # ============================================================
    
    # 2.1 各种数据规模的 mean
    for size in [16, 32, 64, 100, 128, 256, 512, 1000, 1024]:
        seg_count = min(size // 4, 10)
        if seg_count < 2:
            seg_count = 2
        seg_len = size // seg_count
        remainder = size - seg_len * seg_count
        lengths = [seg_len] * seg_count
        lengths[-1] += remainder
        
        test_cases.append({
            'name': f'mean_size_{size}',
            'data': torch.rand(size, dtype=torch.float32),
            'lengths': torch.tensor(lengths, dtype=torch.int64),
            'offsets': None,
            'initial': None,
            'reduce': 'mean',
            'axis': 0,
            'category': 'mean'
        })
    
    # 2.2 Mean 各种 segment 配置
    test_cases.append({
        'name': 'mean_uniform_segments',
        'data': torch.rand(100, dtype=torch.float32),
        'lengths': torch.tensor([25, 25, 25, 25], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'mean'
    })
    
    test_cases.append({
        'name': 'mean_varying_segments',
        'data': torch.rand(100, dtype=torch.float32),
        'lengths': torch.tensor([5, 15, 30, 40, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'mean'
    })
    
    test_cases.append({
        'name': 'mean_single_element_segments',
        'data': torch.rand(10, dtype=torch.float32),
        'lengths': torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'mean'
    })
    
    test_cases.append({
        'name': 'mean_two_segments',
        'data': torch.rand(100, dtype=torch.float32),
        'lengths': torch.tensor([50, 50], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'mean'
    })
    
    test_cases.append({
        'name': 'mean_many_segments',
        'data': torch.rand(100, dtype=torch.float32),
        'lengths': torch.tensor([2] * 50, dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'mean'
    })
    
    test_cases.append({
        'name': 'mean_single_large_segment',
        'data': torch.rand(1000, dtype=torch.float32),
        'lengths': torch.tensor([1000], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'mean'
    })
    
    # 2.3 Mean with float16
    test_cases.append({
        'name': 'mean_fp16_basic',
        'data': torch.rand(32, dtype=torch.float16),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'mean'
    })

    # 2.3 Mean with bfloat16（官方 Case2 很可能覆盖 bf16）
    test_cases.append({
        'name': 'mean_bf16_basic',
        'data': torch.rand(32, dtype=torch.bfloat16),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'mean'
    })
    
    test_cases.append({
        'name': 'mean_fp16_large',
        'data': torch.rand(1000, dtype=torch.float16),
        'lengths': torch.tensor([100, 200, 300, 400], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'mean'
    })
    
    # ============================================================
    # 3. 多维张量测试
    # ============================================================
    
    # 3.1 2D 张量，axis=0
    test_cases.append({
        'name': '2d_axis0_sum',
        'data': torch.rand(32, 16, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'sum',
        'axis': 0,
        'category': 'multidim'
    })
    
    test_cases.append({
        'name': '2d_axis0_mean',
        'data': torch.rand(32, 16, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'multidim'
    })
    
    # 3.2 2D 张量，axis=1 (需要 batched lengths)
    test_cases.append({
        'name': '2d_axis1_sum',
        'data': torch.rand(4, 32, dtype=torch.float32),
        'lengths': torch.tensor([[10, 12, 10]] * 4, dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'sum',
        'axis': 1,
        'category': 'multidim'
    })
    
    test_cases.append({
        'name': '2d_axis1_mean',
        'data': torch.rand(4, 32, dtype=torch.float32),
        'lengths': torch.tensor([[10, 12, 10]] * 4, dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 1,
        'category': 'multidim'
    })
    
    # 3.3 3D 张量
    test_cases.append({
        'name': '3d_axis0_mean',
        'data': torch.rand(32, 8, 4, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'multidim'
    })
    
    test_cases.append({
        'name': '3d_axis1_mean',
        'data': torch.rand(4, 32, 8, dtype=torch.float32),
        'lengths': torch.tensor([[10, 12, 10]] * 4, dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 1,
        'category': 'multidim'
    })
    
    # 3.4 负数 axis
    test_cases.append({
        'name': '2d_axis_neg1_mean',
        'data': torch.rand(4, 32, dtype=torch.float32),
        'lengths': torch.tensor([[10, 12, 10]] * 4, dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': -1,
        'category': 'multidim'
    })
    
    # ============================================================
    # 4. Offsets 模式测试
    # ============================================================
    
    test_cases.append({
        'name': 'offsets_sum',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': None,
        'offsets': torch.tensor([0, 10, 22, 32], dtype=torch.int64),
        'initial': None,
        'reduce': 'sum',
        'axis': 0,
        'category': 'offsets'
    })
    
    test_cases.append({
        'name': 'offsets_mean',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': None,
        'offsets': torch.tensor([0, 10, 22, 32], dtype=torch.int64),
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'offsets'
    })
    
    test_cases.append({
        'name': 'offsets_uneven',
        'data': torch.rand(100, dtype=torch.float32),
        'lengths': None,
        'offsets': torch.tensor([0, 5, 20, 50, 90, 100], dtype=torch.int64),
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'offsets'
    })
    
    # ============================================================
    # 5. 空段测试
    # ============================================================
    
    test_cases.append({
        'name': 'empty_segment_sum',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 0, 12, 0, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'sum',
        'axis': 0,
        'category': 'empty_segment'
    })
    
    test_cases.append({
        'name': 'empty_segment_mean',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 0, 12, 0, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'empty_segment'
    })
    
    test_cases.append({
        'name': 'empty_segment_max',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 0, 12, 0, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'max',
        'axis': 0,
        'category': 'empty_segment'
    })
    
    test_cases.append({
        'name': 'all_empty_segments',
        'data': torch.rand(0, dtype=torch.float32),
        'lengths': torch.tensor([0, 0, 0], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'sum',
        'axis': 0,
        'category': 'empty_segment'
    })
    
    # ============================================================
    # 6. Initial 值测试
    # ============================================================
    
    test_cases.append({
        'name': 'initial_sum',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': 1.0,
        'reduce': 'sum',
        'axis': 0,
        'category': 'initial'
    })
    
    test_cases.append({
        'name': 'initial_mean',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': 0.5,
        'reduce': 'mean',
        'axis': 0,
        'category': 'initial'
    })
    
    test_cases.append({
        'name': 'initial_empty_segment_mean',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 0, 12, 0, 10], dtype=torch.int64),
        'offsets': None,
        'initial': 999.0,
        'reduce': 'mean',
        'axis': 0,
        'category': 'initial'
    })
    
    # ============================================================
    # 7. 特殊数值测试
    # ============================================================
    
    # 包含 NaN
    data_with_nan = torch.rand(32, dtype=torch.float32)
    data_with_nan[5] = float('nan')
    data_with_nan[15] = float('nan')
    test_cases.append({
        'name': 'special_nan_sum',
        'data': data_with_nan.clone(),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'sum',
        'axis': 0,
        'category': 'special'
    })
    
    test_cases.append({
        'name': 'special_nan_max',
        'data': data_with_nan.clone(),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'max',
        'axis': 0,
        'category': 'special'
    })
    
    # 包含负数
    test_cases.append({
        'name': 'special_negative',
        'data': torch.rand(32, dtype=torch.float32) * 2 - 1,  # [-1, 1]
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'sum',
        'axis': 0,
        'category': 'special'
    })
    
    # 包含零
    data_with_zeros = torch.rand(32, dtype=torch.float32)
    data_with_zeros[::4] = 0
    test_cases.append({
        'name': 'special_zeros',
        'data': data_with_zeros,
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'prod',
        'axis': 0,
        'category': 'special'
    })
    
    # 大数值
    test_cases.append({
        'name': 'special_large_values',
        'data': torch.rand(32, dtype=torch.float32) * 1e6,
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'sum',
        'axis': 0,
        'category': 'special'
    })
    
    # 小数值
    test_cases.append({
        'name': 'special_small_values',
        'data': torch.rand(32, dtype=torch.float32) * 1e-6,
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'sum',
        'axis': 0,
        'category': 'special'
    })
    
    # ============================================================
    # 8. 大数据量测试
    # ============================================================
    
    test_cases.append({
        'name': 'large_1k',
        'data': torch.rand(1000, dtype=torch.float32),
        'lengths': torch.tensor([100, 200, 300, 400], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'large'
    })
    
    test_cases.append({
        'name': 'large_10k',
        'data': torch.rand(10000, dtype=torch.float32),
        'lengths': torch.tensor([1000, 2000, 3000, 4000], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'large'
    })
    
    test_cases.append({
        'name': 'large_100k',
        'data': torch.rand(100000, dtype=torch.float32),
        'lengths': torch.tensor([10000, 20000, 30000, 40000], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'large'
    })
    
    test_cases.append({
        'name': 'large_many_segments',
        'data': torch.rand(10000, dtype=torch.float32),
        'lengths': torch.tensor([10] * 1000, dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'large'
    })
    
    # ============================================================
    # 9. 边界情况测试
    # ============================================================
    
    # 单个 segment
    test_cases.append({
        'name': 'edge_single_segment',
        'data': torch.rand(100, dtype=torch.float32),
        'lengths': torch.tensor([100], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'edge'
    })
    
    # 单元素数据
    test_cases.append({
        'name': 'edge_single_element',
        'data': torch.rand(1, dtype=torch.float32),
        'lengths': torch.tensor([1], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'edge'
    })
    
    # 两个 segment
    test_cases.append({
        'name': 'edge_two_segments',
        'data': torch.rand(10, dtype=torch.float32),
        'lengths': torch.tensor([5, 5], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'edge'
    })
    
    # 非常不均匀的 segments
    test_cases.append({
        'name': 'edge_uneven_segments',
        'data': torch.rand(101, dtype=torch.float32),
        'lengths': torch.tensor([1, 100], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'edge'
    })
    
    test_cases.append({
        'name': 'edge_uneven_segments_reverse',
        'data': torch.rand(101, dtype=torch.float32),
        'lengths': torch.tensor([100, 1], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'edge'
    })
    
    # ============================================================
    # 10. 官方可能的 Case2 推测测试
    # ============================================================
    
    # Case2 推测 1: 与 Case1 相似但 float32 + mean
    test_cases.append({
        'name': 'case2_guess_1',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'case2_guess'
    })
    
    # Case2 推测 2: float16 + mean
    test_cases.append({
        'name': 'case2_guess_2',
        'data': torch.rand(32, dtype=torch.float16),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'case2_guess'
    })
    
    # Case2 推测 3: 2D mean axis=0
    test_cases.append({
        'name': 'case2_guess_3',
        'data': torch.rand(32, 16, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'case2_guess'
    })
    
    # Case2 推测 4: 2D mean axis=1 batched
    test_cases.append({
        'name': 'case2_guess_4',
        'data': torch.rand(4, 32, dtype=torch.float32),
        'lengths': torch.tensor([[10, 12, 10]] * 4, dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 1,
        'category': 'case2_guess'
    })
    
    # Case2 推测 5: offsets 模式 mean
    test_cases.append({
        'name': 'case2_guess_5',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': None,
        'offsets': torch.tensor([0, 10, 22, 32], dtype=torch.int64),
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'case2_guess'
    })
    
    # Case2 推测 6: mean with empty segments
    test_cases.append({
        'name': 'case2_guess_6',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 0, 12, 0, 10], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'case2_guess'
    })
    
    # Case2 推测 7: mean with initial
    test_cases.append({
        'name': 'case2_guess_7',
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'offsets': None,
        'initial': 0.0,
        'reduce': 'mean',
        'axis': 0,
        'category': 'case2_guess'
    })
    
    # Case2 推测 8: 3D mean
    test_cases.append({
        'name': 'case2_guess_8',
        'data': torch.rand(8, 32, 4, dtype=torch.float32),
        'lengths': torch.tensor([[10, 12, 10]] * 8, dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 1,
        'category': 'case2_guess'
    })
    
    # Case2 推测 9: 大数据 mean
    test_cases.append({
        'name': 'case2_guess_9',
        'data': torch.rand(1000, dtype=torch.float32),
        'lengths': torch.tensor([100, 200, 300, 400], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'case2_guess'
    })
    
    # Case2 推测 10: 特殊 lengths 配置
    test_cases.append({
        'name': 'case2_guess_10',
        'data': torch.rand(100, dtype=torch.float32),
        'lengths': torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 55], dtype=torch.int64),
        'offsets': None,
        'initial': None,
        'reduce': 'mean',
        'axis': 0,
        'category': 'case2_guess'
    })
    
    return test_cases


def run_single_test(test_case: Dict[str, Any], verbose: bool = False) -> TestResult:
    """运行单个测试用例"""
    result = TestResult(test_case['name'])
    
    try:
        data = test_case['data']
        lengths = test_case['lengths']
        offsets = test_case['offsets']
        initial = test_case['initial']
        reduce_type = test_case['reduce']
        axis = test_case['axis']
        
        # 准备 initial 参数
        initial_for_golden = initial
        initial_tensor = None
        if initial is not None:
            initial_tensor = torch.tensor([initial], dtype=data.dtype)
        
        # 运行 golden
        try:
            golden = run_golden(data, lengths, offsets, initial_for_golden, reduce_type, axis)
        except Exception as e:
            result.status = "skip"
            result.message = f"Golden error: {str(e)}"
            return result
        
        if not CUSTOM_OPS_AVAILABLE:
            result.status = "skip"
            result.message = "custom_ops_lib not available"
            return result
        
        # 运行 NPU
        try:
            actual = run_npu_op(data, lengths, offsets, initial_tensor, reduce_type, axis, golden)
        except Exception as e:
            result.status = "error"
            result.message = f"NPU error: {str(e)}"
            if verbose:
                traceback.print_exc()
            return result
        
        # 比较结果
        rtol = 1e-2 if data.dtype == torch.float16 else 1e-3
        atol = 1e-3 if data.dtype == torch.float16 else 1e-5
        
        match, errors, total = compare_tensors(actual, golden, rtol=rtol, atol=atol)
        
        result.expected = golden
        result.actual = actual
        result.error_count = errors
        result.total_count = total
        
        if match:
            result.status = "pass"
            result.message = f"OK ({total} elements)"
        else:
            result.status = "fail"
            result.message = f"Mismatch: {errors}/{total} errors"
            
    except Exception as e:
        result.status = "error"
        result.message = f"Exception: {str(e)}"
        if verbose:
            traceback.print_exc()
    
    return result


def main():
    parser = argparse.ArgumentParser(description='SegmentReduce 全面测试')
    parser.add_argument('--verbose', '-v', action='store_true', help='详细输出')
    parser.add_argument('--filter', '-f', type=str, default=None, help='过滤测试名称')
    parser.add_argument('--category', '-c', type=str, default=None, 
                        help='过滤类别 (basic, mean, multidim, offsets, empty_segment, initial, special, large, edge, case2_guess)')
    parser.add_argument('--stop-on-fail', '-s', action='store_true', help='失败时停止')
    parser.add_argument('--show-diff', action='store_true', help='显示差异详情')
    args = parser.parse_args()
    
    print("=" * 70)
    print("SegmentReduce 全面测试")
    print("=" * 70)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"custom_ops_lib: {'可用' if CUSTOM_OPS_AVAILABLE else '不可用'}")
    print()
    
    # 生成测试用例
    test_cases = generate_test_cases()
    
    # 过滤
    if args.filter:
        test_cases = [tc for tc in test_cases if args.filter.lower() in tc['name'].lower()]
    if args.category:
        test_cases = [tc for tc in test_cases if tc['category'] == args.category]
    
    print(f"测试用例数: {len(test_cases)}")
    print("-" * 70)
    
    # 运行测试
    results = {
        'pass': [],
        'fail': [],
        'error': [],
        'skip': []
    }
    
    for i, test_case in enumerate(test_cases):
        if args.verbose:
            print(f"\n[{i+1}/{len(test_cases)}] {test_case['name']}")
            print(f"  Data: shape={test_case['data'].shape}, dtype={test_case['data'].dtype}")
            print(f"  Reduce: {test_case['reduce']}, axis={test_case['axis']}")
            if test_case['lengths'] is not None:
                print(f"  Lengths: {test_case['lengths'].shape}")
            if test_case['offsets'] is not None:
                print(f"  Offsets: {test_case['offsets'].shape}")
        
        result = run_single_test(test_case, verbose=args.verbose)
        results[result.status].append(result)
        
        # 输出结果
        status_str = {
            'pass': '\033[92m[PASS]\033[0m',
            'fail': '\033[91m[FAIL]\033[0m',
            'error': '\033[93m[ERROR]\033[0m',
            'skip': '\033[94m[SKIP]\033[0m'
        }[result.status]
        
        if args.verbose or result.status in ['fail', 'error']:
            print(f"  {status_str} {result.name}: {result.message}")
            
            if args.show_diff and result.status == 'fail' and result.expected is not None:
                print(f"    Expected: {result.expected}")
                print(f"    Actual:   {result.actual}")
        else:
            # 简洁模式
            symbol = {'pass': '.', 'fail': 'F', 'error': 'E', 'skip': 'S'}[result.status]
            print(symbol, end='', flush=True)
            if (i + 1) % 50 == 0:
                print(f" [{i+1}/{len(test_cases)}]")
        
        # 失败时停止
        if args.stop_on_fail and result.status in ['fail', 'error']:
            print(f"\n\n停止测试: {result.name} 失败")
            break
    
    if not args.verbose:
        print()
    
    # 统计
    print("\n" + "=" * 70)
    print("测试结果统计")
    print("=" * 70)
    print(f"  \033[92mPASS:  {len(results['pass'])}\033[0m")
    print(f"  \033[91mFAIL:  {len(results['fail'])}\033[0m")
    print(f"  \033[93mERROR: {len(results['error'])}\033[0m")
    print(f"  \033[94mSKIP:  {len(results['skip'])}\033[0m")
    print("-" * 70)
    
    total_run = len(results['pass']) + len(results['fail']) + len(results['error'])
    if total_run > 0:
        pass_rate = len(results['pass']) / total_run * 100
        print(f"  通过率: {pass_rate:.1f}%")
    
    # 列出失败的测试
    if results['fail']:
        print("\n失败的测试:")
        for r in results['fail']:
            print(f"  - {r.name}: {r.message}")
    
    if results['error']:
        print("\n出错的测试:")
        for r in results['error']:
            print(f"  - {r.name}: {r.message}")
    
    print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 返回码
    if results['fail'] or results['error']:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
