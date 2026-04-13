"""
SegmentReduce 算子测试脚本

使用方法：
    python3 test_op.py <case_number>
    
示例：
    python3 test_op.py 1  # 运行 case1
"""

import torch
import torch.nn.functional as F
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
import custom_ops_lib
import numpy as np
import sys  

# 禁用内部格式
torch.npu.config.allow_internal_format = False

# 测试用例数据
# 注意：lengths/offsets 使用 int64 类型（PyTorch 默认）
case_data = {
    'case1': {
        'data': torch.rand(32, dtype=torch.float16),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    },
    'case2': {
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'reduce': 'mean',
        'axis': 0,
        'unsafe': False
    },
    'case3': {
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'reduce': 'max',
        'axis': 0,
        'unsafe': False
    },
    'case4': {
        'data': torch.rand(32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'reduce': 'min',
        'axis': 0,
        'unsafe': False
    },
    'case5': {
        'data': torch.rand(32, dtype=torch.float32) * 0.9 + 0.1,  # 避免太小的值
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'reduce': 'prod',
        'axis': 0,
        'unsafe': False
    },
    'case6': {
        'data': torch.rand(100, dtype=torch.float32),
        'lengths': torch.tensor([25, 25, 25, 25], dtype=torch.int64),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    },
    'case7': {
        'data': torch.rand(32, 16, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    },
    'case8': {
        'data': torch.rand(4, 32, dtype=torch.float32),
        'lengths': torch.tensor([10, 12, 10], dtype=torch.int64),
        'reduce': 'sum',
        'axis': 1,
        'unsafe': False
    },
    'case9': {
        'data': torch.rand(32, dtype=torch.float32),
        'offsets': torch.tensor([0, 10, 22, 32], dtype=torch.int64),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    },
    'case10': {
        'data': torch.rand(1000, dtype=torch.float32),
        'lengths': torch.tensor([100, 200, 300, 400], dtype=torch.int64),
        'reduce': 'sum',
        'axis': 0,
        'unsafe': False
    },
}


def verify_result(real_result, golden, flag):
    """验证结果的正确性"""
    # 根据数据类型设置误差阈值
    if golden.dtype == torch.float32:
        rtol = 1e-4  # fp32相对误差阈值
        atol = 1e-4  # fp32绝对误差阈值
    elif flag:
        rtol = 1e-2  # fp16相对误差阈值（低精度操作）
        atol = 1e-2
    else:
        rtol = 1e-3  # fp16相对误差阈值
        atol = 1e-3

    minimum = 1e-10
    golden = torch.where(golden == 0, torch.tensor(minimum), golden)
    real_result = torch.where(real_result == 0, torch.tensor(minimum), real_result)

    abs_diff = torch.abs(real_result - golden)
    rel_diff = abs_diff / torch.max(torch.abs(real_result), torch.abs(golden))
    is_close = (abs_diff <= atol) | (rel_diff <= rtol)
    
    # 处理 NaN
    both_nan = torch.isnan(real_result) & torch.isnan(golden)
    is_close = is_close | both_nan

    err_num = torch.sum(~is_close).item()

    # 误差数量判断
    if real_result.numel() * rtol < err_num:
        print(f"[ERROR] result error: {err_num}/{real_result.numel()} errors")
        return False
    print("test pass")
    return True

    
class TestCustomOP(TestCase):
    def test_custom_op_case(self, num):
        print(f"Running case{num}...")
        case_name = 'case' + str(num)
        
        if case_name not in case_data:
            print(f"[ERROR] {case_name} not found")
            return False
        
        # 获取测试数据
        input_data = case_data[case_name]["data"]
        input_lengths = case_data[case_name].get("lengths", None)
        input_offsets = case_data[case_name].get("offsets", None)
        input_initial = case_data[case_name].get("initial", None)
        reduce = case_data[case_name]["reduce"]
        axis = case_data[case_name]["axis"]
        unsafe = case_data[case_name]["unsafe"]

        # 计算 PyTorch 参考结果
        # torch.segment_reduce 的 initial 参数要求是 Python Number（不是 Tensor）
        initial_for_golden = input_initial
        initial_tensor_for_npu = None
        if input_initial is not None and isinstance(input_initial, torch.Tensor):
            if input_initial.numel() != 1:
                raise ValueError(f"initial tensor must be scalar/1-element, got numel={input_initial.numel()}")
            initial_for_golden = float(input_initial.item())
            initial_tensor_for_npu = input_initial
        elif input_initial is not None and isinstance(input_initial, (int, float)):
            initial_for_golden = float(input_initial)
            initial_tensor_for_npu = torch.tensor([initial_for_golden], dtype=input_data.dtype)
        else:
            initial_tensor_for_npu = None

        output = torch.segment_reduce(
            input_data, 
            lengths=input_lengths, 
            offsets=input_offsets, 
            initial=initial_for_golden, 
            reduce=reduce, 
            axis=axis,  
            unsafe=unsafe
        )
        
        # 准备 NPU 数据
        input_lengths_npu = input_lengths.npu() if input_lengths is not None else None
        input_offsets_npu = input_offsets.npu() if input_offsets is not None else None
        input_initial_npu = initial_tensor_for_npu.npu() if initial_tensor_for_npu is not None else None

        # 调用自定义算子
        output_npu = custom_ops_lib.custom_op(
            input_data.npu(), 
            input_lengths_npu, 
            input_offsets_npu, 
            input_initial_npu, 
            reduce, 
            axis, 
            unsafe, 
            output
        )
        
        if output_npu is None:
            print(f"{case_name} execution timed out!")
            return False
        
        # 判断是否为低精度操作
        low_precision = reduce in ('sum', 'mean', 'prod')
        
        # 验证结果
            if verify_result(output_npu.cpu(), output, low_precision):
                print(f"{case_name} verify result pass!")
            return True
            else:
                print(f"{case_name} verify result failed!")
            print(f"  Expected shape: {output.shape}")
            print(f"  Got shape: {output_npu.shape}")
            if output.numel() <= 10:
                print(f"  Expected: {output}")
                print(f"  Got: {output_npu.cpu()}")
            return False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 test_op.py <case_number>")
        print("Available cases: 1-10")
        sys.exit(1)
    
    case_num = sys.argv[1]
    tester = TestCustomOP()
    success = tester.test_custom_op_case(case_num)
    sys.exit(0 if success else 1)