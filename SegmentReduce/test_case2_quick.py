#!/usr/bin/env python3
"""
快速复现官方测试 Case2（float32 + mean + int64 lengths）
"""

import torch
import torch_npu

torch.npu.config.allow_internal_format = False

def verify_result(real_result, golden):
    """与官方 test_op.py 相同的验证逻辑"""
    rtol = 1e-4
    atol = 1e-4
    
    minimum = 1e-10
    golden = torch.where(golden == 0, torch.tensor(minimum), golden)
    real_result = torch.where(real_result == 0, torch.tensor(minimum), real_result)
    
    abs_diff = torch.abs(real_result - golden)
    rel_diff = abs_diff / torch.max(torch.abs(real_result), torch.abs(golden))
    is_close = (abs_diff <= atol) | (rel_diff <= rtol)
    both_nan = torch.isnan(real_result) & torch.isnan(golden)
    is_close = is_close | both_nan
    err_num = torch.sum(~is_close).item()
    
    if real_result.numel() * rtol < err_num:
        return False
    return True


def main():
    import custom_ops_lib
    
    # 官方 Case2 配置（完全复制 test_op.py）
    data = torch.rand(32, dtype=torch.float32)
    lengths = torch.tensor([10, 12, 10], dtype=torch.int64)  # 关键：int64
    reduce = 'mean'
    axis = 0
    
    # PyTorch 参考结果
    golden = torch.segment_reduce(data, reduce=reduce, lengths=lengths, axis=axis, unsafe=False)
    print(f"Golden shape: {golden.shape}")
    print(f"Golden: {golden}")
    
    # NPU 计算
    output_npu = custom_ops_lib.custom_op(
        data.npu(),
        lengths.npu(),  # lengths
        None,           # offsets
        None,           # initial
        reduce,
        axis,
        False,          # unsafe
        golden
    )
    
    print(f"NPU shape: {output_npu.shape}")
    print(f"NPU: {output_npu.cpu()}")
    
    # 验证
    if verify_result(output_npu.cpu(), golden):
        print("\n✓ Case2 PASS!")
        return 0
    else:
        print("\n✗ Case2 FAIL!")
        diff = (output_npu.cpu() - golden).abs()
        print(f"Max diff: {diff.max().item():.6f}")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
