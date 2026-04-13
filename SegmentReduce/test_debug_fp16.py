#!/usr/bin/env python3
"""
专门调试 fp16 失败用例的脚本
"""

import torch

def _has_npu():
    return hasattr(torch.Tensor, "npu") and callable(getattr(torch.Tensor, "npu", None))

def _to_npu(t):
    return None if t is None else t.npu()

def main():
    if not _has_npu():
        print("无 NPU 环境")
        return
    
    import custom_ops_lib
    
    print("=" * 70)
    print("FP16 调试测试")
    print("=" * 70)
    
    # 测试 1: 简单的 axis=1, zeros 模式, 有 initial
    print("\n[测试1] axis=1, zeros pattern, with initial=1.0")
    N, N2, K = 3, 10, 3
    data = torch.randn(N, N2, dtype=torch.float16)
    # zeros pattern: 第一个段包含所有元素，其他为空
    lengths = torch.tensor([10, 0, 0], dtype=torch.int32)
    # batched for axis=1
    lengths_batched = lengths.unsqueeze(0).expand(N, -1).contiguous()
    initial = torch.tensor([1.0], dtype=torch.float32)
    
    print(f"data shape: {data.shape}")
    print(f"lengths shape: {lengths_batched.shape}")
    print(f"lengths: {lengths_batched[0].tolist()}")
    print(f"initial: {initial}")
    
    # PyTorch golden
    golden = torch.segment_reduce(data, reduce="sum", lengths=lengths_batched, axis=1, unsafe=False, initial=1.0)
    print(f"PyTorch golden:\n{golden}")
    
    # NPU result
    out = custom_ops_lib.custom_op(
        data.npu(),
        lengths_batched.npu(),
        None,  # offsets
        initial.npu(),
        "sum",
        1,  # axis
        False,  # unsafe
        golden,
    )
    out_cpu = out.cpu()
    print(f"NPU result:\n{out_cpu}")
    
    diff = (out_cpu.float() - golden.float()).abs()
    print(f"Max diff: {diff.max().item():.6f}")
    print(f"Match: {torch.allclose(out_cpu.float(), golden.float(), rtol=1e-3, atol=1e-3, equal_nan=True)}")
    
    # 测试 2: axis=0, even 模式, 无 initial
    print("\n" + "=" * 70)
    print("[测试2] axis=0, even pattern, no initial")
    N, N2, K = 8, 4, 4
    data = torch.randn(N, N2, dtype=torch.float16)
    # even pattern: [2, 2, 2, 2]
    lengths = torch.tensor([2, 2, 2, 2], dtype=torch.int32)
    
    print(f"data shape: {data.shape}")
    print(f"lengths: {lengths.tolist()}")
    print(f"data:\n{data}")
    
    # PyTorch golden
    golden = torch.segment_reduce(data, reduce="sum", lengths=lengths, axis=0, unsafe=False)
    print(f"PyTorch golden:\n{golden}")
    
    # NPU result
    out = custom_ops_lib.custom_op(
        data.npu(),
        lengths.npu(),
        None,  # offsets
        None,  # initial
        "sum",
        0,  # axis
        False,  # unsafe
        golden,
    )
    out_cpu = out.cpu()
    print(f"NPU result:\n{out_cpu}")
    
    diff = (out_cpu.float() - golden.float()).abs()
    print(f"Max diff: {diff.max().item():.6f}")
    print(f"Match: {torch.allclose(out_cpu.float(), golden.float(), rtol=1e-3, atol=1e-3, equal_nan=True)}")
    
    # 手动验证 axis=0, segment 0
    print("\n手动验证 segment 0, column 0:")
    print(f"data[0:2, 0] = {data[0:2, 0].tolist()}")
    print(f"sum = {data[0:2, 0].sum().item()}")
    print(f"golden[0, 0] = {golden[0, 0].item()}")
    print(f"NPU[0, 0] = {out_cpu[0, 0].item()}")
    
    # 测试 3: 较大的 axis=0
    print("\n" + "=" * 70)
    print("[测试3] axis=0, larger size")
    N, N2, K = 32, 64, 4
    data = torch.randn(N, N2, dtype=torch.float16)
    lengths = torch.tensor([8, 8, 8, 8], dtype=torch.int32)
    
    print(f"data shape: {data.shape}")
    print(f"lengths: {lengths.tolist()}")
    
    golden = torch.segment_reduce(data, reduce="sum", lengths=lengths, axis=0, unsafe=False)
    print(f"golden shape: {golden.shape}")
    
    out = custom_ops_lib.custom_op(
        data.npu(),
        lengths.npu(),
        None,
        None,
        "sum",
        0,
        False,
        golden,
    )
    out_cpu = out.cpu()
    
    diff = (out_cpu.float() - golden.float()).abs()
    max_idx = diff.argmax().item()
    print(f"Max diff: {diff.max().item():.6f} at flat index {max_idx}")
    seg_idx = max_idx // N2
    col_idx = max_idx % N2
    print(f"  Location: segment {seg_idx}, column {col_idx}")
    print(f"  Golden: {golden.flatten()[max_idx].item():.6f}")
    print(f"  NPU:    {out_cpu.flatten()[max_idx].item():.6f}")
    print(f"Match: {torch.allclose(out_cpu.float(), golden.float(), rtol=1e-3, atol=1e-3, equal_nan=True)}")
    
    # 验证这个位置的数据
    if seg_idx == 0:
        start, end = 0, 8
    elif seg_idx == 1:
        start, end = 8, 16
    elif seg_idx == 2:
        start, end = 16, 24
    else:
        start, end = 24, 32
    print(f"  Data range: data[{start}:{end}, {col_idx}]")
    print(f"  Data values: {data[start:end, col_idx].tolist()}")
    print(f"  Manual sum (float): {data[start:end, col_idx].float().sum().item():.6f}")
    print(f"  Manual sum (fp16): {data[start:end, col_idx].sum().item():.6f}")
    
    # 测试 4: 检查 offsets 模式
    print("\n" + "=" * 70)
    print("[测试4] offsets mode, axis=1, zeros pattern")
    N, N2, K = 3, 10, 3
    data = torch.randn(N, N2, dtype=torch.float16)
    offsets = torch.tensor([0, 10, 10, 10], dtype=torch.int32)
    offsets_batched = offsets.unsqueeze(0).expand(N, -1).contiguous()
    initial = torch.tensor([1.0], dtype=torch.float32)
    
    print(f"data shape: {data.shape}")
    print(f"offsets shape: {offsets_batched.shape}")
    print(f"offsets: {offsets_batched[0].tolist()}")
    
    golden = torch.segment_reduce(data, reduce="sum", offsets=offsets_batched, axis=1, unsafe=False, initial=1.0)
    print(f"PyTorch golden:\n{golden}")
    
    out = custom_ops_lib.custom_op(
        data.npu(),
        None,  # lengths
        offsets_batched.npu(),
        initial.npu(),
        "sum",
        1,
        False,
        golden,
    )
    out_cpu = out.cpu()
    print(f"NPU result:\n{out_cpu}")
    
    diff = (out_cpu.float() - golden.float()).abs()
    print(f"Max diff: {diff.max().item():.6f}")
    print(f"Match: {torch.allclose(out_cpu.float(), golden.float(), rtol=1e-3, atol=1e-3, equal_nan=True)}")
    
    print("\n" + "=" * 70)
    print("调试测试完成")

if __name__ == "__main__":
    main()
