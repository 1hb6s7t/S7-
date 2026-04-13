#!/usr/bin/env python3
"""
调试 offsets_exceed_axisSize 测试失败
"""

import torch
import numpy as np

try:
    import custom_ops_lib
    HAS_CUSTOM_OPS = True
except ImportError:
    HAS_CUSTOM_OPS = False
    print("ERROR: custom_ops_lib not available")
    exit(1)

def main():
    # 复现测试用例
    torch.manual_seed(42)
    data = torch.rand(100, dtype=torch.float32)
    offsets = torch.tensor([0, 50, 120, 200], dtype=torch.int64)
    
    print("="*60)
    print("调试 offsets_exceed_axisSize")
    print("="*60)
    print(f"data.shape: {data.shape}")
    print(f"offsets: {offsets.tolist()}")
    print()
    
    # PyTorch golden
    print("PyTorch Golden:")
    golden = torch.segment_reduce(
        data, reduce='sum', offsets=offsets, axis=0, unsafe=False
    )
    print(f"  golden.shape: {golden.shape}")
    print(f"  golden: {golden.tolist()}")
    
    # 手动计算验证
    print("\n手动验证:")
    seg0 = data[0:50].sum()
    seg1 = data[50:min(120, 100)].sum()  # 应该是 data[50:100]
    seg2 = data[min(120, 100):min(200, 100)].sum()  # 应该是空段，sum=0
    print(f"  Segment 0 [0, 50): {seg0:.6f}")
    print(f"  Segment 1 [50, 100): {seg1:.6f}")
    print(f"  Segment 2 [100, 100): {seg2:.6f}")
    
    # NPU
    print("\nNPU Result:")
    data_npu = data.npu()
    offsets_npu = offsets.npu()
    result = custom_ops_lib.custom_op(
        data_npu, None, offsets_npu, None,
        'sum', 0, False, golden
    )
    result_cpu = result.cpu()
    print(f"  result.shape: {result_cpu.shape}")
    print(f"  result: {result_cpu.tolist()}")
    
    # 比较
    print("\n对比:")
    for i in range(len(golden)):
        g = golden[i].item()
        r = result_cpu[i].item()
        diff = abs(g - r)
        match = "✓" if diff < 1e-4 else "✗"
        print(f"  Segment {i}: golden={g:.6f}, npu={r:.6f}, diff={diff:.6f} {match}")
    
    # 详细分析 Segment 1
    if len(golden) > 1:
        g1 = golden[1].item()
        r1 = result_cpu[1].item()
        if abs(g1 - r1) > 1e-4:
            print("\n[ERROR] Segment 1 错误分析:")
            print(f"  Golden sum: {g1:.6f}")
            print(f"  NPU sum:    {r1:.6f}")
            print(f"  差值:       {g1 - r1:.6f}")
            print(f"  应读取 data[50:100] 的 50 个元素")
            print(f"  data[50:100] 的前 5 个: {data[50:55].tolist()}")
            print(f"  data[50:100] 的后 5 个: {data[95:100].tolist()}")
            
            # 如果 NPU 结果 < Golden，说明读少了数据
            if r1 < g1:
                missing = g1 - r1
                print(f"  缺少的总和: {missing:.6f}")
                # 估算缺少了多少个元素（假设平均值）
                avg = data[50:100].mean().item()
                approx_missing_count = missing / avg
                print(f"  data[50:100] 平均值: {avg:.6f}")
                print(f"  估算缺少: ~{approx_missing_count:.1f} 个元素")

if __name__ == "__main__":
    main()
