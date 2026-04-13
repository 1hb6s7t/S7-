#!/usr/bin/env python3
"""
验证 PyTorch 对超出边界的 offsets 的处理行为
"""

import torch

def test_offsets_behavior():
    print("="*60)
    print("验证 PyTorch offsets 超出边界的行为")
    print("="*60)
    
    # 测试1：offsets 完全合法
    print("\n测试1: 合法 offsets")
    data1 = torch.arange(10, dtype=torch.float32)
    offsets1 = torch.tensor([0, 3, 7, 10])
    result1 = torch.segment_reduce(data1, reduce='sum', offsets=offsets1, axis=0, unsafe=False)
    print(f"  data: {data1.tolist()}")
    print(f"  offsets: {offsets1.tolist()}")
    print(f"  result: {result1.tolist()}")
    print(f"  验证: seg0=sum([0,1,2])={0+1+2}, seg1=sum([3,4,5,6])={3+4+5+6}, seg2=sum([7,8,9])={7+8+9}")
    
    # 测试2：offsets 超出边界
    print("\n测试2: offsets 超出边界 (unsafe=False)")
    data2 = torch.arange(10, dtype=torch.float32)
    offsets2 = torch.tensor([0, 5, 15, 20])  # 15, 20 > len=10
    try:
        result2 = torch.segment_reduce(data2, reduce='sum', offsets=offsets2, axis=0, unsafe=False)
        print(f"  data: {data2.tolist()}")
        print(f"  offsets: {offsets2.tolist()}")
        print(f"  result: {result2.tolist()}")
        print(f"  ✓ PyTorch 允许超出边界，自动 clamp")
        
        # 手动验证
        seg0_manual = data2[0:5].sum()
        seg1_manual = data2[5:min(15, 10)].sum()  # 应该是 data2[5:10]
        seg2_manual = data2[min(15, 10):min(20, 10)].sum()  # 空段
        print(f"  手动验证: seg0={seg0_manual}, seg1={seg1_manual}, seg2={seg2_manual}")
        
    except Exception as e:
        print(f"  ✗ PyTorch 抛出异常: {e}")
    
    # 测试3：offsets 超出边界 (unsafe=True)
    print("\n测试3: offsets 超出边界 (unsafe=True)")
    data3 = torch.arange(10, dtype=torch.float32)
    offsets3 = torch.tensor([0, 5, 15, 20])
    try:
        result3 = torch.segment_reduce(data3, reduce='sum', offsets=offsets3, axis=0, unsafe=True)
        print(f"  data: {data3.tolist()}")
        print(f"  offsets: {offsets3.tolist()}")
        print(f"  result: {result3.tolist()}")
        print(f"  ✓ unsafe=True 允许超出边界")
    except Exception as e:
        print(f"  ✗ PyTorch 抛出异常: {e}")
    
    # 测试4：offsets 起点超出边界
    print("\n测试4: offsets 起点本身超出边界")
    data4 = torch.arange(10, dtype=torch.float32)
    offsets4 = torch.tensor([0, 5, 15])  # 第2段从15开始（已超出）
    try:
        result4 = torch.segment_reduce(data4, reduce='sum', offsets=offsets4, axis=0, unsafe=False)
        print(f"  data: {data4.tolist()}")
        print(f"  offsets: {offsets4.tolist()}")
        print(f"  result: {result4.tolist()}")
        
        # 分析每个段
        seg0 = data4[0:5].sum()
        seg1_start = min(5, 10)
        seg1_end = min(15, 10)
        if seg1_start < seg1_end:
            seg1 = data4[seg1_start:seg1_end].sum()
        else:
            seg1 = torch.tensor(0.0)
        print(f"  手动验证: seg0={seg0} (data[0:5]), seg1={seg1} (data[5:10])")
        
    except Exception as e:
        print(f"  ✗ PyTorch 抛出异常: {e}")
    
    # 测试5：复现 test_extreme_cases.py 的失败用例
    print("\n测试5: 复现 test_extreme_cases.py 失败用例")
    torch.manual_seed(42)
    data5 = torch.rand(100, dtype=torch.float32)
    offsets5 = torch.tensor([0, 50, 120, 200])
    result5 = torch.segment_reduce(data5, reduce='sum', offsets=offsets5, axis=0, unsafe=False)
    print(f"  data.shape: {data5.shape}")
    print(f"  offsets: {offsets5.tolist()}")
    print(f"  result: {result5.tolist()}")
    
    # 手动计算
    seg0 = data5[0:50].sum()
    seg1 = data5[50:min(120, 100)].sum()
    seg2 = data5[min(120, 100):min(200, 100)].sum()
    print(f"  手动计算:")
    print(f"    seg0 [0:50]:   {seg0:.6f}")
    print(f"    seg1 [50:100]: {seg1:.6f}")
    print(f"    seg2 [100:100]: {seg2:.6f}")
    
    print(f"\n  差异检查:")
    print(f"    seg0: {abs(result5[0] - seg0) < 1e-5}")
    print(f"    seg1: {abs(result5[1] - seg1) < 1e-5}")
    print(f"    seg2: {abs(result5[2] - seg2) < 1e-5}")

if __name__ == "__main__":
    test_offsets_behavior()
