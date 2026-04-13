#!/usr/bin/env python3
"""
测试 indices 模式 - 这可能是 Case2 失败的原因！
PyTorch segment_reduce 支持三种模式：lengths, offsets, indices
我们可能只实现了前两种！
"""

import torch
import numpy as np

try:
    import custom_ops_lib
    HAS_CUSTOM_OPS = True
except ImportError:
    HAS_CUSTOM_OPS = False
    print("ERROR: custom_ops_lib not available")

def test_indices_mode():
    """测试 indices 模式"""
    print("="*60)
    print("测试 indices 模式（scatter-style reduce）")
    print("="*60)
    
    # indices 模式：每个元素指定它属于哪个段
    # 例如：data = [1, 2, 3, 4, 5], indices = [0, 0, 1, 1, 2]
    # 表示 data[0], data[1] 属于 segment 0
    #      data[2], data[3] 属于 segment 1
    #      data[4] 属于 segment 2
    
    print("\n测试1: 基本 indices 模式")
    data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32)
    indices = torch.tensor([0, 0, 1, 1, 2], dtype=torch.int64)
    
    print(f"  data: {data.tolist()}")
    print(f"  indices: {indices.tolist()}")
    
    # 尝试使用 PyTorch 的 indices 模式
    try:
        # 注意：PyTorch segment_reduce 可能不直接支持 indices
        # 它通常用 scatter_reduce 或类似的 API
        # 让我们检查 PyTorch 的实际 API
        
        # 方法1：使用 scatter_reduce（PyTorch 1.12+）
        num_segments = indices.max().item() + 1
        out = torch.zeros(num_segments, dtype=data.dtype)
        out.scatter_reduce_(0, indices, data, reduce='sum')
        print(f"  scatter_reduce 结果: {out.tolist()}")
        print(f"  预期: seg0=1+2=3, seg1=3+4=7, seg2=5")
        
    except Exception as e:
        print(f"  PyTorch 异常: {e}")
    
    print("\n测试2: 检查官方 API 是否支持 indices")
    # 检查 torch.segment_reduce 的签名
    import inspect
    try:
        sig = inspect.signature(torch.segment_reduce)
        print(f"  torch.segment_reduce 参数: {list(sig.parameters.keys())}")
    except Exception as e:
        print(f"  无法获取签名: {e}")
    
    # 尝试直接调用 segment_reduce 的各种参数组合
    print("\n测试3: 尝试 segment_reduce 的 indices 参数")
    try:
        # PyTorch 2.0+ 可能有 indices 参数
        result = torch.segment_reduce(
            data,
            reduce='sum',
            # lengths=None,
            # offsets=None,
            # indices=indices,  # 尝试传入 indices
            axis=0,
            unsafe=False
        )
        print(f"  结果: {result.tolist()}")
    except TypeError as e:
        print(f"  TypeError: {e}")
        print("  说明：torch.segment_reduce 可能不支持 indices 参数")
    except Exception as e:
        print(f"  异常: {e}")

def test_scatter_reduce_as_segment():
    """
    使用 scatter_reduce 实现 segment reduce with indices
    这可能是官方 Case2 使用的模式
    """
    print("\n" + "="*60)
    print("使用 scatter_reduce 实现 indices 模式")
    print("="*60)
    
    # 场景：不同长度的段，使用 indices 指定
    data = torch.rand(100, dtype=torch.float32)
    # 随机生成 indices，指定每个元素属于哪个段
    indices = torch.randint(0, 5, (100,), dtype=torch.int64)  # 5 个段
    
    print(f"  data.shape: {data.shape}")
    print(f"  indices: {indices[:20].tolist()}... (前20个)")
    
    # PyTorch scatter_reduce
    num_segments = 5
    golden = torch.zeros(num_segments, dtype=data.dtype)
    golden.scatter_reduce_(0, indices, data, reduce='sum')
    print(f"  scatter_reduce 结果: {golden.tolist()}")
    
    # 验证：手动计算
    for seg in range(num_segments):
        mask = (indices == seg)
        manual_sum = data[mask].sum()
        print(f"    Segment {seg}: count={mask.sum()}, sum={manual_sum:.4f}, golden={golden[seg]:.4f}")

def test_if_npu_supports_indices():
    """测试我们的 NPU 实现是否支持 indices"""
    if not HAS_CUSTOM_OPS:
        print("\n[SKIP] custom_ops_lib not available")
        return
    
    print("\n" + "="*60)
    print("测试 NPU 实现对 indices 的处理")
    print("="*60)
    
    # 准备数据
    data = torch.rand(20, dtype=torch.float32)
    lengths = torch.tensor([5, 10, 5], dtype=torch.int64)
    
    # 创建 golden
    golden = torch.segment_reduce(data, reduce='sum', lengths=lengths, axis=0, unsafe=False)
    print(f"  使用 lengths 模式的 golden: {golden.tolist()}")
    
    # 测试 NPU（不传 indices）
    print("\n  NPU 测试（无 indices）:")
    try:
        result = custom_ops_lib.custom_op(
            data.npu(),
            lengths.npu(),
            None,  # offsets
            None,  # initial
            'sum',
            0,
            False,
            golden
        )
        print(f"    结果: {result.cpu().tolist()}")
        print(f"    [PASS]" if torch.allclose(result.cpu(), golden, atol=1e-4) else "    [FAIL]")
    except Exception as e:
        print(f"    [ERROR] {e}")
    
    # 查看 custom_op 的签名
    print("\n  检查 custom_op 的参数签名:")
    try:
        import inspect
        # 尝试获取 custom_op 的文档或签名
        print(f"    custom_op: {custom_ops_lib.custom_op}")
        # 如果有 __doc__
        if hasattr(custom_ops_lib.custom_op, '__doc__') and custom_ops_lib.custom_op.__doc__:
            print(f"    doc: {custom_ops_lib.custom_op.__doc__}")
    except Exception as e:
        print(f"    无法获取签名: {e}")

if __name__ == "__main__":
    test_indices_mode()
    test_scatter_reduce_as_segment()
    test_if_npu_supports_indices()
    
    print("\n" + "="*60)
    print("结论：")
    print("="*60)
    print("""
如果 Case2 使用了 indices 模式（scatter-style），而我们的实现
只支持 lengths/offsets 模式，那么 Case2 会失败。

可能的解决方案：
1. 检查官方提供的算子规范，确认是否需要支持 indices
2. 如果需要，实现 indices 模式的 kernel 逻辑
3. indices 模式的语义是：indices[i] 表示 data[i] 属于哪个段
   - 与 lengths/offsets 不同，indices 是 scatter-style 的
   - 需要在 kernel 中使用原子操作或多 pass 实现
""")
