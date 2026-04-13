#!/usr/bin/env python3
"""
Case5 最终定位测试脚本

根据之前的测试结果：
1. test_case5_candidates.py - 所有测试通过
2. diagnose_case5.py - 部分测试失败（可能是 NPU 状态问题）

这个脚本专门测试可能导致 Case5 失败的边界情况：
1. 单元素输出 (outputNum=1)
2. 特殊的 reduceLen 值
3. 特殊的维度组合
4. 特殊的数据分布
"""

import torch
import torch_npu
import sys
import time
import traceback

torch.npu.config.allow_internal_format = False

try:
    import custom_ops_lib
except ImportError:
    print("[ERROR] 无法导入 custom_ops_lib")
    sys.exit(1)

def get_ele(a, dim, keepdim, mode_idx):
    if keepdim:
        elem = torch.gather(a, dim=dim, index=mode_idx)
    else:
        new_shape = list(mode_idx.shape)
        new_shape.insert(dim, 1)
        mode_idx_expand = mode_idx.reshape(new_shape)
        elem = torch.gather(a, dim=dim, index=mode_idx_expand)
        elem = elem.squeeze(dim=dim)
    return elem

def test_case(name, tensor, dim, keepdim, max_time_sec=30):
    """测试单个用例"""
    shape = tensor.shape
    dtype = tensor.dtype
    ndim = tensor.ndim
    rdim = dim if dim >= 0 else ndim + dim
    
    reduceLen = shape[rdim]
    outerNum = 1
    innerNum = 1
    for i in range(rdim):
        outerNum *= shape[i]
    for i in range(rdim + 1, ndim):
        innerNum *= shape[i]
    outputNum = outerNum * innerNum
    
    print(f"\n{'='*60}")
    print(f"测试: {name}")
    print(f"形状: {list(shape)}, 类型: {dtype}")
    print(f"dim={dim}, keepdim={keepdim}")
    print(f"reduceLen={reduceLen}, outputNum={outputNum}")
    print(f"{'='*60}")
    
    try:
        # CPU 计算
        golden_values, golden_indices = torch.mode(tensor, dim=dim, keepdim=keepdim)
        
        # NPU 计算
        tensor_npu = tensor.npu()
        torch.npu.synchronize()
        
        start = time.time()
        values_npu, indices_npu = custom_ops_lib.custom_op(
            tensor_npu, dim, keepdim, golden_values, golden_indices
        )
        torch.npu.synchronize()
        elapsed_ms = (time.time() - start) * 1000
        
        print(f"NPU 耗时: {elapsed_ms:.2f}ms")
        
        if values_npu is None:
            print("[FAIL] 返回 None")
            return False
        
        # 验证
        values_cpu = values_npu.cpu()
        indices_cpu = indices_npu.cpu()
        
        values_match = torch.allclose(values_cpu.float(), golden_values.float(), rtol=1e-3, atol=1e-3)
        elem = get_ele(tensor, rdim, keepdim, indices_cpu)
        indices_valid = torch.equal(values_cpu, elem)
        
        if values_match and indices_valid:
            print("[PASS]")
            return True
        else:
            print(f"[FAIL] values_match={values_match}, indices_valid={indices_valid}")
            if not values_match:
                diff = torch.abs(values_cpu.float() - golden_values.float())
                print(f"  max diff: {diff.max().item()}")
                print(f"  golden: {golden_values}")
                print(f"  result: {values_cpu}")
            if not indices_valid:
                print(f"  golden indices: {golden_indices}")
                print(f"  result indices: {indices_cpu}")
            return False
            
    except Exception as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        return False

def main():
    print("Case5 最终定位测试")
    print("="*60)
    
    results = []
    
    # 1. 单元素输出测试 (outputNum=1)
    print("\n>>> 1. 单元素输出测试 (outputNum=1) <<<")
    results.append(("1d_small", test_case("1d_small", torch.rand(32).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("1d_medium", test_case("1d_medium", torch.rand(256).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("1d_large", test_case("1d_large", torch.rand(1024).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("1d_2048", test_case("1d_2048", torch.rand(2048).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("1d_4096", test_case("1d_4096", torch.rand(4096).uniform_(0, 10).to(torch.float16), -1, False)))
    
    # 2. 特殊 reduceLen 边界值
    print("\n>>> 2. 特殊 reduceLen 边界值 <<<")
    results.append(("rl_1", test_case("rl_1", torch.rand(10, 1).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("rl_2", test_case("rl_2", torch.rand(10, 2).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("rl_3", test_case("rl_3", torch.rand(10, 3).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("rl_7", test_case("rl_7", torch.rand(10, 7).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("rl_15", test_case("rl_15", torch.rand(10, 15).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("rl_16", test_case("rl_16", torch.rand(10, 16).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("rl_17", test_case("rl_17", torch.rand(10, 17).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("rl_31", test_case("rl_31", torch.rand(10, 31).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("rl_33", test_case("rl_33", torch.rand(10, 33).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("rl_63", test_case("rl_63", torch.rand(10, 63).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("rl_65", test_case("rl_65", torch.rand(10, 65).uniform_(0, 10).to(torch.float16), -1, False)))
    
    # 3. 非对齐的形状
    print("\n>>> 3. 非对齐的形状 <<<")
    results.append(("shape_7x13", test_case("shape_7x13", torch.rand(7, 13).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("shape_11x17", test_case("shape_11x17", torch.rand(11, 17).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("shape_13x7", test_case("shape_13x7", torch.rand(13, 7).uniform_(0, 10).to(torch.float16), 0, False)))
    results.append(("shape_3x5x7", test_case("shape_3x5x7", torch.rand(3, 5, 7).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("shape_3x5x7_dim1", test_case("shape_3x5x7_dim1", torch.rand(3, 5, 7).uniform_(0, 10).to(torch.float16), 1, False)))
    
    # 4. 特殊数据分布
    print("\n>>> 4. 特殊数据分布 <<<")
    # 全相同值
    results.append(("all_same", test_case("all_same", torch.ones(64).to(torch.float16) * 5.0, -1, False)))
    # 全不同值
    results.append(("all_diff", test_case("all_diff", torch.arange(64).to(torch.float16), -1, False)))
    # 两个值交替
    results.append(("alternating", test_case("alternating", torch.tensor([1.0, 2.0] * 32, dtype=torch.float16), -1, False)))
    # 一个值出现很多次
    t = torch.zeros(64, dtype=torch.float16)
    t[0] = 1.0
    results.append(("one_diff", test_case("one_diff", t, -1, False)))
    
    # 5. 负数 dim
    print("\n>>> 5. 负数 dim <<<")
    results.append(("neg_dim_2d", test_case("neg_dim_2d", torch.rand(32, 64).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("neg_dim_2d_-2", test_case("neg_dim_2d_-2", torch.rand(32, 64).uniform_(0, 10).to(torch.float16), -2, False)))
    results.append(("neg_dim_3d_-1", test_case("neg_dim_3d_-1", torch.rand(16, 32, 64).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("neg_dim_3d_-2", test_case("neg_dim_3d_-2", torch.rand(16, 32, 64).uniform_(0, 10).to(torch.float16), -2, False)))
    results.append(("neg_dim_3d_-3", test_case("neg_dim_3d_-3", torch.rand(16, 32, 64).uniform_(0, 10).to(torch.float16), -3, False)))
    
    # 6. keepdim=True 各种情况
    print("\n>>> 6. keepdim=True <<<")
    results.append(("keepdim_1d", test_case("keepdim_1d", torch.rand(64).uniform_(0, 10).to(torch.float16), -1, True)))
    results.append(("keepdim_2d_dim0", test_case("keepdim_2d_dim0", torch.rand(32, 64).uniform_(0, 10).to(torch.float16), 0, True)))
    results.append(("keepdim_2d_dim1", test_case("keepdim_2d_dim1", torch.rand(32, 64).uniform_(0, 10).to(torch.float16), 1, True)))
    results.append(("keepdim_3d_dim1", test_case("keepdim_3d_dim1", torch.rand(16, 32, 64).uniform_(0, 10).to(torch.float16), 1, True)))
    
    # 7. 各种数据类型的边界情况
    print("\n>>> 7. 各种数据类型边界情况 <<<")
    # float32
    results.append(("fp32_small", test_case("fp32_small", torch.rand(64).uniform_(0, 10).to(torch.float32), -1, False)))
    results.append(("fp32_2d", test_case("fp32_2d", torch.rand(32, 64).uniform_(0, 10).to(torch.float32), -1, False)))
    # int32
    results.append(("int32_small", test_case("int32_small", torch.randint(-100, 100, (64,), dtype=torch.int32), -1, False)))
    results.append(("int32_2d", test_case("int32_2d", torch.randint(-100, 100, (32, 64), dtype=torch.int32), -1, False)))
    # int64
    results.append(("int64_small", test_case("int64_small", torch.randint(-100, 100, (64,), dtype=torch.int64), -1, False)))
    results.append(("int64_2d", test_case("int64_2d", torch.randint(-100, 100, (32, 64), dtype=torch.int64), -1, False)))
    # int8
    results.append(("int8_small", test_case("int8_small", torch.randint(-128, 127, (64,), dtype=torch.int8), -1, False)))
    results.append(("int8_2d", test_case("int8_2d", torch.randint(-128, 127, (32, 64), dtype=torch.int8), -1, False)))
    # uint8
    results.append(("uint8_small", test_case("uint8_small", torch.randint(0, 255, (64,), dtype=torch.uint8), -1, False)))
    results.append(("uint8_2d", test_case("uint8_2d", torch.randint(0, 255, (32, 64), dtype=torch.uint8), -1, False)))
    # int16
    results.append(("int16_small", test_case("int16_small", torch.randint(-1000, 1000, (64,), dtype=torch.int16), -1, False)))
    results.append(("int16_2d", test_case("int16_2d", torch.randint(-1000, 1000, (32, 64), dtype=torch.int16), -1, False)))
    
    # 8. 高维张量
    print("\n>>> 8. 高维张量 <<<")
    results.append(("4d_last", test_case("4d_last", torch.rand(2, 4, 8, 16).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("4d_dim2", test_case("4d_dim2", torch.rand(2, 4, 8, 16).uniform_(0, 10).to(torch.float16), 2, False)))
    results.append(("5d_last", test_case("5d_last", torch.rand(2, 3, 4, 5, 6).uniform_(0, 10).to(torch.float16), -1, False)))
    results.append(("5d_dim2", test_case("5d_dim2", torch.rand(2, 3, 4, 5, 6).uniform_(0, 10).to(torch.float16), 2, False)))
    results.append(("6d_last", test_case("6d_last", torch.rand(2, 2, 2, 2, 2, 8).uniform_(0, 10).to(torch.float16), -1, False)))
    
    # 9. 极端值测试
    print("\n>>> 9. 极端值测试 <<<")
    results.append(("fp16_max", test_case("fp16_max", torch.tensor([65504.0] * 32 + [1.0] * 32, dtype=torch.float16), -1, False)))
    results.append(("fp16_min", test_case("fp16_min", torch.tensor([-65504.0] * 32 + [-1.0] * 32, dtype=torch.float16), -1, False)))
    results.append(("fp16_tiny", test_case("fp16_tiny", torch.tensor([6.1e-5] * 32 + [1e-4] * 32, dtype=torch.float16), -1, False)))
    
    # 统计结果
    print("\n" + "="*60)
    print("测试结果统计")
    print("="*60)
    
    passed = sum(1 for _, r in results if r)
    failed = [(n, r) for n, r in results if not r]
    
    print(f"通过: {passed}/{len(results)}")
    print(f"失败: {len(failed)}/{len(results)}")
    
    if failed:
        print("\n失败的测试:")
        for name, _ in failed:
            print(f"  - {name}")

if __name__ == "__main__":
    main()

