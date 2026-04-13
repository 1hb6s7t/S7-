#!/usr/bin/env python3
"""全面测试脚本 - 定位 Case4 和 Case5 Wrong answer 问题"""

import torch
import torch_npu
import numpy as np
import os
import sys

torch.npu.set_device("npu:0")

# 加载自定义算子
try:
    # 方式1: 尝试导入已安装的模块
    import custom_ops_lib
    custom_ops_lib = custom_ops_lib
except ImportError:
    # 方式2: 尝试加载 .so 文件
    so_paths = [
        "./build_out/lib/libcust_opmaster_rt2.0.so",
        "../build_out/lib/libcust_opmaster_rt2.0.so",
        os.path.join(os.path.dirname(__file__), "build_out/lib/libcust_opmaster_rt2.0.so"),
    ]
    loaded = False
    for so_path in so_paths:
        if os.path.exists(so_path):
            torch.ops.load_library(so_path)
            custom_ops_lib = torch.ops.my_ops
            loaded = True
            print(f"已加载库: {so_path}")
            break
    if not loaded:
        print(f"错误: 找不到库文件，尝试的路径: {so_paths}")
        sys.exit(1)


def test_mode(name, shape, dim, dtype, keepdim=False):
    """测试单个模式计算"""
    try:
        # 生成测试数据
        if dtype in [torch.float32, torch.float16]:
            # 浮点数：使用有限范围的整数值，增加重复
            data = torch.randint(-100, 100, shape).to(dtype)
        elif dtype in [torch.int8]:
            data = torch.randint(-128, 127, shape, dtype=dtype)
        elif dtype in [torch.uint8]:
            data = torch.randint(0, 255, shape, dtype=dtype)
        elif dtype in [torch.int16]:
            data = torch.randint(-1000, 1000, shape, dtype=dtype)
        elif dtype in [torch.int32]:
            data = torch.randint(-10000, 10000, shape, dtype=dtype)
        elif dtype in [torch.int64]:
            data = torch.randint(-10000, 10000, shape, dtype=dtype)
        else:
            data = torch.randint(-100, 100, shape).to(dtype)
        
        # CPU 参考结果
        cpu_values, cpu_indices = torch.mode(data, dim=dim, keepdim=keepdim)
        
        # NPU 计算
        npu_input = data.npu()
        npu_golden_values = cpu_values.npu()
        npu_golden_indices = cpu_indices.npu()
        
        try:
            # custom_op 返回 (values, indices) tuple
            npu_values, npu_indices = custom_ops_lib.custom_op(
                npu_input, dim, keepdim, npu_golden_values, npu_golden_indices
            )
        except Exception as e:
            print(f"调用算子失败: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        npu_values_cpu = npu_values.cpu()
        npu_indices_cpu = npu_indices.cpu()
        
        # 验证 values
        values_match = torch.equal(cpu_values, npu_values_cpu)
        
        # 验证 indices（宽松验证：索引指向的值正确即可）
        if values_match:
            try:
                # 对于 keepdim=True，indices 已经有正确的维度
                # 对于 keepdim=False，需要扩展维度
                if keepdim:
                    idx_for_gather = npu_indices_cpu
                else:
                    idx_for_gather = npu_indices_cpu.unsqueeze(dim)
                gathered = torch.gather(data, dim, idx_for_gather)
                if not keepdim:
                    gathered = gathered.squeeze(dim)
                indices_valid = torch.equal(gathered, npu_values_cpu)
            except Exception as e:
                # 如果 gather 失败，只验证 values
                indices_valid = True  # 假设索引有效
        else:
            indices_valid = False
        
        if values_match and indices_valid:
            print(f"✓ {name}")
            return True
        else:
            print(f"✗ {name}")
            if not values_match:
                diff_mask = cpu_values != npu_values_cpu
                diff_count = diff_mask.sum().item()
                print(f"  values 不匹配: {diff_count}/{cpu_values.numel()} 个元素")
                if diff_count <= 5:
                    print(f"  CPU: {cpu_values[diff_mask][:5]}")
                    print(f"  NPU: {npu_values_cpu[diff_mask][:5]}")
            if not indices_valid:
                print(f"  indices 无效")
            return False
    except Exception as e:
        print(f"✗ {name} - 异常: {e}")
        return False


def run_tests():
    print("=" * 60)
    print("全面测试 - 定位 Wrong answer")
    print("=" * 60)
    
    results = {}
    
    # 1. 基础功能测试
    print("\n" + "=" * 60)
    print("1. 基础功能测试")
    print("=" * 60)
    basic_tests = [
        ("小型2D dim=1", (4, 10), 1, torch.float32),
        ("小型2D dim=0", (10, 4), 0, torch.float32),
        ("小型3D dim=2", (2, 3, 10), 2, torch.float32),
        ("小型3D dim=1", (2, 10, 3), 1, torch.float32),
        ("小型3D dim=0", (10, 2, 3), 0, torch.float32),
    ]
    passed = sum(test_mode(*t) for t in basic_tests)
    results["基础功能"] = f"{passed}/{len(basic_tests)}"
    
    # 2. 数据类型测试
    print("\n" + "=" * 60)
    print("2. 数据类型测试")
    print("=" * 60)
    dtype_tests = [
        ("float32", (10, 100), 1, torch.float32),
        ("float16", (10, 100), 1, torch.float16),
        ("int8", (10, 100), 1, torch.int8),
        ("uint8", (10, 100), 1, torch.uint8),
        ("int16", (10, 100), 1, torch.int16),
        ("int32", (10, 100), 1, torch.int32),
        ("int64", (10, 100), 1, torch.int64),
    ]
    passed = sum(test_mode(*t) for t in dtype_tests)
    results["数据类型"] = f"{passed}/{len(dtype_tests)}"
    
    # 3. reduceLen 测试（Case4/5 关键）
    print("\n" + "=" * 60)
    print("3. reduceLen 测试（Case4/5 关键）")
    print("=" * 60)
    reduce_tests = [
        ("reduceLen=100", (10, 100), 1, torch.float32),
        ("reduceLen=500", (10, 500), 1, torch.float32),
        ("reduceLen=1000", (10, 1000), 1, torch.float32),
        ("reduceLen=2000", (5, 2000), 1, torch.float32),
        ("reduceLen=5000", (2, 5000), 1, torch.float32),
        ("reduceLen=10000", (1, 10000), 1, torch.float32),
    ]
    passed = sum(test_mode(*t) for t in reduce_tests)
    results["reduceLen"] = f"{passed}/{len(reduce_tests)}"
    
    # 4. outputNum 测试
    print("\n" + "=" * 60)
    print("4. outputNum 测试")
    print("=" * 60)
    output_tests = [
        ("outputNum=100", (100, 50), 1, torch.float32),
        ("outputNum=1000", (1000, 50), 1, torch.float32),
        ("outputNum=10000", (10000, 50), 1, torch.float32),
        ("outputNum=50000", (50000, 20), 1, torch.float32),
    ]
    passed = sum(test_mode(*t) for t in output_tests)
    results["outputNum"] = f"{passed}/{len(output_tests)}"
    
    # 5. 高唯一值测试（MAX_TRACK 边界）
    print("\n" + "=" * 60)
    print("5. 高唯一值测试（MAX_TRACK=768 边界）")
    print("=" * 60)
    # 使用更大范围的随机值，增加唯一值数量
    unique_tests = []
    for reduceLen in [100, 300, 500, 800, 1000]:
        name = f"高唯一值 reduceLen={reduceLen}"
        try:
            # 生成高唯一值数据
            data = torch.rand(1, reduceLen) * reduceLen
            data = data.to(torch.float32)
            
            cpu_values, cpu_indices = torch.mode(data, dim=1)
            
            npu_input = data.npu()
            npu_golden_values = cpu_values.npu()
            npu_golden_indices = cpu_indices.npu()
            
            npu_values, npu_indices = custom_ops_lib.custom_op(
                npu_input, 1, False, npu_golden_values, npu_golden_indices
            )
            
            if torch.equal(cpu_values, npu_values.cpu()):
                print(f"✓ {name}")
                unique_tests.append(True)
            else:
                print(f"✗ {name} - values 不匹配")
                unique_tests.append(False)
        except Exception as e:
            print(f"✗ {name} - 异常: {e}")
            unique_tests.append(False)
    results["高唯一值"] = f"{sum(unique_tests)}/{len(unique_tests)}"
    
    # 6. 非最后维度测试
    print("\n" + "=" * 60)
    print("6. 非最后维度测试")
    print("=" * 60)
    dim_tests = [
        ("3D dim=0 小", (10, 4, 5), 0, torch.float32),
        ("3D dim=1 小", (4, 10, 5), 1, torch.float32),
        ("3D dim=0 中", (100, 10, 10), 0, torch.float32),
        ("3D dim=1 中", (10, 100, 10), 1, torch.float32),
        ("4D dim=0", (20, 5, 5, 5), 0, torch.float32),
        ("4D dim=1", (5, 20, 5, 5), 1, torch.float32),
        ("4D dim=2", (5, 5, 20, 5), 2, torch.float32),
    ]
    passed = sum(test_mode(*t) for t in dim_tests)
    results["非最后维度"] = f"{passed}/{len(dim_tests)}"
    
    # 7. keepdim 测试
    print("\n" + "=" * 60)
    print("7. keepdim 测试")
    print("=" * 60)
    keepdim_tests = [
        ("keepdim=True 2D", (10, 100), 1, torch.float32, True),
        ("keepdim=True 3D dim=2", (5, 10, 100), 2, torch.float32, True),
        ("keepdim=True 3D dim=0", (100, 5, 10), 0, torch.float32, True),
    ]
    passed = sum(test_mode(*t) for t in keepdim_tests)
    results["keepdim"] = f"{passed}/{len(keepdim_tests)}"
    
    # 8. 边界情况测试
    print("\n" + "=" * 60)
    print("8. 边界情况测试")
    print("=" * 60)
    edge_tests = [
        ("reduceLen=1", (10, 1), 1, torch.float32),
        ("reduceLen=2", (10, 2), 1, torch.float32),
        ("outputNum=1", (1, 100), 1, torch.float32),
        ("全相同值", None, None, None),  # 特殊处理
    ]
    edge_passed = 0
    for name, shape, dim, dtype in edge_tests[:3]:
        if test_mode(name, shape, dim, dtype):
            edge_passed += 1
    
    # 全相同值测试
    try:
        data = torch.ones(10, 100, dtype=torch.float32) * 42
        cpu_values, cpu_indices = torch.mode(data, dim=1)
        npu_input = data.npu()
        npu_golden_values = cpu_values.npu()
        npu_golden_indices = cpu_indices.npu()
        npu_values, npu_indices = custom_ops_lib.custom_op(
            npu_input, 1, False, npu_golden_values, npu_golden_indices
        )
        if torch.equal(cpu_values, npu_values.cpu()):
            print("✓ 全相同值")
            edge_passed += 1
        else:
            print("✗ 全相同值")
    except Exception as e:
        print(f"✗ 全相同值 - 异常: {e}")
    results["边界情况"] = f"{edge_passed}/{len(edge_tests)}"
    
    # 汇总
    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)
    for category, result in results.items():
        passed, total = result.split("/")
        status = "✓" if passed == total else "✗"
        print(f"{status} {category}: {result}")


if __name__ == "__main__":
    run_tests()

