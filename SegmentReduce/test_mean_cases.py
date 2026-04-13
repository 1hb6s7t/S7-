"""
专门测试 mean 操作的各种配置，定位官方 Case2 "Wrong answer" 的原因

官方测试特点：
- Case1-5 数据量逐渐增加
- Case1: float16, sum (通过)
- Case2: float32, mean (失败)
- Case3: float32, max (通过)
- Case4: float32, min (通过)
- Case5: float32, prod (通过)

增强功能：
- 自动保存失败样例到 .pt 文件
- 输出失败位置与最大差异
- 覆盖官方规定的取值范围与形状
"""

import torch
import torch_npu
import sys
import os
import traceback
import argparse
from datetime import datetime

torch.npu.config.allow_internal_format = False

try:
    import custom_ops_lib
    HAS_CUSTOM_OPS = True
except ImportError:
    HAS_CUSTOM_OPS = False
    print("[WARNING] custom_ops_lib not found")


def save_failing_case(name, data, lengths, offsets, initial, reduce_type, axis, golden, result_cpu, save_dir="failing_cases"):
    """保存失败样例到 .pt 文件"""
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{save_dir}/fail_{name}_{timestamp}.pt"
    
    case = {
        'name': name,
        'data': data.cpu(),
        'lengths': lengths.cpu() if lengths is not None else None,
        'offsets': offsets.cpu() if offsets is not None else None,
        'initial': initial,
        'reduce': reduce_type,
        'axis': axis,
        'golden': golden.cpu(),
        'result': result_cpu.cpu(),
    }
    torch.save(case, filename)
    print(f"  [SAVED] Failing case saved to {filename}")
    return filename


def run_test(name, data, lengths=None, offsets=None, initial=None, reduce_type='mean', axis=0, 
             save_failed=True, index_dtype=torch.int64):
    """运行单个测试"""
    print(f"\n{'='*60}")
    print(f"Test: {name}")
    print(f"  data.shape={data.shape}, dtype={data.dtype}")
    print(f"  axis={axis}, reduce={reduce_type}")
    
    # 转换 lengths/offsets 到指定的 index_dtype
    if lengths is not None:
        lengths = lengths.to(index_dtype)
        print(f"  lengths.shape={lengths.shape}, dtype={lengths.dtype}")
    if offsets is not None:
        offsets = offsets.to(index_dtype)
        print(f"  offsets.shape={offsets.shape}, dtype={offsets.dtype}")
    if initial is not None:
        print(f"  initial={initial}")
    
    try:
        # 计算 golden（PyTorch）
        golden = torch.segment_reduce(
            data,
            lengths=lengths,
            offsets=offsets,
            initial=initial,
            reduce=reduce_type,
            axis=axis,
            unsafe=False,
        )
        print(f"  golden.shape={golden.shape}")
        
        if not HAS_CUSTOM_OPS:
            print("  [SKIP] custom_ops_lib not available")
            return 'skip', None
        
        # NPU 执行
        data_npu = data.npu()
        lengths_npu = lengths.npu() if lengths is not None else None
        offsets_npu = offsets.npu() if offsets is not None else None
        # initial 需要是 tensor（即使只有一个元素）
        if initial is not None:
            initial_tensor = torch.tensor([initial], dtype=torch.float32)
            initial_npu = initial_tensor.npu()
        else:
            initial_npu = None
        
        result = custom_ops_lib.custom_op(
            data_npu,
            lengths_npu,
            offsets_npu,
            initial_npu,
            reduce_type,
            axis,
            False,  # unsafe
            golden,
        )
        result_cpu = result.cpu()
        
        # 验证（官方标准：fp32 万分之一，fp16 千分之一）
        if golden.dtype == torch.float32:
            atol, rtol = 1e-4, 1e-4
        else:
            atol, rtol = 1e-3, 1e-3
        
        # 处理 NaN：两边都是 NaN 视为相等
        close = torch.isclose(result_cpu, golden, atol=atol, rtol=rtol)
        both_nan = torch.isnan(result_cpu) & torch.isnan(golden)
        # 处理 Inf：两边都是相同符号的 Inf 视为相等
        both_pos_inf = torch.isinf(result_cpu) & torch.isinf(golden) & (result_cpu > 0) & (golden > 0)
        both_neg_inf = torch.isinf(result_cpu) & torch.isinf(golden) & (result_cpu < 0) & (golden < 0)
        close = close | both_nan | both_pos_inf | both_neg_inf
        
        err_count = (~close).sum().item()
        total = golden.numel()
        
        if err_count == 0:
            print(f"  [PASS] {total} elements")
            return 'pass', None
        else:
            # 计算详细差异
            diff = torch.abs(result_cpu - golden)
            diff = torch.where(torch.isnan(diff), torch.tensor(0.0), diff)  # NaN diff -> 0
            max_diff = diff.max().item()
            max_diff_idx = diff.argmax().item()
            
            print(f"  [FAIL] {err_count}/{total} mismatches")
            print(f"  Max diff: {max_diff:.6e} at index {max_diff_idx}")
            print(f"    got={result_cpu.flatten()[max_diff_idx].item():.6f}, expected={golden.flatten()[max_diff_idx].item():.6f}")
            
            # 打印前几个不匹配的
            diff_idx = torch.nonzero(~close).flatten()[:5]
            for idx in diff_idx:
                idx = idx.item()
                print(f"    idx={idx}: got={result_cpu.flatten()[idx].item():.6f}, expected={golden.flatten()[idx].item():.6f}")
            
            # 保存失败样例
            if save_failed:
                save_failing_case(name, data, lengths, offsets, initial, reduce_type, axis, golden, result_cpu)
            
            return 'fail', {'max_diff': max_diff, 'err_count': err_count}
        
    except Exception as e:
        print(f"  [ERROR] {e}")
        traceback.print_exc()
        return 'error', None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save-failed', action='store_true', default=True, help='Save failing cases')
    parser.add_argument('--index-dtype', choices=['int32', 'int64'], default='int32', 
                        help='Index dtype for lengths/offsets (int32=spec, int64=pytorch default)')
    parser.add_argument('--quick', action='store_true', help='Run only quick tests')
    args = parser.parse_args()
    
    index_dtype = torch.int32 if args.index_dtype == 'int32' else torch.int64
    print(f"Using index dtype: {args.index_dtype}")
    
    results = {'pass': 0, 'fail': 0, 'error': 0, 'skip': 0}
    failed_cases = []
    
    def add_result(status, info, name):
        results[status] += 1
        if status == 'fail':
            failed_cases.append((name, info))
    
    # ============ 基本 mean 测试（小数据量）============
    
    # 最简单的 1D mean（类似官方 case2）
    status, info = run_test(
        "1D_mean_basic",
        torch.rand(32, dtype=torch.float32),
        lengths=torch.tensor([10, 12, 10], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_basic")
    
    # ============ 官方规定的取值范围测试 ============
    
    # 取值范围: -1.0~1.0
    status, info = run_test(
        "1D_mean_range_neg1_1",
        torch.rand(100, dtype=torch.float32) * 2 - 1,  # [-1, 1]
        lengths=torch.tensor([25, 25, 25, 25], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_range_neg1_1")
    
    # 取值范围: -1000.0~1000.0
    status, info = run_test(
        "1D_mean_range_neg1000_1000",
        torch.rand(100, dtype=torch.float32) * 2000 - 1000,
        lengths=torch.tensor([25, 25, 25, 25], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_range_neg1000_1000")
    
    # 取值范围: 1~10
    status, info = run_test(
        "1D_mean_range_1_10",
        torch.rand(100, dtype=torch.float32) * 9 + 1,
        lengths=torch.tensor([25, 25, 25, 25], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_range_1_10")
    
    # ============ 官方规定的典型形状测试 ============
    
    # 形状: (2,3,4,5,6,7) - 高维度
    if not args.quick:
        data_6d = torch.rand(2, 3, 4, 5, 6, 7, dtype=torch.float32)
        # axis=0, lengths 只需要1D
        status, info = run_test(
            "6D_mean_axis0",
            data_6d,
            lengths=torch.tensor([1, 1], dtype=torch.int64),
            reduce_type='mean',
            axis=0,
            save_failed=args.save_failed,
            index_dtype=index_dtype,
        )
        add_result(status, info, "6D_mean_axis0")
    
    # 形状: (2024, 3000) - 大矩阵
    if not args.quick:
        status, info = run_test(
            "2D_mean_large_2024x3000",
            torch.rand(2024, 3000, dtype=torch.float32),
            lengths=torch.tensor([500, 500, 500, 524], dtype=torch.int64),
            reduce_type='mean',
            axis=0,
            save_failed=args.save_failed,
            index_dtype=index_dtype,
        )
        add_result(status, info, "2D_mean_large_2024x3000")
    
    # 形状: (4) - 最小
    status, info = run_test(
        "1D_mean_tiny_4",
        torch.rand(4, dtype=torch.float32),
        lengths=torch.tensor([1, 1, 1, 1], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_tiny_4")
    
    # ============ N∈[1,10000] 范围测试 ============
    
    # N=1
    status, info = run_test(
        "1D_mean_N1",
        torch.rand(1, dtype=torch.float32),
        lengths=torch.tensor([1], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_N1")
    
    # N=10000
    if not args.quick:
        status, info = run_test(
            "1D_mean_N10000",
            torch.rand(10000, dtype=torch.float32),
            lengths=torch.tensor([2500, 2500, 2500, 2500], dtype=torch.int64),
            reduce_type='mean',
            axis=0,
            save_failed=args.save_failed,
            index_dtype=index_dtype,
        )
        add_result(status, info, "1D_mean_N10000")
    
    # ============ K∈[1,20] 段数测试 ============
    
    # K=1
    status, info = run_test(
        "1D_mean_K1",
        torch.rand(32, dtype=torch.float32),
        lengths=torch.tensor([32], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_K1")
    
    # K=20
    status, info = run_test(
        "1D_mean_K20",
        torch.rand(100, dtype=torch.float32),
        lengths=torch.tensor([5] * 20, dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_K20")
    
    # ============ 2D axis=1 测试（关键场景）============
    
    # 2D mean on axis=1 (batched lengths)
    status, info = run_test(
        "2D_mean_axis1_batched",
        torch.rand(4, 32, dtype=torch.float32),
        lengths=torch.tensor([
            [10, 12, 10],
            [8, 8, 16],
            [16, 8, 8],
            [32, 0, 0],  # 含空段
        ], dtype=torch.int64),
        reduce_type='mean',
        axis=1,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "2D_mean_axis1_batched")
    
    # ============ 空段测试（mean 特有的 NaN 行为）============
    
    # 部分空段
    status, info = run_test(
        "1D_mean_some_empty",
        torch.rand(16, dtype=torch.float32),
        lengths=torch.tensor([0, 8, 0, 8], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_some_empty")
    
    # ============ offsets 模式 ============
    
    status, info = run_test(
        "1D_mean_offsets",
        torch.rand(32, dtype=torch.float32),
        offsets=torch.tensor([0, 10, 22, 32], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_offsets")
    
    # ============ 非32整倍数场景 ============
    
    status, info = run_test(
        "1D_mean_non_aligned_33",
        torch.rand(33, dtype=torch.float32),
        lengths=torch.tensor([11, 11, 11], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_non_aligned_33")
    
    status, info = run_test(
        "1D_mean_non_aligned_63",
        torch.rand(63, dtype=torch.float32),
        lengths=torch.tensor([21, 21, 21], dtype=torch.int64),
        reduce_type='mean',
        axis=0,
        save_failed=args.save_failed,
        index_dtype=index_dtype,
    )
    add_result(status, info, "1D_mean_non_aligned_63")
    
    # ============ 结果汇总 ============
    print("\n" + "="*60)
    print("Summary:")
    print(f"  PASS:  {results['pass']}")
    print(f"  FAIL:  {results['fail']}")
    print(f"  ERROR: {results['error']}")
    print(f"  SKIP:  {results['skip']}")
    
    if failed_cases:
        print("\nFailed cases:")
        for name, info in failed_cases:
            if info:
                print(f"  - {name}: max_diff={info['max_diff']:.6e}, err_count={info['err_count']}")
            else:
                print(f"  - {name}")
    
    if results['fail'] > 0 or results['error'] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
