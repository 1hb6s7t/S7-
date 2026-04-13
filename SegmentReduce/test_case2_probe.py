#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SegmentReduce 快速测试（按赛题规范与 PyTorch 语义）

优化版：减少用例数量，提升测试速度
"""

import argparse
import time
import sys
from typing import Optional, Dict, Any, List

import torch

try:
    import torch_npu  # noqa: F401
    # 对齐样例/官方环境：禁用内部格式（避免隐式格式导致的偶发差异）
    torch.npu.config.allow_internal_format = False
except Exception:
    pass


def _has_npu() -> bool:
    return hasattr(torch.Tensor, "npu") and callable(getattr(torch.Tensor, "npu", None))


def _to_npu(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return None if t is None else t.npu()


def _verify_result(real_result: torch.Tensor, golden: torch.Tensor, reduce: str) -> bool:
    """验证结果，正确处理 inf 和 nan（对齐样例 test_op.py 的容差逻辑）"""
    if golden.dtype == torch.float32:
        rtol, atol = 1e-4, 1e-4
    else:
        # fp16 的 sum/mean/prod 属于低精度操作，允许更宽松误差
        if reduce in ("sum", "mean", "prod"):
            rtol, atol = 1e-2, 1e-2
        else:
            rtol, atol = 1e-3, 1e-3

    real = real_result.detach().cpu().float()
    ref = golden.detach().cpu().float()
    
    # 特殊值处理
    both_pos_inf = torch.isinf(real) & torch.isinf(ref) & (real > 0) & (ref > 0)
    both_neg_inf = torch.isinf(real) & torch.isinf(ref) & (real < 0) & (ref < 0)
    both_nan = torch.isnan(real) & torch.isnan(ref)
    
    is_finite = torch.isfinite(real) & torch.isfinite(ref)
    
    abs_diff = torch.zeros_like(real)
    abs_diff[is_finite] = torch.abs(real[is_finite] - ref[is_finite])
    
    minimum = 1e-10
    ref_safe = torch.where(ref == 0, torch.tensor(minimum, dtype=ref.dtype), ref)
    real_safe = torch.where(real == 0, torch.tensor(minimum, dtype=real.dtype), real)
    max_abs = torch.max(torch.abs(real_safe), torch.abs(ref_safe))
    rel_diff = abs_diff / max_abs
    
    is_close = (abs_diff <= atol) | (rel_diff <= rtol)
    is_close = is_close | both_pos_inf | both_neg_inf | both_nan
    
    err_num = torch.sum(~is_close).item()
    
    if real.numel() * rtol < err_num:
        return False
    return True


def _get_custom_op():
    import custom_ops_lib
    return custom_ops_lib


def _run_npu(custom_ops_lib, data, lengths, offsets, initial, reduce, axis, golden):
    out = custom_ops_lib.custom_op(
        data.npu(),
        _to_npu(lengths),
        _to_npu(offsets),
        _to_npu(initial),
        reduce,
        axis,
        False,
        golden,
    )
    return out


def _make_lengths(axis_size: int, k: int, pattern: str = "even") -> List[int]:
    if k <= 1:
        return [axis_size]
    if pattern == "even":
        base = axis_size // k
        rem = axis_size % k
        lens = [base] * k
        for i in range(rem):
            lens[i] += 1
        return lens
    if pattern == "zeros":
        lens = [0] * k
        lens[0] = axis_size
        return lens
    # mixed
    lens = [1] * k
    remain = axis_size - k
    if remain < 0:
        lens = [0] * k
        lens[0] = axis_size
        return lens
    lens[-1] += remain
    return lens


def _lengths_to_offsets(lengths: List[int]) -> List[int]:
    offsets = [0]
    s = 0
    for v in lengths:
        s += v
        offsets.append(s)
    return offsets


def _build_case(data_dtype, axis, reduce, use_offsets, with_initial, lengths_pattern, N, N2, k, index_dtype: torch.dtype):
    """构建单个测试用例"""
    axis_size = N if axis == 0 else N2
    data = torch.randn(N, N2, dtype=data_dtype)
    lengths_list = _make_lengths(axis_size, k, lengths_pattern)
    
    # index dtype：赛题规范是 int32，但部分环境/脚本可能默认 int64
    # 这里由外层传入 dtype（build_cases 里设置）

    if axis == 0:
        lengths_tensor = torch.tensor(lengths_list, dtype=index_dtype)
        offsets_tensor = torch.tensor(_lengths_to_offsets(lengths_list), dtype=index_dtype)
    else:
        lengths_tensor = torch.tensor(lengths_list, dtype=index_dtype).unsqueeze(0).expand(N, -1).contiguous()
        offsets_list = _lengths_to_offsets(lengths_list)
        offsets_tensor = torch.tensor(offsets_list, dtype=index_dtype).unsqueeze(0).expand(N, -1).contiguous()

    initial = torch.tensor([1.0], dtype=torch.float32) if with_initial else None

    if use_offsets:
        golden = torch.segment_reduce(data, reduce=reduce, offsets=offsets_tensor, axis=axis, unsafe=False, initial=1.0 if with_initial else None)
        return data, None, offsets_tensor, initial, golden
    else:
        golden = torch.segment_reduce(data, reduce=reduce, lengths=lengths_tensor, axis=axis, unsafe=False, initial=1.0 if with_initial else None)
        return data, lengths_tensor, None, initial, golden


def build_cases(index_dtype: torch.dtype) -> Dict[str, Dict[str, Any]]:
    """构建精简测试用例"""
    cases = {}
    case_id = 1

    # 精简配置：只测试关键组合
    data_types = [torch.float32, torch.float16]  # 去掉 bfloat16（NPU 可能不支持）
    reduces = ["sum", "mean", "max", "min", "prod"]
    axes = [0, 1]
    
    # 精简的尺寸配置（覆盖对齐/非对齐/大尺寸）
    size_configs = [
        (32, 264, 4),
        (9, 217, 3),
        (100, 2200, 5),
    ]

    for dtype in data_types:
        for axis in axes:
            for reduce in reduces:
                # 只测试 lengths 模式（不测试 offsets，减少一半用例）
                for pattern in ["even", "zeros"]:
                    for (N, N2, k) in size_configs:
                        axis_size = N if axis == 0 else N2
                        if k > axis_size:
                            continue
                        
                        name = f"case{case_id:03d}_{dtype}_axis{axis}_{reduce}_{pattern}_N{N}_N2{N2}_K{k}"
                        try:
                            data, lengths, offsets, initial, golden = _build_case(
                                dtype, axis, reduce, False, False, pattern, N, N2, k, index_dtype
                            )
                            cases[name] = {
                                "data": data,
                                "lengths": lengths,
                                "offsets": offsets,
                                "initial": initial,
                                "reduce": reduce,
                                "axis": axis,
                                "golden": golden,
                            }
                            case_id += 1
                        except Exception:
                            pass
    
    return cases


def run_case(custom_ops_lib, case_name: str, case: Dict[str, Any]) -> tuple:
    out = _run_npu(
        custom_ops_lib,
        case["data"],
        case["lengths"],
        case["offsets"],
        case["initial"],
        case["reduce"],
        case["axis"],
        case["golden"],
    )
    ok = _verify_result(out, case["golden"], case["reduce"])
    return ok, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter", type=str, default="", help="过滤包含该字符串的测试")
    parser.add_argument("--verbose", "-v", action="store_true", help="显示每个测试详情")
    parser.add_argument("--limit", type=int, default=0, help="最多运行多少个用例（0=不限制）")
    parser.add_argument("--max-fails", type=int, default=20, help="最多打印多少个 FAIL 的详细 diff")
    parser.add_argument("--index-dtype", type=str, default="int64", choices=["int32", "int64"], help="lengths/offsets dtype (官方测试用 int64)")
    args = parser.parse_args()

    if not _has_npu():
        print("未检测到 NPU")
        return 2

    t0 = time.time()
    print("构建测试用例...", end=" ", flush=True)
    index_dtype = torch.int32 if args.index_dtype == "int32" else torch.int64
    cases = build_cases(index_dtype)
    print(f"共 {len(cases)} 个，用时 {time.time() - t0:.2f}s", flush=True)
    
    print("加载 custom_ops...", end=" ", flush=True)
    custom_ops_lib = _get_custom_op()
    print("完成", flush=True)

    passed, failed = 0, 0
    failed_cases = []

    print("=" * 60)
    print(f"开始测试 ({len(cases)} 个用例)")
    print("=" * 60, flush=True)

    for idx, (name, case) in enumerate(cases.items(), 1):
        if args.filter and args.filter not in name:
            continue
        
        if args.verbose:
            print(f"[{idx}] {name}", end=" ", flush=True)
        
        if args.limit and idx > args.limit:
            break

        try:
            ok, out = run_case(custom_ops_lib, name, case)
            if ok:
                passed += 1
                if args.verbose:
                    print("PASS", flush=True)
            else:
                failed += 1
                failed_cases.append(name)
                if args.verbose:
                    print("FAIL", flush=True)
                else:
                    # 只显示失败的
                    print(f"[FAIL] {name}", flush=True)

                # 打印差异摘要（避免 inf-inf=nan）
                if len(failed_cases) <= args.max_fails:
                    out_cpu = out.detach().cpu()
                    golden_cpu = case["golden"].detach().cpu()
                    out_f = out_cpu.float()
                    gold_f = golden_cpu.float()
                    finite = torch.isfinite(out_f) & torch.isfinite(gold_f)
                    diff = torch.zeros_like(out_f)
                    diff[finite] = (out_f[finite] - gold_f[finite]).abs()
                    max_diff = diff.max().item()
                    max_idx = int(diff.argmax().item()) if diff.numel() > 0 else 0
                    print(f"       Max diff: {max_diff:.6f} at flat index {max_idx}", flush=True)
                    if out_cpu.numel() <= 16:
                        print(f"       Got:      {out_cpu}", flush=True)
                        print(f"       Expected: {golden_cpu}", flush=True)
        except Exception as e:
            failed += 1
            failed_cases.append(name)
            print(f"[ERROR] {name}: {e}", flush=True)
        
        # 每 20 个显示进度
        if idx % 20 == 0 and not args.verbose:
            print(f"  进度: {idx}/{len(cases)}, PASS={passed}, FAIL={failed}", flush=True)

    print("=" * 60)
    print(f"结果: PASS={passed}, FAIL={failed}")
    if failed_cases:
        print("失败用例:")
        for name in failed_cases[:10]:
            print(f"  - {name}")
        if len(failed_cases) > 10:
            print(f"  ... 还有 {len(failed_cases) - 10} 个")
    
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
