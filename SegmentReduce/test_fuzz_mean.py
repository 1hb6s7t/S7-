"""
SegmentReduce - Mean focused fuzz/stress test

目标：
- 在本地 Linux NPU 环境尽可能复现"Case2(mean) Wrong answer"的黑盒问题
- 自动搜索并保存最小失败样例（包含 data/lengths/offsets/initial/axis/unsafe/reduce）

增强功能：
- 覆盖官方规定的取值范围：-1.0~1.0, -1000.0~1000.0, 1~10
- 覆盖官方规定的典型形状：(2,3,4,5,6,7), (2024,3000), (4)
- 支持 int32/int64 切换测试

使用方法：
  python3 test_fuzz_mean.py --iters 200 --seed 0 --save-failed
  python3 test_fuzz_mean.py --iters 100 --index-dtype int32 --save-failed

注意：
- 需要已安装自定义算子 + Python 扩展（custom_ops_lib）
- 本脚本默认只 fuzz reduce=mean（因为官方 Case2 失败只出现在 mean）
"""

import argparse
import os
import sys
import time
import traceback
from datetime import datetime

import numpy as np
import torch
import torch_npu  # noqa: F401

try:
    import custom_ops_lib
except ImportError:
    custom_ops_lib = None

torch.npu.config.allow_internal_format = False

# 官方规定的取值范围
VALUE_RANGES = [
    (-1.0, 1.0),        # 取值范围: -1.0~1.0
    (-1000.0, 1000.0),  # 取值范围: -1000.0~1000.0
    (1.0, 10.0),        # 取值范围: 1~10
    (0.0, 1.0),         # 默认 rand 范围
]

# 官方规定的典型形状
OFFICIAL_SHAPES = [
    (4,),                  # 最小形状
    (32,),                 # 基础 1D
    (100,),                # 中等 1D
    (2, 3, 4, 5, 6, 7),    # 高维度
    (2024, 3000),          # 大矩阵
    (10000,),              # N=10000
]


def _prod(xs):
    r = 1
    for x in xs:
        r *= int(x)
    return int(r)


def _normalize_axis(axis: int, ndim: int) -> int:
    if axis < 0:
        axis += ndim
    return axis


def _make_random_shape(rng: np.random.Generator, use_official=False):
    if use_official and rng.random() < 0.3:
        # 30% 概率使用官方典型形状
        shape = list(OFFICIAL_SHAPES[int(rng.integers(0, len(OFFICIAL_SHAPES)))])
        axis = int(rng.integers(0, len(shape)))
        return shape, axis
    
    # 控制维度不要太大，避免 fuzz 一次跑太久
    ndim = int(rng.integers(1, 5))
    # 候选尺寸：包含一些临界值和非32整倍数
    cand = [1, 2, 3, 4, 8, 16, 31, 32, 33, 63, 64, 65]
    shape = [int(rng.choice(cand)) for _ in range(ndim)]
    axis = int(rng.integers(-ndim, ndim))
    axis_n = _normalize_axis(axis, ndim)
    # 让 axisSize 更有机会变大
    axis_cand = [1, 2, 3, 4, 8, 16, 31, 32, 33, 63, 64, 65, 128, 256, 512]
    shape[axis_n] = int(rng.choice(axis_cand))
    return shape, axis


def _random_partition(rng: np.random.Generator, total: int, k: int, allow_zeros: bool = True):
    """返回长度为 k 的非负整数列表，保证 sum(parts) == total"""
    if k <= 0:
        return []
    if total < 0:
        total = 0
    if k == 1:
        return [total]
    if total == 0:
        return [0] * k
    
    if not allow_zeros:
        if k > total:
            allow_zeros = True
        else:
            remainder = total - k
            if remainder == 0:
                return [1] * k
            cuts = rng.integers(0, remainder + 1, size=(k - 1,), endpoint=True)
            cuts = np.sort(cuts)
            points = np.concatenate(([0], cuts, [remainder]))
            extra = np.diff(points).astype(np.int64).tolist()
            parts = [1 + int(e) for e in extra]
            return parts
    
    cuts = rng.integers(0, total + 1, size=(k - 1,), endpoint=True)
    cuts = np.sort(cuts)
    points = np.concatenate(([0], cuts, [total]))
    parts = np.diff(points).astype(np.int64).tolist()
    return [int(x) for x in parts]


def _make_lengths_offsets(
    rng: np.random.Generator,
    shape,
    axis: int,
    mode: str,
    segment_count: int,
    allow_empty: bool,
    index_dtype: np.dtype,
):
    ndim = len(shape)
    axis_n = _normalize_axis(axis, ndim)
    axis_size = int(shape[axis_n])
    outer_shape = list(shape[:axis_n])
    outer_num = _prod(outer_shape) if outer_shape else 1

    if mode == "lengths":
        out_shape = tuple(outer_shape + [segment_count])
        lengths = np.zeros(out_shape, dtype=index_dtype)
        if outer_num == 1:
            lengths.reshape(-1, segment_count)[0, :] = np.array(
                _random_partition(rng, axis_size, segment_count, allow_zeros=allow_empty), dtype=index_dtype
            )
        else:
            flat = lengths.reshape(outer_num, segment_count)
            for o in range(outer_num):
                flat[o, :] = np.array(
                    _random_partition(rng, axis_size, segment_count, allow_zeros=allow_empty), dtype=index_dtype
                )
        return torch.from_numpy(lengths), None

    if mode == "offsets":
        out_shape = tuple(outer_shape + [segment_count + 1])
        offsets = np.zeros(out_shape, dtype=index_dtype)
        if outer_num == 1:
            parts = _random_partition(rng, axis_size, segment_count, allow_zeros=allow_empty)
            off = np.zeros((segment_count + 1,), dtype=index_dtype)
            for i, l in enumerate(parts):
                off[i + 1] = off[i] + int(l)
            offsets.reshape(-1, segment_count + 1)[0, :] = off
        else:
            flat = offsets.reshape(outer_num, segment_count + 1)
            for o in range(outer_num):
                parts = _random_partition(rng, axis_size, segment_count, allow_zeros=allow_empty)
                off = np.zeros((segment_count + 1,), dtype=index_dtype)
                for i, l in enumerate(parts):
                    off[i + 1] = off[i] + int(l)
                flat[o, :] = off
        return None, torch.from_numpy(offsets)

    raise ValueError(f"unknown mode: {mode}")


def _verify_result(got: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype):
    """使用官方精度标准验证"""
    if dtype == torch.float32:
        rtol, atol = 1e-4, 1e-4
    else:
        rtol, atol = 1e-3, 1e-3
    
    # 处理特殊值
    close = torch.isclose(got, ref, atol=atol, rtol=rtol)
    both_nan = torch.isnan(got) & torch.isnan(ref)
    both_pos_inf = torch.isinf(got) & torch.isinf(ref) & (got > 0) & (ref > 0)
    both_neg_inf = torch.isinf(got) & torch.isinf(ref) & (got < 0) & (ref < 0)
    close = close | both_nan | both_pos_inf | both_neg_inf
    
    err_count = (~close).sum().item()
    total = ref.numel()
    
    # 按官方标准：错误数量超过 total * rtol 则失败
    if total * rtol < err_count:
        return False, err_count, total
    return True, err_count, total


def run_one(case_id: int, rng: np.random.Generator, args):
    # 选择形状
    shape, axis = _make_random_shape(rng, use_official=args.use_official_shapes)
    
    # 数据类型（偏重 float32，因为 Case2 用的是 float32）
    dtype = torch.float16 if rng.random() < 0.2 else torch.float32

    reduce_type = "mean"

    # segment_count: K∈[1,20]（官方规定）
    axis_n = _normalize_axis(axis, len(shape))
    axis_size = int(shape[axis_n])
    if axis_size <= 0:
        segment_count = int(rng.integers(1, 9))
    else:
        max_seg = min(20, axis_size + 1)  # K∈[1,20]
        segment_count = int(rng.integers(1, max_seg + 1))

    mode = "lengths" if rng.random() < 0.7 else "offsets"  # 偏重 lengths
    allow_empty = bool(rng.random() < 0.2)

    # index dtype
    index_np_dtype = np.int32 if args.index_dtype == 'int32' else np.int64

    lengths, offsets = _make_lengths_offsets(
        rng=rng,
        shape=shape,
        axis=axis,
        mode=mode,
        segment_count=segment_count,
        allow_empty=allow_empty,
        index_dtype=index_np_dtype,
    )

    # initial（偶尔使用）
    initial = None
    initial_tensor = None
    if rng.random() < 0.2:
        initial = float(rng.uniform(-1, 1))
        initial_tensor = torch.tensor([initial], dtype=torch.float32)

    unsafe = False

    # 数据生成（使用官方规定的取值范围）
    value_range = VALUE_RANGES[int(rng.integers(0, len(VALUE_RANGES)))]
    low, high = value_range
    data = torch.rand(*shape, dtype=dtype) * (high - low) + low

    # 参考结果（CPU）
    try:
        golden = torch.segment_reduce(
            data,
            lengths=lengths,
            offsets=offsets,
            initial=initial,
            reduce=reduce_type,
            axis=axis,
            unsafe=unsafe,
        )
    except Exception as e:
        if args.verbose:
            print(f"\n[SKIP] golden error: {repr(e)}")
        return "skip", None

    if custom_ops_lib is None:
        return "skip", None

    # NPU 执行
    try:
        out_npu = custom_ops_lib.custom_op(
            data.npu(),
            lengths.npu() if lengths is not None else None,
            offsets.npu() if offsets is not None else None,
            initial_tensor.npu() if initial_tensor is not None else None,
            reduce_type,
            axis,
            unsafe,
            golden,
        )
        out_cpu = out_npu.cpu()
        
        passed, err_count, total = _verify_result(out_cpu, golden, dtype)
        
        if passed:
            return "pass", None
        else:
            # 计算详细差异
            diff = torch.abs(out_cpu - golden)
            diff = torch.where(torch.isnan(diff), torch.tensor(0.0), diff)
            max_diff = diff.max().item()
            max_diff_idx = diff.argmax().item()
            
            info = {
                "case_id": case_id,
                "shape": shape,
                "dtype": str(dtype),
                "axis": axis,
                "reduce": reduce_type,
                "mode": mode,
                "segment_count": segment_count,
                "allow_empty": allow_empty,
                "unsafe": unsafe,
                "value_range": value_range,
                "index_dtype": args.index_dtype,
                "err_count": err_count,
                "total": total,
                "max_diff": max_diff,
                "max_diff_idx": max_diff_idx,
                "data": data.cpu(),
                "lengths": lengths.cpu() if lengths is not None else None,
                "offsets": offsets.cpu() if offsets is not None else None,
                "initial": initial_tensor.cpu() if initial_tensor is not None else None,
                "golden": golden.cpu(),
                "result": out_cpu.cpu(),
            }
            return "fail", info
            
    except Exception as e:
        info = {
            "case_id": case_id,
            "shape": shape,
            "dtype": str(dtype),
            "axis": axis,
            "reduce": reduce_type,
            "mode": mode,
            "segment_count": segment_count,
            "allow_empty": allow_empty,
            "unsafe": unsafe,
            "error": repr(e),
            "data": data.cpu(),
            "lengths": lengths.cpu() if lengths is not None else None,
            "offsets": offsets.cpu() if offsets is not None else None,
            "initial": initial_tensor.cpu() if initial_tensor is not None else None,
            "golden": golden.cpu(),
        }
        return "error", info


def main():
    parser = argparse.ArgumentParser(description="SegmentReduce mean fuzz test")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=int, default=0, help="Start from iteration N")
    parser.add_argument("--save-failed", action="store_true", default=True)
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--index-dtype", choices=['int32', 'int64'], default='int32',
                        help="Index dtype for lengths/offsets (int32=spec, int64=pytorch)")
    parser.add_argument("--use-official-shapes", action="store_true", default=True,
                        help="Include official typical shapes in fuzzing")
    parser.add_argument("--stop-on-fail", action="store_true", default=True,
                        help="Stop on first failure")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    results = {"pass": 0, "fail": 0, "skip": 0, "error": 0}
    failed = []

    print("=" * 70)
    print("SegmentReduce mean fuzz test")
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"iters={args.iters}, seed={args.seed}, start={args.start}")
    print(f"index_dtype={args.index_dtype}, use_official_shapes={args.use_official_shapes}")
    print(f"custom_ops_lib={'OK' if custom_ops_lib is not None else 'MISSING'}")
    print("=" * 70)

    for i in range(args.start, args.iters):
        if not args.verbose:
            print(f"\rRunning {i+1}/{args.iters} (pass={results['pass']}, fail={results['fail']}) ...", 
                  end="", flush=True)
        
        status, info = run_one(i, rng, args)
        results[status] += 1
        
        if status in ("fail", "error") and info is not None:
            failed.append(info)
            if args.verbose or True:  # 总是打印失败信息
                print(f"\n[{status.upper()}] iter={i}")
                print(f"  shape={info.get('shape')}, axis={info.get('axis')}, dtype={info.get('dtype')}")
                print(f"  mode={info.get('mode')}, segment_count={info.get('segment_count')}")
                print(f"  index_dtype={info.get('index_dtype')}, value_range={info.get('value_range')}")
                if 'max_diff' in info:
                    print(f"  err_count={info.get('err_count')}/{info.get('total')}, max_diff={info.get('max_diff'):.6e}")
                if 'error' in info:
                    print(f"  error={info.get('error')}")
            
            if args.stop_on_fail:
                break

    print("\n")
    print("=" * 70)
    print("Summary")
    for k, v in results.items():
        print(f"  {k.upper():<6}: {v}")

    if failed and args.save_failed:
        save_dir = "failed_fuzz_cases"
        os.makedirs(save_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(save_dir, f"segment_reduce_mean_fail_{ts}.pt")
        torch.save(failed[0], path)
        print(f"\nSaved first failed case to: {path}")
        print(f"  shape={failed[0].get('shape')}, axis={failed[0].get('axis')}")
        print(f"  To reload: case = torch.load('{path}')")

    return 0 if results["fail"] == 0 and results["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
