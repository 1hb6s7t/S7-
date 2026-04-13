"""
复现 fuzz 崩溃的脚本

用法：
    python3 repro_crash.py --seed 0 --iter 99
    
这会精确复现 seed=0 时第 99 次迭代的配置
"""

import torch
import torch_npu
import numpy as np
import sys
import argparse
import json

torch.npu.config.allow_internal_format = False

try:
    import custom_ops_lib
    HAS_CUSTOM_OPS = True
except ImportError:
    HAS_CUSTOM_OPS = False
    print("[WARNING] custom_ops_lib not found")


def _normalize_axis(axis, ndim):
    if axis < 0:
        axis += ndim
    return axis


def _prod(lst):
    r = 1
    for x in lst:
        r *= x
    return r


def _make_random_shape(rng):
    # 与 test_fuzz_mean.py 保持一致
    ndim = int(rng.integers(1, 5))
    cand = [1, 2, 3, 4, 8, 16, 32, 64]
    shape = [int(rng.choice(cand)) for _ in range(ndim)]
    axis = int(rng.integers(-ndim, ndim))
    axis_n = _normalize_axis(axis, ndim)
    axis_cand = [1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512]
    shape[axis_n] = int(rng.choice(axis_cand))
    return shape, axis


def _random_partition(rng, total, k, allow_zeros=True):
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


def _make_lengths_offsets(rng, shape, axis, mode, segment_count, batched, allow_empty):
    ndim = len(shape)
    axis_n = _normalize_axis(axis, ndim)
    axis_size = int(shape[axis_n])
    outer_shape = list(shape[:axis_n])
    outer_num = _prod(outer_shape) if outer_shape else 1

    if mode == "lengths":
        out_shape = tuple(outer_shape + [segment_count])
        lengths = np.zeros(out_shape, dtype=np.int64)
        if outer_num == 1:
            lengths.reshape(-1, segment_count)[0, :] = np.array(
                _random_partition(rng, axis_size, segment_count, allow_zeros=allow_empty), dtype=np.int64
            )
        else:
            flat = lengths.reshape(outer_num, segment_count)
            for o in range(outer_num):
                flat[o, :] = np.array(
                    _random_partition(rng, axis_size, segment_count, allow_zeros=allow_empty), dtype=np.int64
                )
        return torch.from_numpy(lengths), None

    if mode == "offsets":
        out_shape = tuple(outer_shape + [segment_count + 1])
        offsets = np.zeros(out_shape, dtype=np.int64)
        if outer_num == 1:
            parts = _random_partition(rng, axis_size, segment_count, allow_zeros=allow_empty)
            off = np.zeros((segment_count + 1,), dtype=np.int64)
            for i, l in enumerate(parts):
                off[i + 1] = off[i] + int(l)
            offsets.reshape(-1, segment_count + 1)[0, :] = off
        else:
            flat = offsets.reshape(outer_num, segment_count + 1)
            for o in range(outer_num):
                parts = _random_partition(rng, axis_size, segment_count, allow_zeros=allow_empty)
                off = np.zeros((segment_count + 1,), dtype=np.int64)
                for i, l in enumerate(parts):
                    off[i + 1] = off[i] + int(l)
                flat[o, :] = off
        return None, torch.from_numpy(offsets)

    return None, None


def generate_config(seed, target_iter):
    """生成指定迭代的配置"""
    rng = np.random.default_rng(seed)
    
    # 运行到 target_iter，消耗相同的随机数
    for i in range(target_iter + 1):
        shape, axis = _make_random_shape(rng)
        dtype = torch.float16 if rng.random() < 0.3 else torch.float32

        axis_n = _normalize_axis(axis, len(shape))
        axis_size = int(shape[axis_n])
        if axis_size <= 0:
            segment_count = int(rng.integers(1, 9))
        else:
            max_seg = min(65, axis_size + 1)
            segment_count = int(rng.integers(1, max_seg))

        mode = "lengths" if rng.random() < 0.6 else "offsets"
        allow_empty = bool(rng.random() < 0.3)

        outer_shape = shape[:axis_n]
        outer_num = _prod(outer_shape) if outer_shape else 1
        batched = True

        lengths, offsets = _make_lengths_offsets(
            rng=rng,
            shape=shape,
            axis=axis,
            mode=mode,
            segment_count=segment_count,
            batched=batched,
            allow_empty=allow_empty,
        )

        initial = None
        initial_tensor = None
        if rng.random() < 0.3:
            initial = float(rng.normal(loc=0.0, scale=1.0))
            initial_tensor = torch.tensor([initial], dtype=dtype)

        data = torch.randn(*shape, dtype=dtype)
        if rng.random() < 0.05 and data.numel() > 0:
            data = data.flatten()
            data[int(rng.integers(0, data.numel()))] = float("nan")
            data = data.reshape(*shape)
    
    # 返回最后一次迭代的配置
    return {
        "shape": shape,
        "dtype": dtype,
        "axis": axis,
        "segment_count": segment_count,
        "mode": mode,
        "allow_empty": allow_empty,
        "batched": batched,
        "data": data,
        "lengths": lengths,
        "offsets": offsets,
        "initial": initial,
        "initial_tensor": initial_tensor,
    }


def main():
    parser = argparse.ArgumentParser(description="Reproduce fuzz crash")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iter", type=int, default=99)
    parser.add_argument("--dry-run", action="store_true", help="Only print config, don't run NPU")
    args = parser.parse_args()

    print(f"Generating config for seed={args.seed}, iter={args.iter}...")
    config = generate_config(args.seed, args.iter)

    print("\n" + "="*60)
    print("Configuration:")
    print(f"  shape: {config['shape']}")
    print(f"  dtype: {config['dtype']}")
    print(f"  axis: {config['axis']}")
    print(f"  segment_count: {config['segment_count']}")
    print(f"  mode: {config['mode']}")
    print(f"  allow_empty: {config['allow_empty']}")
    print(f"  initial: {config['initial']}")
    if config['lengths'] is not None:
        print(f"  lengths.shape: {config['lengths'].shape}")
        print(f"  lengths:\n{config['lengths']}")
    if config['offsets'] is not None:
        print(f"  offsets.shape: {config['offsets'].shape}")
        print(f"  offsets:\n{config['offsets']}")
    print(f"  data.shape: {config['data'].shape}")
    print("="*60)

    if args.dry_run:
        print("\n[DRY RUN] Skipping NPU execution")
        return 0

    # 计算 golden
    print("\nComputing golden (PyTorch CPU)...")
    try:
        golden = torch.segment_reduce(
            config['data'],
            lengths=config['lengths'],
            offsets=config['offsets'],
            initial=config['initial'],
            reduce='mean',
            axis=config['axis'],
            unsafe=False,
        )
        print(f"  golden.shape: {golden.shape}")
    except Exception as e:
        print(f"  [ERROR] golden computation failed: {e}")
        return 1

    if not HAS_CUSTOM_OPS:
        print("\n[SKIP] custom_ops_lib not available")
        return 0

    # NPU 执行
    # NPU 执行
    print("\nRunning NPU...")
    data_npu = config['data'].npu()
    lengths_npu = config['lengths'].npu() if config['lengths'] is not None else None
    offsets_npu = config['offsets'].npu() if offsets is not None else None
    initial_npu = config['initial_tensor'].npu() if config['initial_tensor'] is not None else None

    try:
        result = custom_ops_lib.custom_op(
            data_npu,
            lengths_npu,
            offsets_npu,
            initial_npu,
            'mean',
            config['axis'],
            False,
            golden,
        )
        result_cpu = result.cpu()
        print(f"  result.shape: {result_cpu.shape}")
        
        # 验证
        close = torch.isclose(result_cpu, golden, atol=1e-4, rtol=1e-4)
        both_nan = torch.isnan(result_cpu) & torch.isnan(golden)
        close = close | both_nan
        err_count = (~close).sum().item()
        
        if err_count == 0:
            print("\n[PASS]")
        else:
            print(f"\n[FAIL] {err_count}/{golden.numel()} mismatches")
            diff_idx = torch.nonzero(~close).flatten()[:10]
            for idx in diff_idx:
                idx = idx.item()
                print(f"  idx={idx}: got={result_cpu.flatten()[idx].item()}, expected={golden.flatten()[idx].item()}")
        
    except Exception as e:
        print(f"\n[ERROR] NPU execution failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
