"""Decode KV bandwidth comparison for FA4 CuTe on SM100.

Adapted from flash-attention-4/benchmark/benchmark_decode_bw_hd128_vs_hd256.py.
This version keeps the same decode-style workload generation and KV-only
bandwidth accounting, but compares the current community CuTe implementation:

- head_dim=128
- head_dim=256

for each of the following pack_gqa modes:

- auto
- false
- true

The benchmark only measures paged-KV decode / MTP style forward.

Typical usage:
    python benchmarks/benchmark_decode_bw_hd128_vs_hd256.py --quick
    python benchmarks/benchmark_decode_bw_hd128_vs_hd256.py --gqa-configs 8:1 --kv-configs medium,long
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import types
from datetime import datetime
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Avoid ImportError from flash_attn/__init__.py when the FA2 extension is absent.
if "flash_attn_2_cuda" not in sys.modules:
    sys.modules["flash_attn_2_cuda"] = types.ModuleType("flash_attn_2_cuda")

from flash_attn.cute.interface import flash_attn_varlen_func


DEFAULT_GQA_CONFIGS = [(16, 1), (8, 1)]
DEFAULT_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64]
DEFAULT_SEQLEN_Q_LIST = [1, 2, 4, 8]
DEFAULT_KV_CONFIGS = ["short", "medium", "long", "very_long", "mixed_var"]
DEFAULT_PACK_MODES = ["auto", "false", "true"]

DTYPE = torch.bfloat16
PAGE_SIZE = 128
DEFAULT_WARMUP = 5
DEFAULT_ITERS = 30

SEQLEN_KV_CONFIGS = {
    "short": 512,
    "medium": 4096,
    "long": 32768,
    "very_long": 131072,
    "mixed_var": "mixed",
}


def csv_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


def csv_strs(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_gqa_configs(text: str) -> list[tuple[int, int]]:
    out = []
    for item in csv_strs(text):
        lhs, rhs = item.split(":")
        out.append((int(lhs), int(rhs)))
    return out


def pack_mode_to_arg(mode: str) -> bool | None:
    if mode == "auto":
        return None
    if mode == "true":
        return True
    if mode == "false":
        return False
    raise ValueError(f"Unsupported pack_gqa mode: {mode}")


def generate_seqlens_kv(config_name: str, batch_size: int, rng) -> list[int]:
    if config_name == "mixed_var":
        log_min, log_max = math.log(128), math.log(131072)
        log_vals = rng.uniform(log_min, log_max, size=batch_size)
        seqlens = [int(round(math.exp(v) / PAGE_SIZE)) * PAGE_SIZE for v in log_vals]
        return [max(PAGE_SIZE, s) for s in seqlens]
    val = SEQLEN_KV_CONFIGS[config_name]
    return [val] * batch_size


def bench_once(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def calc_kv_bandwidth(seqlens_kv: list[int], nheads_kv: int, headdim: int, time_ms: float) -> tuple[int, float]:
    total_kv_tokens = sum(seqlens_kv)
    kv_bytes = total_kv_tokens * nheads_kv * headdim * DTYPE.itemsize * 2
    bw_gbs = kv_bytes / (time_ms * 1e-3) / 1e9
    return kv_bytes, bw_gbs


def run_decode_once(
    seqlens_q: list[int],
    seqlens_kv: list[int],
    nheads_q: int,
    nheads_kv: int,
    headdim: int,
    pack_mode: str,
    num_splits: int,
    force_varlen_q: bool,
    warmup: int,
    iters: int,
) -> float:
    device = "cuda"
    softmax_scale = 1.0 / math.sqrt(headdim)
    batch = len(seqlens_q)
    max_seqlen_q = max(seqlens_q)
    uniform_q = all(s == max_seqlen_q for s in seqlens_q)
    if uniform_q and not force_varlen_q:
        q = torch.randn(batch, max_seqlen_q, nheads_q, headdim, dtype=DTYPE, device=device)
        cu_seqlens_q = None
    else:
        total_q = sum(seqlens_q)
        q = torch.randn(total_q, nheads_q, headdim, dtype=DTYPE, device=device)
        cu_seqlens_q = torch.zeros(batch + 1, device=device, dtype=torch.int32)
        cu_seqlens_q[1:] = torch.tensor(seqlens_q, dtype=torch.int32, device=device).cumsum(0)

    pages_per_seq = [(k + PAGE_SIZE - 1) // PAGE_SIZE for k in seqlens_kv]
    total_pages = sum(pages_per_seq)
    max_pages = max(pages_per_seq)
    k_pages = torch.randn(total_pages, PAGE_SIZE, nheads_kv, headdim, dtype=DTYPE, device=device)
    v_pages = torch.randn(total_pages, PAGE_SIZE, nheads_kv, headdim, dtype=DTYPE, device=device)

    page_table = torch.zeros(batch, max_pages, device=device, dtype=torch.int32)
    offset = 0
    for i, npages in enumerate(pages_per_seq):
        page_table[i, :npages] = torch.arange(offset, offset + npages, device=device, dtype=torch.int32)
        offset += npages

    seqused_k = torch.tensor(seqlens_kv, device=device, dtype=torch.int32)
    max_seqlen_k = max_pages * PAGE_SIZE
    causal = max_seqlen_q > 1
    pack_gqa = pack_mode_to_arg(pack_mode)

    def fn():
        return flash_attn_varlen_func(
            q,
            k_pages,
            v_pages,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=None,
            page_table=page_table,
            seqused_q=None,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=(None, None),
            num_splits=num_splits,
            pack_gqa=pack_gqa,
        )

    fn()
    torch.cuda.synchronize()
    return bench_once(fn, warmup=warmup, iters=iters)


def estimate_required_bytes(seqlens_kv: list[int], nheads_kv: int, headdim: int) -> int:
    total_pages = sum((k + PAGE_SIZE - 1) // PAGE_SIZE for k in seqlens_kv)
    return total_pages * PAGE_SIZE * nheads_kv * headdim * DTYPE.itemsize * 2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gqa-configs", type=parse_gqa_configs, default=DEFAULT_GQA_CONFIGS)
    parser.add_argument("--batch-sizes", type=csv_ints, default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--seqlen-q-list", type=csv_ints, default=DEFAULT_SEQLEN_Q_LIST)
    parser.add_argument("--kv-configs", type=csv_strs, default=DEFAULT_KV_CONFIGS)
    parser.add_argument("--pack-modes", type=csv_strs, default=DEFAULT_PACK_MODES)
    parser.add_argument("--num-splits", type=int, default=0,
                        help="Pass-through to flash_attn_varlen_func. 0 keeps original benchmark behavior.")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Run a smaller subset of the original workload")
    parser.add_argument("--force-varlen-q", action="store_true",
                        help="Use cu_seqlens_q even when all seqlen_q values are equal. "
                             "Disabled by default so the benchmark matches the common uniform-Q decode workload.")
    return parser.parse_args()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")

    args = parse_args()
    if args.quick:
        args.batch_sizes = [16, 64]
        args.seqlen_q_list = [1, 2]
        args.kv_configs = ["medium", "long"]

    p = torch.cuda.get_device_properties(0)
    print(
        f"Decode KV Bandwidth: current FA4 CuTe hd128 vs hd256\n"
        f"  device={p.name}, cc={p.major}.{p.minor}, sm={p.multi_processor_count}\n"
        f"  GQA configs={args.gqa_configs}\n"
        f"  dtype={DTYPE}, page_size={PAGE_SIZE}\n"
        f"  pack_modes={args.pack_modes}\n"
        f"  num_splits={args.num_splits}\n"
        f"  force_varlen_q={args.force_varlen_q}\n"
        f"  warmup={args.warmup}, iters={args.iters}\n",
        flush=True,
    )

    import numpy as np

    all_results = []
    for nheads_q, nheads_kv in args.gqa_configs:
        rng = np.random.default_rng(args.seed)
        print(f"\n{'#' * 84}")
        print(f"# GQA {nheads_q}:{nheads_kv}")
        print(f"{'#' * 84}\n")

        header = (
            f"{'BS':>4} {'SQ':>3} {'KV_cfg':>10} | {'sum_kv':>10} | "
            f"{'128_auto':>9} {'128_off':>9} {'128_on':>9} | "
            f"{'256_auto':>9} {'256_off':>9} {'256_on':>9} | "
            f"{'256/128 auto':>12} {'256_on/off':>11}"
        )
        print(header)
        print("-" * len(header))

        for sq in args.seqlen_q_list:
            for bs in args.batch_sizes:
                for cfg in args.kv_configs:
                    seqlens_kv = generate_seqlens_kv(cfg, bs, rng)
                    seqlens_q = [sq] * bs
                    sum_kv = sum(seqlens_kv)

                    free, _ = torch.cuda.mem_get_info()
                    est_bytes = max(
                        estimate_required_bytes(seqlens_kv, nheads_kv, 128),
                        estimate_required_bytes(seqlens_kv, nheads_kv, 256),
                    )
                    if est_bytes > int(free * 0.70):
                        print(f"{bs:4d} {sq:3d} {cfg:>10} | {sum_kv:10d} | {'OOM':>9}")
                        all_results.append(
                            {
                                "gqa": f"{nheads_q}:{nheads_kv}",
                                "bs": bs,
                                "sq": sq,
                                "kv_cfg": cfg,
                                "sum_kv": sum_kv,
                                "status": "OOM",
                            }
                        )
                        continue

                    row = {
                        "gqa": f"{nheads_q}:{nheads_kv}",
                        "bs": bs,
                        "sq": sq,
                        "kv_cfg": cfg,
                        "sum_kv": sum_kv,
                    }

                    for headdim in (128, 256):
                        for pack_mode in args.pack_modes:
                            key_prefix = f"hd{headdim}_{pack_mode}"
                            ms = gbs = None
                            try:
                                ms = run_decode_once(
                                    seqlens_q,
                                    seqlens_kv,
                                    nheads_q,
                                    nheads_kv,
                                    headdim,
                                    pack_mode,
                                    args.num_splits,
                                    args.force_varlen_q,
                                    args.warmup,
                                    args.iters,
                                )
                                _, gbs = calc_kv_bandwidth(seqlens_kv, nheads_kv, headdim, ms)
                            except Exception as e:
                                print(
                                    f"  [hd={headdim} pack={pack_mode} bs={bs} sq={sq} {cfg}] ERR: {e}",
                                    flush=True,
                                )
                            torch.cuda.empty_cache()
                            row[f"{key_prefix}_ms"] = ms
                            row[f"{key_prefix}_gbs"] = gbs

                    def _fmt_bw(v):
                        return f"{v:9.1f}" if v is not None else f"{'-':>9}"

                    auto_128 = row.get("hd128_auto_gbs")
                    off_128 = row.get("hd128_false_gbs")
                    on_128 = row.get("hd128_true_gbs")
                    auto_256 = row.get("hd256_auto_gbs")
                    off_256 = row.get("hd256_false_gbs")
                    on_256 = row.get("hd256_true_gbs")
                    ratio_auto = (
                        f"{auto_256 / auto_128:12.2f}x"
                        if auto_128 not in (None, 0) and auto_256 is not None
                        else f"{'-':>12}"
                    )
                    ratio_onoff_256 = (
                        f"{on_256 / off_256:11.2f}x"
                        if off_256 not in (None, 0) and on_256 is not None
                        else f"{'-':>11}"
                    )
                    print(
                        f"{bs:4d} {sq:3d} {cfg:>10} | {sum_kv:10d} | "
                        f"{_fmt_bw(auto_128)} {_fmt_bw(off_128)} {_fmt_bw(on_128)} | "
                        f"{_fmt_bw(auto_256)} {_fmt_bw(off_256)} {_fmt_bw(on_256)} | "
                        f"{ratio_auto} {ratio_onoff_256}",
                        flush=True,
                    )
                    all_results.append(row)
            print()

        print(f"\n{'=' * 84}")
        print(f"Peak KV Bandwidth (GB/s) — GQA {nheads_q}:{nheads_kv}")
        print(f"{'=' * 84}")
        summary_header = f"{'sq':>4} | {'variant':>12} | " + " | ".join(
            f"{cfg:>10}" for cfg in args.kv_configs
        )
        print(summary_header)
        print("-" * len(summary_header))
        for sq in args.seqlen_q_list:
            for variant in ("hd128_auto", "hd128_true", "hd256_auto", "hd256_true"):
                cells = []
                metric_key = f"{variant}_gbs"
                for cfg in args.kv_configs:
                    matching = [
                        r for r in all_results
                        if r.get("gqa") == f"{nheads_q}:{nheads_kv}"
                        and r.get("sq") == sq
                        and r.get("kv_cfg") == cfg
                        and r.get(metric_key) is not None
                    ]
                    if matching:
                        peak = max(r[metric_key] for r in matching)
                        cells.append(f"{peak:10.1f}")
                    else:
                        cells.append(f"{'N/A':>10}")
                print(f"{sq:4d} | {variant:>12} | " + " | ".join(cells))
            print()
        print(f"{'=' * 84}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = REPO_ROOT / "benchmark_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"decode_bw_hd128_vs_hd256_packgqa_{ts}.csv"
    fieldnames = sorted({k for row in all_results for k in row.keys()})
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()
