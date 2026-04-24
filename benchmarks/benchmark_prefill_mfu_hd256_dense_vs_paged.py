"""Benchmark hd256 prefill MFU: dense KV vs paged KV on FA CuTe.

This benchmark focuses on SM100 hd256 forward and compares:

- dense / contiguous KV input
- paged KV input (page_size=128)

for two prefill-style workload families:

- full prefill: seqlen_q == seqlen_k
- chunked prefill: seqlen_q < seqlen_k

By default, the full-prefill sweep stops at 64K because 1M x 1M attention is
not a practical prefill workload. The chunked-prefill sweep still reaches
1M KV context by default.

The FLOPS / MFU calculation matches the shared benchmark utilities used by
`benchmark_attn.py`. Results are written to `benchmark_results/`.

Typical usage:
    python benchmarks/benchmark_prefill_mfu_hd256_dense_vs_paged.py --quick
    python benchmarks/benchmark_prefill_mfu_hd256_dense_vs_paged.py
    python benchmarks/benchmark_prefill_mfu_hd256_dense_vs_paged.py --gqa-configs 8:1,16:1
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import types
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
from einops import rearrange
from triton.testing import do_bench


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Avoid ImportError from flash_attn/__init__.py when the FA2 extension is absent.
if "flash_attn_2_cuda" not in sys.modules:
    sys.modules["flash_attn_2_cuda"] = types.ModuleType("flash_attn_2_cuda")

from flash_attn.cute.bench_utils import bandwidth_fwd_bytes, flops
from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func


DEFAULT_GQA_CONFIGS = [(8, 1), (16, 1)]
DEFAULT_FULL_SEQLENS = [4 * 1024, 8 * 1024, 16 * 1024, 32 * 1024, 64 * 1024]
DEFAULT_CHUNKED_Q = [1024, 4096, 16384]
DEFAULT_CHUNKED_MULTS = [4, 16, 64]
DEFAULT_WORKLOADS = ["full", "chunked"]
DEFAULT_PACK_MODES = ["auto", "true", "false"]
DEFAULT_WARMUP = 5
DEFAULT_ITERS = 20
DEFAULT_PAGE_SIZE = 128
DEFAULT_TOTAL_Q_TOKENS = 32 * 1024
DEFAULT_TOTAL_KV_TOKENS = 1024 * 1024


@dataclass(frozen=True)
class Workload:
    kind: str
    seqlen_q: int
    seqlen_k: int


def parse_int_k(text: str) -> int:
    text = text.strip().lower()
    if text.endswith("k"):
        return int(text[:-1]) * 1024
    if text.endswith("m"):
        return int(text[:-1]) * 1024 * 1024
    return int(text)


def csv_ints(text: str) -> list[int]:
    return [parse_int_k(x) for x in text.split(",") if x.strip()]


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


def get_peak_flops(device_index: int = 0, dtype: torch.dtype = torch.bfloat16) -> float | None:
    """Return peak BF16 dense TFLOPS for the given device. Returns None if unknown."""
    peak_bf16_flops = {
        "A100": 312e12,
        "A6000": 309.7e12,
        "L40S": 362e12,
        "H100 SXM": 989e12,
        "H100 NVL": 835e12,
        "H100 PCIe": 756e12,
        "H200": 989e12,
        "H20": 148e12,
        "GB200": 2.5e15,
        "GB300": 2.5e15,
        "B300": 2.25e15,
        "B200": 2.25e15,
    }
    device_name = torch.cuda.get_device_name(device_index)
    peak = None
    for key in sorted(peak_bf16_flops, key=len, reverse=True):
        if key.lower() in device_name.lower():
            peak = peak_bf16_flops[key]
            break
    if peak is None:
        return None
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        peak *= 2
    return peak


def choose_batch_size(
    seqlen_q: int,
    seqlen_k: int,
    total_q_tokens: int,
    total_kv_tokens: int,
    batch_size_override: int | None,
) -> int:
    if batch_size_override is not None:
        return batch_size_override
    by_q = max(1, total_q_tokens // seqlen_q)
    by_k = max(1, total_kv_tokens // seqlen_k)
    return max(1, min(by_q, by_k))


def build_workloads(args) -> list[Workload]:
    workloads: list[Workload] = []
    if "full" in args.workloads:
        for seqlen in args.full_seqlens:
            workloads.append(Workload("full", seqlen, seqlen))
    if "chunked" in args.workloads:
        seen = set()
        for seqlen_q in args.chunked_q:
            for mult in args.chunked_mults:
                seqlen_k = seqlen_q * mult
                if seqlen_k <= seqlen_q or seqlen_k > args.max_seqlen_k:
                    continue
                key = ("chunked", seqlen_q, seqlen_k)
                if key not in seen:
                    seen.add(key)
                    workloads.append(Workload("chunked", seqlen_q, seqlen_k))
    workloads.sort(key=lambda x: (x.kind, x.seqlen_k, x.seqlen_q))
    return workloads


def make_qkv(
    batch_size: int,
    seqlen_q: int,
    seqlen_k: int,
    nheads_q: int,
    nheads_kv: int,
    headdim: int,
    dtype: torch.dtype,
    device: str,
):
    q = torch.randn(batch_size, seqlen_q, nheads_q, headdim, dtype=dtype, device=device)
    k = torch.randn(batch_size, seqlen_k, nheads_kv, headdim, dtype=dtype, device=device)
    v = torch.randn(batch_size, seqlen_k, nheads_kv, headdim, dtype=dtype, device=device)
    return q, k, v


def build_paged_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    page_size: int,
    scramble_pages: bool,
):
    batch_size, seqlen_k, nheads_kv, headdim = k.shape
    pages_per_seq = math.ceil(seqlen_k / page_size)
    total_pages = batch_size * pages_per_seq
    device = k.device

    if scramble_pages:
        flat_pages = torch.randperm(total_pages, device=device, dtype=torch.int64).to(torch.int32)
    else:
        flat_pages = torch.arange(total_pages, device=device, dtype=torch.int32)
    page_table = rearrange(flat_pages, "(b p) -> b p", b=batch_size, p=pages_per_seq)

    if seqlen_k % page_size == 0:
        k_pages = rearrange(k, "b (n p) h d -> (b n) p h d", p=page_size).contiguous()
        v_pages = rearrange(v, "b (n p) h d -> (b n) p h d", p=page_size).contiguous()
        k_paged = torch.empty_like(k_pages)
        v_paged = torch.empty_like(v_pages)
        phys_idx = page_table.reshape(-1).to(torch.long)
        k_paged[phys_idx] = k_pages
        v_paged[phys_idx] = v_pages
    else:
        k_paged = torch.zeros(total_pages, page_size, nheads_kv, headdim, dtype=k.dtype, device=device)
        v_paged = torch.zeros_like(k_paged)
        for batch_idx in range(batch_size):
            for page_idx_in_seq in range(pages_per_seq):
                phys_page = page_table[batch_idx, page_idx_in_seq].to(torch.long)
                start = page_idx_in_seq * page_size
                end = min(start + page_size, seqlen_k)
                if start < end:
                    k_paged[phys_page, : end - start] = k[batch_idx, start:end]
                    v_paged[phys_page, : end - start] = v[batch_idx, start:end]

    seqused_k = torch.full((batch_size,), seqlen_k, dtype=torch.int32, device=device)
    return k_paged, v_paged, page_table, seqused_k, pages_per_seq


def bench_ms(fn, warmup: int, iters: int) -> float:
    fn()
    torch.cuda.synchronize()
    return float(do_bench(fn, warmup=warmup, rep=iters))


def run_dense_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    num_splits: int,
    pack_gqa: bool | None,
    warmup: int,
    iters: int,
) -> float:
    fn = lambda: flash_attn_func(
        q,
        k,
        v,
        causal=causal,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
    )
    return bench_ms(fn, warmup=warmup, iters=iters)


def run_paged_prefill(
    q: torch.Tensor,
    k_paged: torch.Tensor,
    v_paged: torch.Tensor,
    page_table: torch.Tensor,
    seqused_k: torch.Tensor,
    seqlen_q: int,
    pages_per_seq: int,
    page_size: int,
    causal: bool,
    num_splits: int,
    pack_gqa: bool | None,
    warmup: int,
    iters: int,
) -> float:
    fn = lambda: flash_attn_varlen_func(
        q,
        k_paged,
        v_paged,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=seqused_k,
        page_table=page_table,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=pages_per_seq * page_size,
        causal=causal,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
    )
    return bench_ms(fn, warmup=warmup, iters=iters)


def summarize_perf(
    batch_size: int,
    nheads_q: int,
    nheads_kv: int,
    seqlen_q: int,
    seqlen_k: int,
    headdim: int,
    causal: bool,
    time_ms: float,
    peak_flops: float | None,
) -> dict[str, float | None]:
    nflops = flops(batch_size, nheads_q, seqlen_q, seqlen_k, headdim, headdim, causal=causal)
    nbytes = bandwidth_fwd_bytes(batch_size, nheads_q, nheads_kv, seqlen_q, seqlen_k, headdim, headdim)
    tflops = nflops / (time_ms * 1e-3) / 1e12
    tbs = nbytes / (time_ms * 1e-3) / 1e12
    mfu = None if peak_flops is None else nflops / (time_ms * 1e-3) / peak_flops * 100
    return {"time_ms": time_ms, "tflops": tflops, "mfu": mfu, "tbs": tbs}


def fmt_metric(x: float | None, precision: int = 1) -> str:
    if x is None:
        return "—"
    return f"{x:.{precision}f}"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gqa-configs", type=parse_gqa_configs, default=DEFAULT_GQA_CONFIGS)
    parser.add_argument(
        "--full-seqlens",
        type=csv_ints,
        default=DEFAULT_FULL_SEQLENS,
        help="Full-prefill seqlens. Keep this moderate; chunked prefill covers the 1M KV cases.",
    )
    parser.add_argument("--chunked-q", type=csv_ints, default=DEFAULT_CHUNKED_Q)
    parser.add_argument("--chunked-mults", type=lambda s: [int(x) for x in s.split(",") if x], default=DEFAULT_CHUNKED_MULTS)
    parser.add_argument("--max-seqlen-k", type=parse_int_k, default=1024 * 1024)
    parser.add_argument("--workloads", type=csv_strs, default=DEFAULT_WORKLOADS,
                        help="Comma-separated subset of: full,chunked")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--total-q-tokens", type=parse_int_k, default=DEFAULT_TOTAL_Q_TOKENS)
    parser.add_argument("--total-kv-tokens", type=parse_int_k, default=DEFAULT_TOTAL_KV_TOKENS)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--pack-modes", type=csv_strs, default=DEFAULT_PACK_MODES,
                        help="Comma-separated pack_gqa modes: auto,true,false")
    parser.add_argument("--num-splits", type=int, default=0,
                        help="Pass-through num_splits. 0 keeps kernel auto heuristic.")
    parser.add_argument("--causal", type=str.lower, choices=["true", "false"], default="true")
    parser.add_argument("--dtype", type=str.lower, choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    parser.add_argument("--no-scramble-pages", action="store_true",
                        help="Keep page_table contiguous instead of randomly permuted.")
    parser.add_argument("--quick", action="store_true", help="Run a smaller subset for smoke testing.")
    return parser.parse_args()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    cc = torch.cuda.get_device_capability()
    if cc[0] != 10:
        print(
            f"Warning: this script targets SM100 hd256 paged prefill. Current device cc={cc[0]}.{cc[1]}",
            flush=True,
        )

    args = parse_args()
    if args.quick:
        args.gqa_configs = [(8, 1)]
        args.full_seqlens = [4 * 1024, 16 * 1024, 64 * 1024]
        args.chunked_q = [1024, 4096]
        args.chunked_mults = [16]
        args.iters = min(args.iters, 5)
        args.warmup = min(args.warmup, 2)

    invalid = set(args.workloads) - {"full", "chunked"}
    if invalid:
        raise ValueError(f"Unsupported workloads: {sorted(invalid)}")

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    causal = args.causal == "true"
    headdim = 256
    device = "cuda"
    peak_flops = get_peak_flops(0, dtype=dtype)
    scramble_pages = not args.no_scramble_pages
    workloads = build_workloads(args)
    if not workloads:
        raise ValueError("No workloads selected.")

    p = torch.cuda.get_device_properties(0)
    print(
        f"hd256 Prefill MFU: dense KV vs paged KV\n"
        f"  device={p.name}, cc={p.major}.{p.minor}, sm={p.multi_processor_count}\n"
        f"  dtype={dtype}, causal={causal}, page_size={args.page_size}\n"
        f"  gqa_configs={args.gqa_configs}\n"
        f"  pack_modes={args.pack_modes}, num_splits={args.num_splits}\n"
        f"  total_q_tokens={args.total_q_tokens}, total_kv_tokens={args.total_kv_tokens}\n"
        f"  workloads={args.workloads}, full_max={max(args.full_seqlens) if args.full_seqlens else '—'}, "
        f"chunked_max_k={args.max_seqlen_k}\n"
        f"  scramble_pages={scramble_pages}, warmup={args.warmup}, iters={args.iters}\n",
        flush=True,
    )

    rows = []
    for nheads_q, nheads_kv in args.gqa_configs:
        print(f"\n{'#' * 96}")
        print(f"# GQA {nheads_q}:{nheads_kv}")
        print(f"{'#' * 96}\n")
        header = (
            f"{'kind':>8} {'B':>3} {'SQ':>8} {'SK':>8} {'pack':>6} | "
            f"{'dense ms':>9} {'dense TF':>9} {'dense MFU':>10} | "
            f"{'paged ms':>9} {'paged TF':>9} {'paged MFU':>10} | "
            f"{'paged/dense MFU':>15} {'paged/dense TF':>14}"
        )
        print(header)
        print("-" * len(header))

        for workload in workloads:
            for pack_mode in args.pack_modes:
                pack_gqa = pack_mode_to_arg(pack_mode)
                batch_size = choose_batch_size(
                    workload.seqlen_q,
                    workload.seqlen_k,
                    args.total_q_tokens,
                    args.total_kv_tokens,
                    args.batch_size,
                )
                dense_perf = paged_perf = None
                error = None
                q = k = v = None
                k_paged = v_paged = page_table = seqused_k = None
                try:
                    q, k, v = make_qkv(
                        batch_size=batch_size,
                        seqlen_q=workload.seqlen_q,
                        seqlen_k=workload.seqlen_k,
                        nheads_q=nheads_q,
                        nheads_kv=nheads_kv,
                        headdim=headdim,
                        dtype=dtype,
                        device=device,
                    )
                    dense_ms = run_dense_prefill(
                        q,
                        k,
                        v,
                        causal=causal,
                        num_splits=args.num_splits,
                        pack_gqa=pack_gqa,
                        warmup=args.warmup,
                        iters=args.iters,
                    )
                    dense_perf = summarize_perf(
                        batch_size,
                        nheads_q,
                        nheads_kv,
                        workload.seqlen_q,
                        workload.seqlen_k,
                        headdim,
                        causal,
                        dense_ms,
                        peak_flops,
                    )

                    k_paged, v_paged, page_table, seqused_k, pages_per_seq = build_paged_kv(
                        k,
                        v,
                        page_size=args.page_size,
                        scramble_pages=scramble_pages,
                    )
                    del k, v
                    k = v = None
                    torch.cuda.empty_cache()

                    paged_ms = run_paged_prefill(
                        q,
                        k_paged,
                        v_paged,
                        page_table,
                        seqused_k,
                        seqlen_q=workload.seqlen_q,
                        pages_per_seq=pages_per_seq,
                        page_size=args.page_size,
                        causal=causal,
                        num_splits=args.num_splits,
                        pack_gqa=pack_gqa,
                        warmup=args.warmup,
                        iters=args.iters,
                    )
                    paged_perf = summarize_perf(
                        batch_size,
                        nheads_q,
                        nheads_kv,
                        workload.seqlen_q,
                        workload.seqlen_k,
                        headdim,
                        causal,
                        paged_ms,
                        peak_flops,
                    )
                except torch.OutOfMemoryError as exc:
                    error = f"OOM: {exc}"
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as exc:  # keep the sweep going
                    error = f"{type(exc).__name__}: {exc}"
                finally:
                    del q, k, v, k_paged, v_paged, page_table, seqused_k
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                row = {
                    "kind": workload.kind,
                    "nheads_q": nheads_q,
                    "nheads_kv": nheads_kv,
                    "batch_size": batch_size,
                    "seqlen_q": workload.seqlen_q,
                    "seqlen_k": workload.seqlen_k,
                    "pack_mode": pack_mode,
                    "num_splits": args.num_splits,
                    "page_size": args.page_size,
                    "dense_ms": None if dense_perf is None else dense_perf["time_ms"],
                    "dense_tflops": None if dense_perf is None else dense_perf["tflops"],
                    "dense_mfu": None if dense_perf is None else dense_perf["mfu"],
                    "dense_tbs": None if dense_perf is None else dense_perf["tbs"],
                    "paged_ms": None if paged_perf is None else paged_perf["time_ms"],
                    "paged_tflops": None if paged_perf is None else paged_perf["tflops"],
                    "paged_mfu": None if paged_perf is None else paged_perf["mfu"],
                    "paged_tbs": None if paged_perf is None else paged_perf["tbs"],
                    "paged_over_dense_mfu": None
                    if dense_perf is None or paged_perf is None or dense_perf["mfu"] in (None, 0)
                    else paged_perf["mfu"] / dense_perf["mfu"],
                    "paged_over_dense_tflops": None
                    if dense_perf is None or paged_perf is None or dense_perf["tflops"] == 0
                    else paged_perf["tflops"] / dense_perf["tflops"],
                    "error": error,
                }
                rows.append(row)

                if error is None:
                    print(
                        f"{workload.kind:>8} {batch_size:>3} {workload.seqlen_q:>8} {workload.seqlen_k:>8} {pack_mode:>6} | "
                        f"{fmt_metric(row['dense_ms'], 2):>9} {fmt_metric(row['dense_tflops'], 0):>9} {fmt_metric(row['dense_mfu'], 1):>10} | "
                        f"{fmt_metric(row['paged_ms'], 2):>9} {fmt_metric(row['paged_tflops'], 0):>9} {fmt_metric(row['paged_mfu'], 1):>10} | "
                        f"{fmt_metric(row['paged_over_dense_mfu'], 2):>15}x {fmt_metric(row['paged_over_dense_tflops'], 2):>13}x"
                    )
                else:
                    print(
                        f"{workload.kind:>8} {batch_size:>3} {workload.seqlen_q:>8} {workload.seqlen_k:>8} {pack_mode:>6} | "
                        f"{'ERROR':>9} {'ERROR':>9} {'ERROR':>10} | "
                        f"{'ERROR':>9} {'ERROR':>9} {'ERROR':>10} | "
                        f"{error}"
                    )

    out_dir = REPO_ROOT / "benchmark_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"prefill_mfu_hd256_dense_vs_paged_{ts}.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()
