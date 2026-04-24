# SM100 CuTe: `head_dim=256` Paged KV Support

## Summary

This PR extends the dedicated SM100 CuTe forward path for `(head_dim, head_dim_v) = (256, 256)` so that it no longer only handles dense KV. The dedicated `hdim=256` path now supports paged KV, `pack_gqa`, and `split_kv`, instead of falling back to the generic SM100 kernel.

## Supported

The dedicated `hdim=256` SM100 forward path now supports:

- Dense KV and paged KV
- Paged KV with `page_size == 128`
- Decode, full prefill, and chunked prefill
- `pack_gqa`
- Dedicated `split_kv`
- `paged KV + split_kv`
- `pack_gqa + split_kv`
- `split_kv + cu_seqlens_q / cu_seqlens_k`
- MHA / GQA / MQA
- Causal and non-causal attention
- Batch size `> 1`
- `seqused_q`
- `seqused_k` with paged KV
- BF16 test coverage on the dedicated paged/split/GQA paths

## Remaining Gaps vs. Generic SM100 `hdim=128`

Compared with the broader generic SM100 `hdim=128` path, the dedicated `hdim=256` path is still more constrained:

- SM100 forward only
- Only `(head_dim, head_dim_v) = (256, 256)`
- Only `page_size == 128` is supported for paged KV
- No non-TMA paged KV path for `page_size != 128`
- No `score_mod`
- No `mask_mod`
- No aux tensors
- No block-sparse attention
- No local/windowed attention
- No `learnable_sink`
- No `q_subtile_factor`
- No descale / FP8-style path in this kernel
- `pack_gqa` with `cu_seqlens_q` is supported
- Dedicated `split_kv` supports varlen Q/K (`cu_seqlens_q` / `cu_seqlens_k`) on the `hdim=256` path

## Validation Coverage

Targeted tests were added for:

- paged KV with `page_size=128`
- `seqused_k`
- dedicated `split_kv`
- `split_kv + cu_seqlens_q / cu_seqlens_k`
- `pack_gqa`
- `pack_gqa + split_kv`
- dense and paged KV
- batch size `1` and batch size `> 1`
- causal and non-causal paths

## Performance

All numbers below were collected on GB200, BF16, `num_splits=0`, unless noted otherwise.

### Decode Bandwidth

Decode numbers below are from the paged-KV path with `seqlen_q = 1`, `pack_gqa = auto`, and `page_size = 128`.

| Workload | `hdim=256` bandwidth |
| --- | ---: |
| GQA 8:1, B=64, medium | 1951.4 GB/s |
| GQA 8:1, B=64, long | 4836.8 GB/s |
| GQA 8:1, B=64, very_long | 5490.3 GB/s |
| GQA 16:1, B=64, medium | 1939.0 GB/s |
| GQA 16:1, B=64, long | 4782.8 GB/s |
| GQA 16:1, B=64, very_long | 5389.5 GB/s |

### Prefill FLOPS

Prefill numbers below compare dense KV vs. paged KV on the dedicated `hdim=256` path.

#### Chunked Prefill

| Workload | Dense | Paged | Ratio |
| --- | ---: | ---: | ---: |
| GQA 8:1, 4K -> 64K | 1419.9 TFLOPS | 1309.9 TFLOPS | 0.92x |
| GQA 8:1, 8K -> 128K | 1395.7 TFLOPS | 1429.9 TFLOPS | 1.02x |
| GQA 8:1, 16K -> 1M | 1428.6 TFLOPS | 1454.7 TFLOPS | 1.02x |
| GQA 16:1, 4K -> 64K | 1400.7 TFLOPS | 1415.5 TFLOPS | 1.01x |
| GQA 16:1, 8K -> 128K | 1486.6 TFLOPS | 1446.6 TFLOPS | 0.97x |
| GQA 16:1, 16K -> 1M | 1382.1 TFLOPS | 1426.7 TFLOPS | 1.03x |

#### Full Prefill

| Workload | Dense | Paged | Ratio |
| --- | ---: | ---: | ---: |
| GQA 8:1, 64K | 1357.6 TFLOPS | 1367.7 TFLOPS | 1.01x |
| GQA 16:1, 64K | 1446.7 TFLOPS | 1363.3 TFLOPS | 0.94x |

In practice, paged-KV prefill is close to dense-KV prefill on the common large-shape workloads we tested, including chunked prefill up to `seqlen_k = 1M`.
