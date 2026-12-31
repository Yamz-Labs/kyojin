# attn_rows: general multi-row attention op

Core op, driven by config values only (window, compress ratio, latent dim, rope dim, heads). No model name, no cache name inside the kernel.
Code: `kyojin_core/backends/triton_attn_rows.py` (`triton_attn_rows` is a thin alias of it). Callers: `backends/attn_kernels.py`.

## Signature

```
attn_rows(q [T, H, dv + dr], sets = [(K, lo[T], hi[T] [, max_len]), ...], scale, sinks [H] | None, head_dim_v = dv) -> out [T, H, dv]
```

- One KV head. Every set is its own key tensor `K [N_i, dv + dr]` with a `[lo, hi)` key range per row. Values are `K[:, :dv]` (K = V); the `dr`
  trailing columns only join the scores (MLA rope part).
- One softmax over the union of all sets, plus the sink column when `sinks` is given. Empty rows return the sink-only result (zeros).
- `max_len` = largest `hi - lo` of the set, sizes the key split. Omitted -> read from the ranges (one host sync); hot paths pass it.
- Constraints: `H % BH == 0`, `dv % BD == 0`, `dr in (0, 16, 32, 64, 128)`, `K.stride(1) == 1`. fp32 inputs run the fp16 path.
- Not covered: separate V tensor (true GQA with K != V). Use the generic attention path there.

## How the caller picks the sets (config only)

| attention | sets | config values |
|---|---|---|
| sliding window | `[(ring, lo, hi)]` | window |
| sliding window + pool | window set + `(pool, 0, n_visible_pool[t])` | window, compress ratio (pool rows = ctx // ratio) |
| absorbed MLA (K = V latent) | `[(latent_k, lo, hi)]`, `dv = kv_lora`, `dr = rope_dim` | kv_lora, rope_dim, heads |
| plain causal (shared K = V) | `[(K, lo, hi)]` | heads, head dim |

Implementation: each set is split over its keys (split-K, `seg_plan`), partials `(m, l, acc)` of all sets go to one `_merge_kernel` launch.
Score, online softmax, P.V, split merge, KV write, rope and softmax pooling live in `backends/triton_row_ops.py`; every attention row kernel
(`triton_attn_rows`, `triton_seg_prefill`, `triton_swa_prefill`, `triton_qsa_prefill`, `triton_dsa_gather`, `kpool_triton`) is built from them.

## Who uses it

- `attn_swa_pool` (window + gated pool, `_two_buffer`) and `attn_mla` fallback path (`attn_rows`) in `attn_kernels.py`: every model whose graph has these nodes
  (ERNIE-5.5, the DSV4-style compressed attention, MLA models with latent K = V). Selected by `select(...)` from shapes and device.
- `mla_rows_attention` (T >= 64 prefill rows) is `triton_seg_prefill` with 64-key tiles; CUDA keeps a direct launch up to latent 256 (5 % faster there, same bits).
  `mla_rows_split_attention` (2..16 long-ctx verify rows) reads each key tile once for all rows; `attn_rows` launches one program per row.

## Tests (CPU, numpy Triton shim, `tests/ernie55/test_seg_rows.py`)

fp64 torch reference, with and without sink, T in {1, 3, 8}: window 64 / hd 128 / 16 heads, window 64 + 12 pool rows, plain causal hd 128,
MLA kv_lora 512 + rope 64, `max_len` inferred.

## Status

- CPU: logic verified through the shim (masks, index math, partial layout, merge). The shim does not check compilation, layouts or `tl.dot` numerics.
- CUDA / ROCm: Triton runs there; DS4.1 HIP kernels still win where `select()` binds them.
- Metal / MLX: no kernel (see ticket).

## PORT ticket: Metal `attn_rows`

Owner: <owner>   Date: <date>   Status: open

Implement in MLX/Metal (custom kernel or `mx.fast.metal_kernel`) the same op, selected by the same config values:
1. Inputs: `q [T, H, dv + dr]` (fp16/bf16), a list of key sets `(K [N, dv + dr], lo[T], hi[T])`, `scale`, optional `sinks [H]`, `dv`.
2. Math per row t, head h: `s = scale * q . K[n]` over `n in [lo[t], hi[t])` of every set, softmax over all sets + the sink logit, `out = p @ K[:, :dv]`.
   fp32 accumulators (m, l, acc); empty range -> only the sink (output 0, no NaN).
3. Multi-row tiling (long prefill): a threadgroup handles TT rows x BH heads and loads each key tile once for all rows, masking per row with its own `[lo, hi)`.
4. Split-K over keys for T = 1 / long context (chunks of >= 256 keys), partials merged with a log-sum-exp pass including the sink.
5. Parity: `tests/ernie55/test_seg_rows.py` configs (window 64 hd 128, window + pool, plain causal, MLA 512 + 64) against the fp64 reference, tolerance 2e-3 fp16.
6. Wire into the Metal backend where `attn_swa_pool` / `attn_mla` run today (`mlx_swa_pool.py`, `mlx_mla.py`), behind a kill switch.

## Prefill path (T >= 64, one key set)

Long prefill rows (sliding-window or causal MLA latent, one key set) go to `backends/triton_seg_prefill.py`: a program owns TT rows x BH heads,
loops once over the union of its rows' ranges, keeps the online softmax per tile row with the sink as starting point and writes the output
directly (no split-K partials, no merge; fp32 q cast in the kernel, output in q's dtype). Optional per-row key mask (`seg_prefill(..., mask=)`,
for a sparse indexer's allow mask). gfx1151, latent 512 + rope 64, 64 heads, T 2048: window 512 36.3 -> 12.4 ms, causal 78.7 -> 27.3 ms.
Tiles are fixed: TT 8, BH 8, BN 32, BD 128, 8 warps, 64-row threshold.
Tests: `tests/core/test_seg_prefill.py` (numpy shim + GPU).

## What stays Triton-only (CUDA + ROCm), and what was kept as two kernels

- `triton_row_ops` and the kernels built on it: no Metal twin yet (PORT ticket above).
- `kpool_triton`: sparse and full MLA decode are `_mla_dec_kernel` (constexpr MODE). The windowed decode, the k-pool / QSA staging writes and
  the MLA store writes keep their own kernels: one shared body cost 8 %, 10-13 % and 3 % on a 3090.
- `triton_gqa`: one split kernel and one combine for decode and verify / prefill (`BASE2` keeps each caller's bits).
- Row kernels stay apart: `attn_rows` split-K (`_seg_kernel`), many-row prefill (`_seg_pf_kernel`), causal MLA rows (`_causal_rows_kernel`) and
  `_mha_rows_kernel`. One shared body was 5-10 % slower on a 3090 (split-K and causal rows).
- `ext/attn_fn` paged split / combine: partials are normalised per split, a different contract from `merge_splits`.
- `triton_dsa_gather` sink join: written out; `sink_join` lets the compiler fuse an FMA and changes the output bits.
- `ext/attn_fn/qdec*.{cu,cuh,hip}`, `qc_unpack`, `qwrite_triton`: packed-KV decode / write on device instructions, untouched.


## What stays per backend, and why

The plan (which call a kernel covers, split counts, key chunks, tile ladder, mask shape) is `kv/dense_plan.py`; the bias + sink block is `graph/bias_sink.py`;
the staged window is `kv/paged.window_prefill`; the length / block / token routes are `kv/len_attn.py`. What remains in a backend launches a kernel:

- Metal: `attn_relbias_sink_vec.attend`, `sdpa_dec.split_run` / `sdpa_decode`, `mla_dec_nax.attend`, `sdpa_len._two_pass`, `msattn._kern`, `rowinv.rowdot`,
  `fuse_attn` ring writers (`_write_rings`, `kv_proc`, `kv_apply`): threadgroup grids and templates of their own source.
- Triton: `attn_rows`, `seg_prefill`, `mla_mha_rows`, `mla_rows_split_attention` (one key tile read for all rows; `attn_rows` launches one program per row),
  `pool_compress`, `triton_paged` `_split` / `_combine` / `_prefill_launch` / `_prefill_combine`, `qwrite_triton`, `kvwin_triton`.
- CUDA only: the direct launch of `mla_rows_attention` up to latent 256 (speed, numbers in the code); `_fa2_attend`.
- ROCm only: `_ck_attend` (vendor library).
- `qdec.py`: compiler flags, the shared-memory attribute and occupancy query (CUDA), the kept partial buffers (HIP: captured graphs hold their pointers).
- `tensor_unit_trunc` and `metal_nax.nax_status`: probes of the Apple GPU, no counterpart on the other cards.
- `engine/kv_ring.write_window_kv` reads sorted window rows, the MLX ring reads ring order + key positions: another read order can change the bits.
