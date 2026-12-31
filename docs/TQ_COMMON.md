# TurboQuant KV: one shared format and op (kyojin-core, branch `core/tq-common`)

Reference (numpy, normative): `kyojin_core/kv/tq_format.py` (+ `kv/tq_codebooks.py`). Tests: `tests/tq/`. Mac Metal = `kyojin_mlx/tq.py` (tq6w / tq5w; design from exllamav3 `cache/tq.py`, `doc/kv_tq.md`).

## Layout (per KV head vector x, head_dim D in {64,128,256}, bits in 2..6)
- `y = R x`, `R = H diag(s) / sqrt(D)`: H = Sylvester Hadamard, `s = SIGNS[:D]` (1 -> +1, 0 -> -1; the 256-char prefix is shared by all D = `torch.rand(256, generator=manual_seed(20240611)) < 0.5 -> -1`).
- `n = ||y||`; `code = nearest Lloyd-Max centroid of y/n` (codebook(D,bits), ascending, ties: count of midpoints strictly below); `scale = fp16(n / ||centroid[code]||)`; dequant `= fp16(centroid[code] * f32(scale))` in the ROTATED domain. Cost = bits + 16/D bits/value.
- Words: `uint32 [B,H,cap,D/32*bits]`, scale `fp16 [B,H,cap]` (rows layout). Per 32-dim group `bits` words; code bits as power-of-two planes, high plane first (6 bit = 4-bit plane (4 words, code bits 2..5) + 2-bit plane (2 words, bits 0..1); 5 bit = 4+1; 4 bit = 4; 3 bit = 2+1; 2 bit = 2). Word i of a w-bit plane holds in-group values `[i*32/w, (i+1)*32/w)` at bit offset `j*w`. A backend may keep a private runtime layout (Mac tiles K words 32 keys wide) but the ops take/return rows layout.
- Sink + window: first `sink_n` positions and the last `NR = min(L, window+margin)` positions (margin 80, linear oldest-first, not circular) kept fp16 in the ROTATED domain; EVERY position is also written to the pool. Row i (position p_i = L-T+i) reads key j at fp16 iff `j < sink_n or j > p_i - window`, else from the pool. Attention runs in the rotated domain: q rotated in, `o = R^T sum p v` out.

## Ops (Backend methods, `kyojin_core/backend.py`)
- `kv_tq_write(y fp32 [N,D] rotated, *, bits) -> (words, scale)` (exists)
- `kv_tq_read(words, scale, *, bits, dim, dtype=None) -> [N,D]` rotated (exists; bit-exact fp16)
- **new** `attn_tq_decode(q, kpool, vpool, sink, ring, *, length, scale, window, sink_n, kbits, vbits) -> [B,Hq,T,D]` raw domain, dtype of q. `q [B,Hq,T,D]` raw, T = 1 (decode) or 2..8 (verify); `kpool/vpool = (words, scale)`; `sink = (sk, sv)` fp16 `[B,Hk,min(sink_n,L),D]`; `ring = (rk, rv)` fp16 `[B,Hk,NR,D]` (or None when window=0); `length` = tokens incl. the T query rows (positions = L-T..L-1). Causal per row. GQA: head h reads kv head h//rep.
- Softmax partial order (for comparing partials; final result is order-independent up to tolerance): `(o_un, m, l)` per partial, rotated domain, merged by log-sum-exp. Order: pool splits ascending over keys `[sink_n, T0)` with `T0 = max(sink_n, L-window-T+1)` (keys every row reads from the pool), then ONE last fp16 partial = sink keys U keys `[T0, L)` (per row: overlay if `j > p_i-window` else pool). Reference: `attn_tq_decode_ref(..., nsplit=k, return_partials=True)`.
- Mac limit: with `window = 0` only T = 1 is valid (verify kernel assumes window >= 1). The numpy reference handles both.

## Tolerances (tq_format.TOL_*)
write: codes equal except <=1e-4 fraction, and any mismatch is an adjacent code; dequant: bit-exact; attention: `max|o-o_ref|/max|o_ref| <= 4e-3`, row cosine `>= 0.99998`. Mac measured: rel 4.8e-4 .. 1.0e-3 (T 1..8, L up to 2700, D 64/128/256, B 1-2).

## Env flags (Mac engine)
`KYOJIN_TQ=kbits:vbits:sink:window` (e.g. `6:6:4:256` tq6w, `5:5:4:256` tq5w; unset/0/off = off), `KYOJIN_TQ_DECODE=0` (generic dequant path instead of the fused kernel), tuning: `KYOJIN_TQ_NSPLIT/VU/ROWS/NAX/MARGIN/PF`. Test flags: `KYOJIN_MLX_PATH=<dir holding kyojin_mlx/>`, `KYOJIN_TQ_PARITY=numpy,mlx,cuda,hip`. Default behavior unchanged: `attn_tq_decode` is a new abstract op (`BlockUnsupported` until implemented); the MLX one builds a cache shell over the given arrays and calls `TQKVCache._decode`; `TQKVCache.attend` is untouched.

## Codebook source
`kv/tq_codebooks.py`, copied verbatim from `kyojin_mlx/tq_codebooks.py`: Lloyd iteration (fp64) on the density `(1-t^2)^((D-3)/2)` of one coordinate of a uniform unit vector in R^D, stored fp32; keys `(D, bits)` for D 64/128/256 (512 present, but only 256 signs exist) x bits 4/5/6. Note: `KV_FORMATS` in backend.py still lists `tq3/tq4`; there is no 3-bit codebook and the engine ships 5/6 bit (`tq5`/`tq6` names to add when a backend wires the format string).

## Test commands
- numpy only: `pytest tests/tq -q` (reference self-test + format checks)
- MLX: `KYOJIN_MLX_PATH=~/kyojin-mlx $WORK/ernie55/venv/bin/python -m pytest tests/tq -q` (the venv with torch + mlx + mlx_lm; do NOT set PYTHONPATH)
- new backend: one line in `tests/tq/backends.py`: `register("cuda", lambda: Adapter(get_backend("cuda"), to_dev=..., to_np=...))`, then `KYOJIN_TQ_PARITY=numpy,cuda pytest tests/tq -q`.

## Mac numbers (the owning lane/RESULT.md, 23/11, cell tqv6, pool-pass kernel, ms per decode attention call, best UN 2 x split)
| ctx | fp16 | TQ | ratio |
|---|---|---|---|
| 128K | 0.547 | 0.436 | x0.80 |
| 512K | 2.012 | 1.507 | x0.75 |
Loads-only floor x0.58 / x0.53 (38 % of the bytes). Caveat: those kernels skipped sink + window rows; the exact overlay was added as one extra split afterwards (tqv7, not measured in the notes I found). An earlier structure with the branch inside the load was x1.03-1.09 (slower than fp16): loop structure matters, not layout.

## To implement
- **the owning lane (CUDA)** and **lead_rocm (HIP)**: `kv_tq_write`, `kv_tq_read` (bit-exact), `attn_tq_decode` (T 1..8, pool + sink + ring, split-K, LSE merge, `R^T` on the output) in rows layout or a private runtime layout with a rows<->private converter; run `tests/tq` with your adapter until green at the stated tolerances; then pick the window mask/branch-free pool pass design that won on Mac (no branch inside the key load, all raw loads issued before decode).

## HIP / ROCm (branch `ship/tq-hip`)
`TorchTq` mixin (`backends/torch_tq.py`) on the rocm backend: `kv_tq_write` / `kv_tq_read` in torch (`kv/tq_torch.py`, bit-exact), `attn_tq_decode` through the native kernels CUDA and HIP share (`ext/csrc/kv/tq_attn.cu`, launched by `backends/torch_kv/tq_attn.py`: pool pass over split ranges + fp16 sink / ring pass with per-row pool / overlay select for T > 1, one merge + un-rotation), the shared score path off-GPU and without the ext (4 / 5 / 6 bits have their own instances, a pair with a 2 or 3 bit side one that reads the widths at run time) (window = 0 needs T = 1 for the kernel). GPU: `tests/backends/test_tq_ext.py`, `KYOJIN_TQ_PARITY=numpy,hip python -m pytest tests/tq -q`.

## MLX graph engine (branch `blk/mlx`)
`KYOJIN_TQ=kbits:vbits:sink:window` (`--kv-mode tq`) turns every eligible `kv` state of the V2 MLX graph into TurboQuant (`backends/mlx_tq_kv.py`); `attn_gqa` routes it. Eligibility on shapes only: plain GQA (`n_kv`, `head_dim` in {64, 128, 256}, both bit widths with a codebook), full attention (sliding-window layers are bounded and stay fp16), no sinks / bias-sink / MLA / DS4.1 caches. Two states, same bytes and codes as `ext/mlx/tq.TQKVCache` (layout 2, checkpoints layout 1):
- `FixedTqKV` (window > 0, `new_state_fixed`): pool preallocated to the state cap, fp16 sink (+ one junk row) + circular ring (position p in slot p % R, R = window + margin, the layout of the torch store), live rows `n`, furthest written position `hi`. Rows <= 8 are written on device at the position array and attended with `TQKVCache._decode(dyn=(info, bound))`: L / S / T0 come from an int32 array computed on device, the splits from the Stepper's live bucket, so the step stays inside `mx.compile`. Prompt pieces (> 8 rows) run the TQKVCache write + chunked prefill on the same buffers. Spec rewind only moves `n` (exact within the margin); a deeper one, or a prompt piece after a rewind, refills the lost ring rows from the pool (`tq_store.ring_fix`).
- `TqGqaKV` (window 0, growing graphs): wraps a TQKVCache; the graph steps eager.
`kv_bytes_per_token` / `lane_kv_bytes` / `plan_mlx_slots` count `n_kv * ((kb + vb) * D / 8 + 4)` per full-attention layer; `/health` reports `kv_format` (`tq k6v6 sink4 window256`), `kv_tq_states`, `kv_fp16_states`; only packs with no eligible state report `KYOJIN_TQ` as ignored.
Measured on M5 Ultra (6:6:4:256, one load, compiled decode, synthetic K / V fill; KL over 64 teacher-forced rows after an 8K text prompt, fp16 = reference):

| model | KL mean / p99 | top-1 | 64K decode fp16 -> tq | 128K decode fp16 -> tq | KV at cap 132K fp16 -> tq |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B (UD-Q4_K_XL GGUF) | 1.97e-3 / 1.28e-2 | 100 % | 109.2 -> 105.9 tok/s | 90.3 -> 91.5 | 2.52 -> 0.96 GiB |
| Qwen3.8-27B (Q4_K_M GGUF) | 1.62e-4 / 7.66e-4 | 100 % | 34.2 -> 34.8 | 29.6 -> 30.5 | 8.06 -> 3.08 GiB |
