# SPDX-License-Identifier: MIT
"""16-bit operands for the non-router fp32 GEMMs of prefill rows on the GPU (Kyojin V1 Hy4 prefill set: HY4_PREFILL_IX + HY4_PF_FUSE
ix_scores_fused, Engram kv through the Q8 linear). Torch only (no Triton import at module load) so the policy and the reference maths run on CPU.

Why: GGUF matrices of non-`linear` blocks under 64 MB are bound as fp32 (gguf_common.SMALL_DENSE_BYTES), so the k-pool indexer query projection,
its [T*H, P] score einsum (+ two [T, H, P] fp32 temporaries) and the Engram kv projection ran as fp32 SGEMMs (~2-3 TFLOPS on gfx1151); V1 ran all
three with fp16 operands and fp32 accumulation.
Routers are never touched here (they stay fp32).

Also the torch kernel / device hooks of graph/kpool_block (top-n selection, capture and position probes, dense vs id-list allow)."""
import torch


def rows_ok(x, min_rows=17):
    return torch.is_tensor(x) and x.is_cuda and x.dim() >= 2 and x.shape[0] >= min_rows


def scores_f32(iq, pk, wt, start, kpool, tail, scale=None, rows=None):
    """fp32-grade fused scorer of the prefill rows (default on GPU; same maths and dtypes as the fp32 einsum, no [T * H, P] temporaries):
    kpool_triton.kpool_pf_scores_f32 in 'split' mode (fp16 hi/lo WMMA x3).
    None when not covered (CPU, T < 17, H * 4 or d not a multiple of 16 / power of two): the caller keeps its einsum."""
    mode = "split"
    if not rows_ok(iq) or not iq.is_cuda or iq.dim() != 3 or pk.shape[0] == 0:
        return None
    T, H, d = iq.shape
    if H & (H - 1) or d % 16 or d & (d - 1):
        return None
    try:
        from kyojin_core.backends.kpool_triton import kpool_pf_scores_f32
    except ImportError:
        return None
    if scale is not None:
        wt = wt * scale                                                  # relu(x * c) = c * relu(x)
    return kpool_pf_scores_f32(iq.float(), pk.float(), wt.float(), int(start), int(kpool), bool(tail), mode, 4, 64, 16, 4)


SORT_ELEMS = 1 << 25                                    # scores per block of the unique-key top-k (int64 images: 256 MB)


def top_order(sc, n_top: int):
    """the first min(n_top, P) columns of torch.sort(-sc, dim=1, stable=True).indices for k-pool scores sc [T, P] (descending score, ties by the
    lower group id; -inf = a group the row cannot see), without sorting all P columns when n_top is small against P: the top-k of the unique
    (score, id) images (graph/tokidx_select.topk_ids), a bounded block of rows at a time. No value is read back on any input."""
    T, P = int(sc.shape[0]), int(sc.shape[1])
    if n_top <= 0 or P == 0:
        return torch.zeros((T, 0), dtype=torch.long, device=sc.device)
    if 5 * n_top >= P:                                                 # the full sort wins below (2.25 vs 2.93 ms at P 2048, 4.0 vs 3.4 at P 3072; n_top 511, T 4096)
        return torch.sort(sc, dim=1, descending=True, stable=True).indices[:, :n_top]
    from kyojin_core.backends.tokidx_stream import topk_ids
    step = max(1, SORT_ELEMS // P)
    parts = [topk_ids(sc[a:a + step], n_top) for a in range(0, T, step)]
    return parts[0] if len(parts) == 1 else torch.cat(parts, 0)


def top_set(sc, n_top: int):
    """top_order's SET of ids per row, in no particular order (no sort): the k-pool prefill selection's consumers read it as a set
    (qsa_allow.PoolRows) under a positional `take` = the first min(visible, n_top) entries (torch_topk.cut_set). No host sync."""
    T, P = int(sc.shape[0]), int(sc.shape[1])
    if n_top <= 0 or P == 0 or 5 * n_top >= P or not sc.is_cuda:
        return top_order(sc, n_top)
    from kyojin_core.backends.torch_topk import cut_set
    try:
        return cut_set(sc, n_top)
    except ImportError:
        return top_order(sc, n_top)



STREAM_BLOCKS = 32                                      # blocks for each one kept from which the stream wins: at 16, 2048 rows 4.7 -> 5.3 ms (RTX 3090), 8192 rows 54 -> 71 (gfx1151)


def stream_set(iq, pk, wt, pos, k: int, tail: bool, n: int, scale=None):
    """the n best visible blocks of prompt rows by the streamed selection of the token indexer (a block = a key at its last row): (ids [T, n], valid [T, n]) in no
    order, equal scores -> the lower id; None = not a shape it takes. 2048 rows over 32K blocks, 32 heads x 128, n 512: 59.4 -> 28.9 ms (gfx1151), 22.2 -> 11.9 (RTX 3090)."""
    from kyojin_core.backends.tokidx_scores import token_scores_ok
    from kyojin_core.graph import tokidx, tokidx_plan as plan
    P = int(pk.shape[0])
    if not rows_ok(iq) or n <= 0 or P < STREAM_BLOCKS * n or not tokidx.streams(iq.shape[0], iq.shape[1], P, n) or plan.exact_only(P, plan.capacity(n, plan.SAMPLE), plan.SAMPLE):
        return None
    iq, pk, wt = iq.float(), pk.float(), wt.float()
    if not token_scores_ok(iq, pk):
        return None
    from kyojin_core.backends.tokidx_stream import topk_rows
    last = torch.arange(P, device=iq.device) * k + (k if tail else k - 1)                       # visible from its last row on, from the next one with a tail
    return topk_rows(iq, pk, wt if scale is None else wt * scale, pos.reshape(-1), last, n)     # relu(x * c) = c * relu(x)


def keeps_blocks(pos, n_tot: int, k: int) -> bool:
    """prompt rows the gathered kernels take from the block ids: 64 or more, on the GPU (the dense [T, N] bool is GBs of traffic per layer there)"""
    return pos.is_cuda and int(pos.shape[0]) >= 64


def topn(sc, n):
    """(top_v, top_p, valid_p) of the decode selection: one launch on the GPU (kpool_triton.kpool_topn for n <= 64 / full rows,
    portable_glue.try_portable_topn for P <= 8192, n <= 1024), the stable sort elsewhere;
    n = 0 (no block can be taken): the empty (R, 0) selection"""
    if n <= 0:
        R = sc.shape[0]
        return None, torch.zeros(R, 0, dtype=torch.long, device=sc.device), torch.zeros(R, 0, dtype=torch.bool, device=sc.device)
    if sc.is_cuda:
        if sc.dim() == 2 and 64 < n < sc.shape[1] <= 8192 and n <= 1024:
            from kyojin_core.backends import caps as _caps
            if 0 < sc.shape[0] <= (64 if sc.shape[1] >= _caps.build().topn_select_rows else 16):
                from kyojin_core.ext import portable_glue as _pg
                hit = _pg.try_portable_topn(sc, n)
                if hit is not None:
                    return hit
        try:
            from kyojin_core.backends import kpool_triton
        except ImportError:
            from kyojin_core.backends.torch_topk import top_sorted
            top_v, top_p = top_sorted(sc, n)
            return top_v, top_p, torch.isfinite(top_v)
        return kpool_triton.kpool_topn(sc, n)
    from kyojin_core.backends.torch_topk import top_sorted
    top_v, top_p = top_sorted(sc, n)
    return top_v, top_p, torch.isfinite(top_v)


def fused_kernels(x):
    """the capture-safe Triton module of the decode scores when x is on a GPU and Triton is there, else None"""
    if not x.is_cuda:
        return None
    try:
        from kyojin_core.backends import kpool_triton
    except ImportError:
        return None
    return kpool_triton


def capturing(x):
    return x.is_cuda and torch.cuda.is_current_stream_capturing()


def has_positions(pos, rows):
    return torch.is_tensor(pos) and pos.is_cuda and pos.numel() >= rows
