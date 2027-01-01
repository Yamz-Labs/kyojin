"""Attention-kernel mixin for the compressed / latent attention ops (HCA pool + window, MLA latent). Mix it BEFORE TorchRef: `class B(AttnKernels, TorchRef)`.
Overrides `attn_swa_pool` and `attn_mla` (same signatures and the same results as the torch reference); the kernel is chosen by op + shapes + device, never by model name:
  select("pool_compress", ratio=..)  /  select("swa_pool_decode"|"mla_decode", heads=.., dim=.., n_pool=..)  ->  "ds41_hip" | "triton" | "torch"
DS4.1 kernels (the exllamav3 dsv41_hip.hip kernels, HIP, gfx1151) and why they bind only when the shapes allow it:
  ds41_compress    ratio <= 8, fp32 state kst/sst [ratio, 512]              -> not for ratio 128
  ds41_attn_dec    64 heads x 512, nc <= 1024 pool rows, ring [128, 512], output FUSED with inverse rope + fp8 fake-quant -> binds only when nothing sits between
                   the attention and the inverse rope (a VHA post-mix does), and never past 1024 pool rows (= 128K context at ratio 128)
Everything else runs the Triton kernels of triton_attn_rows.py (CUDA and ROCm)."""
from __future__ import annotations

import functools
import math
from types import SimpleNamespace

import torch

from kyojin_core.graph import swa_ring as SR
from kyojin_core.graph.tree_rows import TreeRows
from kyojin_core.engine.kv_ring import alloc_static_kv, ring_put, ring_step_rows, write_window_kv
from kyojin_core.graph.gqa_block import attn_gqa_static, push_rows
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.swa_block import swa_params
from kyojin_core.graph.qsa_allow import PoolRows
from kyojin_core.graph.mla_ops import round_up
from kyojin_core.graph.mla_forward import mla_graph, mla_sessions
from kyojin_core.graph.mla_state import StaticMlaKV
from kyojin_core.graph.weight_cache import derived
from . import caps
from . import mla_absorb as MA
from .torch_graph_ops import TorchOps
from .torch_mla_ops import MlaStoreOps
from .torch_static_store import RowsKern

from kyojin_core.attn_dispatch import forced_impl
from kyojin_core.graph.poshint import host_pos, host_pos0
from kyojin_core.kv import dense_plan as DP
from kyojin_core.kv import window_policy as WP

_O = get_ops("torch")


def _window_keys(be, state, k, v, pos, window):
    """the keys a sliding-window call reads: (K, V [N, n_kv, d], their positions, oldest first, the first query's and the first key's position as host
    ints when the rows are a prompt's: contiguous, else None) after its rows are stored. A session that starts at 0
    keeps a ring {kk, vv} (engine/kv_ring): decode / verify rows go through device positions in one fixed shape (capture-safe), prompt rows through
    the host position. A cache of {k, v, pos} rows (restored, or started past 0) keeps growing by concatenation: never inside a capture."""
    capturing, T = caps.capturing(), k.shape[0]
    if "kk" not in state:
        if capturing:
            raise RuntimeError("sliding-window attention: no ring store to capture")
        if "k" in state or host_pos0(be, pos) != 0:
            return (*push_rows(_O, state, k, v, pos, window), None)
        alloc_static_kv(state, torch, k.shape[1], k.shape[2], T, window, True, k.device, k.dtype)
    at = None
    if capturing or T <= 16:
        kk, vv, k_pos = ring_step_rows(state, torch, k, v, pos, window)
        if not capturing:
            state["n"] = host_pos0(be, pos) + T
    else:
        p0 = host_pos0(be, pos)
        kk, vv, lo = write_window_kv(state, torch, k, v, p0, window, True)
        k_pos, at = torch.arange(lo, lo + kk.shape[1], device=pos.device), (p0, lo)
    return kk.permute(1, 0, 2), vv.permute(1, 0, 2), k_pos, at


_CK_ATTN_PF_ALLOW_RATIO = 2.5    # CK fmha + mask bias while the key band <= this x the allowed keys per row (else the gathered top-k path)
_MLA_ROWS_MIN = 64               # MLA prefill rows from which the MHA / rows kernels run (fewer: the fused absorbed form)

try:
    from . import triton_attn_rows as triton_attn
except Exception:                                             # noqa: BLE001  (no triton: the torch reference stays in charge)
    triton_attn = None

try:
    from . import triton_gqa
except Exception:                                             # noqa: BLE001
    triton_gqa = None

try:
    from . import glue_triton as glue
except Exception:                                             # noqa: BLE001
    glue = None

_HIP = bool(getattr(torch.version, "hip", None))
_CK_ATTN_PF_MIN = 1024          # prefill rows from which the CK fmha un-absorbed MLA path is tried under a key mask (the gathered top-k path wins below); windowed
# rows: from _HEADS_WINDOW_MIN, causal rows: from _MLA_ROWS_MIN
#                                 (gfx1151, 64 heads, against the key-block launch: 64 rows over 8K keys 17.5 -> 11.1 ms, 512 rows 29.7 -> 21.9, over 1K 4.9 -> 2.9)
_CK_KV_BYTES = 3 << 30          # per-head keys and values of that path in flight: more keys go by groups of heads


def select(op, *, heads=64, dim=512, ratio=0, n_pool=0, post_between=True, device="cuda"):
    """kernel family for one op; env KYOJIN_ATTN_IMPL=torch|triton forces one. The decode-attention choice lives in kyojin_core/attn_dispatch.py (one table for all 3 backends)"""
    f = forced_impl()
    if f != "auto":
        return f
    if triton_attn is None or str(device).startswith("cpu"):
        return "torch"
    if _HIP and op == "pool_compress" and 0 < ratio <= 8 and dim == 512:
        return "ds41_hip"
    from kyojin_core.attn_dispatch import attn_impl
    return attn_impl(op, heads=heads, dim=dim, n_pool=n_pool, post_between=post_between, device=device, pool_dec_ext=_HIP)   # the dsv41 HIP ext


def _seg_pf():
    try:
        from . import triton_seg_prefill
    except Exception:                                         # noqa: BLE001  (no triton: the dense path)
        return None
    return triton_seg_prefill


_CK_LOGGED = set()


def pf_head_major(T):
    """many-row MLA prefill on HIP with the CK fmha library: the q of an attn_mla node (written by its rope_heads) and its output (read by its
    sigmoid_gate) stay head-major ([H, T, d] storage seen as a [T, H, d] view) on the graph edges torch_rocm.plan_graph marks (_hm_node).
    A CK tile of rows is then one contiguous run instead of an H * d-stride gather; on the gathered path q.transpose(0, 1) is contiguous.
    Strix gfx1151, hd 256, served 4096-row chunks: 64-head window layer fmha 10.7 -> 6.9 ms, 32-head dense-band 18.2 -> 16.0 ms per call; a separate
    transpose pass would cost 2.5-6.4 ms, so the layout is only kept where the producer / consumer read and write it in place."""
    if not _HIP or T < _CK_ATTN_PF_MIN:
        return False
    from . import ck_mla
    return ck_mla.available()


def _hm_node(be, block):
    """the node being run (node-aware executor: be._cur) is a `block` node marked by plan_graph, its output may change layout (not be._cur_plain: a debug
    hook / patch / capture reads it) and it runs for one session (not be._cur_multi: per-session outputs of a batch must stack)"""
    n = getattr(be, "_cur", None)
    return (n is not None and n.block == block and id(n) in getattr(be, "_hm_nodes", ()) and not getattr(be, "_cur_plain", False)
            and not getattr(be, "_cur_multi", False))


def _ck_note(msg):
    if msg not in _CK_LOGGED:
        _CK_LOGGED.add(msg)
        print(f"[kyojin] CK attention prefill: {msg}", flush=True)


def _ck_run(tag, launch):
    """launch(fmha) on the vendor library; None = library missing, declined (a None result) or failed: the caller keeps its path, the reason logged once"""
    try:
        from . import ck_mla
        if not ck_mla.available():
            _ck_note("libckmla.so not found (build: kyojin_core/ext/ck_fmha/build_mla.sh, EXL3_CKMLA_SO), using the fallback path")
            return None
        o = launch(ck_mla.fmha)
        _ck_note(f"{tag}: " + ("declined this shape, using the fallback path" if o is None else "engaged"))
        return o
    except Exception as e:      # noqa: BLE001
        _ck_note(f"{tag}: failed ({type(e).__name__}: {e}), using the fallback path")
        return None


_KV_W_CACHE = {}


def _ck_kv_head_major(kc, k_b, v_b, nope, P, heads=slice(None)):
    """K / V of the un-absorbed MLA prefill head-major (always) from the latent rows kc [N, R + P] (latent, rope key): two batched GEMMs,
    K = [lat | pe][H, N, R + P] @ Wk[H, R + P, 256] (Wk = k_b in cols 0..nope-1, an identity block copying the rope key into cols nope..255) and
    V = lat @ Wv[H, R, 256], into [H, N, 256] buffers seen as [N, H, 256] (row stride 256, head stride N * 256), so a CK key tile is one contiguous run.
    The identity rows replace the strided broadcast of the rope key into the slab (0.79 ms per hy4 window call, ~48 GB/s) and the zero W columns it
    overwrote: bitwise the former slab GEMM + copy (the rope cols sum exact zeros then pe * 1), hy4 window H 64 N 4607: 5.01 -> 4.41 ms.
    lat = the latent clamped to the fp16 range. W is built once per weight (graph/weight_cache.derived); `heads`: the K / V of these heads only."""
    H, R = k_b.shape[0], k_b.shape[1]

    def make():
        Wk = torch.zeros(H, R + P, 256, dtype=torch.float16, device=kc.device)
        Wk[:, :R, :nope] = k_b.half()
        if P > 0:
            Wk[:, R:, nope:] = torch.eye(P, dtype=torch.float16, device=kc.device)
        Wv = torch.zeros(H, R, 256, dtype=torch.float16, device=kc.device)
        Wv[:, :, :v_b.shape[1]] = v_b.half().transpose(1, 2)
        if sum(w.numel() for _, ws in _KV_W_CACHE.values() for w in ws) * 2 > 6 * 2**30:
            _KV_W_CACHE.clear()
        return Wk, Wv

    Ws = derived(_KV_W_CACHE, (k_b, v_b), P, make)
    Wk, Wv = (w[heads] for w in Ws)
    H, N = Wk.shape[0], kc.shape[0]
    le = torch.empty(N, R + P, dtype=torch.float16, device=kc.device)
    if kc.dtype == torch.float16:                   # fp16 store: the clamp in fp16 is bitwise the fp32 round trip (inf -> +-65504, nan kept)
        torch.clamp(kc[:, :R], -65504.0, 65504.0, out=le[:, :R])
    else:
        le[:, :R] = kc[:, :R].float().clamp(-65504.0, 65504.0)
    if P > 0:
        le[:, R:] = kc[:, R:R + P]
    K = torch.bmm(le.unsqueeze(0).expand(H, N, R + P), Wk)
    V = torch.bmm(le[:, :R].unsqueeze(0).expand(H, N, R), Wv)
    return K.permute(1, 0, 2), V.permute(1, 0, 2)


def _mla_ck_prefill(q, ck, k_b, v_b, allow, sinks, n, R, P, window, o_hm=False):
    """Many-row MLA prefill on the composable-kernel fmha (un-absorbed form: K / V decompressed from the latent by one GEMM, hd == vd == 256, fp16,
    sink + window + the allow mask as an fp16 bias inside). q is read in place (any row / head strides, e.g. head-major); o_hm: the output is a head-major
    [H, T, vd] buffer returned as a [T, H, vd] view (pf_head_major), else [T, H * vd]. None = not covered / library missing / declined: the caller keeps its path (the reason is logged once)."""
    T, H = q.shape[0], q.shape[1]
    if T < (_CK_ATTN_PF_MIN if allow is not None else _HEADS_WINDOW_MIN if window else _MLA_ROWS_MIN) or not q.is_cuda or not _HIP:
        return None
    if k_b is None or v_b is None or P < 0 or k_b.dim() != 3 or v_b.dim() != 3:
        return None
    nope = q.shape[-1] - P
    vd = v_b.shape[1]
    if nope + P != 256 or vd != 256 or tuple(k_b.shape) != (H, R, nope) or tuple(v_b.shape) != (H, vd, R) or ck.shape[1] != R + P:
        return None
    N = n + T
    klo = WP.first_key(n, T, window)
    Nk = N - klo
    step = _CK_KV_BYTES // (Nk * 512 * 2)
    if step < 1:
        return None

    def launch(fmha):
        bias = None
        if allow is not None:
            blocks = allow if isinstance(allow, PoolRows) else None       # the dense mask only when CK is actually chosen
            am = None if blocks is not None else (allow.to_dense_mask(N, q.device) if hasattr(allow, "to_dense_mask") else allow)
            # CK computes every key of the band (the mask is a bias), the gathered top-k path (list_kernel) only the allowed ones:
            # CK wins while the band is below ~2.5x the allowed keys per row (Strix gfx1151 MLA hd 256, H 32 / 64, 2048-row chunks, ~2046
            # allowed: CK 17 / 32 ms at band 2x, 27 / 51 ms at 3x vs gathered (rocm dsa_lat_gather_pf) 25 / 37 ms at any band).
            # Allowed keys = the selection's row width, from its shapes (a speed choice only, both paths are exact on any mask); a raw mask is counted.
            if Nk > _CK_ATTN_PF_ALLOW_RATIO * (blocks.row_width() if blocks is not None else int(am[-1, klo:N].sum())):
                return None
            if blocks is not None:
                am = blocks.to_dense_mask(N, q.device)
            full = torch.empty(T, round_up(Nk, 8), dtype=torch.float16, device=q.device)
            bias = _ck_bias(am[:, klo:N], full[:, :Nk])
        qq = q if (q.dtype == torch.float16 and q.stride(2) == 1 and q.stride(0) % 8 == 0 and q.stride(1) % 8 == 0) else q.half().contiguous()
        ob = torch.empty(H, T, vd, dtype=torch.float16, device=q.device).transpose(0, 1) if o_hm else None
        if ob is None:
            ob = torch.empty(T, H, vd, dtype=torch.float16, device=q.device)
        for a in range(0, H, step):
            hs = slice(a, min(H, a + step))
            kk, vv = _ck_kv_head_major(ck[klo:N], k_b, v_b, nope, P, hs)
            if fmha(qq[:, hs], kk, vv, 1.0 / math.sqrt(q.shape[-1]), None if sinks is None else sinks[hs], bias, int(window or 0), out=ob[:, hs]) is None:
                return None
        return ob
    o = _ck_run("MLA un-absorbed", launch)
    return None if o is None else (o if o_hm else o.reshape(T, -1)).to(q.dtype)


def _ck_bias(mask, out):
    """the mask as the fp16 bias CK adds to the scores (0 / -30000, exact in fp16), written into `out`"""
    zero, neg = (torch.full((), x, dtype=torch.float16, device=mask.device) for x in (0.0, -30000.0))
    return torch.where(mask, zero, neg, out=out)


CK_BIAS_ELEMS = 1 << 27                                # fp16 elements of the one reusable mask-bias block (256 MiB)


def ck_bias_rows(need: int, T: int, elems: int | None = None) -> int:
    """rows of the mask-bias block: a FIXED element budget (so the allocator serves every chunk from the same block, whatever the context) and
    rows * padded row stride < 2^31 (CK addresses the bias with 32-bit offsets); >= 1 row"""
    pad = round_up(need, 8)
    return int(max(1, min(int(T), min(int(elems or CK_BIAS_ELEMS), (1 << 31) - 1) // pad)))


def ck_masked_rows(q, k, v, m, scale, fmha, elems: int | None = None):
    """CK fmha over a dense allow mask [T, N] (True = visible; the mask alone decides, rows are independent so row blocks are exact) without
    materialising a [T, N] fp32 / fp16 bias: the fp16 bias (0 / -30000, exact in fp16) of one block of rows at a time in a fixed-size buffer.
    q [T, H, D]; returns [T, H, D] (None when fmha declines). The former single call built where(fp32) + half + padded copy = ~9 B per mask element
    per chunk with a new size every chunk (Nano 440K: 16 GB transient, cached by the allocator), and crossed 2^31 elements at T * N > 2^31."""
    T, N = int(q.shape[0]), int(m.shape[1])
    pad = round_up(N, 8)
    rb = ck_bias_rows(N, T, elems)
    buf = torch.empty(rb, pad, dtype=torch.float16, device=q.device)
    out = torch.empty(T, q.shape[1], v.shape[2], dtype=torch.float16, device=q.device)
    for r0 in range(0, T, rb):
        r1 = min(T, r0 + rb)
        b = _ck_bias(m[r0:r1], buf[:r1 - r0, :N])
        if fmha(q[r0:r1], k, v, scale, bias=b, causal=False, out=out[r0:r1]) is None:
            return None
    return out


def _gqa_ck_prefill(qh, K, V, need, n_head, n_kv, head_dim, mask=None, window=0):
    """Causal GQA prefill rows on the composable-kernel fmha (native GQA: nhead_k < nhead_q, strided KV straight from the static cache,
    no fp32 score tiles). qh [n_head, T, D] fp16, K / V [n_kv, cap, D], the last query on the last of the `need` keys, window > 0: each row sees its last
    `window` keys; None = not covered / library missing / declined (the caller keeps its path)."""
    T = qh.shape[1]
    if (not qh.is_cuda or not _HIP
            or head_dim not in (64, 128, 256) or qh.dtype != torch.float16 or K.dtype != torch.float16):    # size-ok: the built instances of the vendor library
        return None
    if T < _CK_ATTN_PF_MIN and (T < 64 or mask is None and T * int(need) < 1 << 22):
        return None                    # short causal chunks stay on the fallback unless the score matrix is big (T x keys >= 4M: a 512-row chunk over a cached 8K prefix)
    if mask is not None:               # dense allow mask (True = visible), shared by all heads: [T, need] or [1, T, need]; it alone decides visibility (no causal rule added)
        mask = mask[0] if (mask.dim() == 3 and mask.shape[0] == 1) else mask
        if tuple(mask.shape) != (T, need):
            _ck_note(f"GQA: allow mask {tuple(mask.shape)} not shared-head [T, need], using the tiled path")
            return None
    q, k, v, scale = qh.transpose(0, 1), K[:, :need].permute(1, 0, 2), V[:, :need].permute(1, 0, 2), 1.0 / math.sqrt(head_dim)
    o = _ck_run("GQA", lambda fmha: fmha(q, k, v, scale, causal=True, window=int(window)) if mask is None else ck_masked_rows(q, k, v, mask, scale, fmha))
    return None if o is None else o.transpose(0, 1)                      # [n_head, T, D]


def _staged_ck(qh, K, V, need, scale):
    """one call of the narrow-head vendor kernel (triton_paged._ck_attend) on a contiguous copy of the keys -> [H, T, D]; None = library, shape or memory
    missing. It runs the 128 x 64 tiles that the strided build does not have (gfx1151, head_dim 128, 8192 rows over 16K keys: 107 -> 55 ms)."""
    from kyojin_core.ext.attn_fn import triton_paged as TP
    from kyojin_core.kv.paged import stage_short
    n_kv, _, D = K.shape
    if TP._ckpf() is None or stage_short(2 * need * n_kv * D * 2, K.device):
        return None
    y = torch.empty(1, qh.shape[1], qh.shape[0], D, dtype=torch.float16, device=qh.device)
    ok = TP._ck_attend(qh.transpose(0, 1)[None], K[:, :need].transpose(0, 1)[None], V[:, :need].transpose(0, 1)[None], scale, y)
    return y[0].transpose(0, 1) if ok else None


def gqa_prompt(qh, K, V, need, window=0):
    """the prompt rows of a causal (window 0) or sliding-window attention, every head count, head size and 16-bit KV type: qh [H, T, D], K / V [n_kv, cap, D]
    (strided), the last query on the last of the `need` keys -> [H, T, D], or None: the caller keeps its path (fp32 keys, no Triton, short chunks, and the
    causal rows on CUDA outside dense_plan.key_tiles_pay: there the fused SDPA is the faster one).
    ROCm: the vendor kernel above head_dim 128 (causal and window), the staged one for causal rows of head_dim 128, else triton_gqa_prefill."""
    H, T, D = qh.shape
    if not qh.is_cuda or T <= 32 or not (window or (T >= 64 if _HIP else DP.key_tiles_pay(T, need, D))):
        return None
    scale = 1.0 / math.sqrt(D)
    if _HIP:
        o = _gqa_ck_prefill(qh, K, V, need, H, K.shape[0], D, window=window) if D > 128 else None
        if o is None and D == 128 and not window and qh.dtype == K.dtype == torch.float16 and DP.staged_copy_pays(T, H, K.shape[0]):
            o = _staged_ck(qh, K, V, need, scale)
        if o is not None:
            return o
    try:
        from . import triton_gqa_prefill as GP
    except Exception:                                         # noqa: BLE001  (no triton)
        return None
    q, k, v = qh.transpose(0, 1), K[:, :need].transpose(0, 1), V[:, :need].transpose(0, 1)
    return GP.prefill(q, k, v, scale, int(window)).transpose(0, 1) if GP.covers(q, k, v) else None


_HEADS_WINDOW_MIN = 256 if _HIP else 64                # window rows that pay the decompression, at window 512 and 2048 alike: gfx1151 128 rows x0.8 - 0.9, 256 x1.2; RTX 3090 40 x0.6, 64 x1.0, 128 x1.7
# The same floor for CK on windowed rows (_mla_ck_prefill). gfx1151, whole passes of 30 windowed layers, absorbed rows kernel -> CK: 128 rows +5 %, 256 rows -5 %, 512 rows -10 %
HEADS_BYTES = 1 << 30                                 # per-head keys and values in flight of latent prompt rows


def latent_heads_prompt(q, lat, kpe, k_b, v_b, window=0):
    """prompt rows of a latent attention as the plain attention it is once its keys and values are decompressed per head: q [T, H, nope + rope], lat [N, R],
    kpe [N, rope], the last query on the last key -> [T, H, vd]. The heads go in groups of HEADS_BYTES, each over all its keys: one softmax per row, no
    partial results to join. None = not covered (a value wider than a key; causal rows on ROCm, where
    the key-block launch of heads_prefill is even or faster: gfx1151, 512 rows over 8K keys 32.5 against 35.5 ms).
    RTX 3090, 64 heads of 256, 8192 rows over 8K keys: causal 127 -> 99 ms, window 2048 146 -> 25; products straight into the head order
    (the kernel alone): 2048 rows 19.4 -> 16.5, 8192 rows 36.3 -> 34.1, window 1024 14.2 -> 13.1 (gfx1151 71.9 -> 52.9)."""
    (T, H, D), N, nope, vd = q.shape, lat.shape[0], k_b.shape[2], v_b.shape[1]
    lo = WP.first_key(N - T, T, window)
    if vd > D or nope + kpe.shape[1] != D or not q.is_cuda or T < (_HEADS_WINDOW_MIN if window else _MLA_ROWS_MIN) or (_HIP and not window):
        return None
    from .torch_sdpa_prefill import masked_prefill_sdpa
    lat, n = lat[lo:].half(), N - lo
    step = max(1, min(H, HEADS_BYTES // (n * 2 * D * 2)))
    kb, vb = k_b.half(), v_b.half().transpose(1, 2)
    out = torch.empty(H, T, vd, dtype=torch.float16, device=q.device)
    K, V = (torch.empty(step, n, D, dtype=torch.float16, device=q.device) for _ in "kv")       # every group's, written in place: no copy into the head order
    K[..., nope:], V[..., vd:] = kpe[lo:], 0
    for a in range(0, H, step):
        b = min(H, a + step)
        k, v, x = K[:b - a], V[:b - a], lat[None].expand(b - a, -1, -1)
        torch.bmm(x, kb[a:b], out=k[..., :nope])
        torch.bmm(x, vb[a:b], out=v[..., :vd])
        qh = q[:, a:b].half().transpose(0, 1)
        y = gqa_prompt(qh, k, v, n, window)
        if y is None:
            if window:
                return None
            y = masked_prefill_sdpa(qh, k, v, n - T)
        out[a:b] = y[..., :vd]
    return out.transpose(0, 1)


def _in_place(kind, q8: bool, q, H, R, P, rope_mode) -> bool:
    """the static latent store serves this decode / verify call (graph/mla_state.decode_route) in place, capture-safe. q8 store: the full-context kind
    needs the gfx11 WMMA kernel that reads q8 there; what is not served runs on a transient fp16 copy of the rows (mla_q8.shadow)"""
    if not kind or not q.is_cuda or R % 64 or not caps.rope_width(P) or (P and rope_mode not in (None, "norm")):
        return False
    if not q8 or kind == "sparse":
        return True
    from kyojin_core.backends.kpool_triton import mla_full_q8_in_place
    return kind == "full" and mla_full_q8_in_place(H, R, P)


from kyojin_core.kv import mla_q8 as MQ  # noqa: E402

class _MlaKernels(MlaStoreOps):
    """the launches of graph/mla_forward over the static latent store graph/mla_state.StaticMlaKV (None = shape not covered). one_launch: the last key_rows ran
    as one launch; o_hm: the output of many prompt rows stays head-major"""
    one_launch = False

    def __init__(self, be, kva, rope_mode, R, P, rope_base, kb_t, vb_t, qlat, o_hm):
        super().__init__(kva, R, P, rope_base, kb_t, vb_t, qlat)
        self.be, self.rope_mode, self.o_hm = be, rope_mode, o_hm

    def q8_alloc(self, state, cap, window):
        """KYOJIN_MLA_KV=q8: int8 latent + fp16 group scales"""
        ok = self.kva.is_cuda and MQ.supported(self.R, self.P, window)
        if ok:
            MQ.alloc(state, cap, self.R, self.P, self.kva.device)
        return ok

    def serves(self, kind, q8, q):
        return _in_place(kind, q8, q, q.shape[1], self.R, self.P, self.rope_mode)

    def row_positions(self, pos, T):
        """one device position per row"""
        return torch.is_tensor(pos) and pos.is_cuda and pos.numel() == T

    def allow_mask(self, sel, S):
        if sel is None:
            return None
        return (sel.to_dense_mask(S, self.kva.device) if hasattr(sel, "to_dense_mask") else sel.to(self.kva.device))[..., :S]

    def key_rows(self, k, n, T, pos):
        """rope the key tail and copy the latent into rows [n, n + T): one launch + 4 tiny angle ops instead of ~26 (rope_heads, cat, copy)"""
        kva, R, P, mode = self.kva, self.R, self.P, self.rope_mode
        self.one_launch = (glue is not None and T < _MLA_ROWS_MIN and P > 0 and mode in (None, "norm") and P % 2 == 0 and kva.shape[1] == R + P
                      and glue.on("ATTN_PREP", kva))
        if self.one_launch:
            glue.mla_kv_prep(kva, pos, k[n:n + T], R, P, self.rope_base)
        else:
            k[n:n + T] = kva[:, :R] if P == 0 else torch.cat([kva[:, :R], self.be.rope_heads(kva[:, R:], pos, dims=P, base=self.rope_base, mode=mode or "norm")], -1)

    def prompt_kernel(self, kind, s, sel, sinks, window):
        y = _mla_ck_prefill(s.q, s.ck, s.k_b, s.v_b, sel, sinks, s.n, s.R, s.P, window, o_hm=self.o_hm)
        if y is None and sel is None and sinks is None and s.k_b is not None and s.v_b is not None and not caps.capturing():
            y = latent_heads_prompt(s.q, s.ck[:s.S, :s.R], s.ck[:s.S, s.R:s.R + s.P], s.k_b, s.v_b, int(window or 0))
            y = None if y is None else y.reshape(s.T, -1).to(s.q.dtype)
        return y

    # rows under a key mask: the listed keys only (triton_dsa_gather), else one flash pass over the causal range with the mask per row
    def select_ok(self, kind, s, sinks, window):
        K = _seg_pf() if kind == "mask" and s.v_b is not None and s.k_b is not None else None
        # every prompt row count (mla_rows asks past `short_rows` only): the indexer's short chunks are dense masks (kpool_pf.keeps_blocks), and the
        # dense route they fell to under 64 rows attends over all S keys in fp32 (28 s for a 40-token follow-up at 262K)
        return K is not None and K.device_ok(s.q, s.ck) and s.S == s.n + s.T

    # the projections run in the latent cache's dtype when fp16 / bf16, else fp16 (the rule of mla_absorb.absorb_weights)
    def rows_dtype(self, s): return s.ck.dtype if s.ck.dtype in (torch.float16, torch.bfloat16) else torch.float16
    def f16_absorb(self, k_b, v_b): return True
    def absorb16(self, x, w): return torch.einsum("hrk,htk->htr", w.to(x.dtype), x[0])[None]

    def list_kernel(self, s, sinks):
        if not s.q.is_cuda:
            return None
        from . import triton_dsa_gather as gather
        return gather.list_kernel(self, s, sinks, self.rows_dtype(s))

    def select_attend(self, s, q, sel, sinks):
        K, sel = _seg_pf(), sel.to(s.q.device)
        sel = sel if sel.stride(0) == 0 and sel.stride(1) == 1 else sel.contiguous()          # one shared mask row stays one row
        qq = self.join_q(q[0].transpose(0, 1), s.q_pe[0].transpose(0, 1).to(q.dtype))
        if not K.ok(qq, s.ck, s.R, s.P, mask=sel):
            return None
        hi = (s.n + 1 + torch.arange(s.T, device=s.q.device)).to(torch.int32)
        return K.seg_prefill(qq, s.ck, torch.zeros_like(hi), hi, s.scale, sinks, s.R, mask=sel).transpose(0, 1)[None]

    # K / V decompressed per head, 8192 latent rows at a time: (dk + dv) instead of (2 R + P) per key / head
    heads_block = 8192
    def heads_ok(self, s): return s.T >= _MLA_ROWS_MIN and s.P > 0 and s.v_b is not None and triton_attn.mla_mha_ok(s.q.shape[-1], s.P, s.v_b.shape[1], s.R)
    def heads_dtype(self, s): return torch.float16
    def heads_query(self, s, dt): return s.q.to(dt).contiguous()
    def heads_weight(self, w, dt): return w.shape[0], w.to(dt).permute(1, 0, 2).reshape(w.shape[1], -1)          # one GEMM for all heads
    def heads_up(self, lat, w): return (lat @ w[1]).view(lat.shape[0], w[0], -1)                                 # [S, H, d]
    def heads_attend(self, q, k, kpe, v, n0, b0, sinks, scale): return triton_attn.mla_mha_rows(q, k, kpe.contiguous(), v, scale, n0, b0)

    def latent_rows(self, kind, s, sel, sinks, window, short):
        if kind == "mask":
            return None
        T, H, n, R, P, ck, dev = s.T, s.q.shape[1], s.n, s.R, s.P, s.ck, s.q.device
        q_nope, q_pe = s.q[..., :s.q.shape[-1] - P], s.q[..., s.q.shape[-1] - P:]
        qq = self.join_q(self.absorb_q(q_nope) if short else MA.einsum_abs("hrk,thk->thr", s.k_b, q_nope), q_pe)
        if kind == "full" and T >= _MLA_ROWS_MIN and P and caps.rope_width(P) and H % 8 == 0:
            o = triton_attn.mla_rows_attention(qq, ck, sinks, s.scale, n, da=R)                    # one KV read for BR rows x BH heads
        elif kind == "full" and 2 <= T <= 16 and n >= 4096 and P and caps.rope_width(P) and H % 16 == 0 and R % 128 == 0:
            o = triton_attn.mla_rows_split_attention(qq, ck, sinks, s.scale, n, da=R, S=16)
        else:
            if kind == "full" and self.one_launch:
                lo, hi, _, _ = glue.seg_bounds(T, n, 0, 1 << 30, 0, 0, dev)                        # lo = 0, hi = n + 1 + t in one launch
            else:
                hi = n + 1 + torch.arange(T, device=dev, dtype=torch.int32)
                lo = (hi - int(window)).clamp_min(0) if window else torch.zeros_like(hi)
            o = triton_attn.attn_rows(qq, [(ck, lo, hi, min(n + T, int(window)) if window else n + T)], s.scale, sinks, R)
        return o.reshape(T, H, -1)

    def absorb(self, o_lat, v_b=None):
        """the kernels' [T, H, R] (verify rows: the decode's bmm, one weight read for all rows; more: the einsum) | the dense route's [1, H, T, R]"""
        if o_lat.ndim == 4:
            return TorchOps.absorb(self, o_lat, v_b)
        if v_b is None or o_lat.shape[0] <= self.short_rows:               # v_b None: the step rows of several sessions (mla_sessions), any count
            return super().absorb(o_lat)
        return MA.einsum_abs("hdr,thr->thd", v_b, o_lat).permute(1, 0, 2)[None]


class _SwaRingKit(SR.RingStore):
    """the kernels of graph.swa_ring (one per backend instance: it caches the compressor constants of each layer)"""
    def __init__(self):
        super().__init__("torch")
        self.consts = {}

    def capturing(self, q):
        return self.o.capturing(q)

    def device_ok(self, q, c, pos, T):
        """the in-kernel step: T = 1, or 2..8 verify rows with their device positions"""
        hd, ratio, rd = c.head_dim, c.ratio, c.rope_dim
        if not (q.is_cuda and caps.tile_width(hd) and hd % 64 == 0 and c.n_head % 16 == 0 and (ratio == 0 or (ratio <= 256 and (ratio & (ratio - 1)) == 0))
                and rd >= 2 and rd < hd and ((rd // 2) & (rd // 2 - 1)) == 0):
            return False
        return T == 1 or (2 <= T <= SR.DEVICE_ROWS and (ratio == 0 or ratio >= 16) and torch.is_tensor(pos) and pos.is_cuda and pos.numel() == T)

    def step_positions(self, q, state, pos, T):
        if torch.is_tensor(pos) and pos.is_cuda:
            return pos.reshape(-1)[:T]
        return torch.tensor([int(state["n"])], dtype=torch.long, device=q.device)

    def device_append(self, state, c, kv, pos):
        T, hd = int(kv.shape[0]), int(c.head_dim)
        if not (kv.is_cuda and caps.tile_width(hd) and hd % 64 == 0 and (T == 1 or 2 <= T <= SR.DEVICE_ROWS)
                and torch.is_tensor(pos) and pos.is_cuda and pos.numel() == T):
            return False
        from kyojin_core.backends.kpool_triton import swa_pool_update
        p = pos.reshape(-1)[:T]
        swa_pool_update(kv, None, None, None, None, state["ring_buf"], None, None, None, state["pool"], p, int(c.window), 0, 0, 0.0)
        if not self.capturing(kv):
            state["n"] = int(host_pos(p, -1)) + 1
            state["_rec"] = None
        return True

    def project(self, x, c):
        from .wdtype_mm import mm_f32                  # stored bf16 compressor weights read in place (gfx11: bf16 WMMA, exact split of x)
        return mm_f32(x, c.ckv), mm_f32(x, c.cgate)

    def pool_compress(self, kvc, sc, starts, c):
        return triton_attn.pool_compress(kvc, sc, c.cnorm, *self.angles(starts, c.rope_dim, c.base, c.yarn, kvc), c.eps, c.rope_dim)

    def _compressor(self, c, x):
        """(kg [T, 2 hd] the rows' fp32 projections, cape, cnorm, freqs); without a pool, four None"""
        kg = cape = cnorm = freqs = None
        if c.ratio:
            from .wdtype_mm import mm_f32
            # BACKEND-ONLY: key of raw pointers; weight_cache.derived (4 weak references, versions, shapes) costs 1.04x the T = 1 step (Strix, 228 -> 237 us)
            key = (c.ckv.data_ptr(), c.cgate.data_ptr(), c.cape.data_ptr(), c.cnorm.data_ptr(), c.rope_dim, float(c.base),
                   tuple(sorted(c.yarn.items())) if c.yarn else None, str(x.device))
            ent = self.consts.get(key)
            if ent is None:
                if len(self.consts) > 128:
                    self.consts.clear()
                ent = self.consts[key] = (torch.cat([c.ckv, c.cgate], dim=0).contiguous(), c.cape.float().contiguous(), c.cnorm.float().contiguous(),
                                          self.freqs(c.rope_dim, c.base, c.yarn, x), (c.ckv, c.cgate, c.cape, c.cnorm))    # held: no other weight at these addresses
            ckv_cgate, cape, cnorm, freqs, _ = ent
            kg = mm_f32(x, ckv_cgate)
        return kg, cape, cnorm, freqs

    def sessions_step(self, states, c, q, kv, x, pos, sinks):
        from kyojin_core.backends.kpool_triton import swa_pool_decode, swa_pool_update
        from kyojin_core.backends.torch_static_store import session_table
        names = ("ring_buf", "pool", "kvc_buf", "sc_buf", "ent_buf")
        (ring, pool, *staging), tab = session_table([[s[n if c.ratio else "ring_buf"] for s in states] for n in names], q.device)
        if tab is None:
            return None
        swa_pool_update(kv, *self._compressor(c, x), ring, *staging, pool, pos, c.window, c.ratio, c.rope_dim, c.eps, sess=tab)
        return swa_pool_decode(q, ring, pool, pos, c.window, c.ratio, c.head_dim ** -0.5, sinks, sess=tab)

    def device_step(self, state, c, q, kv, x, pos, rec, sinks):
        from kyojin_core.backends.kpool_triton import swa_pool_decode, swa_pool_update
        kg, cape, cnorm, freqs = self._compressor(c, x)
        rrec, krec, srec = rec
        swa_pool_update(kv, kg, cape, cnorm, freqs, state["ring_buf"], state.get("kvc_buf"), state.get("sc_buf"), state.get("ent_buf"), state["pool"],
                        pos, c.window, c.ratio, c.rope_dim, c.eps, rrec=rrec, krec=krec, srec=srec)
        return swa_pool_decode(q, state["ring_buf"], state["pool"], pos, c.window, c.ratio, c.head_dim ** -0.5, sinks)

    def seg_bounds(self, q, T, n, kbase, W, ratio, npool):
        if glue is None or not glue.on("ATTN_PREP", q):
            return None
        return glue.seg_bounds(T, n, kbase, W, ratio, npool, q.device)

    def attend(self, q, keys, pool, segs, scale, sinks, hd):
        return _two_buffer(q, keys, pool, segs, scale, sinks, hd)

    def prefill(self, q, keys, pool, p, kbase, W, ratio, scale, sinks):
        from . import triton_swa_prefill as tsp
        return tsp.swa_prefill(q, keys, pool, p, kbase, W, ratio, scale, sinks) if tsp.swa_prefill_ok(q) else None


class AttnKernels:
    _mla_absorb_f16 = True                                     # mla_absorb policy: fp16 absorb copies for fp32 activations

    def rope_heads(self, x, pos, *a, **kw):
        """the q rope of an attn_mla node marked by plan_graph writes head-major in many-row prefill (pf_head_major); everything else: unchanged"""
        hd = kw.get("head_dim")
        if (hd and not a and x.dim() == 2 and x.is_cuda and x.dtype == torch.float16 and x.shape[1] % hd == 0 and _hm_node(self, "rope_heads")
                and pf_head_major(x.shape[0]) and not torch.cuda.is_current_stream_capturing()):
            y = self.rope_launch(x.reshape(x.shape[0], -1, hd), pos, dims=kw["dims"], base=kw["base"], mode=kw.get("mode", "neox"), head_major=True)
            if y is not None:
                return y
        return super().rope_heads(x, pos, *a, **kw)

    @staticmethod
    def _swa_ring_ok(q, n_head, head_dim, ratio) -> bool:
        """the ring store and its kernels serve this shape"""
        return not (select("swa_pool_decode", heads=n_head, dim=head_dim, ratio=ratio, device=q.device.type) == "torch" or q.dtype == torch.float64
                    or (ratio and ratio & (ratio - 1)) or n_head % 16)

    def attn_swa_pool_batch(self, q, kv, x, pos, *, sinks, states, rows=1, **params):
        """graph/batch.run_batch hook: one decode row of each of N sessions in the launches of one (graph/swa_ring.attn_sessions); None = the per-session loop"""
        c = swa_params(**dict(params, window=int(params["window"]), ratio=int(params["ratio"] or 0)))
        if not self._swa_ring_ok(q, c.n_head, c.head_dim, c.ratio) or any("kv" in s for s in states):
            return None
        return SR.attn_sessions(self.__dict__.setdefault("_swa_ring_kit", _SwaRingKit()), states, c, q, kv, x, pos, sinks, rows)

    def _swa_ring_kv_ok(self, kv, head_dim, state) -> bool:
        """the circular ring store serves swa_kv_append for this tensor / state"""
        return ("kv" not in state and kv.dtype != torch.float64 and caps.tile_width(head_dim)
                and select("swa_pool_decode", heads=16, dim=head_dim, ratio=0, device=kv.device.type) != "torch")

    def swa_kv_append(self, kv, pos, *, window, head_dim, state):
        """context rows into the capture-safe circular ring store when the backend supports swa_ring; else the torch-format reference store"""
        if not self._swa_ring_kv_ok(kv, head_dim, state):
            return super().swa_kv_append(kv, pos, window=window, head_dim=head_dim, state=state)
        kit = self.__dict__.setdefault("_swa_ring_kit", _SwaRingKit())
        T = int(kv.shape[0])
        if "ring_buf" not in state and T > 0 and not kit.capturing(kv) and int(host_pos(pos, 0)) > 0 and T < int(window):
            # Empty ring starting past 0 with fewer than `window` rows would expose unmasked zero slots in swa_pool_decode: keep ref "kv"/"pos".
            return super().swa_kv_append(kv, pos, window=window, head_dim=head_dim, state=state)
        return SR.append(kit, state, SimpleNamespace(window=int(window), head_dim=int(head_dim), ratio=0), kv, pos)

    def attn_swa_pool(self, q, kv, x, pos, *, n_head, head_dim, rope_dim, window, ratio, eps, base, sinks, ckv=None, cgate=None, cape=None, cnorm=None,
                      yarn=None, state):
        kw = dict(n_head=n_head, head_dim=head_dim, rope_dim=rope_dim, window=window, ratio=ratio, eps=eps, base=base, ckv=ckv, cgate=cgate, cape=cape,
                  cnorm=cnorm, yarn=yarn)
        if not self._swa_ring_ok(q, n_head, head_dim, ratio) or "kv" in state:
            if "ring_buf" in state and "kv" not in state and not ratio and not int(state.get("_ratio") or 0):
                # ratio=0 ring-backed context read by a non-ring shape (e.g. n_head % 16 != 0 or float64)
                ref = SR.ring_as_ref(get_ops("torch"), state, int(window))
                out = super().attn_swa_pool(q, kv, x, pos, sinks=sinks, state=ref, **kw)
                SR.append(self.__dict__.setdefault("_swa_ring_kit", _SwaRingKit()), state,
                          SimpleNamespace(window=int(window), head_dim=int(head_dim), ratio=0), kv, pos)
                return out
            return super().attn_swa_pool(q, kv, x, pos, sinks=sinks, state=state, **kw)
        kit = self.__dict__.setdefault("_swa_ring_kit", _SwaRingKit())
        return SR.attn(kit, state, swa_params(**dict(kw, window=int(window), ratio=int(ratio or 0))), q, kv, x, pos, sinks)

    @staticmethod
    def _mla_static(q, allow, k) -> bool:
        """the static latent store and its kernels serve this attn_mla call"""
        return not (select("mla_decode", heads=k["n_head"], dim=k["kv_lora"], device=q.device.type) == "torch"
                    or (k.get("k_b") is None and k.get("kv_b") is None) or q.dtype == torch.float64 or k["n_head"] % 16 or k["kv_lora"] % 128
                    or (k["window"] and allow is not None))

    def _mla_table(self, q, kva, *, n_head, kv_lora, rope_dim, rope_base=1e4, rope_mode=None, k_b=None, v_b=None, kv_b=None, qlat=None, **_):
        """(the launch table of a call, k_b, v_b); q [T, H, nope + P]"""
        k_b, v_b, kb_t, vb_t = MA.absorb_weights(self.__dict__.setdefault("_kvb_cache", {}), q, n_head, kv_lora, q.shape[-1] - rope_dim, k_b, v_b, kv_b,
                                                 f16=self._mla_absorb_f16)
        hm = qlat is None and _hm_node(self, "attn_mla") and pf_head_major(q.shape[0])
        return _MlaKernels(self, kva, rope_mode, kv_lora, rope_dim, rope_base, kb_t, vb_t, qlat, hm), k_b, v_b

    def attn_mla(self, q, kva, pos, allow=None, *, state, qlat=None, **k):
        """graph/mla_forward.mla_graph on the static latent store. rope_mode None = q arrives already roped (older graphs); a mode = its tail is roped here
        (graphs of the generic drafter path). qlat: one session of mla_sessions, its absorbed query."""
        mode = k.get("rope_mode")
        if not self._mla_static(q, allow, k):
            if not mode:
                k.pop("rope_mode", None)
            return super().attn_mla(q, kva, pos, allow, state=state, **k)
        T, H, P, base = q.shape[0], k["n_head"], k["rope_dim"], k.get("rope_base", 1e4)
        q, kva = q.reshape(T, H, -1), kva[:, :k["kv_lora"] + P]      # a pack may store the projection wider (EXL3 pads to 128 columns)
        o, k_b, v_b = self._mla_table(q, kva, qlat=qlat, **k)
        if mode and P > 0:
            q = self.rope_heads(q, pos, dims=P, base=base, head_dim=q.shape[-1], mode=mode).reshape(T, H, -1)
        return mla_graph(o, q, kva, pos, allow, n_head=H, kv_lora=k["kv_lora"], rope_dim=P, window=k["window"], rope_base=base, masked=True, k_b=k_b, v_b=v_b,
                         sinks=k.get("sinks"), state=StaticMlaKV(state), rope_q=False, rope_k=False, state_only=self.state_only)

    def attn_mla_batch(self, q, kva, pos, allow=None, *, states, rows, **k):
        """graph/batch.run_batch hook (`<block>_batch`): graph/mla_forward.mla_sessions. None (run_batch falls back to the per-session loop) when the step
        is not a decode / verify of the static path (CPU / torch impl, fp64, odd shapes, > 16 rows, a rope mode that touches the nope dims)."""
        N, M, H = len(states), int(rows), k["n_head"]
        if N < 2 or not 1 <= M <= 16 or q.shape[0] != N * M or k.get("rope_mode") not in (None, "norm") or not self._mla_static(q, allow, k):
            return None
        q3, kva = q.reshape(N * M, H, -1), kva[:, :k["kv_lora"] + k["rope_dim"]]
        o = self._mla_table(q3, kva, **k)[0]
        return mla_sessions(o, self, functools.partial(self.attn_mla, **k), q3[..., :q3.shape[-1] - k["rope_dim"]], (q, kva, pos, allow), states, M)

    def static_kv_ok(self, n_head, n_kv, head_dim, window=0, sinks=None):
        """capability: attn_gqa below keeps this GQA layout's KV in the preallocated, position-indexed (capture-safe) fp16 store {kk, vv, n}
        (the split-K Triton path; the same conditions as its fallback test). Draft heads read it (mtp_gqa ensure) to preallocate their own KV."""
        return (triton_gqa is not None and torch.device(getattr(self, "dev", "cpu")).type == "cuda" and not window and sinks is None
                and caps.tile_width(head_dim) and n_head % n_kv == 0
                and forced_impl() != "torch")

    gqa_ops, gqa_static_kern = _O, RowsKern

    def attn_gqa(self, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, state):
        """graph/gqa_block.attn_gqa_static over the live-sized static fp16 KV [n_kv, cap, head_dim] (ROCm & CUDA, 0-based contiguous positions).
        Sliding-window layers keep a ring store: <= 32 rows on the split-K kernel, prompt rows on gqa_prompt,
        else (fp32 keys, tree rows) the grouped bmm launch over the keys of _window_keys.
        Else the growing store (cached_store): the fp32 reference for CPU, float64, sinks, a fresh
        state past position 0 and KYOJIN_ATTN_IMPL=torch."""
        from kyojin_core.kv import tq_static as _TQ
        dims = dict(n_head=n_head, n_kv=n_kv, head_dim=head_dim, state=state)
        fused = state is not None and q.is_cuda and sinks is None and caps.tile_width(head_dim) and n_head % n_kv == 0 and forced_impl() != "torch"
        if (fused and not window and triton_gqa is not None and q.dtype != torch.float64 and "k" not in state
                and ("kk" in state or _TQ.is_tq(state) or caps.capturing() or host_pos0(self, pos) == 0)):          # a fresh state: the pass's host copy, no wait for the card per layer and session
            return attn_gqa_static(self, q, k_new, v_new, pos, allow, **dims)
        if fused and window and (allow is None or isinstance(allow, TreeRows)):
            T = q.shape[0]
            if T <= 32 and triton_gqa is not None and q.dtype != torch.float64 and "kk" in state and state["kk"].dtype == torch.float16:
                return _window_split(self, q, k_new, v_new, pos, window, tree=allow, **dims)
            K, V, k_pos, at = _window_keys(self, state, k_new.reshape(T, n_kv, head_dim), v_new.reshape(T, n_kv, head_dim), pos, window)
            if at is not None and allow is None:
                qh = q.reshape(T, n_head, head_dim).transpose(0, 1).to(K.dtype)          # a wide stream reads 16-bit keys as the full layers do
                o = gqa_prompt(qh, K.transpose(0, 1), V.transpose(0, 1), K.shape[0], window)
                if o is not None:
                    return o.transpose(0, 1).reshape(T, -1).to(q.dtype)
            return window_bmm(q.reshape(T, n_head, head_dim), K, V, pos, k_pos, window, 1.0 / math.sqrt(head_dim), at if allow is None else None, allow)
        return super().attn_gqa(q, k_new, v_new, pos, allow, window=window, sinks=sinks, **dims)


def _window_split(be, q, k_new, v_new, pos, window, *, n_head, n_kv, head_dim, state, tree=None):
    """decode / verify rows of a window layer on its fp16 ring: the split-K kernel of the full layers reads the ring in place (one launch; a verify row has
    the bits of the one-row step). fp32 rows (a batch round) read it as the full layers do, fp16 queries: the ring is not widened. Device positions
    only: capture-safe. Causal rows take the launch of N sessions with N = 1, which writes the ring itself; a draft tree writes it first."""
    if tree is None and hasattr(be, "gqa_static_kern"):
        from kyojin_core.backends.torch_static_store import sessions_row
        y = sessions_row(be, q, k_new, v_new, pos, n_head=n_head, n_kv=n_kv, head_dim=head_dim, window=window, states=[state], rows=q.shape[0], least=1)
        if y is not None:
            return y
    T, grp, p = q.shape[0], n_head // n_kv, pos.reshape(-1)
    ring_put(state, k_new.reshape(T, n_kv, head_dim), v_new.reshape(T, n_kv, head_dim), p)
    qg = q.half().reshape(T, n_kv, grp, head_dim).transpose(0, 1).reshape(n_kv, T * grp, head_dim)
    y = triton_gqa.attn_static_splitk(qg, state["kk"], state["vv"], p, grp, window=int(window), tree=None if tree is None else tree.words(depths=True))
    if not caps.capturing():
        state["n"] = host_pos0(be, pos) + T
    return y.reshape(n_kv, T, grp, head_dim).transpose(0, 1).reshape(T, -1).to(q.dtype)


def window_bmm(q, K, V, pos, k_pos, window, scale, at=None, tree=None):
    """the launch of the fp16 / bf16 window layers: one bmm per kv group over its td * T query rows (the K / V slab is read once
    per kv group, not once per head). quality_gate vs the fp32 reference: PASS kl_mean 6.1e-9, top1_flip 0.0 (ROCm iGPU, NVFP4 window pack, 1024 rows); layer
    661 -> 115 us (T = 1), 793 -> 128 us (T = 8), 8.16 -> 5.89 ms (T = 512) at a full 2048 window. Rows go in blocks of <= 64 MiB of scores, each over the
    keys it sees.
    at = (first query position, first key position) when the rows are contiguous; None: a key position < 0 does not exist yet."""
    (T, H, D), (N, n_kv, _) = q.shape, K.shape
    td, size = H // n_kv, max(q.element_size(), 2)
    k3, v3 = K.to(q.dtype).permute(1, 2, 0), V.to(q.dtype).permute(1, 0, 2)                  # [kv, D, N], [kv, N, D]: strided views (no copy)
    whole = H * T * N * size <= (64 << 20)
    step = T if whole else max(64, min(512, (64 << 20) // max(1, H * min(N, int(window) + 512) * size)))
    outs = []
    for i0 in range(0, T, step):
        see, k0, k1 = (WP.visible(pos[i0:i0 + step, None], k_pos[None, :], window) if tree is None else tree.visible(k_pos, window)[i0:i0 + step]), 0, N
        tb = see.shape[0]
        if at is not None:                                                  # contiguous rows: the columns are known without reading the mask back
            k0, k1 = max(0, at[0] + i0 - int(window) + 1 - at[1]), at[0] + i0 + tb - at[1]
        else:
            see = see & (k_pos >= 0)                                        # a ring younger than its window: keys that do not exist yet
            if not whole:
                nz = see.any(dim=0).nonzero(as_tuple=False)
                k0, k1 = (int(nz[0].item()), int(nz[-1].item()) + 1) if nz.numel() else (0, 1)
        sc = torch.bmm(q[i0:i0 + tb].permute(1, 0, 2).reshape(n_kv, td * tb, D).contiguous(), k3[:, :, k0:k1]).reshape(H, tb, k1 - k0) * scale
        p = torch.softmax(sc.masked_fill(~see[None, :, k0:k1], float("-inf")), -1)
        outs.append(torch.bmm(p.reshape(n_kv, td * tb, k1 - k0), v3[:, k0:k1]).reshape(H, tb, D).permute(1, 0, 2).reshape(tb, -1))
    return outs[0] if len(outs) == 1 else torch.cat(outs, 0)


def _two_buffer(q, keys, pool, segs, scale, sinks, hd):
    """window rows (keys) and pool rows are different tensors: one attn_rows call with two key sets (shared partials, one merge)"""
    if pool is None or len(segs) == 1:
        return triton_attn.attn_rows(q, [(keys,) + tuple(segs[0])], scale, sinks, hd)
    return triton_attn.attn_rows(q, [(K,) + tuple(sg) for K, sg in zip((keys, pool), segs)], scale, sinks, hd)


try:                                                                # spec package absent: no rewind, the driver replays
    from kyojin_core.spec.state_iface import register as _register
    _register(SR.RingPoolKind("torch"))
except Exception:                                                   # noqa: BLE001
    pass
