"""Fused multi-slot decode attention on MLX (generic GQA / QSA block-sparse): one pair of split-K launch + merge kernels over up to
MS_SLOTS active batch sessions instead of one gather + SDPA chain per slot in mlx_batch_decode.

The sessions' fixed-shape KV caches are separate contiguous arrays (`state["k"]`, `state["v"]`, shape [1, Hk, cap, D]). Each slot is its own buffer input
(k0 .. k11, v0 .. v11) and the kernel picks the row's pointer in registers: no copy, no cache-layout change. One compiled variant covers all
group sizes up to MS_SLOTS: fewer sessions bind the first session's buffers to the unused slots and the grid covers only its rows.

Pass 1 is byte-for-byte the arithmetic of `sdpa_len._P1` / `sdpa_len._P1_BLK` (one-query-head slice per simdgroup, fp32 partials, same
head-pair / key-block split, same key order), pass 2 is `sdpa_len._P2`. With the same `nb` / `hpt` as the single-slot call (nb is chosen from
B = 1, so each slot keeps its exact block split), every slot is bit-identical to calling `sdpa_len` per slot.

Windowed rows of many sessions on a chip with matrix units take the split-K body of `sdpa_dec` instead (`_nax_takes`): same stores, not the
same accumulation order, so a row differs from the one-user call by fp32 rounding; alone or among 8 to 12 sessions it has the same bits.

Sessions whose first keys are the same (kv/shared_rows) take `sdpa_shared_sessions`: these keys are read once for all of them, their own keys after them
session by session, and one merge joins both parts under one softmax. It differs from the private read by fp32 rounding.

Buffer count (Metal limit 31): dense q + 12 k + 12 v + n + scale + 3 outputs = 30; block q + 12 k + 12 v + blk_ids + meta + scale + 3
outputs = 31. No `<input>_shape` / `<input>_strides` reference: CAP, D, BSEL and R are template constants.
"""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import mlx.core as mx

from kyojin_core.graph.ops import get_ops
from kyojin_core.kv import len_attn as LA

from . import sdpa_dec as SD
from . import sdpa_len as SL
from . import kernels as KN
from . import msl as MSL

ENABLE = True
NAX = True
MS_SLOTS = 12                                             # most active batch slots packed into one launch pair
_SESS_MAX = MS_SLOTS
MAX_CHUNKED_ROWS = 32                                     # most rows of a session sdpa_rows_sessions cuts into chunks (a compiled verify step's)


def _p1_len_source(S: int) -> str:
    src = SL._P1
    assert src.count("n[0]") == 2
    src = src.replace("n[0]", "n[b]")
    old_ptrs = (
        "    const long ks = k_strides[2], vs = v_strides[2];\n"
        "    const device T_* kp = k + b * k_strides[0] + kvh * k_strides[1] + long(lo + max(s0, 0)) * ks + sl * QPT;\n"
        "    const device T_* vp = v + b * v_strides[0] + kvh * v_strides[1] + long(lo + max(s0, 0)) * vs + sl * QPT;\n"
    )
    pick_k, pick_v = (MSL.pick(n, S, cond="b == {}") for n in "kv")
    new_ptrs = (
        "    constexpr long ks = D, vs = D;\n"
        f"    const device T_* kb = {pick_k};\n"
        f"    const device T_* vb = {pick_v};\n"
        "    const device T_* kp = kb + (long(kvh) * CAP + long(lo + max(s0, 0))) * D + sl * QPT;\n"
        "    const device T_* vp = vb + (long(kvh) * CAP + long(lo + max(s0, 0))) * D + sl * QPT;\n"
    )
    src = MSL.derive(src, (old_ptrs, new_ptrs))
    assert "_shape" not in src and "_strides" not in src
    return src


def _p1_blk_source(S: int) -> str:
    src = SL._P1_BLK
    old_meta = (
        "    const int S_MAX = k_shape[2];\n"
        "    const int cc_v = cc[b];\n"
        "    const int qe_v = min(qe[b], S_MAX);\n"
    )
    new_meta = (
        "    const int S_MAX = meta[b * 3];\n"
        "    const int cc_v = meta[b * 3 + 1];\n"
        "    const int qe_v = min(meta[b * 3 + 2], S_MAX);\n"
    )
    src = MSL.derive(src, (old_meta, new_meta))
    old_ptrs = (
        "    const long ks = k_strides[2], vs = v_strides[2];\n"
        "    const int kshare = KSHARE;\n"
        "    const long bko = kshare ? 0 : long(b) * k_strides[0];\n"
        "    const long bvo = kshare ? 0 : long(b) * v_strides[0];\n"
        "    const device T_* kbase = k + bko + kvh * k_strides[1] + sl * QPT;\n"
        "    const device T_* vbase = v + bvo + kvh * v_strides[1] + sl * QPT;\n"
    )
    pick_k, pick_v = (MSL.pick(n, S, cond="b == {}") for n in "kv")
    new_ptrs = (
        "    constexpr long ks = D, vs = D;\n"
        f"    const device T_* kb = {pick_k};\n"
        f"    const device T_* vb = {pick_v};\n"
        "    const device T_* kbase = kb + (long(kvh) * CAP) * D + sl * QPT;\n"
        "    const device T_* vbase = vb + (long(kvh) * CAP) * D + sl * QPT;\n"
    )
    src = MSL.derive(src, (old_ptrs, new_ptrs))
    assert src.count("blk_ids[b * BSEL + t / R]") == 1  # the per-row block lists are already batch-indexed in the base kernel
    assert "_shape" not in src and "_strides" not in src
    return src


def _kern(kind: str):
    slots = [f"k{i}" for i in range(_SESS_MAX)] + [f"v{i}" for i in range(_SESS_MAX)]
    if kind == "p2":
        return KN._kern(None, "kyojin_msattn_p2", "part sums maxs", "out", SL._P2, "")
    name, extra, source = {"p1_len": ("kyojin_msattn_p1", ["n", "scale"], _p1_len_source),
                           "p1_blk": ("kyojin_msattn_blk_p1", ["blk_ids", "meta", "scale"], _p1_blk_source)}[kind]
    k = KN._kern(kind, name, ["q"] + slots + extra, "part sums maxs", lambda: source(_SESS_MAX), "", ensure_row_contiguous=False)
    return k


_KIT = SimpleNamespace(o=get_ops("mlx"), contiguous=mx.contiguous, slots=_SESS_MAX,
                       two_pass=lambda kind, *a: SL._two_pass(_kern(kind), _kern("p2"), *a))
_R = LA.Routes(_KIT, SL)                            # the routes of kv/len_attn over these kernels, with the device table of sdpa_len


# the split-K matrix-unit body of sdpa_dec over separate stores: info[0] = window (0 = none), MT query rows per session (the last MT of its n[b] keys), so
# every session has its own key count and, with a window, its own first key; row t of a window starts t keys later. tail: info[0] = the first key of every session.
# tree: the rows are draft-tree rows, vis [B, MT, 3] = (keys before the pass n0, the row's first key, bit j = key n0 + j is the row or an ancestor)
def _nax_source(S: int, tail: bool = False, tree: bool = False) -> str:
    pick_k, pick_v = (MSL.pick(n, S, cond="b == {}") for n in ("ks", "vs"))     # the body has its own k0 / k1
    src = MSL.derive(
        SD._NAX_SRC,
        ("const int N = info[0], T = info[1], G = info[2], R = info[3], C = info[4], NS = info[5];",
         "constexpr int T = MT; const int G = info[2], R = info[3], NS = info[5];\n"
         f"    const int lo = {'info[0]' if tail else 'info[0] > 0 ? max(0, n[b] - info[0] - T + 1) : 0'};\n"
         "    const int N = n[b] - lo;\n"
         f"    const int first = {'0' if tail else 'T > 1 && info[0] > 0 ? N - T - info[0] + 1 : 0'}, last_first = T > 1 ? first + T - 1 : 0;      // row t sees keys c >= first + t\n"
         "    const int C = T > 1 ? (N + NS * BK - 1) / (NS * BK) * BK : max(BK, N / NS / BK * BK);"),      # rows: equal chunks, an empty split weighs nothing
        ("const device T_* K = k + b * k_strides[0] + hk * k_strides[1] + d_group * BDh;",
         f"const device T_* K = {pick_k} + (long(hk) * CAP + lo) * D + d_group * BDh;"),
        ("const device T_* V = v + b * v_strides[0] + hk * v_strides[1] + d_group * BDh;",
         f"const device T_* V = {pick_v} + (long(hk) * CAP + lo) * D + d_group * BDh;"),
        ("const int ks = k_strides[2], vs = v_strides[2];", "constexpr int ks = D, vs = D;"),
        ("if (kb + BK > vis0) {", "if (kb + BK > vis0 || WINT && kb < last_first) {"),
        ("(c > lim) ?", "(c > lim || WINT && c < first + r % T) ?"))
    if tree:                        # an earlier key from the row's first one on; a key of the pass by the row's bit
        src = MSL.derive(
            src,
            ("    const int lo = info[0] > 0 ? max(0, n[b] - info[0] - T + 1) : 0;\n",
             "    const device int* vr = vis + b * MT * 3;\n    const int n0 = vr[0];\n    const int lo = info[0] > 0 ? max(0, n0 - info[0] + 1) : 0;\n"),
            ("if (kb + BK > vis0 || WINT && kb < last_first) {", "if (kb + BK > n0 - lo || info[0] > 0 && kb < 32) {       // 32: a row's first key is at most its depth past lo"),
            ("const int lim = min(k1 - 1, vis0 + r % T);\n",
             "const int lim = k1 - 1;\n                    const int low = vr[(r % T) * 3 + 1] - lo;\n                    const uint word = uint(vr[(r % T) * 3 + 2]);\n"),
            ("(c > lim || WINT && c < first + r % T) ?", "(c > lim || (c < n0 - lo ? c < low : !((word >> uint(min(c - (n0 - lo), 31))) & 1u))) ?"))
    return src


def _nax_part(q, ks: list, vs: list, scale: float, lens, first: int, ns: int, tail: bool = False, vis=None):
    """the partials of `ns` key splits for [B <= MS_SLOTS, Hq, T, D] over separate stores -> (outputs, max + sum, info, rows per split). first: the window,
    or with `tail` the first key; vis: the rows of a draft tree"""
    B, Hq, T, D = q.shape
    Hk, cap = ks[0].shape[1], ks[0].shape[2]
    G = Hq // Hk
    WM, WN = SD.row_groups(G * T, D)
    info = mx.array([first, T, G, G * T, 0, ns], dtype=mx.int32)
    pad = _SESS_MAX - B
    inputs = [mx.contiguous(q)] + ks + [ks[0]] * pad + vs + [vs[0]] * pad
    slots = [f"ks{i}" for i in range(_SESS_MAX)] + [f"vs{i}" for i in range(_SESS_MAX)]
    tree = vis is not None
    part = KN._kern("naxr" if tree else "naxt" if tail else "naxs", "kyojin_msattn_nax_tree" if tree else "kyojin_msattn_nax_tail" if tail else "kyojin_msattn_nax",
                    ["q"] + slots + ["info", "scale", "n"] + (["vis"] if tree else []), "po pml",
                    lambda: _nax_source(_SESS_MAX, tail, tree), SD._nax_header, ensure_row_contiguous=False)
    extra = [info, mx.array([scale], dtype=mx.float32), lens.astype(mx.int32)] + ([vis] if tree else [])
    RP = WM * 16
    n = Hk * B * ns * RP
    po, pml = part(inputs=inputs + extra, template=[("D", D), ("BK", SD.NAX_BK), ("TQ", 1), ("CAP", cap), ("MT", T), ("WINT", T > 1 and first > 0 and not tail and not tree), ("WM", WM), ("WN", WN), ("T_", q.dtype)],
                   grid=(ns * WM * WN * 32, Hk, B), threadgroup=(WM * WN * 32, 1, 1), output_shapes=[(n, D), (n, 2)],
                   output_dtypes=[mx.float32, mx.float32])
    return po, pml, info, RP


def _nax_sessions(q, ks: list, vs: list, scale: float, lens, window: int):
    """[B <= MS_SLOTS, Hq, 1, D] through the split-K launch pair of sdpa_dec"""
    B, Hq, _, D = q.shape
    Hk = ks[0].shape[1]
    G = Hq // Hk
    # the split count of ONE session, so a row has the same bits alone and among others
    po, pml, info, RP = _nax_part(q, ks, vs, scale, lens, window, SD.nsplit(window, Hk, up=G > 16))
    out = SD._mrg_kernel()(inputs=[po, pml, info], template=[("D", D), ("RP", RP), ("T_", q.dtype)], grid=(D, G, B * Hk),
                           threadgroup=(min(D, 256), 1, 1), output_shapes=[(B * Hq, D)], output_dtypes=[q.dtype])[0]
    return out.reshape(B, Hq, 1, D)


def tree_chunks(T: int) -> list:
    """[(first row, end row)] of the launch chunks of a T-row draft tree: equal sizes, the last one ends at T"""
    n = -(-T // SD.MAX_T)
    t = -(-T // n)
    return [(e - t, e) for e in (min((i + 1) * t, T) for i in range(n))]


def tree_vis(words, depth, n0, window: int):
    """int32 [chunk rows, 3] = (keys before the pass, the row's first key, its word): the `vis` of the tree kernel. Built once per pass and window"""
    T = words.shape[0]
    row = mx.array([r for a, e in tree_chunks(T) for r in range(a, e)], dtype=mx.int32)
    d = depth[row].astype(mx.int32)
    low = mx.maximum(n0 + d - window + 1, 0) if window else mx.zeros_like(d)
    return mx.contiguous(mx.stack([mx.broadcast_to(n0, d.shape), low, words[row]], axis=1).astype(mx.int32))


def sdpa_rows_sessions(q, ks: list, vs: list, scale: float, lens, window: int, live: int, tree=None):
    """q [B, Hq, T, D], the T newest rows of each of B sessions over the first lens[b] <= live keys of (ks[b], vs[b]), causal, `window` keys back (0 = all):
    one launch pair for up to MS_SLOTS sessions -> [B * T, Hq * D] in the order of the rows. None = not taken (short keys, dtype, no matrix units).
    More rows than one threadgroup holds (SD.MAX_T, a deep verify): cut into equal chunks, each chunk one more session of the same store that ends
    where its rows end; a row reads the keys it read in one piece.
    tree = the `tree_vis` of one session whose T <= 32 rows are a draft tree (graph/tree_rows): in place of the causal order a row sees the pass's
    rows named by its word, and the window counts from its depth"""
    B, Hq, T, D = q.shape
    if tree is not None and (B != 1 or T > 32):
        return None
    if SD.MAX_T < T <= MAX_CHUNKED_ROWS and tree is None:
        n = -(-T // SD.MAX_T)
        t = -(-T // n)
        ends = [min((i + 1) * t, T) for i in range(n)]                  # the last chunk overlaps the one before when T is no multiple of t
        y = sdpa_rows_sessions(mx.concatenate([q[:, :, e - t:e] for e in ends]), ks * n, vs * n, scale,
                               mx.concatenate([lens - (T - e) for e in ends]), window, live)
        if y is None:
            return None
        y = y.reshape(n, B, t, -1)
        return mx.concatenate([y[i, :, i * t + t - e:] for i, e in enumerate(ends)], axis=1).reshape(B * T, -1)
    Hk, cap = ks[0].shape[1], ks[0].shape[2]
    parts = tree_chunks(T) if tree is not None else []
    chunk = parts[0][1] - parts[0][0] if parts else T
    keys = min(live, window + T - 1) if window else live
    if not (ENABLE and NAX) or Hq % Hk or D not in LA.HEAD_DIMS or q.dtype not in (mx.float16, mx.bfloat16) or not SD.takes(Hq, Hk, chunk, keys, D):   # size-ok: head widths the Metal attention kernels are built for
        return None
    if any(x.dtype != q.dtype or x.shape != (1, Hk, cap, D) for x in (*ks, *vs)):
        return None
    G, outs = Hq // Hk, []
    ns = SD.nsplit(keys, Hk, up=G * chunk > 16)                            # of ONE session: a row has the same bits alone and among others
    if tree is not None:
        n = len(parts)
        po, pml, info, RP = _nax_part(mx.concatenate([q[:, :, a:e] for a, e in parts]), ks * n, vs * n, scale, mx.concatenate([lens - (T - e) for _, e in parts]),
                                      window, ns, vis=tree)
        y = SD._mrg_rows_kernel()(inputs=[po, pml, info], template=[("D", D), ("HK", Hk), ("RP", RP), ("T_", q.dtype)], grid=(D, G * chunk, n * Hk),
                                  threadgroup=(min(D, 256), 1, 1), output_shapes=[(n * chunk, Hq * D)], output_dtypes=[q.dtype])[0]
        return y if n * chunk == T else mx.concatenate([y[i * chunk + chunk - (e - i * chunk):(i + 1) * chunk] for i, (_, e) in enumerate(parts)])
    for i in range(0, B, _SESS_MAX):
        j = min(B, i + _SESS_MAX)
        whole = B <= _SESS_MAX
        po, pml, info, RP = _nax_part(q if whole else q[i:j], ks[i:j], vs[i:j], scale, lens if whole else lens[i:j], window, ns)
        outs.append(SD._mrg_rows_kernel()(inputs=[po, pml, info], template=[("D", D), ("HK", Hk), ("RP", RP), ("T_", q.dtype)], grid=(D, G * T, (j - i) * Hk),
                                          threadgroup=(min(D, 256), 1, 1), output_shapes=[((j - i) * T, Hq * D)], output_dtypes=[q.dtype])[0])
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)


# ---- common first keys of many sessions, read once
# every row sees every key: no causal tail
_ALL_EDIT = ("const int vis0 = N - T;", "const int vis0 = N;")

# join of the two parts of a session's row under one softmax: a = the splits of the common keys (row g * T + b of kv head hk), t = those of its own keys
# (row g of group b * HK + hk); every split holds an unnormalised output, its maximum and its denominator
_JOIN = """    const uint d = thread_position_in_grid.x, g = thread_position_in_grid.y, bh = thread_position_in_grid.z;
    const int G = ti[3], T = ai[1], NA = ai[5], NT = ti[5];
    const int a0 = int(bh % HK) * NA, t0 = int(bh) * NT, ra = int(g) * T + int(bh / HK), rt = int(g);
    float M = -1e30f;
    for (int s = 0; s < NA; s++) M = max(M, am[((a0 + s) * RA + ra) * 2]);
    for (int s = 0; s < NT; s++) M = max(M, tm[((t0 + s) * RT + rt) * 2]);
    float acc = 0.0f, L = 0.0f;
    for (int s = 0; s < NA; s++) {
        const int p = (a0 + s) * RA + ra;
        const float w = fast::exp(am[p * 2] - M);
        acc += w * ao[p * D + d];
        L += w * am[p * 2 + 1];
    }
    for (int s = 0; s < NT; s++) {
        const int p = (t0 + s) * RT + rt;
        const float w = fast::exp(tm[p * 2] - M);
        acc += w * to[p * D + d];
        L += w * tm[p * 2 + 1];
    }
    out[(int(bh) * G + rt) * D + d] = (T_)(acc / L);
"""


def _common_part(q, k, v, scale: float, n: int):
    """the partials of the first `n` keys of ONE store for the rows of all sessions q [B, Hq, 1, D] -> (outputs, max + sum, info, rows per split)"""
    B, Hq, _, D = q.shape
    Hk = k.shape[1]
    G, R = Hq // Hk, Hq // Hk * B
    WM, WN = SD.row_groups(R, D)
    ns, C = SD.DP.tail_chunks(n, SD.nsplit(n, Hk, up=WM > 1), SD.NAX_BK)
    info = mx.array([n, B, G, R, C, ns], dtype=mx.int32)
    part = KN._kern("naxa", "kyojin_sdpa_nax_all", ["q", "k", "v", "info", "scale"], "po pml", lambda: MSL.derive(SD._NAX_SRC, _ALL_EDIT), SD._nax_header,
                    ensure_row_contiguous=False)
    RP = WM * 16
    rows = Hk * ns * RP
    po, pml = part(inputs=[mx.contiguous(q.transpose(2, 1, 0, 3)), k, v, info, mx.array([scale], dtype=mx.float32)],
                   template=[("D", D), ("BK", SD.NAX_BK), ("TQ", 1), ("WM", WM), ("WN", WN), ("T_", q.dtype)], grid=(ns * WM * WN * 32, Hk, 1),
                   threadgroup=(WM * WN * 32, 1, 1), output_shapes=[(rows, D), (rows, 2)], output_dtypes=[mx.float32, mx.float32])
    return po, pml, info, RP


def shared_ok() -> bool:
    return ENABLE and NAX and SD.nax_ok()


def sdpa_shared_sessions(q, ks: list, vs: list, scale: float, lens, n: int, live: int):
    """q [B, Hq, 1, D]: row b over the first lens[b] keys of (ks[b], vs[b]), n < lens[b] <= live, where the first `n` keys of all stores are equal: they
    are read once, from ks[0] / vs[0]. None = not taken (dtype, head dim, too many query heads per kv head for two rows of one launch)"""
    B, Hq, _, D = q.shape
    Hk = ks[0].shape[1]
    G = Hq // Hk
    per = min(_SESS_MAX, SD.MAX_ROWS // G)
    if not shared_ok() or Hq % Hk or per < 2 or D not in LA.HEAD_DIMS or q.dtype != ks[0].dtype or q.dtype not in (mx.float16, mx.bfloat16):   # size-ok: head widths the Metal attention kernels are built for; others read per store
        return None
    outs = []
    for i in range(0, B, per):
        qi, b = q[i:i + per], min(per, B - i)
        ao, am, ai, RA = _common_part(qi, ks[0], vs[0], scale, n)
        ns = SD.nsplit(live - n, Hk * b, up=G > 16)
        to, tm, ti, RT = _nax_part(qi, ks[i:i + per], vs[i:i + per], scale, lens[i:i + per], n, ns, tail=True)
        join = KN._kern(None, "kyojin_msattn_join", "ao am ai to tm ti", "out", _JOIN, "")
        outs.append(join(inputs=[ao, am, ai, to, tm, ti], template=[("D", D), ("HK", Hk), ("RA", RA), ("RT", RT), ("T_", q.dtype)], grid=(D, G, b * Hk),
                         threadgroup=(min(D, 256), 1, 1), output_shapes=[(b * Hq, D)], output_dtypes=[q.dtype])[0].reshape(b, Hq, 1, D))
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)


@lru_cache(maxsize=None)
def _nax_limits() -> tuple[int, int]:
    """(fewest sessions of one launch, longest window) for which windowed rows take the matrix units: chip table `sdpa_nax_sessions`,
    `sdpa_nax_window`. On wide GPUs (cores >= 32, measured on 64-core M5 Ultra, ABBA 16-layer chain, fp16 & bf16), defaults are (4, 4096)
    with window > 2048 gated on G >= 4 in `_nax_takes` (every G >= 4 cell at B=4..12, W=4096 wins 1.01-2.07x; B=4 W=512..2048 wins across shapes).
    Narrow GPUs keep (8, 2048). Without a window the two tie (0.90 to 1.10), so full attention stays on the vector kernel."""
    from .tuning import chip
    c = chip()
    wide = int(c.get("cores", 0)) >= 32
    return int(c.get("sdpa_nax_sessions", 4 if wide else 8)), int(c.get("sdpa_nax_window", 4096 if wide else 2048))


def _nax_takes(q, ks: list, window: int) -> bool:
    fewest, longest = _nax_limits()
    g = q.shape[1] // ks[0].shape[1]
    return (NAX and 0 < window <= longest and (window <= 2048 or g >= 4) and len(ks) >= fewest
            and q.dtype == ks[0].dtype and q.dtype in (mx.float16, mx.bfloat16) and g <= SD.MAX_ROWS and SD.nax_ok())


def sdpa_len_sessions(q, ks: list, vs: list, scale: float, lens, window: int = 0):
    if _nax_takes(q, ks, window):
        return _nax_sessions(q, ks, vs, scale, lens, window)
    return _R.sessions(q, ks, vs, scale, lens=lens, window=window)


def sdpa_blocks_sessions(q, ks: list, vs: list, scale: float, blk_ids, meta, block_size: int):
    return _R.sessions(q, ks, vs, scale, blk_ids=blk_ids, meta=meta, block_size=block_size)


def sessions_ok(n_head: int, n_kv: int, head_dim: int) -> bool:
    return ENABLE and mx.default_device() == mx.gpu and _R.sessions_ok(n_head, n_kv, head_dim)
