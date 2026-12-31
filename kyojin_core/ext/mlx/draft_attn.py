"""Block-drafter attention on MLX: every session's block rows over its own context ring plus the block's own keys, one split-K launch and one
merge for all sessions (the MLX side of `OpTable.draft_attend_sessions`).

The body is the split-K matrix-unit kernel of `sdpa_dec` (same accumulation, same merge) with two changes: the keys of a session are the slots of
its ring followed by the block's keys, both read in place (no concatenation of the ring per layer and per session), and a ring slot is visible by the
position it holds (empty, past the anchor or outside a window) instead of by its index. Query rows of one kv head share the reads of its keys.

Buffers: q + S ring k + S ring v + block k, v + ring positions + anchors + info + scale (S = 8: under Metal's 31)."""
from __future__ import annotations

import mlx.core as mx

from . import kernels as KN
from . import msl as MSL
from . import sdpa_dec as SD
from kyojin_core.kv import dense_plan as DP
from kyojin_core.kv import len_attn as LA

SESSIONS = 8        # ring pairs bound to one launch; more sessions take more launches


def _source(S: int) -> str:
    pick_k, pick_v = (MSL.pick(n, S, cond="b == {}") for n in ("kr", "vr"))
    return MSL.derive(
        SD._NAX_SRC,
        ("const int N = info[0], T = info[1], G = info[2], R = info[3], C = info[4], NS = info[5];",
         "constexpr int N = CAP; const int T = info[1], G = info[2], R = info[3], C = info[4], NS = info[5];\n"
         "    const int anchor = anchors[b];"),
        ("const device T_* K = k + b * k_strides[0] + hk * k_strides[1] + d_group * BDh;",
         f"const device T_* K = {pick_k} + long(hk) * CAP * D + d_group * BDh;"),
        ("const device T_* V = v + b * v_strides[0] + hk * v_strides[1] + d_group * BDh;",
         f"const device T_* V = {pick_v} + long(hk) * CAP * D + d_group * BDh;"),
        ("const int ks = k_strides[2], vs = v_strides[2];", "constexpr int ks = D, vs = D;"),
        ("    const int vis0 = N - T;                     // row r sees keys c <= vis0 + r % T\n", ""),
        # the ring's chunk, then (last split only) the block's own keys
        ("    for (int kb = k0; kb < k1; kb += BK) {\n        const short lim_k = (short)min(BK, k1 - kb);\n"
         "        const device T_* Kb = K + ulong(kb) * ks;\n        const device T_* Vb = V + ulong(kb) * vs;\n",
         "    const int nseg = int(split) == NS - 1 ? 2 : 1;\n"
         "    for (int seg = 0; seg < nseg; ++seg) {\n"
         "    const int s0 = seg ? 0 : k0, s1 = seg ? T : k1;\n"
         "    const long own = (long(b) * Hk + hk) * T * D + d_group * BDh;\n"
         "    const device T_* Ks = seg ? kb_ + own : K;\n"
         "    const device T_* Vs = seg ? vb_ + own : V;\n"
         "    for (int kb = s0; kb < s1; kb += BK) {\n        const short lim_k = (short)min(BK, s1 - kb);\n"
         "        const device T_* Kb = Ks + ulong(kb) * ks;\n        const device T_* Vb = Vs + ulong(kb) * vs;\n"),
        ("        if (kb + BK > vis0) {                   // key tail of the range and causal tail of the verify rows\n",
         "        {                                       // the positions a query row sees\n"),
        ("                    const int lim = min(k1 - 1, vis0 + r % T);\n",
         "                    const int t = r % T;\n"
         "                    const int low = max(max(0, CTXW > 0 ? anchor - CTXW : 0), WINDOW > 0 ? anchor + t - WINDOW + 1 : 0);\n"),
        ("                        fg[loc] = (c > lim) ? -1e30f : fg[loc];\n",
         "                        bool seen = c < s1;\n"
         "                        if (seen && seg == 0) {\n"
         "                            const float at = cpos[long(b) * CAP + c];\n"
         "                            seen = at >= float(low) && at < float(anchor);\n"
         "                        } else if (seen && CAUSAL) seen = c <= t;\n"
         "                        fg[loc] = seen ? fg[loc] : -1e30f;\n"),
        ("                    otile_t::NAXFrag_t::mma(Otile.frag_at(iq, id), Otile.frag_at(iq, id + 1), Stile.frag_at(iq, ik), metal::false_type{},\n"
         "                                            Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});\n            }\n        }\n    }\n",
         "                    otile_t::NAXFrag_t::mma(Otile.frag_at(iq, id), Otile.frag_at(iq, id + 1), Stile.frag_at(iq, ik), metal::false_type{},\n"
         "                                            Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});\n            }\n        }\n    }\n    }\n"))


def takes(q, rings) -> bool:
    """q [N, B, NH, HD] against rings [(k [NKV, R, HD], v, position [R])]"""
    N, B, NH, D = q.shape
    k0 = rings[0][0]
    NKV, R = k0.shape[0], k0.shape[1]
    return (D in LA.HEAD_DIMS and D in (64, 128, 256) and NH % NKV == 0 and NH // NKV * B <= SD.MAX_ROWS and R >= SD.NAX_BK and SD.nax_ok()      # size-ok: head widths of the kernel
            and q.dtype in (mx.float16, mx.bfloat16)
            and all(k.dtype == q.dtype and v.dtype == q.dtype and k.shape == k0.shape and v.shape == k0.shape for k, v, _ in rings))


def attend(q, k, v, rings, anchors, scale: float, window: int = 0, ctx_window: int = 0, causal: bool = False):
    """q [N, B, NH, HD], k / v [N, B, NKV, HD] (the block's own), rings[n] = (k [NKV, R, HD], v, position [R] float, < 0 = empty) of session n,
    anchors [N] int = the position of each block's first row -> [N * B, NH * HD]. Row t of a block sees the ring positions in
    [max(0, anchor - ctx_window, anchor + t - window + 1), anchor) (0 = no such bound) and the block's keys (causal: keys j <= t)."""
    N, B, NH, D = q.shape
    NKV, R = rings[0][0].shape[0], rings[0][0].shape[1]
    G = NH // NKV
    WM, WN = SD.row_groups(G * B, D)
    ns, C = DP.tail_chunks(R, SD.nsplit(R, NKV, up=WM > 1), SD.NAX_BK)          # of ONE session: a row has the same bits alone and among others
    qt = mx.contiguous(q.transpose(0, 2, 1, 3))                                  # [N, NH, B, D]: the G * B rows of one kv head in a row
    kb, vb = (mx.contiguous(x.transpose(0, 2, 1, 3).astype(q.dtype)) for x in (k, v))
    cpos = mx.contiguous(mx.stack([r[2] for r in rings]).astype(mx.float32))
    anchors = mx.contiguous(anchors.astype(mx.int32))
    RP = WM * 16
    merge = SD._mrg_rows_kernel()
    kern = KN._kern("drafta", "kyojin_draft_attn", ["q"] + [f"kr{i}" for i in range(SESSIONS)] + [f"vr{i}" for i in range(SESSIONS)]
                    + ["kb_", "vb_", "cpos", "anchors", "info", "scale"], "po pml", lambda: _source(SESSIONS), SD._nax_header, ensure_row_contiguous=False)
    out = []
    for i in range(0, N, SESSIONS):
        part = rings[i:i + SESSIONS]
        n = len(part)
        pad = [part[0]] * (SESSIONS - n)
        info = mx.array([R, B, G, G * B, C, ns], dtype=mx.int32)
        whole = N <= SESSIONS
        inputs = ([qt if whole else qt[i:i + n]] + [mx.contiguous(r[0]) for r in part + pad] + [mx.contiguous(r[1]) for r in part + pad]
                  + [kb if whole else mx.contiguous(kb[i:i + n]), vb if whole else mx.contiguous(vb[i:i + n]), cpos if whole else mx.contiguous(cpos[i:i + n]),
                     anchors if whole else mx.contiguous(anchors[i:i + n]), info, mx.array([scale], dtype=mx.float32)])
        rows = NKV * n * ns * RP
        po, pml = kern(inputs=inputs, template=[("D", D), ("BK", SD.NAX_BK), ("TQ", 1), ("CAP", R), ("WINDOW", int(window)), ("CTXW", int(ctx_window)),
                                                ("CAUSAL", bool(causal)), ("WM", WM), ("WN", WN), ("T_", q.dtype)],
                       grid=(ns * WM * WN * 32, NKV, n), threadgroup=(WM * WN * 32, 1, 1), output_shapes=[(rows, D), (rows, 2)],
                       output_dtypes=[mx.float32, mx.float32])
        out.append(merge(inputs=[po, pml, info], template=[("D", D), ("HK", NKV), ("RP", RP), ("T_", q.dtype)], grid=(D, G * B, n * NKV),
                         threadgroup=(min(D, 256), 1, 1), output_shapes=[(n * B, NH * D)], output_dtypes=[q.dtype])[0])
    return out[0] if len(out) == 1 else mx.concatenate(out, axis=0)
