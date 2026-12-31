# SPDX-License-Identifier: MIT
"""Flag mla_decode_vec (default 0): the decode attention core of an absorbed-MLA layer (1 .. 8 rows) as ONE launch, the flash-attention-vec shape of llama.cpp
(ggml-metal flash_attn_ext_vec, nwg = 1: no cross-threadgroup split, no reduce dispatch).

The stock core after the k_b absorb is ~15-25 small launches per layer (scores matmul, rope-score matmul, add, mask, keep, sink concat, softmax, slice, strided copies, P @ latent). Here, between the two
absorb products (qa = q_nope @ k_b^T before, o @ v_b^T after), ONE kernel:

  grid     one threadgroup (4 simdgroups = 128 threads) per (head, query row). The latent is ONE kv head shared by every head and row: keys are the 576-wide cache rows [latent 512 | k_pe 64]; V = the first
           512 columns of the same row (a view of K, nothing is copied).
  keys     the row's cell list is dealt to 8 lane groups (4 simdgroups x 2 groups of 16 lanes), one key per group per step. A lane owns 9 float4 of the key row (strided by 16, coalesced across the group)
           and 8 float4 of the output; the 16-lane dot product is a 4-step xor shuffle. Online softmax (m, l, acc) per group; the two groups of a simdgroup merge by shuffle, the four simdgroups in
           threadgroup memory, together with the attention sink (it joins the denominator only). One launch writes o [heads, rows, 512].
  cells    kind 0 window: the visible slots (off + r - window, off + r], read straight from the buffer with the device offset (no dynamic slice, no mask build); window 0 = every slot <= off + r.
           kind 1 keep: slots <= off + r with keep[r, slot] (the indexer's mask; only kept keys are loaded).
           kind 2 ids: the key list ids [rows, W] (-1 = none) of the gather path (kpool picks + tail, past FIXED_GATHER_DEC slots).
  dtypes   the buffer (K / V) and the queries are read in their own dtype (fp32 or fp16; fp32 scores and accumulation). The fp16 cache of llama.cpp is the attn_fp16 arm; its buffer rounding is a
           separate, measured quality cost (+3.1 % PPL at 4096 in n9-a), so the kernel does not require it.
Same maths as the stock core; the differences are rounding points only (scores and P stay fp32). Metal only; anything outside the contract runs the stock core (`why` counts the reason)."""
from __future__ import annotations

import textwrap

import mlx.core as mx
from kyojin_core.kv import dense_plan as DP
from . import attn_vec as V
from . import msl as MSL
from . import kernels as KN

MAX_ROWS = 8
NSG = 4                                           # simdgroups per threadgroup
_k: dict = {}
SPLIT = -1                                       # -1 auto from the buffer capacity, 1 off, else the number of key chunks per (head, row)
_MSRC = r"""
    const uint hr = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint h = hr / ROWS;
    const device float* pp = part + ulong(hr) * NSPLIT * (KV + 4);
    float Mx = -INFINITY;
    for (uint s = 0; s < NSPLIT; ++s) Mx = max(Mx, pp[s * (KV + 4) + KV]);
    float den = 0.0f;
    if (HASSINK) { Mx = max(Mx, sinks[h]); den = exp(sinks[h] - Mx); }
    float4 o = float4(0.0f);
    for (uint s = 0; s < NSPLIT; ++s) {
        const float mm = pp[s * (KV + 4) + KV];
        const float ws = (mm == -INFINITY) ? 0.0f : exp(mm - Mx);
        den += ws * pp[s * (KV + 4) + KV + 1];
        o += ws * ((const device float4*)(pp + s * (KV + 4)))[tid];
    }
    o *= (den > 0.0f) ? (1.0f / den) : 0.0f;
    device OT* po = out + ulong(hr) * KV + 4 * tid;
    """ + V.STORE4 + r""""""


def _nsplit(C: int, nh: int, L: int) -> int:
    return SPLIT if SPLIT > 0 else DP.pow2_splits(C, min_keys=512, top=32, programs=nh * L, fill=512)
DT = {mx.float16: "f16", mx.bfloat16: "bf16", mx.float32: "f32"}

_SRC = r"""
    constexpr uint NL = 16;                                    // lanes per key
    constexpr uint NVL = KV / 4 / NL;                          // float4 of the latent part per lane (8); one more float4 per lane covers the rope part
    const uint h = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint g = lane / NL;
    const uint jl = lane % NL;

    const float sc = par[0];
    float4 q4[NVL + 1];
    {
        const device QT* pa = qa + (ulong(h) * ROWS + r) * KV;
        for (uint i = 0; i < NVL; ++i) {
            const uint e = 4 * (jl + NL * i);
            q4[i] = float4(float(pa[e]), float(pa[e + 1]), float(pa[e + 2]), float(pa[e + 3])) * sc;
        }
        q4[NVL] = float4(0.0f);
        if (RD > 0) {                                           // RD = 0: a NoPE latent (no rope part, glm5_next)
            const auto pr = qp + (ulong(h) * ROWS + r) * RD;
            const uint e = 4 * jl;
            q4[NVL] = float4(float(pr[e]), float(pr[e + 1]), float(pr[e + 2]), float(pr[e + 3])) * sc;
        }
    }

    const int hi = min(int(off[0]) + int(r), int(C) - 1);
    const int lo = (WIN > 0) ? max(0, hi - int(WIN) + 1) : 0;
    const int n = (KIND == 2) ? int(W) : (hi - lo + 1);
    // flash-decoding split: threadgroup z owns the key chunk [jb, je) of the cell list (NSPLIT = 1: all of it)
    const uint sp = threadgroup_position_in_grid.z;
    const int chunk = (n + int(NSPLIT) - 1) / int(NSPLIT);
    const int jb = int(sp) * chunk;
    const int je = min(n, jb + chunk);

    float m = -INFINITY, l = 0.0f;
    float4 acc[NVL];
    for (uint i = 0; i < NVL; ++i) acc[i] = float4(0.0f);

    for (int j0 = jb; j0 < je; j0 += 2 * int(NSG)) {
        const int j = j0 + int(sg) * 2 + int(g);
        int slot = -1;
        if (j < je) {
            if (KIND == 2) {
                slot = ids[ulong(r) * W + j];
                if (slot > hi) slot = -1;
            } else {
                slot = lo + j;
                if (KIND == 1 && !keep[ulong(r) * C + slot]) slot = -1;
            }
        }
        float4 kv[NVL];
        float part = 0.0f;
        for (uint i = 0; i < NVL; ++i) kv[i] = float4(0.0f);
        if (slot >= 0) {
            const device vec<T, 4>* kp = (const device vec<T, 4>*)(buf + ulong(slot) * DSTR);
            for (uint i = 0; i < NVL; ++i) {
                kv[i] = float4(kp[jl + NL * i]);
                part += dot(kv[i], q4[i]);
            }
            if (RD > 0) part += dot(float4(kp[jl + NL * NVL]), q4[NVL]);
        }
""" + V.LANE_DOT + r"""        const float s = (slot >= 0) ? part : -INFINITY;
""" + MSL.SOFTMAX_STEP + r"""
    }

    // the two lane groups of this simdgroup
    {
""" + MSL.LANE_MERGE + r"""
    }

""" + V.group_store("KV") + r"""
    if (tid >= KV / 4) return;                                  // one float4 of the output per thread
    float Mx = -INFINITY;
    for (uint s = 0; s < NSG; ++s) Mx = max(Mx, tm[s]);
    float den = 0.0f;
    if (NSPLIT > 1) {                                           // partial (unnormalised acc, max, sum): the merge kernel finishes with the sink
""" + textwrap.indent(V.GROUP_SUM, "    ") + r"""        device float* pp = (device float*)(out) + ((ulong(h) * ROWS + r) * NSPLIT + sp) * (KV + 4);
        ((device float4*)pp)[tid] = o;
        if (tid == 0) { pp[KV] = Mx; pp[KV + 1] = den; }
        return;
    }
    if (HASSINK) { Mx = max(Mx, sinks[h]); den = exp(sinks[h] - Mx); }
""" + V.GROUP_SUM + V.NORMALIZE + r"""    device OT* po = out + (ulong(h) * ROWS + r) * KV + 4 * tid;
    """ + V.STORE4 + r""""""


MS_SLOTS = 16                                    # sessions of one launch: their key buffers + 8 other bindings


def _sessions_src() -> str:
    """rows of several sessions (TS each): row r reads its session's buffer buf<r / TS>, its newest visible slot is off[r]; keep [ROWS, C], ids [ROWS, W]"""
    return MSL.derive(_SRC, ("    const int hi = min(int(off[0]) + int(r), int(C) - 1);\n",
                             f"    const int hi = int(off[r]);\n    const uint se = r / TS;\n    const device T* bufs = {MSL.pick('buf', MS_SLOTS, cond='se == {}')};\n"),
                      ("(buf + ulong(slot) * DSTR)", "(bufs + ulong(slot) * DSTR)"))


def _const(name, make):
    """a placeholder input as a CONSTANT array (mx.zeros inside a traced layer would be a launch per layer and call)"""
    v = _k.get(("const", name))
    if v is None:
        v = _k[("const", name)] = make()
    return v


def takes(kv: int, rd: int) -> bool:
    """latent widths of whole float4 per lane (16 lanes a key), one float4 of the output per thread of the group; rope: one float4 per lane, or none"""
    return kv % 64 == 0 and 0 < kv <= 4 * 32 * NSG and rd in (0, 64)      # size-ok: 16 lanes x 4 values


def attend_sessions(qa, q_pe, bufs, pos, kind: int, extra, sinks, scale: float, window: int):
    """`attend` for len(bufs) <= MS_SLOTS sessions of L rows each in one launch: qa / q_pe [1, nh, N * L, .] and pos int32 [N * L] session-major, bufs[i] [1, 1, C_i, D],
    extra: keep [N * L, C] or ids [N * L, W] of all rows. A row's result is attend()'s when the buffers have one capacity (it sets the key split)."""
    return attend(qa, q_pe, bufs, pos, kind, extra, sinks, scale, window)


def attend(qa, q_pe, buf, off, kind: int, extra, sinks, scale: float, window: int):
    """-> o [1, nh, L, KV] in qa's dtype (P @ latent per head; the v_b absorb follows). off: int32 [1], the write offset BEFORE the new rows (row r sits at slot off + r)."""
    _, nh, L, KV = qa.shape
    ses = buf if isinstance(buf, list) else None
    buf = ses[0] if ses else buf
    C, D = max(b.shape[2] for b in ses or (buf,)), buf.shape[3]
    hs = sinks is not None
    rd = q_pe.shape[-1]                                         # 64 (one float4 per lane), or 0 for a NoPE latent (the kernel never reads qp then)
    if rd == 0:
        q_pe = _const(("noqp", qa.dtype), lambda: mx.zeros((4,), dtype=qa.dtype))
    elif q_pe.dtype != qa.dtype:
        q_pe = q_pe.astype(qa.dtype)
    W = int(extra.shape[-1]) if kind == 2 else 0
    name, src, bufs = f"kyojin_mla_vec_{kind}_{int(hs)}_{DT[qa.dtype]}_{DT[buf.dtype]}_r{rd}", _SRC, "buf"
    if ses:
        name, src, bufs = name + "_ms", _k.get("ms") or _k.setdefault("ms", _sessions_src()), " ".join(f"buf{i}" for i in range(MS_SLOTS))
    kern = KN._kern(None, name, f"qa qp {bufs} off keep ids sinks par", "out", src, "")
    par = _k.get(("par", scale))
    if par is None:
        par = _k[("par", scale)] = mx.array([scale], dtype=mx.float32)
    keep = extra if kind == 1 else _const("nokeep", lambda: mx.array([False]))
    ids = extra if kind == 2 else _const("noids", lambda: mx.array([0], dtype=mx.int32))
    sk = sinks.astype(mx.float32) if hs else _const("nosink", lambda: mx.array([0.0], dtype=mx.float32))
    ns = _nsplit(C if kind != 2 else max(W, 1), nh, L // len(ses) if ses else L)
    tpl = [("ROWS", L), ("KV", KV), ("RD", rd), ("C", C), ("DSTR", D), ("WIN", int(window)), ("KIND", kind), ("W", W), ("HASSINK", hs), ("NSG", NSG), ("T", buf.dtype), ("QT", qa.dtype),
           ("OT", qa.dtype if ns == 1 else mx.float32), ("NSPLIT", ns)] + ([("TS", L // len(ses))] if ses else [])
    ins = [qa, q_pe, *(ses + [buf] * (MS_SLOTS - len(ses)) if ses else [buf]), off.astype(mx.int32).reshape(-1), keep, ids, sk, par]
    if ns == 1:
        return kern(inputs=ins, template=tpl, grid=(32 * NSG * nh, L, 1), threadgroup=(32 * NSG, 1, 1), output_shapes=[(1, nh, L, KV)], output_dtypes=[qa.dtype])[0]
    part = kern(inputs=ins, template=tpl, grid=(32 * NSG * nh, L, ns), threadgroup=(32 * NSG, 1, 1), output_shapes=[(nh, L, ns, KV + 4)], output_dtypes=[mx.float32])[0]
    mk = KN._kern(None, f"kyojin_mla_vec_merge_{int(hs)}_{DT[qa.dtype]}", "part sinks", "out", _MSRC, "")
    return mk(inputs=[part, sk], template=[("ROWS", L), ("KV", KV), ("NSPLIT", ns), ("HASSINK", hs), ("OT", qa.dtype)], grid=(nh * L * (KV // 4), 1, 1), threadgroup=(KV // 4, 1, 1),
              output_shapes=[(1, nh, L, KV)], output_dtypes=[qa.dtype])[0]
