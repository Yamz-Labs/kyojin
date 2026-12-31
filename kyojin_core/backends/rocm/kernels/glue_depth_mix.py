"""Fused block-depth-attention mix (Triton; same file runs on CPU with TRITON_INTERPRET=1).

mix(states, query) = softmax_s(query . rms(state_s) / sqrt(D)) applied to rms(state_s), states = blocks + [cur]   (rms eps 1e-6, query [Q, D], out [Q, T, D])
torch chain = 10 aten launches per call (stack, rms 5, bmm, div, softmax, bmm), 145 calls per token (48 attn + 48 ffn + 48 message mixes of the loop passes + the output mix).
Fused = ONE launch: one program per (token, query) streams the states once with an online softmax (the rows of D = 2304 stay in registers, no [S, T, D] copy), the
optional epilogue is the input norm that follows the mix in the step: out = rms(mixed) * nw[q] (6 more aten launches saved; the program owns the whole row, no cross-program reduction).
The block states are read where the step stored them (fp16 / fp32). No host sync, no allocation inside a call with in-place states and `out` given: graph safe.
BACKEND-ONLY: a portable core was tried and dropped: new / old on RTX 3090 1.8 at 9 blocks (decode), 3.2-3.8 at T 2048.
"""
import math
import torch
import triton
import triton.language as tl

from kyojin_core.backends.glue_triton import _rms

BLK = 4096


@triton.jit
def _step(x, qv, m, l, acc, eps, inv_sqrt_d, D: tl.constexpr):
    xn = _rms(x, D, eps)
    sc = tl.sum(qv * xn, 0) * inv_sqrt_d
    m_new = tl.maximum(m, sc)
    a = tl.exp(m - m_new)
    p = tl.exp(sc - m_new)
    return m_new, l * a + p, acc * a + p * xn


@triton.jit
def _mix_store(o, NW, OUT, q, k, km, eps_n, D: tl.constexpr, HAS_NW: tl.constexpr, NW_PER_Q: tl.constexpr):
    """the mixed row of one (token, query), with the optional input-norm epilogue rms(o) * nw"""
    if HAS_NW:
        w = tl.load(NW + (q * D if NW_PER_Q else 0) + k, mask=km, other=0.0)
        o = _rms(o, D, eps_n) * w
    tl.store(OUT + k, o, mask=km)


@triton.jit
def _ld_state(S, ST, t, k, km):
    return tl.load(S + t * ST + k, mask=km, other=0.0).to(tl.float32)


@triton.jit
def _mix_direct_kernel(S, ST, CUR, QRY, OUT, s_cur, s_out_q, s_out_t, NW, Q, eps, eps_n, inv_sqrt_d,
                       NB: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, HAS_NW: tl.constexpr, NW_PER_Q: tl.constexpr):
    """Zero-copy depth_mix over NB <= 9 block tensors (tuple S, row strides ST) + cur for ANY T >= 1 (prefill + decode); optional norm epilogue
    as _mix_kernel. 1-D grid token-major (program = t * Q + q): the Q programs of one token run side by side, so a state row comes from DRAM once
    and from L2 for the other Q - 1 queries (a (T, Q) grid spaces them T programs apart: Q DRAM reads of every state at prefill T)."""
    pid = tl.program_id(0)
    t = pid // Q
    q = pid - t * Q
    k = tl.arange(0, BLOCK)
    km = k < D
    qv = tl.load(QRY + q * D + k, mask=km, other=0.0)
    m = -1e30
    l = 0.0
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(NB):
        x = _ld_state(S[i], ST[i], t, k, km)
        m, l, acc = _step(x, qv, m, l, acc, eps, inv_sqrt_d, D)
    x = _ld_state(CUR, s_cur, t, k, km)
    m, l, acc = _step(x, qv, m, l, acc, eps, inv_sqrt_d, D)
    _mix_store(acc / l, NW, OUT + q * s_out_q + t * s_out_t, q, k, km, eps_n, D, HAS_NW, NW_PER_Q)


@triton.jit
def _ldz(S, ST, t, k, km, ON: tl.constexpr):
    if ON:
        x = _ld_state(S, ST, t, k, km)
    else:
        x = tl.zeros(k.shape, dtype=tl.float32)
    return x


@triton.jit
def _sum20(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19,
           b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19):
    return (a0 + b0, a1 + b1, a2 + b2, a3 + b3, a4 + b4, a5 + b5, a6 + b6, a7 + b7, a8 + b8, a9 + b9,
            a10 + b10, a11 + b11, a12 + b12, a13 + b13, a14 + b14, a15 + b15, a16 + b16, a17 + b17, a18 + b18, a19 + b19)


@triton.jit
def _p(ss, dq, m, eps, inv_sqrt_d, D: tl.constexpr):
    """softmax weight (unnormalized) of one state folded with its rms scale: p * r"""
    r = tl.rsqrt(ss / D + eps)
    return tl.exp(dq * r * inv_sqrt_d - m) * r


@triton.jit
def _sc(ss, dq, eps, inv_sqrt_d, D: tl.constexpr):
    return dq * tl.rsqrt(ss / D + eps) * inv_sqrt_d


@triton.jit
def _mix_par2_kernel(S, ST, CUR, QRY, OUT, s_cur, s_out_q, s_out_t, NW, Q, eps, eps_n, inv_sqrt_d,
                     NB: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, HAS_NW: tl.constexpr, NW_PER_Q: tl.constexpr):
    """depth_mix in 2 reduction rounds (grid (T, Q); Q unused: one signature with _mix_direct_kernel): every state row is loaded up front (the
    loads overlap instead of each paying a memory latency behind the previous state's reduction barriers), ONE multi-operand reduction gives x.x
    and q.x of all <= 10 states, exact softmax over the scalar scores, one weighted row sum (+ the optional norm epilogue reduction). Same math as
    _mix_direct_kernel, fp32 sum order differs (ulp level)."""
    t = tl.program_id(0)
    q = tl.program_id(1)
    k = tl.arange(0, BLOCK)
    km = k < D
    qv = tl.load(QRY + q * D + k, mask=km, other=0.0)
    xc = _ld_state(CUR, s_cur, t, k, km)
    x0 = _ldz(S[0], ST[0], t, k, km, NB > 0)
    x1 = _ldz(S[1], ST[1], t, k, km, NB > 1)
    x2 = _ldz(S[2], ST[2], t, k, km, NB > 2)
    x3 = _ldz(S[3], ST[3], t, k, km, NB > 3)
    x4 = _ldz(S[4], ST[4], t, k, km, NB > 4)
    x5 = _ldz(S[5], ST[5], t, k, km, NB > 5)
    x6 = _ldz(S[6], ST[6], t, k, km, NB > 6)
    x7 = _ldz(S[7], ST[7], t, k, km, NB > 7)
    x8 = _ldz(S[8], ST[8], t, k, km, NB > 8)
    xs = (x0, x1, x2, x3, x4, x5, x6, x7, x8)
    dots = tl.reduce(
        (xc * xc, qv * xc, x0 * x0, qv * x0, x1 * x1, qv * x1, x2 * x2, qv * x2, x3 * x3, qv * x3, x4 * x4, qv * x4,
         x5 * x5, qv * x5, x6 * x6, qv * x6, x7 * x7, qv * x7, x8 * x8, qv * x8), 0, _sum20)
    scc = _sc(dots[0], dots[1], eps, inv_sqrt_d, D)
    m = scc
    for i in tl.static_range(NB):
        m = tl.maximum(m, _sc(dots[2 * i + 2], dots[2 * i + 3], eps, inv_sqrt_d, D))
    # l = sum of the softmax numerators p_s = w_s / r_s
    l = tl.exp(scc - m)
    acc = xc * _p(dots[0], dots[1], m, eps, inv_sqrt_d, D)
    for i in tl.static_range(NB):
        l += tl.exp(_sc(dots[2 * i + 2], dots[2 * i + 3], eps, inv_sqrt_d, D) - m)
        acc += xs[i] * _p(dots[2 * i + 2], dots[2 * i + 3], m, eps, inv_sqrt_d, D)
    _mix_store(acc / l, NW, OUT + q * s_out_q + t * s_out_t, q, k, km, eps_n, D, HAS_NW, NW_PER_Q)


def _mix_cfg(nb):
    """(kernel, num_warps) of one decode mix launch. On CUDA: _mix_par2_kernel when there is >= 1 block state
    (RTX 3090 D 2304 graph replay: NB 1 3.06 -> 2.78 us, NB 3 4.85 -> 3.34, NB 9 10.0 -> 4.9), the direct kernel at
    NB 0 (2.2 vs 2.6 us); 4 warps (8/16 slower, 1-2 spill). ROCm keeps the direct kernel until measured there."""
    return (_mix_par2_kernel if (nb > 0 and torch.version.hip is None) else _mix_direct_kernel), 4


def _launch_direct(blks, cur, qry, out, nw, eps, eps_n, decode=False):
    """one direct / par2 launch: blks = the block states (each [T, D], unit column stride, fp16 / fp32), cur [T, D], qry fp32 [Q, D] contiguous,
    out [Q, T, D] fp32 (unit column stride); nw None | [D] | [Q, D] fp32 contiguous (epilogue rms(out, eps_n) * nw)"""
    T, D = cur.shape
    nb = len(blks)
    states = tuple(blks) + (cur,) * (9 - nb)          # fixed arity: slots >= NB are never read
    per_q = nw is not None and nw.dim() == 2 and nw.shape[0] > 1
    kern, nwarps = _mix_cfg(nb) if decode else (_mix_direct_kernel, 4)
    Q = qry.shape[0]
    kern[(T * Q,) if kern is _mix_direct_kernel else (T, Q)](
        states, tuple(x.stride(0) for x in states), cur, qry, out, cur.stride(0), out.stride(0), out.stride(1), nw if nw is not None else cur, Q,
        float(eps), float(eps_n), 1.0 / math.sqrt(D), NB=nb, D=D, BLOCK=BLK, HAS_NW=nw is not None, NW_PER_Q=per_q, num_warps=nwarps,
    )
    return out


def _in_place(s, T, D):
    """a block state as the kernel reads it: in place when [T, D] fp16 / fp32 with unit column stride (widened to fp32 in registers, the values of
    .float()), else an fp32 contiguous copy. Inkling2 8K chunk: no [8192, 2304] fp16 -> fp32 copy per block per mix (96 per prefill chunk)."""
    if (s.dim() == 2 and tuple(s.shape) == (T, D) and s.stride(1) == 1
            and s.dtype in (torch.float16, torch.float32)):
        return s
    return s.float().contiguous()


def direct_ok(states, query) -> bool:
    """decode states the zero-copy kernel reads in place: <= 9 blocks + cur, 2-D [T <= 32, D <= BLK] fp16 / fp32 rows with unit column stride, one device"""
    if not 1 <= len(states) <= 10 or query.dim() != 2:
        return False
    T, D = states[-1].shape if states[-1].dim() == 2 else (0, 0)
    dev = states[-1].device
    return 0 < T <= 32 and D <= BLK and query.shape[1] == D and all(
        s.dim() == 2 and s.shape == (T, D) and s.stride(1) == 1 and s.dtype in (torch.float16, torch.float32) and s.device == dev for s in states)


def mix(states, query, eps=1e-6, out=None, nw=None, eps_n=1e-6, decode=False):
    """softmax mix over `states = blocks + [cur]` (<= 10 of [T, D], D <= 4096, any T) for Q queries -> [Q, T, D] fp32. A state is read in place when
    it can be (_in_place), else from an fp32 copy. nw: norm epilogue rms(mixed, eps_n) * nw, [D] or [Q, D]. decode: the caller checked direct_ok (the step's
    rows, T <= 32, all read in place: no second scan), may take the 2-round kernel of _mix_cfg."""
    T, D = states[-1].shape
    assert 1 <= len(states) <= 10 and D <= BLK and query.shape[1] == D
    qry = query if (query.dtype == torch.float32 and query.is_contiguous()) else query.float().contiguous()
    if out is None:
        out = torch.empty((qry.shape[0], T, D), dtype=torch.float32, device=states[-1].device)
    if T == 0 or qry.shape[0] == 0:
        return out
    rows = states if decode else [_in_place(s, T, D) for s in states]
    return _launch_direct(rows[:-1], rows[-1], qry, out, nw, eps, eps_n, decode=decode)
