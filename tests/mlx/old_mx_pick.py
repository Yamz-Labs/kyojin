"""MLX-side sampled picker for the MLX engine (replaces the per-token host math of sampler.np_pick on the decode path).

np_pick pulled the whole [V] logits row to the host every token (np.array of an mx array: a sync + a V-float copy) and ran the sampler
transform in numpy: about -3 % (ERNIE) to -5.7 % (Inkling) at T 0.7. mx_pick runs the same transform on the device, and one small
array (token, margin, ambiguity flag) comes back:
- law: sampler.target_probs (temperature, top_k with ties at the k-th value kept, min_p, top_p with an exclusive cumsum, renormalised);
- randomness: the SAME seeded numpy Generator as np_pick, one uniform per draw (the inverse-CDF draw of sample_np). pick.rng is shared with
  verify_np on the speculative path, so a seed consumes the same uniform stream as np_pick, draw for draw;
- draws: np_pick's token, bit for bit, for a given seed. The device result is used only when it cannot differ from numpy's:
  * the uniform lies more than EDGE (2e-5 of the mass) inside its CDF interval. The device CDF is a two-level fp32 scan, within ~5e-7 of
    numpy's fp64 one at V = 201K when the support is the same;
  * no cut is ambiguous: no top_p exclusive cumsum within 1e-6 + 1.2e-7 * rank of top_p (the worst-case drift of two fp32 sequential
    scans), no prob within 1e-6 (relative) of the min_p threshold, no logit within 1e-6 (relative) of the top_k value without being equal to it.
  Otherwise the row comes to the host and np_pick's exact path draws with the SAME uniform. The rate is pick.host / draws, about
  sum_t min(p_t, 2 EDGE) plus the ambiguous cuts; a flat distribution with a top_p cut through thousands of tokens goes mostly to the host;
- top_p sorts only the TOP (1024) candidates when their mass exceeds top_p (the cut then lies inside them); otherwise a full sort;
- a token of probability 0 is never drawn (same guard as sample_np).
Unseeded GPU requests use the Metal Gumbel-Max kernel (`ext/mlx/gumbel_sample.sample_1row`) with its own key stream: same Sampling
law, runs as one kernel (no probability row built on the host/device) and no host fallback for near-boundary draws. Seeded requests and
non-GPU devices retain the exact numpy-aligned inverse-CDF path below (a seed stays bit-for-bit reproducible, CPU tests stay portable).
Non-mlx logits (numpy rows, CPU engine tests) take the numpy path of np_pick: same law, same uniforms."""
from __future__ import annotations

import os

import numpy as np

from kyojin_core import arrays

from kyojin_core.spec.sampler import host_rows, sample_np, target_probs

__all__ = ["target_probs_mx", "sample_mx", "mx_pick", "make_pick"]
EDGE = 2e-5                       # host fallback margin (fraction of the mass) around a CDF boundary (>= 10x the CDF error)
BLOCK = 1024                      # two-level CDF: per-block scans + a scan of the block sums
TOP = 1024                        # top_p candidates sorted on the device
REL = 1e-6                        # relative tolerance of the min_p / top_k thresholds (~8 fp32 ulps)
SCAN_ULP = 1.2e-7                 # per-rank drift bound of two fp32 sequential scans of values summing to <= 1
COUNTS = {"draws": 0, "host": 0}  # process-wide: device draws / of which drawn on the host (boundary or ambiguous cut); MlxEngine /v1/stats


def _mx():
    import mlx.core as mx
    return mx


def _probs(x, sp, exact=True):
    """[.., V] mx logits (last row) -> ([V] float32 probabilities with the law of target_probs, device bool: a cut is ambiguous).
    exact=False (the picker): no host sync in top_p; a cut outside the top TOP candidates only sets the bool (the caller draws on the host)"""
    mx = _mx()
    x = x.reshape(-1, x.shape[-1])[-1].astype(mx.float32) / mx.array(max(float(sp.temperature), 1e-5), dtype=mx.float32)
    V = int(x.shape[-1])
    amb = mx.array(False)
    if sp.top_k and sp.top_k > 0 and int(sp.top_k) < V:
        kth = mx.min(mx.topk(x, int(sp.top_k)))
        amb = amb | mx.any((x != kth) & (mx.abs(x - kth) <= REL * mx.abs(kth)))
        x = mx.where(x < kth, mx.array(-np.inf, dtype=mx.float32), x)
    pr = mx.exp(x - mx.max(x))
    pr = pr / mx.sum(pr)
    if sp.min_p and sp.min_p > 0:
        thr = float(sp.min_p) * mx.max(pr)
        amb = amb | mx.any(mx.abs(pr - thr) <= REL * thr)
        pr = mx.where(pr < thr, mx.array(0.0, dtype=mx.float32), pr)
    if sp.top_p is not None and sp.top_p < 1.0:
        pr, a = _top_p(pr, float(sp.top_p), V, exact)
        amb = amb | a
    return pr / mx.sum(pr), amb


def target_probs_mx(x, sp):
    """[V] (or [.., V]: the last row) mx logits -> [V] float32 mx probabilities, the law of target_probs"""
    return _probs(x, sp)[0]


def _cut(pr, i, top_p):
    mx = _mx()
    v = pr[i]
    ex = mx.cumsum(v) - v
    keep = ex <= top_p                                        # = not ((cumsum - v) > top_p), as numpy
    tol = 1e-6 + SCAN_ULP * mx.arange(int(v.shape[0]), dtype=mx.float32)
    amb = mx.any(mx.abs(ex - top_p) <= tol)
    return mx.zeros_like(pr).at[i].add(mx.where(keep, v, 0.0)), v, amb


def _top_p(pr, top_p, V, exact=True):
    mx = _mx()
    if V > TOP:
        i = mx.argpartition(-pr, TOP - 1)[:TOP]
        i = i[mx.argsort(-pr[i])]
        out, v, amb = _cut(pr, i, top_p)
        inside = mx.sum(v) > top_p + 1e-4                     # the cut lies inside the top candidates (with room for the scan drift): exact
        if not exact:
            return out, amb | ~inside                         # no sync: outside -> the caller's host draw (np_pick's law, same uniform)
        if bool(inside.item()):
            return out, amb
    out, _, amb = _cut(pr, mx.argsort(-pr), top_p)
    return out, amb


def _cdf(p, V):
    """fp32 CDF with a two-level scan: error ~ (BLOCK + V / BLOCK) ulps instead of V ulps for a flat cumsum"""
    mx = _mx()
    if V <= BLOCK:
        return mx.cumsum(p)
    nb = -(-V // BLOCK)
    q = mx.concatenate([p, mx.zeros((nb * BLOCK - V,), dtype=p.dtype)]) if nb * BLOCK != V else p
    inner = mx.cumsum(q.reshape(nb, BLOCK), axis=1)
    bs = inner[:, -1]
    off = mx.cumsum(bs) - bs
    return (inner + off[:, None]).reshape(-1)[:V]


def sample_mx(p, u: float, edge: float = 0.0, amb=None):
    """inverse-CDF draw from a [V] mx probability row at uniform u in [0, 1): the index sample_np picks (searchsorted right), on the device.
    edge > 0 / amb: returns None when u * mass lies within edge * mass of a boundary of the drawn interval, or when amb (a device bool) is
    set; the caller then draws on the host."""
    mx = _mx()
    V = int(p.shape[-1])
    c = _cdf(p, V)
    thr = mx.array(u, dtype=mx.float32) * c[-1]
    t = mx.minimum(mx.sum(c <= thr).astype(mx.int32), V - 1)
    last_nz = (V - 1) - mx.argmax((p > 0)[::-1]).astype(mx.int32)
    tt = mx.where(p[t] > 0, t, last_nz)
    lo = mx.where(tt > 0, c[mx.maximum(tt - 1, 0)], 0.0)
    margin = mx.minimum(thr - lo, c[tt] - thr) / c[-1]
    flag = mx.array(0.0) if amb is None else amb.astype(mx.float32)
    r = np.array(mx.stack([tt.astype(mx.float32), margin.astype(mx.float32), flag]))   # one host read (token exact in fp32: V < 2^24)
    if (edge > 0 and not r[1] >= edge) or r[2] > 0:
        return None
    return int(r[0])


class _Fixed:
    """an rng stand-in that returns an already drawn uniform (the host fallback reuses the device draw's uniform)"""

    def __init__(self, u):
        self.u = u

    def random(self):
        return self.u


def _gpu_gumbel(sp) -> bool:
    """True on an unseeded GPU request: the Metal Gumbel-Max kernel is available and the seeded numpy-exact stream is not requested."""
    if getattr(sp, "seed", None) is not None:
        return False
    try:
        mx = _mx()
        api = getattr(mx, "metal", None)
        avail = getattr(api, "is_available", None)
        if not callable(avail) or not avail():
            return False
        return "gpu" in str(mx.default_device()).lower()
    except Exception:                                              # noqa: BLE001
        return False


def mx_pick(sp):
    """the MLX engine's sampled picker: Gumbel-Max Metal kernel on unseeded GPU device rows (sample_1row), else _probs + sample_mx
    with the exact seeded numpy-aligned stream (.rng shared with np_pick / verify_np)"""
    rng = np.random.default_rng(int(sp.seed) if sp.seed is not None else int.from_bytes(os.urandom(7), "little"))
    fast = bool(_gpu_gumbel(sp))
    krng = np.random.default_rng(int.from_bytes(os.urandom(7), "little")) if fast else None

    def next_key():
        k = pick.krng.integers(0, 2 ** 32, size=2, dtype=np.uint32)
        return int(k[0]), int(k[1])

    def keys_for(rows: int):
        """[rows, 6] uint32 Gumbel keys: the point-mass reject kernel reads pair 4:6 of each row (one plain-draw pair per row,
        consumed in row order so a fully accepted round matches consecutive plain draws)."""
        k = pick.krng.integers(0, 2 ** 32, size=(int(rows), 2), dtype=np.uint32)
        out = np.zeros((int(rows), 6), dtype=np.uint32)
        out[:, 4:] = k
        return out

    def gumbel(lg):
        """[1] uint32 lazy Gumbel-Max token of the last row of `lg` (next key of pick's stream), None when this request has no such path"""
        if not pick.gumbel or arrays.on_host(lg):
            return None
        try:
            from kyojin_core.ext.mlx import gumbel_sample as GS
            return GS.sample_1row(lg[-1:] if getattr(lg, "ndim", 1) == 2 and int(lg.shape[0]) != 1 else lg, pick.sp, pick.next_key())
        except Exception:                                      # noqa: BLE001  (unsupported dtype/device)
            return None

    def pick(lg):
        tok = gumbel(lg)                                       # unseeded GPU: one Gumbel-Max kernel, its own key stream
        if tok is not None:
            try:
                val = int(tok[0].item())
                COUNTS["draws"] += 1
                return val
            except Exception:                                  # noqa: BLE001  (exact device path below)
                pass
        if not arrays.on_host(lg):                             # device logits: the device law; host rows take np_pick's path
            u = pick.rng.random()                              # pick.rng: the stream verify_np shares (read at call time)
            COUNTS["draws"] += 1
            pr, amb = _probs(lg, sp, exact=False)
            t = sample_mx(pr, u, EDGE, amb)
            if t is not None:
                return t
            pick.host += 1                                     # near a boundary / an ambiguous cut: np_pick's exact path, same uniform
            COUNTS["host"] += 1
            return sample_np(target_probs(host_rows(lg)[-1], sp), _Fixed(u))
        return sample_np(target_probs(host_rows(lg)[-1], sp), pick.rng)
    def lazy(lg):
        """unseeded GPU Gumbel draw WITHOUT the host read: [1] uint32 lazy token (the caller evaluates all lanes' tokens in one sync), None when this
        request has no such path (seeded, host rows, constrained): the caller then uses pick(lg). Same kernel, same key stream, same order as pick."""
        tok = gumbel(lg)
        if tok is not None:
            COUNTS["draws"] += 1
        return tok
    pick.lazy = lazy
    pick.sp, pick.rng, pick.host = sp, rng, 0
    pick.gumbel, pick.krng, pick.next_key, pick.keys_for = fast, krng, next_key, keys_for
    return pick


def make_pick(sp):
    """the engine hook: mx_pick"""
    return mx_pick(sp)
