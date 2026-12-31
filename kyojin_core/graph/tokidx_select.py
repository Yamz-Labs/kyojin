# SPDX-License-Identifier: MIT
"""Streaming exact top-K of the DSA token indexer: no [T, H, N] fp32 intermediate, no sort of a full row.

score[t, n] = sum_h w[t, h] * relu(q[t, h, :] . ik[n, :]) (-inf where ipos[n] > pos[t]); a row selects its K best keys, equal scores -> the EARLIEST
keys (the stable descending sort of TorchRef.token_indexer). Instead of sorting [rows, N]:

1. a strided pseudo-random sample of the keys (1 in `S`) is scored with the same kernel; its order statistic gives a per-row lower bound `lo` that
   keeps ~K + SIGMA * sqrt(K * S) candidates with overwhelming probability;
2. ONE fused kernel scores every (row, key) tile and appends the keys with score >= lo (index + score) to a per-row buffer [CAP] with an atomic
   slot counter: the scores are never written;
3. an exact selection on the small buffer: unique int64 keys (order-preserving score bits << 32 | 2^32-1-key id), plain top-K = (score desc, earliest key).

Exactness: the K best keys all have score >= lo as soon as count(score >= lo) >= K, and every key with score >= lo is in the buffer as long as the
count fits CAP. Both are CHECKED per row, on the device; a row that fails either check is ranked from all its
exact scores inside the same launch (kern.pick), so the result never depends on the sampling luck and
the host never waits for a device value: every buffer has a size known from the shapes. Scores of the kernel and of `token_scores` are the same fp32
FMA chain (bit-equal per element).
Output: idx [T, K] long (unordered), valid [T, K] bool (False = padding: fewer than K visible keys; idx 0).

The selection driver, written once over an array library `xp` and a kernel set `kern` (ready, fp16_bounds, scores, sample_scores, bound,
candidates, collect, pick); `scores` / `chain` are the indexer score chain (dispatching / plain reference). backends/tokidx_stream binds it.
"""
from __future__ import annotations

from kyojin_core.graph import tokidx as _TI, tokidx_plan as _plan
from kyojin_core.graph.tokidx_plan import SAMPLE, SIGMA, NONE_KEY as _NONE


class StreamSelect:
    """exact streaming top-K of the DSA indexer over one array library"""

    def __init__(self, xp, kern, *, scores, chain):
        self.xp, self.kern, self.scores, self.chain = xp, kern, scores, chain

    def _u32key(self, s, idx):
        """unique int64 per (score, key id): order-preserving int32 image of the fp32 score << 32 | (2^32 - 1 - id); bigger = better (score desc, earlier id)"""
        b = (s.to(self.xp.float32) + 0.0).contiguous().view(self.xp.int32)                          # + 0.0: -0.0 -> +0.0 (equal scores, distinct bit patterns)
        return ((b ^ ((b >> 31) & 0x7FFFFFFF)).to(self.xp.int64) << 32) + (0xFFFFFFFF - idx.to(self.xp.int64))

    def topk_ids(self, sc, K, ipos=None, pos=None):
        """idx [T, K] of the top-K of sc [T, N] in the dense stable sort order (score desc, earlier key): bit-identical to
        torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :K] (unique int64 image per (score, key), so the K unique keys have one
        order). Sorts only the top-K candidate keys instead of the whole [T, N] rows: ROCm verify rows (T 2..16) at depth."""
        T, N = sc.shape
        key = self._u32key(sc, self.xp.arange(N, device=sc.device)[None, :].expand(T, -1))
        best = self.xp.topk(key, min(int(K), N), dim=1, sorted=False).values
        if best.shape[1] > 1:
            best = self.xp.sort(best, dim=1, descending=True).values
        return (0xFFFFFFFF - (best & 0xFFFFFFFF)).to(self.xp.long)

    def exact_rows(self, q, ik, w, pos, ipos, K):
        """exact selection from full rows of scores, a bounded block of rows at a time: short contexts and the test oracle. -> (idx [T, K], valid [T, K])"""
        T, H, N = q.shape[0], q.shape[1], ik.shape[0]
        step, parts = _TI.row_block(T, H, N), []
        for r in (slice(a, a + step) for a in range(0, T, step)):
            sc = self.scores(q[r], ik, w[r], pos[r], ipos)
            key = self._u32key(sc, self.xp.arange(N, device=q.device)[None, :].expand(sc.shape[0], -1))
            parts.append(self._finish_keys(self.xp.topk(key, min(K, N), dim=-1, sorted=False).values, ipos, pos[r], K))
        return tuple(self.xp.cat(c, 0) for c in zip(*parts))

    def _finish_keys(self, best, ipos, pos, K):
        """unique int64 keys [T, c] (_NONE = absent) -> (idx [T, K] long, valid [T, K] bool), padding idx 0 / False; valid = the key is present and visible to its row"""
        T, c = best.shape
        got = best != _NONE
        idx = self.xp.where(got, 0xFFFFFFFF - (best & 0xFFFFFFFF), self.xp.zeros(best.shape, dtype=self.xp.int64, device=best.device))
        valid = got & (ipos[idx] <= pos[:, None])
        if c < K:
            idx = self.xp.cat([idx, idx.new_zeros(T, K - c)], 1)
            valid = self.xp.cat([valid, valid.new_zeros(T, K - c)], 1)
        return idx, valid

    # ----------------------------------------------------------------------------------------------------------------- candidate collection
    def _cands_torch(self, q, ik, w, pos, ipos, lo, cap):
        """CPU / reference of the fused kernel: -> cs [T, cap] fp32, ci [T, cap] int32, cnt [T] int32 (the keys with visible score >= lo, ascending key order)"""
        T = q.shape[0]
        sc = self.chain(q, ik, w, pos, ipos)
        vis = ipos[None, :] <= pos[:, None]
        cond = vis & (sc >= lo[:, None])
        cnt = cond.sum(1).to(self.xp.int32)
        slot = self.xp.cumsum(cond.to(self.xp.int32), 1) - 1
        cs = self.xp.zeros(T, cap, dtype=self.xp.float32, device=q.device)
        ci = self.xp.zeros(T, cap, dtype=self.xp.int32, device=q.device)
        r, c = cond.nonzero(as_tuple=True)
        s = slot[r, c]
        keep = s < cap
        cs[r[keep], s[keep]] = sc[r[keep], c[keep]]
        ci[r[keep], s[keep]] = c[keep].to(self.xp.int32)
        return cs, ci, cnt

    # ----------------------------------------------------------------------------------------------------------------- driver
    def _sample_index(self, N, device, S=SAMPLE):
        """one key per group of S, at a hashed offset inside the group (no aliasing with a period of S)"""
        m = N // S
        j = self.xp.arange(m, device=device, dtype=self.xp.int64)
        off = ((j * 2654435761 + 40503) >> 7) % S
        return j * S + off

    def _bound(self, q, ik, w, pos, ipos, nvis, K, S):
        """per-row lower bound lo [T] fp32 (-inf: keep every visible key) from the scored sample. Any value is safe: the bound only prunes candidates, and a row it
        misleads is caught by its count or by L < lo and ranked whole. q and ik fp16 (_side) on a GPU"""
        T, N = q.shape[0], ik.shape[0]
        sidx = self._sample_index(N, q.device, S)
        m = int(sidx.shape[0])
        if m < 8:
            return self.xp.full((T,), float("-inf"), device=q.device)
        iks, ips = ik[sidx], ipos[sidx]
        if q.device.type != "cpu":
            ssc = self.kern.scores(q, iks, w, pos, ips)
            return self.kern.bound(self.kern.sample_scores(q, iks, w, pos, ips) if ssc is None else ssc, nvis, K)
        ssc = self.scores(q, iks.float(), w, pos, ips)                              # [T, m]
        mvis = (ips[None, :] <= pos[:, None]).sum(1).to(self.xp.float32)
        mu = K / nvis.clamp(min=1).to(self.xp.float32) * mvis
        r = self.xp.ceil(mu + SIGMA * self.xp.sqrt(mu) + 8).clamp(max=m).to(self.xp.long)
        top = self.xp.topk(ssc, min(_plan.bound_rank(K, S), m), dim=1).values
        lo = self.xp.gather(top, 1, (r - 1).clamp(0, top.shape[1] - 1)[:, None])[:, 0]             # r-th largest sample score per row
        return self.xp.where((r >= mvis.to(self.xp.long)) | (nvis <= K), self.xp.full_like(lo, float("-inf")), lo)

    def _in_range(self, x):
        """the device scalar that brings x into the fp16 range: 1, or a power of two when |x| reaches 6e4. The scores are homogeneous in q and in
        the keys and a power of two is exact, so the filter on scaled operands orders the keys like the scores; the exact pass reads x as given."""
        lo, hi = self.xp.aminmax(x)
        big = self.xp.maximum(-lo, hi)
        one = self.xp.ones_like(big)
        return self.xp.where(big < 6.0e4, one, self.xp.ldexp(one, 15 - self.xp.frexp(big).exponent))

    def _side(self, x):
        """one operand of the filter: (xh = fp16(x) in the fp16 range, |x|, |x - xh|), the lengths over the last axis"""
        return self.kern.fp16_bounds(x, self._in_range(x))

    def _select_filtered(self, q, ik, w, pos, ipos, nvis, K, S, cap, keys, qs):
        """ids [T, K] int32 ascending (-1 past the last) of the K best keys of each row, from fp16 matrix-unit scores and interval arithmetic. A candidate n has an fp16
        score a_n and a rigorous error bound b_n, so its exact fp32 score lies in [a_n - b_n, a_n + b_n] = [lb_n, ub_n]. With L = the K-th largest lb and U = the
        (K+1)-th largest ub: a key with ub < L is out, a key with lb > U is in, and only the keys in between are scored again in fp32 (the bits of the dense
        score), ordered by (score desc, earlier key). A row with more candidates than cap, fewer than K or L < lo is ranked from all its keys in the same launch.
        b(t, n) = aq_t kn_n + (aq_t + bq_t) ekn_n + 2^-15 bq_t kn_n (x 1.0625 in the kernel), with qh = fp16(q), kh = fp16(ik), dq = q - qh, dk = ik - kh:
          |q.k - qh.kh| <= |dq||k| + |q||dk| + |dq||dk| (Cauchy-Schwarz per head, |.| = L2 norm); the 2^-15 term covers the fp32 accumulation of both paths (<= 2^-16 of
          sum |q_d k_d| <= |q||k|). Subnormal fp16 roundings are inside dq / dk (they are the true residuals). aq = sum_h |w_h||dq_h|, bq = sum_h |w_h||q_h|,
        kn = |k|, ekn = |dk|. keys = _side(ik), qs = _side(q); lo, lb and ub are in their units"""
        (kh, kn, ekn), (qh, qn, eqn), aw = keys, qs, w.abs()
        rows = tuple((aw * x).sum(1).contiguous() for x in (eqn, qn))
        lo = self._bound(qh, kh, w, pos, ipos, nvis, K, S)
        got = self.kern.candidates(qh, kh, w, rows, (kn, ekn), lo, nvis, cap)
        if got is None:                                                  # widths without a matrix kernel of their own
            lb = self.xp.empty((q.shape[0], cap), dtype=self.xp.float32, device=q.device)
            ub, ci, cnt = self.kern.collect(qh, kh, w, pos, ipos, lo, cap, "fp16", (*rows, kn, ekn, lb), qh=qh, kh=kh)
            got = ub, lb, ci, cnt
        return self.kern.pick(q, ik, w, *got, lo, nvis, K)

    def pick_rows(self, q, ik, w, pos, ipos, K, *, S: int = SAMPLE, cap: int | None = None, rows: int | None = None):
        """`topk_rows` as the kernels write it: ids int32 [T, K] ascending, -1 past the last; None: not on a GPU, or a context short enough to rank whole"""
        T, N = q.shape[0], ik.shape[0]
        cap = int(cap or _plan.capacity(K, S))
        if q.device.type == "cpu" or _plan.exact_only(N, cap, S) or not self.kern.ready():
            return None
        nvis = self.xp.searchsorted(ipos.contiguous(), pos.contiguous(), right=True)
        rows = int(rows or _plan.chunk_rows(T, N, S))
        keys, qs = self._side(ik), self._side(q)
        ids = [self._select_filtered(q[r], ik, w[r], pos[r], ipos, nvis[r], K, S, cap, keys, [x[r] for x in qs]) for r in (slice(a, a + rows) for a in range(0, T, rows))]
        return ids[0] if len(ids) == 1 else self.xp.cat(ids, 0)

    def topk_rows(self, q, ik, w, pos, ipos, K, *, S: int = SAMPLE, cap: int | None = None, rows: int | None = None):
        """exact DSA top-K of every row. q [T, H, d] fp32, ik [N, d] fp32, w [T, H] fp32, pos [T], ipos [N] (non-decreasing). -> (idx [T, K] long, valid [T, K] bool)"""
        ids = self.pick_rows(q, ik, w, pos, ipos, K, S=S, cap=cap, rows=rows)
        if ids is not None:
            return ids.clamp(min=0).to(self.xp.long), ids >= 0
        T, N = q.shape[0], ik.shape[0]
        cap = int(cap or _plan.capacity(K, S))
        if q.device.type != "cpu" or _plan.exact_only(N, cap, S):
            return self.exact_rows(q, ik, w, pos, ipos, K)
        nvis = self.xp.searchsorted(ipos.contiguous(), pos.contiguous(), right=True)
        rows = int(rows or _plan.chunk_rows(T, N, S))
        best, oks = [], []
        for r in (slice(a, a + rows) for a in range(0, T, rows)):
            nv = nvis[r]
            lo = self._bound(q[r], ik, w[r], pos[r], ipos, nv, K, S)
            cs, ci, cnt = self._cands_torch(q[r], ik, w[r], pos[r], ipos, lo, cap)
            oks.append((cnt >= self.xp.clamp(nv, max=K).to(self.xp.int32)) & (cnt <= cap))
            col = self.xp.arange(cap, device=q.device)[None, :]
            key = self.xp.where(col < cnt.clamp(max=cap)[:, None], self._u32key(cs, ci), self.xp.full_like(ci, _NONE, dtype=self.xp.int64))
            best.append(self.xp.topk(key, min(int(K), cap), dim=1, sorted=False).values)
        idx, valid = self._finish_keys(self.xp.cat(best, 0), ipos, pos, K)
        bad = (~self.xp.cat(oks, 0)).nonzero(as_tuple=True)[0]           # host arrays: nothing to wait for
        if bad.numel():
            idx[bad], valid[bad] = self.exact_rows(q[bad], ik, w[bad], pos[bad], ipos, K)
        return idx, valid
