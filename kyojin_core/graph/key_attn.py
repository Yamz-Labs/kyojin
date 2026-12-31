# SPDX-License-Identifier: MIT
"""Attention of T query rows over the K keys each row selected (graph/tokidx, qsa_allow.KeyAllow), on every array library: never a [T, N] mask.
The op table supplies the launches: `key_rows` (a kernel that reads the keys in place, None = not covered) and `key_attend` (the keys gathered per row)."""
from __future__ import annotations

ROW_ELEMS = 1 << 27     # gathered K / V elements per row block (fp16: 256 MB per array)


def attend_keys(o, q, k, v, idx, valid, scale, sinks=None, pos_q=None, pos_k=None, window=0):
    """q [T, Hq, D], k / v [N, Hkv, D], idx [T, K] key ids, valid bool [T, K] (False = padding), Hq % Hkv == 0; sinks [Hq]: one extra softmax logit per
    head, no value; window: keep pos_q - pos_k[idx] < window. -> [T, Hq, D] in q's dtype."""
    if not window or pos_q is None:
        pos_q, pos_k, window = None, None, 0
    y = o.key_rows(q, k, v, idx, valid, scale, sinks, pos_q, pos_k, window)
    if y is not None:
        return y
    def rows(q, ids, ok, pos_q):
        if window:
            ok = ok & ((pos_q[:, None] - pos_k[ids]) < window)
        return o.key_attend(q, k, v, ids, ok, scale, sinks)

    T, step, out = q.shape[0], max(1, ROW_ELEMS // max(1, idx.shape[1] * k.shape[1] * k.shape[2])), []
    if T <= step:
        return rows(q, idx, valid, pos_q)
    for r in range(0, T, step):
        o.next_block(out, rows(q[r:r + step], idx[r:r + step], valid[r:r + step], pos_q[r:r + step] if window else None))      # two blocks of gathered copies
    return o.concat([y for y, in out], 0)


def attend_selected(o, q, k, v, allow, scale, **kw):
    """attend_keys under `allow` when it lists keys for each of the T rows over exactly the N keys of k; None = another kind of selection, the dense mask"""
    if not hasattr(allow, "valid") or allow.idx.ndim != 2 or allow.idx.shape[0] != q.shape[0] or int(allow.n) != k.shape[0]:
        return None
    dev = o.device_of(q)
    return attend_keys(o, q, k, v, o.to(allow.idx, dev), o.to(allow.valid, dev), scale, **kw)
