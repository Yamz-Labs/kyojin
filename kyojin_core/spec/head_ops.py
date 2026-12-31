# SPDX-License-Identifier: MIT
"""Draft / MTP / spec head composition written ONCE for every backend: host-side gates plus the block drafter, rnn_hidden chain and MTP chain bodies
over an OpTable `o` (graph/ops.py). A head `h` supplies only the kernel hooks named in each function; no framework import here."""
import math

from kyojin_core.spec.draft_rank import foreseen
from kyojin_core.spec.heads.rnn_math import gru_step

FEED_CHUNK = 2048                                                       # context rows fed per head pass
def feed_chunks(total: int): return [(a, min(a + FEED_CHUNK, total)) for a in range(0, total, FEED_CHUNK)]
def ring_tail(T: int, R: int) -> int: return max(0, T - R)              # first of T fed rows that fits a ring of R slots
def unpack_rows(rows, n: int) -> tuple: return tuple([(float if i % 2 else int)(v) for v in r][:n] for i, r in enumerate(rows))  # [tok, prob, (alt tok, alt prob)]
def unpack_many(rows, n: int) -> tuple: return tuple([[(float if i else int)(v) for v in r[:n]] for r in rr] for i, rr in enumerate(rows))  # (tokens, probs) per slot
def gate(depth, cap: int, pos=None, n_ctx=0, N=None):  # -> (drafts to make: min(depth, cap), 0 when pos != n_ctx or N == 0; the empty result)
    n = min(int(depth), int(cap))
    return (0 if n <= 0 or N == 0 or (pos is not None and int(pos) != int(n_ctx)) else n), (([[] for _ in range(N)], [[] for _ in range(N)]) if N is not None else ([], []))
class DraftTokens:  # draft() of a head that drafts with confidences: the tokens of draft_conf()
    def draft(self, st, anchor: int, pos: int, depth: int) -> list[int]: return self.draft_conf(st, anchor, pos, depth)[0]
def sure(toks, ps) -> tuple:
    """(drafts, probabilities) up to the first probability that is not finite: a head that computed NaN has no draft to verify, the round goes on with what
    came before it, plain when nothing did. No probabilities (a head without a confidence): the drafts as they are"""
    n = next((j for j, p in enumerate(ps or ()) if not math.isfinite(p)), None)
    return (toks, ps) if n is None else (list(toks)[:n], list(ps)[:n])


def flush_together(drafters) -> None:
    """the queued context rows of several drafters over one head through it in one pass (head.feed_together) where the head has one; what it does not
    take goes through at its owner's next read of its context (ContextDrafter.flush)"""
    heads = {}
    for d in drafters:
        behind = getattr(getattr(d, "head", None), "fed_behind", None)
        if behind is not None and len(getattr(d, "_pend", None) or ()) == 1 and behind(d._st, d._pend_n):
            d.drop_pending()                                              # fed behind the verify pass that kept them (one round's rows: more may only add up to its count)
        if getattr(d, "_pend", None) and getattr(getattr(d, "head", None), "feed_together", None) is not None:
            heads.setdefault(id(d.head), []).append(d)
    for ds in heads.values():
        if len(ds) > 1:
            for i in ds[0].head.feed_together([d._st for d in ds], [d._pend for d in ds]):
                ds[i].drop_pending()


def batch_propose(drafters, depth: int):
    """LoopBatchDraft hook of the block drafter: the drafts of N slots over ONE shared head in one block pass
    (head.draft_conf_many) -> (tokens per slot, probabilities per slot); None when the slots do not share a head. A slot out of step drafts nothing."""
    h = drafters[0].head
    if any(getattr(d, "head", None) is not h for d in drafters):
        return None
    flush_together(drafters)
    sts = [d.state for d in drafters]
    live = [i for i, d in enumerate(drafters) if d.ids and len(d.ids) - 1 == int(sts[i].n_ctx)]
    toks, ps = [[] for _ in drafters], [[] for _ in drafters]
    if live and depth > 0:
        picks = [getattr(drafters[i], "ranker", None) for i in live]      # sampled lanes: each draft is ranked with its own request's noise
        rank = getattr(h, "rank_with", None)                  # a head without it drafts its top-1, as the lone run does
        ranked = rank is not None and any(p is not None for p in picks)
        if rank is not None:
            rank(*picks)                                      # an all-greedy batch too: a lone run's sampler may still be armed on the shared head
        try:
            t, p = h.draft_conf_many([sts[i] for i in live], [drafters[i].ids[-1] for i in live], [len(drafters[i].ids) - 1 for i in live], depth)
            if ranked:
                for j, i in enumerate(live):
                    drafters[i].shown = h.shown(j)
        finally:
            if ranked:
                rank()                                                    # a pass that failed too: the head is shared
        for j, i in enumerate(live):
            toks[i], ps[i] = t[j], p[j]
            drafters[i].stats["calls"] += 1
            drafters[i].stats["drafted"] += len(t[j])
    return toks, ps


def top1_conf(o, lg):
    """(argmax, its softmax probability) over the last axis of fp32 logits: the confidence the spec policy calibrates"""
    t = o.argmax(lg, -1)
    return t, o.exp(o.take_along(lg, t[..., None], -1)[..., 0] - o.logsumexp(lg, -1))


def top_pairs(o, lg, top: int) -> list:
    """[ids, softmax probabilities] of each of the `top` best candidates over the last axis, flat: a draft tree's alternatives (spec/tree.py)"""
    if not top:
        return []
    ids, lse = o.top_any(lg, top), o.logsumexp(lg, -1)
    ps = o.exp(o.take_along(lg, ids, -1) - lse[..., None])
    return [x[..., r] for r in range(top) for x in (ids, ps)]


def draft_chain(pick, step, y, depth: int) -> list:
    """the MTP draft chain: pick(y) -> draft, step(draft, y, j) -> the next rows; -> the drafts of `depth` steps (no step after the last)"""
    out = []
    for j in range(int(depth)):
        out.append(pick(y))
        if j + 1 < int(depth):
            y = step(out[-1], y, j)
    return out


def keep_taps(kp: list, p0: int, H, keep: int) -> None:
    """the kept verified trunk taps [(row0, [T, D])], rows ascending, by reference: H [T, D] of rows p0 .. p0 + T - 1 replaces the rows kept at
    p0 or later (a rewind); chunks ending more than `keep` rows behind the newest row are dropped"""
    T = int(H.shape[0])
    if T <= 0:
        return
    while kp and kp[-1][0] >= p0:
        kp.pop()
    if kp and kp[-1][0] + int(kp[-1][1].shape[0]) > p0:
        q0, G = kp[-1]
        kp[-1] = (q0, G[:p0 - q0])
    kp.append((int(p0), H))
    while kp[0][0] + int(kp[0][1].shape[0]) <= p0 + T - keep:
        kp.pop(0)


def tap_row(kp: list, j: int):
    """the kept tap of row j [1, D] (keep_taps), None = not held"""
    for q0, G in reversed(kp):
        if q0 <= j < q0 + int(G.shape[0]):
            return G[j - q0:j - q0 + 1].reshape(1, -1)
    return None


def mtp_input(o, be, toks, h, embed, enorm, hnorm, eps: float, off: float = 0.0):
    """the MTP layer's input pair, cat[rms(embed(toks), enorm), rms(h, hnorm)] (the eh_proj / fc input)"""
    kw = {"weight_offset": off} if off else {}
    en = be.rmsnorm(be.embed(toks, norm_eps=0.0, table=embed), eps=eps, weight=enorm, **kw)
    return o.concat([en, be.rmsnorm(o.cast_like(h, en), eps=eps, weight=hnorm, **kw)], -1)


def group_conv(o, x, base, dyn, gs: int, nb=None, side: int = 0):
    """grouped dynamic causal convolution along the block rows: out[t] = sum_i (base[i] + dyn[t, side, i]) * x[t - i]; x [R, D] = N stacked blocks of nb rows
    (default one block): the shift never crosses from one block into the next. base [KS, D], dyn [R, sides, KS, D / gs]"""
    R, D = x.shape
    B = int(nb) if nb else R
    y = o.group_conv(x, base, dyn, gs, B, side)               # one launch on a card
    if y is not None:
        return y
    N, G = R // B, D // gs
    xb = x.reshape(N, B, G, gs)
    out = o.zeros_like(xb)
    for i in range(base.shape[0]):
        vals = xb if i == 0 else o.concat([o.zeros_like(xb[:, :i]), xb[:, :-i]], 1)
        out = out + (o.cast_like(base[i].reshape(1, 1, G, gs), x) + dyn[:, side, i].reshape(N, B, G, 1)) * vals
    return out.reshape(R, D)


def _conv_prepare(o, h, x, base, kp, gs, nb):
    """-> (input convolved with base[0] + side 0 of its predicted kernels, the predicted kernels [R, 2, KS, D / gs]: side 1 is the output's)"""
    R, D = x.shape
    dyn = h._proj(x, kp).reshape(R, 2, base[0].shape[0], D // gs)
    return group_conv(o, x, base[0], dyn, gs, nb), dyn


def context_rows(o, h, taps, p0):
    """taps [T, n_taps * D] at positions p0 .. -> per layer (i, k [NKV, T', HD], v [NKV, T', HD], lo): the rows lo .. T - 1 that fit its ring.
    Hooks: h._ctx(taps, w), h._proj(x, w), h._norm(x, w)."""
    T = taps.shape[0]
    kv = h._proj(h._norm(h._ctx(taps, h.fc), h.hnorm), h.w_ctx)
    kvd = h.NKV * h.HD
    for i, ly in enumerate(h.layers):
        k = kv[:, (2 * i) * kvd:(2 * i + 1) * kvd].reshape(T, h.NKV, h.HD)
        v = kv[:, (2 * i + 1) * kvd:(2 * i + 2) * kvd].reshape(T, h.NKV, h.HD)
        k = o.permute(o.rope_tnh(h._norm(k, ly.kn), h.theta, p0), 1, 0, 2)
        lo = ring_tail(T, ly.R)
        yield i, k[:, lo:], o.permute(v, 1, 0, 2)[:, lo:], lo


def block_forward(o, h, x, a, N: int, ring, take=None, block=None):
    """one block pass of N sessions of `block` rows each (None: the trained block): x = the embedded [N * B, D] rows, a[n] the position of session n's anchor (host ints or a device tensor;
    zero host syncs inside the N loop, so the whole pass captures into one device graph), ring(n, i) -> (k, v, pos) of its layer i
    -> (logits [N, rows, V], final hidden rows [N, rows, D]); rows = the whole block (sample_from_anchor) or rows 1.., the first `take` of them: the
    drafts that can be verified. The row-wise work runs on the stacked rows; attention reads each session's own context, in one launch for every session
    where the table has it (o.draft_attend_sessions). Hooks: h._proj, h._norm, h._glu(a, b), h._attend(q, k, v, ck, cv, ok), h._logits.
    Masks: context strictly before the anchor; a causal sliding layer clips each query row to its window; causal layers see block rows j <= i."""
    B, NH, NKV, HD = block or h.block, h.NH, h.NKV, h.HD
    qd, kvd = NH * HD, NKV * HD
    jj = o.arange_like(B, x)
    at = None                                                           # the anchors and every row's position, on the device
    if o.draft_attends():
        at = a if o.is_tensor(a) else o.as_long([int(p) for p in a], o.device_of(x))
        every = (at[:, None] + jj[None, :]).reshape(-1)
    for i, ly in enumerate(h.layers):
        y = h._norm(x, ly.inn)
        if ly.conv is not None:
            gs, ab, akp, mb, mkp = ly.conv
            y, adyn = _conv_prepare(o, h, y, ab, akp, gs, B)
        qkv = h._proj(y, ly.wq)
        q = h._norm(qkv[:, :qd].reshape(N, B, NH, HD), ly.qn)
        k = h._norm(qkv[:, qd:qd + kvd].reshape(N, B, NKV, HD), ly.kn)
        v = qkv[:, qd + kvd:].reshape(N, B, NKV, HD)
        y = None
        if at is not None:
            qr, kr = (o.rope_tnh(t.reshape(N * B, t.shape[2], HD), h.theta, every).reshape(N, B, t.shape[2], HD) for t in (q, k))
            y = o.draft_attend_sessions(qr, kr, v, [ring(n, i) for n in range(N)], at, ly.window if ly.window and ly.causal else 0, h.ctx_window, ly.causal)
        if y is None:
            okb = o.broadcast(jj[None, :] <= (jj[:, None] if ly.causal else B), (B, B))
            outs = []
            for n in range(N):
                ck, cv, cp = ring(n, i)
                qpos = o.cast(jj + a[n], "float32")
                ok = (cp[None, :] >= 0) & (cp[None, :] < qpos[0])
                if ly.window and ly.causal:
                    ok = ok & (cp[None, :] > qpos[:, None] - ly.window)
                if h.ctx_window:
                    ok = ok & (cp[None, :] >= qpos[0] - h.ctx_window)
                outs.append(h._attend(o.permute(o.rope_tnh(q[n], h.theta, a[n]), 1, 0, 2), o.permute(o.rope_tnh(k[n], h.theta, a[n]), 1, 0, 2),
                                      o.permute(v[n], 1, 0, 2), ck, cv, o.concat([o.broadcast(ok, (B, cp.shape[0])), okb], 1)))
            y = o.concat(outs, 0)
        y = h._proj(y, ly.wo)
        if ly.conv is not None:
            y = group_conv(o, y, ab[1], adyn, gs, B, 1)
        x = x + y
        y = h._norm(x, ly.post)
        if ly.conv is not None:
            y, mdyn = _conv_prepare(o, h, y, mb, mkp, gs, B)
        y = h._proj(h._glu(*h._halves(y, ly.wgu)), ly.wd)
        if ly.conv is not None:
            y = group_conv(o, y, mb[1], mdyn, gs, B, 1)
        x = x + y
    hid = h._norm(x, h.norm).reshape(N, B, -1)
    rows = hid if h.sfa else hid[:, 1:]
    if take is not None and take < rows.shape[1]:
        rows = rows[:, :take]
    nr = rows.shape[1]
    return h._logits(rows.reshape(N * nr, -1)).reshape(N, nr, -1), rows


def block_pick(o, h, lg, rows, anchors, steps=None, top: int = 0):
    """the head's selection rule (argmax | candidate selector | Markov bias chain), all sessions stepped together: lg [N, R, V], rows [N, R, D],
    anchors [N] -> [2, N, steps] fp32 (tokens, their probabilities).
    top: + the `top` best candidates of every step, [2 + 2 * top, N, steps] = tokens, probabilities, then (token, probability) per rank;
    a candidate selector gives its whole table instead (select_edges), and on a table that does not trace it always does: the chain is then read
    on the host (edges_of), no step's launches waiting for the step before.
    Hooks: h._topk(x, k), h._proj."""
    if h.kind == "selector" and (top or not o.TRACES):
        return select_edges(o, h, lg, rows, anchors, steps)
    at = o.take_last
    N, R = lg.shape[0], lg.shape[1]
    out = [[] for _ in range(2 + 2 * top)]
    if h.kind not in ("selector", "markov"):
        pr = o.softmax(lg, -1)
        ids = lg.argmax(-1)[..., None]
        alt = h._topk(lg, top) if top else None
        more = [x for r in range(top) for x in (alt[..., r], at(pr, alt)[..., r])]
        return o.stack([o.cast(x, "float32") for x in (ids[..., 0], at(pr, ids)[..., 0], *more)], 0)
    if h.kind == "selector":
        cand = h._topk(lg, h.sel_k)
        unary = at(lg, cand)
        hp = o.cast(h._proj(rows.reshape(N * R, -1), h.sel_hp), "float32").reshape(N, R, -1)
    prev = anchors
    for r in range(R if steps is None else min(steps, R)):
        if h.kind == "selector":
            c = cand[:, r]
            sc = unary[:, r] + (o.cast(h.sel_pred[prev], "float32")[:, None] * hp[:, r][:, None] * o.cast(h.sel_succ[c], "float32")).sum(-1)
        else:
            sc = lg[:, r] + o.cast(h.mk_w1[prev] @ h.mk_w2.T, "float32")
        if h.kind == "selector" and h.softcap > 0:
            sc = h.softcap * o.tanh(sc / h.softcap)
        s = sc.argmax(-1)[:, None]
        pr = o.softmax(sc, -1)
        prev = at(c, s)[:, 0] if h.kind == "selector" else s[:, 0]
        out[0].append(prev)
        out[1].append(at(pr, s)[:, 0])
        if top:
            alt = h._topk(sc, top)
            tok, p = at(c, alt) if h.kind == "selector" else alt, at(pr, alt)
            for r2 in range(top):
                out[2 + 2 * r2].append(tok[:, r2])
                out[3 + 2 * r2].append(p[:, r2])
    return o.stack([o.cast(o.stack(x, 1), "float32") for x in out], 0)


def select_edges(o, h, lg, rows, anchors, steps=None):
    """the candidate selector's whole table in one product, no step waiting for the one before it: [N, S, K + K * K] fp32 = the K candidates of every
    step, then the probability of each after each candidate of the step before (step 0: after the anchor, K equal rows). `edges_of` reads it"""
    N, S = lg.shape[0], lg.shape[1] if steps is None else min(steps, lg.shape[1])
    lg, K = lg[:, :S], h.sel_k
    cand = h._topk(lg, K)
    hp = o.cast(h._proj(rows[:, :S].reshape(N * S, -1), h.sel_hp), "float32").reshape(N, S, 1, -1)
    first = o.zeros((N, 1, K), cand.dtype, o.device_of(cand)) + o.cast_like(anchors, cand).reshape(N, 1, 1)
    pred = o.cast(h.sel_pred[o.concat([first, cand[:, :-1]], 1)], "float32") * hp                                       # [N, S, K, rank]
    sc = o.take_last(lg, cand)[:, :, None] + pred @ o.cast(h.sel_succ[cand], "float32").swapaxes(-1, -2)
    if h.softcap > 0:
        sc = h.softcap * o.tanh(sc / h.softcap)
    return o.concat([o.cast(cand, "float32"), o.softmax(sc, -1).reshape(N, S, K * K)], -1)


def tree_table(o, h, out, top: int):
    """a captured draft's output (block_pick with `top` candidates, one session) as the table a device-built tree reads (glue_ops.draft_tree) -> ([S, K + K | K * K], K)"""
    if h.kind == "selector":
        return foreseen(out[0], h.sel_k)[0], h.sel_k
    return o.concat([out[2::2, 0], out[3::2, 0]], 0).swapaxes(0, 1), top


def edges_of(table) -> tuple:
    """one session's host table [S, K + K * K] of select_edges -> (candidate ids [S, K], probabilities [S, K, K]): a spec/tree.Lattice"""
    K = int((1 + 4 * table.shape[-1]) ** 0.5) // 2
    return table[:, :K].astype("int64"), table[:, K:].reshape(-1, K, K)


def chains(table) -> list:
    """the host table [N, S, K + K * K] of select_edges -> [tokens [N][S], their probabilities [N][S]]: the best candidate after the one before, every
    session stepped together (spec/tree.Lattice.chain of each)"""
    N, S = table.shape[0], table.shape[1]
    K = int((1 + 4 * table.shape[-1]) ** 0.5) // 2
    ids, p = table[:, :, :K].astype("int64"), table[:, :, K:].reshape(N, S, K, K)
    at = list(range(N))
    a, toks, ps = [0] * N, [], []
    for d in range(S):
        row = p[at, d, a]
        a = row.argmax(-1)
        toks.append(ids[at, d, a])
        ps.append(row[at, a])
    return [[[int(x[n]) for x in toks] for n in at], [[float(x[n]) for x in ps] for n in at]]


def rnn_context_kv(o, h, x, dn, wkvc, knc, p0):
    """one layer's context rows x [T, H] at positions p0 .. -> (k, v) [T, NKV, HD] bf16. Hooks: h._mm."""
    kv = h._mm(o.rms32(x, dn, h.eps), wkvc)
    T, kvd = x.shape[0], h.NKV * h.HD
    k = o.rope_tnh(o.rms32(kv[:, :kvd].reshape(T, h.NKV, h.HD), knc, h.eps), h.theta, p0)
    return o.cast(k, "bfloat16"), o.cast(kv[:, kvd:].reshape(T, h.NKV, h.HD), "bfloat16")


def rnn_block(o, h, x, attend):
    """the rnn_hidden draft block over its rows x [B, H] -> final hidden rows. attend(l, layer, qkv) -> [B, NH * HD] is the backend's cache read;
    hooks: h._weights(layer) -> (inn, wqkv, wo, post, wgu, wd), h._mm, h._lin."""
    for l, ly in enumerate(h.layers):
        inn, wqkv, wo, post, wgu, wd = h._weights(ly)
        x = x + h._lin(attend(l, ly, h._mm(o.rms32(x, inn, h.eps), wqkv)), wo)
        gu = h._mm(o.rms32(x, post, h.eps), wgu)
        x = x + h._lin(o.silu(gu[:, :h.ff]) * gu[:, h.ff:], wd)
    return o.rms32(x, h.norm_w, h.eps)


def rnn_chain(o, h, c_hid, base, ctx, state, prev, i0: int, n: int):
    """n steps of the rnn_hidden low-rank token chain from step i0: prev [1], state [rank], ctx = the context vector, c_hid / base = the block's hidden
    rows / vocab base -> ([token], [its probability], state, prev); device values only (no host read: capturable in a graph).
    Hooks: h._w1(prev), h._mm, h._markov(latent) -> [V]."""
    toks, ps = [], []
    for i in range(i0, i0 + n):
        joint = o.concat([state, h._w1(prev), c_hid[i + 1], ctx], 0)[None]
        state, lat = gru_step(o, state, h._mm(joint, h.wj)[0] + h.bj, h.rank)
        lg = base[i] + h._markov(lat)
        prev = lg.argmax().reshape(1)
        toks.append(prev[0])
        ps.append(o.take_last(o.softmax(lg, -1), prev)[0])
    return toks, ps, state, prev
