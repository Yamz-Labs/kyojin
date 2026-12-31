"""The one sampler of the engine, written once for torch tensors and numpy arrays (`xp`: where / clip / amax / sum share a spelling).
target_probs(x, sp): logits [M, V] / [V] -> float32 probabilities of plain sampling (temperature, top_k, min_p, top_p); only the k-th value,
the softmax and the nucleus cut differ per array kind (numpy: the bit-exact candidate cut of spec/sampler.py).
target_row: the target's own draw after each row of a verify pass, with the noise a plain step would draw that position with (Pick.ahead). A drafter gives one
token a row, so the exact speculative rule (Leviathan / Chen) is "accept the draft while it equals the draw": the text is plain sampling's, whatever was drafted.
On mlx rows `flag(device bool)` is an optional
hook that receives each cut-ambiguity bit (top_k tie, min_p edge, top_p scan drift) so the picker can hand a near-boundary draw to the exact numpy
host rule with the same uniform; Pick draws from it (seeded stream bit-equal to its host rule, Gumbel-Max kernel on unseeded GPU rows)."""
from __future__ import annotations

import functools
import importlib
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from kyojin_core.graph.token_guard import NO_TOKEN, draw_valid, token_argmax
from kyojin_core import arrays
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.engine.sampler_params import law
from kyojin_core.graph.ops import get_ops, ops_of
from kyojin_core.spec.state_iface import HeadNeed
from kyojin_core.spec.tree import DraftTree

__all__ = ["deferred", "penalize", "seed_context", "target_probs", "sample_mx", "Pick", "make_pick", "host_rows", "sample_np",
           "pick_window", "sampled_spec", "race", "target_row", "host_row", "draws_tree", "SampledRows"]
EDGE = 2e-5                       # host fallback margin (fraction of the mass) around a CDF boundary (>= 10x the CDF error)
BLOCK = 1024                      # two-level CDF: per-block scans + a scan of the block sums
TOP = 1024                        # top_p candidates sorted on the device
REL = 1e-6                        # relative tolerance of the min_p / top_k thresholds (~8 fp32 ulps)
SCAN_ULP = 1.2e-7                 # per-rank drift bound of two fp32 sequential scans of values summing to <= 1
WINDOWS = (6.0, 8.0)              # logit windows of a screened min-p head: each is a captured program of its own (6: min_p >= 0.0025 at temperature 1)
HEAD_TOPK = 64                    # exact best rows of a screened top-k head: one captured program for every top_k up to it
TOPP_COUNTS = {"cand": 0, "full": 0}  # numpy top_p rows cut inside the candidates / through the full sort
COUNTS = {"draws": 0, "host": 0}  # process-wide: device draws / of which drawn on the host (boundary or ambiguous cut); MlxEngine /v1/stats


def _xp(x):
    kind = type(x).__module__.split(".")[0]
    return importlib.import_module(type(x).__module__) if kind != "numpy" and hasattr(x, "dtype") else np


def _lazy(xp) -> bool:
    """xp is the lazy-array library (mlx): nothing is computed until a host read"""
    return xp.__name__.endswith(".core")


def penalize(x, seen, sp):
    """float32 logits x [.., V] (numpy / torch / mlx) with the OpenAI presence / frequency and the repetition penalty of `sp` applied for the
    tokens of the last `sp.repeat_last_n` of `seen` (the prompt tail the engine seeded + what the request generated): x' = (x / r if x > 0 else
    x * r) - frequency * count - presence * (count > 0); then the excluded token of `sp.ban` (-inf). The counts are built once on the host; only
    the where / subtract differ per array kind (zero cost for a neutral request: target_probs does not call it)."""
    xp, V = _xp(x), x.shape[-1]

    def dev(a):
        return a if xp is np else xp.array(a) if xp.__name__.endswith(".core") else xp.as_tensor(a, device=x.device)
    ban = None
    if sp.ban:
        gen = seen[getattr(sp, "base", 0):]
        if len(gen) < len(sp.ban) and tuple(gen) == sp.ban[:len(gen)]:
            ban = sp.ban[len(gen)]
    if sp.numeric:
        n = int(getattr(sp, "repeat_last_n", 0))
        win = seen[-n:] if n > 0 else seen                               # the penalty window (Engine.submit seeds `seen` with the prompt)
        c = dev(np.bincount(np.asarray([t for t in win if 0 <= t < V], dtype=np.int64), minlength=V).astype(np.float32))
        hit, r = c > 0, float(sp.repetition_penalty)
        if r != 1.0:
            x = xp.where(hit, xp.where(x > 0, x / r, x * r), x)
        x = x - float(sp.frequency_penalty) * c - float(sp.presence_penalty) * xp.where(hit, 1.0, 0.0)
    if ban is not None and 0 <= ban < V:
        m = np.zeros(V, dtype=bool)
        m[ban] = True
        x = xp.where(dev(m), -np.inf if xp is np else float("-inf"), x)
    return x


def seed_context(sp, ids) -> None:
    """a penalized request's history starts as the tail of its prompt (window sp.repeat_last_n; 0 = generated tokens only, neutral = untouched)"""
    n = int(sp.repeat_last_n)
    if sp.numeric and n != 0 and not sp.seen:
        sp.seen.extend(int(t) for t in (ids[-n:] if n > 0 else ids))
        sp.base = len(sp.seen)


def _kth(xp, x, k: int):
    """the k-th largest value of each row [M, 1]"""
    if xp is np:
        return np.partition(x, x.shape[-1] - k, axis=-1)[:, x.shape[-1] - k][:, None]
    v = xp.topk(x, k)
    return xp.min(v, axis=-1, keepdims=True) if _lazy(xp) else v.values[:, -1:]


def target_probs(logits, sp, flag=None, exact=True, each=None, late=None):
    """[M, V] (or [V]) logits -> float32 probabilities of plain sampling with `sp`, same shape: one chain for every array kind.
    exact=True on torch: the exact law, no host read (a top_p cut without a small top_k sorts the whole row). exact=False: the TOP shortlist, no host
    read on any array kind; a row whose shortlist does not reach top_p is cut to it, and `flag` (when given) is told. late (a list, torch): the
    shortlist too, its "did not reach top_p" bit appended for a caller that reads the draw anyway and redraws exactly (deferred).
    each: one config per row (lazy arrays; same top_k and min_p, top_p cut on all rows or none): temperature / top_p become columns, one sort serves all"""
    xp = _xp(logits)
    lazy, amax = _lazy(xp), xp.max if _lazy(xp) else xp.amax
    x = np.asarray(logits, dtype=np.float32) if xp is np else logits.astype(xp.float32) if lazy else logits.float()
    one, V = x.ndim == 1, x.shape[-1]
    if getattr(sp, "penalized", False):
        x = penalize(x, sp.seen, sp)
    temp, top_p, k, min_p = law(sp)
    cut = top_p < 1.0
    if each:
        temp, top_p = (xp.array([law(s)[j] for s in each], dtype=xp.float32)[:, None] for j in (0, 1))
    x = x.reshape(-1, V) / temp
    if 0 < k < V:
        kth = _kth(xp, x, k)
        if flag:
            flag(xp.any((x != kth) & (xp.abs(x - kth) <= REL * xp.abs(kth))))
        x = xp.where(x < kth, float("-inf"), x)
    if xp is np or lazy:
        pr = xp.exp(x - amax(x, -1, keepdims=True))
        pr = pr / pr.sum(-1, keepdims=True)
    else:
        pr = xp.softmax(x, -1)
    if min_p > 0:
        thr = min_p * amax(pr, -1, keepdims=True)
        if flag:
            flag(xp.any(xp.abs(pr - thr) <= REL * thr))
        pr = xp.where(pr < thr, 0.0, pr)
        pr = pr.astype(np.float32) if xp is np else pr
    if cut:
        if xp is np:
            pr = _top_p_rows(pr, top_p)
        else:
            late = None if lazy else late
            pr, amb = nucleus(pr, top_p, k, exact if late is None else False)
            if late is not None and amb is not None:
                late.append(amb)
            if flag and amb is not None:
                flag(amb)
    pr = pr / pr.sum(-1, keepdims=True)
    return pr[0] if one else pr


def _gumbel_kernels():
    """backends/mlx_sampler: a lazy-library row draws on its Gumbel-Max kernels, every other device row on the array ops below"""
    return importlib.import_module("kyojin_core.backends.mlx_sampler")


def nucleus(pr, top_p: float, top_k: int = 0, exact: bool | None = True):
    """probabilities [.., V] (torch / mlx) with the nucleus kept, the rest 0 -> (probs, amb); rows are renormalised by the caller. The kept
    set is the host law: the descending prefix whose mass before a token is <= top_p. The TOP largest are sorted first: the cut lies inside
    them when their mass clears top_p by 1e-4 (room for the scan drift), or (torch) when top_k <= TOP left no other nonzero.
    torch, never a host read: exact=False takes the TOP candidates, amb = "a row's cut may lie outside them"; else the full sort.
    mlx: amb = a rank within the scan drift of top_p, and with exact=False "the cut is outside the candidates"; exact=True reads the coverage on
    the host and sorts the whole row when short; exact=None: the full sort."""
    xp, V = _xp(pr), pr.shape[-1]
    lazy = _lazy(xp)
    o = get_ops("mlx" if lazy else "torch")
    sure = not lazy and 0 < top_k <= TOP                             # lazy (mlx) always takes TOP candidates and flags a cut outside them
    K = top_k if sure else TOP

    def head(k):
        v, i = o.top_sorted(pr, k)
        return v, i, xp.cumsum(v, -1) - v

    def keep(v, i, before):
        amb = None
        if lazy:
            amb = xp.any(xp.abs(before - top_p) <= 1e-6 + SCAN_ULP * xp.arange(v.shape[-1], dtype=xp.float32))
        return o.put_along(xp.zeros_like(pr), i, xp.where(before <= top_p, v, 0.0), -1), amb

    short = sure or (exact is not None if lazy else exact is False)
    if short and V > (K if lazy else 2 * K):
        v, i, before = head(K)
        if sure:
            return keep(v, i, before)
        inside = xp.sum(v, -1) > top_p + 1e-4
        if not exact:
            out, amb = keep(v, i, before)
            return out, ~xp.all(inside) if amb is None else amb | ~xp.all(inside)     # outside -> the caller's exact draw
        if bool(inside.all()):                                       # mlx only (exact torch never takes the shortlist without `sure`)
            return keep(v, i, before)
    return keep(*head(V))


def _cdf(p, V):
    """fp32 CDF along the last axis with a two-level scan: error ~ (BLOCK + V / BLOCK) ulps instead of V ulps for a flat cumsum"""
    xp = _xp(p)
    if V <= BLOCK:
        return xp.cumsum(p, axis=-1)
    lead, nb = tuple(p.shape[:-1]), -(-V // BLOCK)
    q = xp.concatenate([p, xp.zeros((*lead, nb * BLOCK - V), dtype=p.dtype)], axis=-1) if nb * BLOCK != V else p
    inner = xp.cumsum(q.reshape(*lead, nb, BLOCK), axis=-1)
    bs = inner[..., -1]
    off = xp.cumsum(bs, axis=-1) - bs
    return (inner + off[..., None]).reshape(*lead, nb * BLOCK)[..., :V]


def _cdf_draw(p, u):
    """p [.., V] mx probability rows, u uniforms broadcastable to [.., 1] -> (token int32 [.., 1], margin [.., 1]) of the inverse-CDF draw, the index
    sample_np picks (searchsorted right). margin: distance of u * mass to the nearest boundary of the drawn interval, as a fraction of the mass"""
    xp, V = _xp(p), int(p.shape[-1])
    c = _cdf(p, V)
    total = c[..., -1:]
    thr = u * total
    t = xp.minimum(xp.sum(c <= thr, axis=-1, keepdims=True).astype(xp.int32), V - 1)
    last_nz = (V - 1) - xp.argmax((p > 0)[..., ::-1], axis=-1, keepdims=True).astype(xp.int32)
    tt = xp.where(xp.take_along_axis(p, t, axis=-1) > 0, t, last_nz)
    lo = xp.where(tt > 0, xp.take_along_axis(c, xp.maximum(tt - 1, 0), axis=-1), 0.0)
    return tt, xp.minimum(thr - lo, xp.take_along_axis(c, tt, axis=-1) - thr) / total


def sample_mx(p, u: float, edge: float = 0.0, amb=None):
    """inverse-CDF draw from a [V] mx probability row at uniform u in [0, 1): the index sample_np picks (searchsorted right), on the device.
    edge > 0 / amb: returns None when u * mass lies within edge * mass of a boundary of the drawn interval, or when amb (a device bool) is
    set; the caller then draws on the host."""
    xp = _xp(p)
    tt, margin = _cdf_draw(p, xp.array(u, dtype=xp.float32))
    flag = xp.array(0.0) if amb is None else amb.astype(xp.float32)
    r = np.array(xp.stack([tt[0].astype(xp.float32), margin[0].astype(xp.float32), flag]))   # one host read (token exact in fp32: V < 2^24)
    if (edge > 0 and not r[1] >= edge) or r[2] > 0:
        return None
    if np.isnan(r[1]):                                             # no probability mass: a non-finite logits row
        return NO_TOKEN
    return int(r[0])


def _gpu_gumbel(sp) -> bool:
    """True on an unseeded GPU request: the Metal Gumbel-Max kernel is available and the seeded numpy-exact stream is not requested."""
    if getattr(sp, "seed", None) is not None:
        return False
    try:
        return importlib.import_module("kyojin_core.backends.mlx_sampler").gpu_gumbel(sp)
    except Exception:                                              # noqa: BLE001
        return False


def _entropy(sp=None) -> int:
    """the request's seed, else a fresh one"""
    seed = getattr(sp, "seed", None)
    return int(seed) if seed is not None else int.from_bytes(os.urandom(7), "little")


class Pick:
    """the sampled token picker of one request, every engine: pick(logits [V] | [M, V]) -> the last row's token. The law is target_probs; where the row lives
    decides the stream:
      torch      a generator on the row's device (`gen`), the draw stays on the device (`dev`)
      mlx        unseeded on the GPU: the Gumbel-Max kernel over the key stream `krng`; else one uniform of `rng` through the device CDF, and the host rule with
                 the same uniform when the draw is near a boundary
      host       one uniform of `rng` through the float64 CDF; a seeded stream of numpy
    A penalized request records every token in sp.seen (what penalize reads) and has no lazy draw.
    ONE draw a position of the text, made in order and once (`ahead`), whichever pass reads the position first: a verify pass draws its rows with the noise
    of the positions they stand at, the round spends that of the tokens it emitted (`took`). A seed then has one text, drafted or not, however long the
    drafts were and whatever tree the pass read."""

    def __init__(self, sp):
        self.sp, self.host, self._gen, self._ahead, self._V, self.n = sp, 0, None, {}, 0, 0      # _V: the width of a noise row, known from the first draw; n: tokens drawn
        self.rng = np.random.default_rng(_entropy(sp))
        self.krng = np.random.default_rng(_entropy())
        self.penalized = bool(getattr(sp, "penalized", False))

    @functools.cached_property
    def gumbel(self) -> bool:
        """the Gumbel kernel serves this request (it has no penalty input)"""
        return not self.penalized and bool(_gpu_gumbel(self.sp))

    def gen(self, device):
        """the request's seeded torch generator"""
        if self._gen is None:
            from kyojin_core.backends.torch_sampler import seeded_generator
            self._gen = seeded_generator(device, _entropy(self.sp))
        return self._gen

    def ahead(self, kind: str, n: int, make) -> list:
        """the draws `kind` of the text's next n positions, those no pass asked for yet made now"""
        q = self._ahead.setdefault(kind, [])
        while len(q) < n:
            q.append(make())
        return q[:n]

    def took(self, n: int = 1) -> None:
        """the text went on by n tokens: their draws are spent"""
        self.n += n
        for q in self._ahead.values():
            del q[:n]

    def units(self, n: int) -> list:
        """the uniforms of the next n positions"""
        return self.ahead("unit", n, lambda: _Fixed(self.rng.random()))

    def noise(self, at, V: int, device):
        """torch [len(at), V]: the Exp(1) race of the positions `at` ahead. argmax(p / race) is torch.multinomial's own draw from the same generator"""
        from kyojin_core.backends.torch_sampler import race_row
        at, self._V = list(at), int(V)
        rows = self.ahead("race", max(at) + 1, lambda: race_row(V, self.gen(device)))
        return get_ops("torch").stack([rows[i] for i in at])

    def noise_of(self, ids, start=0, reach: int = 0):
        """ids [S, K]: the candidates of the S positions from `start` ahead (an int, or a device scalar of at most `reach`) -> [S, K] the Exp(1) race each will
        meet at its position. torch ids meet the race of this request's generator, host (numpy) ids the Gumbel keys of its verify rows; None where its draws
        are neither (no draw yet, or the host rule of a seeded request on a lazy array library)"""
        if isinstance(ids, np.ndarray):
            if not self.gumbel:
                return None
            return gumbel_race(ids.astype(np.int64), self.keys_for(range(int(start), int(start) + len(ids)))[:, 4:])
        if not self._V:
            return None
        o, S, dev = get_ops("torch"), ids.shape[0], ids.device
        rows = self.noise(range(S + int(reach)), self._V, dev)
        at = o.arange(0, S, dev) + start
        return rows[at[:, None], o.cast(ids, "int64")]

    def foresee(self, table, K: int, ab, start=0, reach: int = 0, noise=None):
        """draft_rank.foresee of a draft whose first token stands `start` positions ahead: the table with the noise its candidates will meet (noise: its
        noise_of, already read). The table itself where that noise is not known"""
        from kyojin_core.spec import draft_rank
        noise = self.noise_of(table[:, :K], start, reach) if noise is None else noise
        if noise is None:
            return table
        return draft_rank.foresee(np if isinstance(table, np.ndarray) else get_ops("torch").xp, table, K, noise, law(self.sp)[0], ab)

    def keys_for(self, at):
        """[len(at), 6] uint32 Gumbel keys of the positions `at` ahead: the reject kernel reads pair 4:6 of each row, a plain draw the pair itself"""
        at = list(at)
        ks = self.ahead("key", max(at) + 1, lambda: self.krng.integers(0, 2 ** 32, size=2, dtype=np.uint32))
        out = np.zeros((len(at), 6), dtype=np.uint32)
        out[:, 4:] = [ks[i] for i in at]
        return out

    def align(self, n: int) -> None:
        """the request has emitted n tokens: the draws of the positions another stream drew (a batch's plain rounds) are spent, the later ones keep their
        position. A draw a ranked draft looked at is neither moved to another position nor thrown away: whether a round reaches its position may depend on it"""
        if n > self.n:
            self.took(n - self.n)
        self.n = n

    def next_key(self):
        return tuple(int(x) for x in self.keys_for([0])[0, 4:])

    def _token(self, lg, late=None, exact=True):
        if arrays.on_host(lg):
            return None
        if _lazy(_xp(lg)):
            tok = _gumbel_kernels().token(lg, self)
        else:
            tok = race(lg, self.noise([0], lg.shape[-1], lg.device), self.sp, late, exact)
        if tok is not None:
            self.took()
            COUNTS["draws"] += 1
        return tok

    def dev(self, lg, late=None):
        """the draw as a 1-element device array, no host read (the caller reads all its lanes' tokens at once); None = no such path here: use pick(lg).
        late (a list): the caller reads the draw before anything uses it and runs the redraws appended here (deferred); without it the token may
        feed the next step unread, so the torch nucleus stays on its shortlist"""
        return None if self.penalized else self._token(lg, late, exact=late is not None)

    def __call__(self, lg) -> int:
        late = []
        tok = self._token(lg, late)
        if late:                                                  # one host read: the token and "the shortlist fell short"
            o, (bit, redo) = ops_of(lg), late[0]
            t, short = o.concat([o.cast(tok.reshape(-1), "int64"), o.cast(bit.reshape(1), "int64")]).tolist()
            t = int(redo()) if short else int(t)
        else:
            t = self._uniform(lg) if tok is None else int(tok)
        if self.penalized:
            self.sp.seen.append(t)
        return t

    def _uniform(self, lg) -> int:
        """one uniform of `rng` through the CDF of the last row"""
        u = self.units(1)[0]
        self.took()
        if arrays.on_host(lg):
            return sample_np(target_probs(host_rows(lg)[-1], self.sp), u)
        amb = [_xp(lg).array(False)]
        COUNTS["draws"] += 1

        def flag(a):
            amb[0] = amb[0] | a
        t = sample_mx(target_probs(lg.reshape(-1, lg.shape[-1])[-1], self.sp, flag, False), u.random(), EDGE, amb[0])
        if t is None:                                          # near a boundary / an ambiguous cut: the exact host rule, same uniform
            self.host += 1
            COUNTS["host"] += 1
            t = sample_np(target_probs(host_rows(lg)[-1], self.sp), u)
        return t


make_pick = Pick


def gumbel_race(ids, keys):
    """ids [S, K], keys [S, 2] uint32 -> [S, K] the Exp(1) race of each id under its position's key, the hash of ext/mlx/gumbel_sample (kj_draw_gumbel:
    g = -log race), so argmax(p / race) is the kernel's argmax(x / temperature + g)"""
    def mix(h):
        h = h ^ (h >> 16)
        h = h * np.uint32(0x7FEB352D)
        h = h ^ (h >> 15)
        h = h * np.uint32(0x846CA68B)
        return h ^ (h >> 16)
    keys = np.asarray(keys, np.uint32)
    with np.errstate(over="ignore"):
        h = mix(mix(np.asarray(ids).astype(np.uint32) * np.uint32(0x9E3779B1) + keys[:, :1]) + keys[:, 1:])
    return -np.log(((h >> 9).astype(np.float32) + np.float32(.5)) * np.float32(2.0 ** -23))


def race_topk(logits, noise, sp):
    """`race` under a top-k cut followed by a top-p one, on the k candidates alone: target_probs' law (the scores equal to the k-th count in the mass, as there)
    without its full-width passes"""
    o, V = ops_of(logits), noise.shape[-1]
    temp, top_p, k, min_p = law(sp)
    x = logits.float().reshape(-1, V)
    v, i = o.top_sorted(x, k)
    last = v[:, -1:]
    w = o.xp.exp((v - v[:, :1]) / temp)
    ties = (x == last).sum(-1, keepdims=True) - (v == last).sum(-1, keepdims=True)
    p = w / (w.sum(-1, keepdims=True) + ties * w[:, -1:])
    if min_p > 0:
        p = o.where(p < min_p * p[:, :1], 0.0, p)
    p = o.where(o.xp.cumsum(p, -1) - p <= top_p, p, 0.0)
    n = o.take_last(noise.reshape(-1, V), i)
    return draw_valid(o, p, lambda p: o.take_last(i, o.argmax(p / n, -1)[:, None])[:, 0])


def race(logits, noise, sp, late=None, exact=True):
    """torch logits [n, V] | [V] and the noise [n, V] of their positions (Pick.noise) -> [n] tokens, no host read. late: see deferred"""
    o = ops_of(logits)
    _, top_p, k, _ = law(sp)
    if 0 < k <= TOP and 2 * k < noise.shape[-1] and top_p < 1.0 and not getattr(sp, "penalized", False):
        return race_topk(logits, noise, sp)
    return deferred(lambda bits: draw_valid(o, target_probs(logits, sp, exact=exact, late=bits).reshape(noise.shape), lambda p: o.argmax(p / noise, -1)), late)


def deferred(draw, late=None):
    """draw(bits) -> device tokens, the exact-law check left to the caller's host read. late None: draw(None). Else draw on the shortlist and, when
    it took one, append (bit "a row fell short of top_p", redo) to `late`: redo() draws from the exact law with the same noise"""
    if late is None:
        return draw(None)
    bits = []
    out = draw(bits)
    if bits:
        late.append((bits[0], lambda: draw(None)))
    return out


# ---- numpy rows: the MLX engine's host round (Mac venvs have no torch) ----
def host_rows(x) -> np.ndarray:
    """an mx.array / numpy [.., V] logits block -> float32 [M, V] numpy (no torch)"""
    from kyojin_core import arrays
    a = arrays.of(x).host_f32(x)                                        # a framework array: its adapter's host copy (numpy: as is)
    return a.reshape(-1, a.shape[-1])


def _top_p_full(pr, top_p):
    i = np.argsort(-pr, axis=-1, kind="stable")
    v = np.take_along_axis(pr, i, -1)
    cut = (np.cumsum(v, -1) - v) > top_p
    np.put_along_axis(pr, i, np.where(cut, 0.0, v), -1)
    return pr


def _top_p_rows(pr, top_p):
    """the full stable-argsort nucleus cut, bit for bit, from the largest probabilities when the cut lies inside them.
    b = the TOP-th largest probability of the row; S = {p >= b} (every token tied with b included, so bf16 logits' exact ties are inside)
    is exactly the first |S| entries of the stable sort (larger p first, then ascending index). Ordered that way, the sequential float32
    cumsum over S and the cut flags are the full sort's own values. A row takes the full sort when |S| > 4 TOP (a huge tie) or when S's
    mass does not clear top_p by 1e-5 (a token past S could still be kept). b = 0 (top_k / min_p zeroed the tail): S = the nonzero
    tokens, zeros stay zero on both paths."""
    M, V = pr.shape
    T = TOP
    if T <= 0 or T >= V:
        TOPP_COUNTS["full"] += M
        return _top_p_full(pr, top_p)
    bs = -np.partition(-pr, T - 1, axis=-1)[:, T - 1]
    out = np.zeros_like(pr)
    for r in range(M):
        row = pr[r]
        idx = np.flatnonzero(row > 0) if bs[r] <= 0 else np.flatnonzero(row >= bs[r])     # ascending index
        if 0 < len(idx) <= 4 * T:                                   # none: a non-finite row, the full sort hands it on to sample_np's guard
            v = row[idx]
            o = np.argsort(-v, kind="stable")
            idx, v = idx[o], v[o]
            cs = np.cumsum(v)
            if bs[r] <= 0 or float(cs[-1]) > float(np.float32(top_p)) + 1e-5:
                out[r, idx] = np.where((cs - v) > top_p, 0.0, v).astype(pr.dtype)
                TOPP_COUNTS["cand"] += 1
                continue
        out[r] = _top_p_full(row[None].copy(), top_p)[0]
        TOPP_COUNTS["full"] += 1
    return out


class _Fixed:
    """a uniform already drawn, as the generator sample_np reads"""

    def __init__(self, u):
        self.random = lambda: u


def sample_np(p, rng) -> int:
    """inverse-CDF draw from a [V] probability row (a zero-probability token is never drawn)"""
    c = np.cumsum(np.asarray(p, dtype=np.float64))
    if not c[-1] > 0:                                              # a non-finite logits row
        return NO_TOKEN
    t = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
    if t >= len(c) or p[t] <= 0:
        t = int(np.flatnonzero(np.asarray(p) > 0)[-1])
    return t


def pick_window(picks):
    """what state_iface.head_pick takes for a pass read by these pickers (None = greedy): True = the best token of each row, a window W = every logit
    within W of it, a HeadNeed = a window and the k best (top-k laws: the whole distribution lives on them, any top_p / min_p), False = the full row.
    A min-p law at top_p 1 has a window; a grammar's pick, a penalty or a ban takes the full row"""
    out, topk = True, 0
    for pk in picks:
        if pk is None:
            continue
        sp = getattr(pk, "sp", None)
        if sp is None or hasattr(pk, "verify") or sp.constraint is not None or sp.penalized:
            return False
        temp, top_p, k, min_p = law(sp)
        w = None
        if top_p >= 1.0 and min_p > 0.0:
            need = temp * math.log(1.0 / min(min_p, 1.0))
            w = next((w for w in WINDOWS if need <= w), None)
        if w is not None:
            out = w if out is True else max(out, w)
        elif 0 < k <= HEAD_TOPK:
            topk = HEAD_TOPK
        else:
            return False
    return HeadNeed(0.0 if out is True else out, topk) if topk else out


# ---- the verify rows of a sampled request ----
def sampled_spec(pick) -> bool:
    """True when a sampled request (pick is not None) may draft: the picker exposes its Sampling + generator."""
    return pick is not None and getattr(pick, "sp", None) is not None and not getattr(pick.sp, "penalized", False)


def may_draft(pick) -> bool:
    """True when a request may draft, every engine: greedy (pick None), rejection-sampled, or under a grammar (pick.verify masks the verified rows).
    A penalized pick, or one without a Sampling, decodes plain."""
    return pick is None or sampled_spec(pick)


def draws_tree(pick) -> bool:
    """True when a request's verify pass may read a draft tree: greedy, or a free sampler. A grammar's pick follows ONE text"""
    return pick is None or (sampled_spec(pick) and not hasattr(pick, "verify"))


def target_row(logits, d, pick, late=None, at=None):
    """the target's SAMPLED token after each row of [next] + d, as a lazy device array [k + 1] (logits [>= k + 1, V], rows beyond are padding; d: k drafts, host
    ints or a device array), None = the host rule draws (a penalized request; a seeded one of a caller without `late`). Every row is drawn from its plain law with the noise of
    its position, without a look at the drafts: following the draft that equals the draw emits plain sampling's text. at: the position of each row (a draft tree's depths), else 0, 1, .. late: see deferred"""
    if arrays.on_host(logits):
        return None
    rows = range(len(d) + 1) if at is None else at
    if _lazy(_xp(logits)):
        if late is not None and _by_uniform(logits, pick):
            (row, bit), = _uniform_rows([(logits, d, pick, at)])
            late.append(bit)
            return row
        return _gumbel_kernels().target_row(logits, d, pick, rows)
    return race(logits[:len(rows)], pick.noise(rows, logits.shape[-1], logits.device), pick.sp, late)


def _by_uniform(logits, pick) -> bool:
    """the rows of this request are drawn by _uniform_rows: a lazy array library, no Gumbel kernel (a seed), no penalty"""
    return not arrays.on_host(logits) and _lazy(_xp(logits)) and hasattr(pick, "units") and not pick.gumbel and not pick.penalized


def _uniform_rows(jobs: list) -> list:
    """target_row of requests on a lazy array library that share top_k, min_p and "has a top_p cut", in one pass (a pass a request costs more than the
    host rule from 4 requests on): the device rule of their plain draws (Pick._uniform), every row at the uniform of its position, nothing read.
    jobs [(logits, drafts, pick, positions)] -> [(uint32 [rows], (bit, redo))]: a request with a row near a CDF boundary, or any ambiguous cut of the
    pass, is drawn again by the host rule (the caller's one read says so), same uniforms"""
    xp = _xp(jobs[0][0])
    ats = [list(range(len(d) + 1) if at is None else at) for _, d, _, at in jobs]
    us = [pick.units(max(at) + 1) for (_, _, pick, _), at in zip(jobs, ats)]
    xs = [lg.reshape(-1, lg.shape[-1])[:len(at)] for (lg, *_), at in zip(jobs, ats)]
    each = [pick.sp for (_, _, pick, _), at in zip(jobs, ats) for _ in at] if len(jobs) > 1 else None
    amb = [xp.array(False)]

    def flag(a):
        amb[0] = amb[0] | a
    p = target_probs(xs[0] if each is None else xp.concatenate(xs), jobs[0][2].sp, flag, False, each)
    tok, margin = _cdf_draw(p, xp.array([u[i].random() for u, at in zip(us, ats) for i in at], dtype=xp.float32)[:, None])
    out, lo = [], 0
    for job, at in zip(jobs, ats):
        n = len(at)
        COUNTS["draws"] += n

        def redo(job=job, n=n):
            COUNTS["host"] += n
            row = host_row(*job)
            return np.array(row + [-1] * (n - len(row)), np.int64)     # a chain stops at its first refused draft: the rows after it are not read
        out.append((tok[lo:lo + n, 0].astype(xp.uint32), (amb[0] | ~xp.all(margin[lo:lo + n] >= EDGE), redo)))
        lo += n
    return out


def host_row(logits, d, pick, at=None):
    """target_row on the host. A chain (at None) stops at the first draw that is not its draft: no row after it is read"""
    rows = host_rows(logits)
    if at is not None:
        us = pick.units(max(at) + 1)
        return [sample_np(target_probs(rows[j], pick.sp), us[i]) for j, i in enumerate(at)]
    out = []
    for j, u in enumerate(pick.units(len(d) + 1)):
        out.append(sample_np(target_probs(rows[j], pick.sp), u))
        if j < len(d) and out[-1] != int(d[j]):
            break
    return out


HOST_LANES = 8        # threads of the host draws of one round


@functools.lru_cache(maxsize=1)
def _host_pool():
    return ThreadPoolExecutor(HOST_LANES, thread_name_prefix="kyojin-draw")


def host_draws(jobs: dict) -> dict:
    """{request: (logits rows, drafts, pick, positions)} -> {request: its target row} by the host rule, the requests drawn side by side (numpy holds no
    interpreter lock on [V] rows). Each draws from its own pick alone, so the tokens are those of one request after another. The rows are read
    from the device here, on the caller's thread."""
    if len(jobs) < 2:
        return {j: host_row(*job) for j, job in jobs.items()}
    rows = [(host_rows(lg), *job) for lg, *job in jobs.values()]
    return dict(zip(jobs, _host_pool().map(lambda job: host_row(*job), rows)))


class SampledRows:
    """run_batch's sampled rule: tokens(v, token_lists, i) = the target's token after each row of request i, so the walk accepts a draft exactly when the target
    draw equals it. picks[i] None = argmax. All the device draws of a round (and its greedy rows) are read
    in ONE host sync."""

    def __init__(self, picks: list):
        self.picks, self.draws = picks, {}

    def round(self, logits, token_lists, behind=None) -> dict:
        """{request: its target row} of the requests drawn on the device. behind(row): what is queued once the row of a lone request is drawn on a torch
        device, before the host reads it (the next draft); a row drawn again after that read (`late`) is the caller's to notice"""
        out = {j: pk.verify(logits[j], t[1:]) for j, (pk, t) in enumerate(zip(self.picks, token_lists)) if hasattr(pk, "verify")}      # duck: a grammar's pick
        rows, late, greedy, host, seeded = {}, {}, [], {}, {}
        for j, (pk, t) in enumerate(zip(self.picks, token_lists)):
            if j in out:
                continue
            if pk is None:
                if not arrays.on_host(logits[j]):
                    greedy.append(j)
                continue
            bits = []
            at = t.depth if isinstance(t, DraftTree) else None
            if _by_uniform(logits[j], pk):
                _, top_p, k, min_p = law(pk.sp)
                seeded.setdefault((top_p < 1.0, k, min_p), {})[j] = (logits[j][:len(t)], t[1:], pk, at)
                continue
            r = target_row(logits[j][:len(t)], t[1:], pk, bits, at)
            if r is not None:
                rows[j] = r
                if bits:
                    late[j] = bits[0]
            else:                                                 # the host rule
                host[j] = (logits[j], t[1:], pk, at)
        for jobs in seeded.values():
            for j, (rows[j], late[j]) in zip(jobs, _uniform_rows(list(jobs.values()))):
                pass
        out.update(host_draws(host))
        if not rows:                                              # no sampled row to read: tokens() reads each greedy slot itself
            return out
        for j in greedy:
            rows[j] = token_argmax(logits[j][:len(token_lists[j])])
        xs = list(rows.values())
        if late:                                                   # torch: the "shortlist fell short" bits ride on the same read
            o = ops_of(xs[0])
            xs = [o.cast(x, "int64") for x in (*xs, *(bit.reshape(1) for bit, _ in late.values()))]
        flat, at = xs[0] if len(xs) == 1 else arrays.of(xs[0]).concat(xs), 0
        if behind is None or len(rows) > 1:
            flat = flat.tolist()
        else:
            read = get_runtime("torch").read_later(flat)          # its copy goes before what follows
            behind(rows[0])
            flat = read()
        for j in rows:
            n = len(token_lists[j])
            out[j], at = [int(x) for x in flat[at:at + n]], at + n
        for j, short in zip(late, flat[at:]):
            if short:
                out[j] = [int(x) for x in late[j][1]().tolist()]
        return out

    def took(self, i: int, n: int) -> None:
        """request i went on by n tokens (a grammar's pick follows its own text)"""
        pk = self.picks[i]
        if pk is not None and not hasattr(pk, "verify"):
            pk.took(n)

    def tokens(self, v, token_lists, i: int):
        if i == 0:                                                 # the walk reads the requests in order: a new round
            self.draws = self.round(v.logits, token_lists)
        pk, t = self.picks[i], token_lists[i]
        if i in self.draws:
            return self.draws[i]
        if pk is None:
            return [int(x) for x in token_argmax(v.logits[i][:len(t)]).tolist()]
        return host_row(v.logits[i], t[1:], pk)
