"""Several sampled lanes on long texts, CPU: plain batch steps, drafted chains and drafted trees mixed at random follow the law of plain decoding.

Drafts are argmax, random, or the very draws to come (they read the noise ahead). The toy target reads the two tokens before, so the law is a
table of next-token probabilities. The negative controls reuse one draw on purpose (a round counts one token less than it emitted)."""
import math
import random

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_sampler as ts  # noqa: E402
from kyojin_core.engine import pick as pk_mod  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import sampler as rj  # noqa: E402
from kyojin_core.spec.tree import DraftTree  # noqa: E402

V, LEN = 5, 60
TABLE = torch.randn(V, V, V, generator=torch.Generator().manual_seed(3)) * 1.4
SAMPLINGS = [dict(temperature=1.0), dict(temperature=0.8, top_p=0.9), dict(temperature=1.0, min_p=0.08, top_k=4)]


def look(contexts):
    return torch.stack([TABLE[a, b] for a, b in contexts])


def draft(x, pick, rnd):
    """(the tokens of a chain or the tree, the target's logits after each row)"""
    how, ctx, d = rnd.random(), x[-2:], []
    for j in range(rnd.randrange(1, 5)):
        p = TABLE[ctx[-2], ctx[-1]]
        y = (int(p.argmax()) if how < 0.4 else rnd.randrange(V) if how < 0.6
             else int(rj.race(p[None], pick.noise([j], V, "cpu"), pick.sp)[0]))
        d.append(y)
        ctx = ctx + [y]
    if rnd.random() < 0.5:
        chain = [x[-1], *d]
        return chain, look([(x[:-1] + chain[:r + 1])[-2:] for r in range(len(chain))])
    tree = DraftTree(x[-1])
    tree.add(0, (d[0] + 1) % V, 0.0)                               # a branch beside the drafted one
    at = 0
    for y in d:
        at = tree.add(at, y, 0.0)
    contexts = []
    for r in range(len(tree)):
        path, q = [], r
        while q >= 0:
            path.append(tree[q])
            q = tree.parent[q]
        contexts.append((x[:-1] + path[::-1])[-2:])
    return tree, look(contexts)


def run(seeds, mixed, rnd):
    """one text of LEN tokens a lane, and the accepted drafts"""
    picks = [rj.make_pick(Sampling(seed=s, **SAMPLINGS[i])) for i, s in enumerate(seeds)]
    texts, kept = [[0, 1] for _ in picks], 0
    while min(map(len, texts)) < LEN + 2:
        if not mixed or rnd.random() < 0.25:
            t = pk_mod.launch_rows(picks, [look([x[-2:]])[0] for x in texts], rj.target_probs, ts)
            t = t[0] if isinstance(t, tuple) else t
            for x, y in zip(texts, t.reshape(-1).tolist() if hasattr(t, "reshape") else t):
                x.append(int(y))
            continue
        tokens, logits = zip(*(draft(x, p, rnd) for x, p in zip(texts, picks)))
        rows = rj.SampledRows(picks)
        out = rows.round(list(logits), list(tokens))
        for i, (t, x) in enumerate(zip(tokens, texts)):
            row = out[i]
            if isinstance(t, DraftTree):
                path = t.walk(row)
                emitted = [t[r] for r in path[1:]] + [row[path[-1]]]
            else:
                m = next((j for j in range(len(t) - 1) if row[j] != t[j + 1]), len(t) - 1)
                emitted = row[:m + 1]
            kept += len(emitted) - 1
            rows.took(i, len(emitted))
            x += emitted
    return [x[2:LEN + 2] for x in texts], kept


def reuse_a_draw(monkeypatch):
    took = rj.SampledRows.took
    monkeypatch.setattr(rj.SampledRows, "took", lambda self, i, n: took(self, i, n - 1 if n > 1 else n))


@pytest.fixture(autouse=True)
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def seeded_differences():
    rnd, bad, kept = random.Random(1), 0, 0
    for s in range(10):
        seeds = [3 * s, 3 * s + 1, 3 * s + 2]
        plain, _ = run(seeds, False, rnd)
        mixed, k = run(seeds, True, rnd)
        kept += k
        bad += sum(a != b for a, b in zip(plain, mixed))
    return bad, kept


def law_excess(n):
    """chi-square of each lane's next token given the two before, as standard deviations above its mean, and of lanes 0 x 1 at the same step"""
    rnd = random.Random(1)
    probs = [rj.target_probs(TABLE.reshape(-1, V), Sampling(**sp)).reshape(V, V, V).double() for sp in SAMPLINGS]
    seen = [torch.zeros(V, V, V, dtype=torch.double) for _ in SAMPLINGS]
    cross = torch.zeros(V, V, dtype=torch.double)
    for r in range(n):
        texts, _ = run([10**6 + 3 * r + i for i in range(3)], True, rnd)
        for i, x in enumerate(texts):
            y = [0, 1] + x
            for a, b, c in zip(y, y[1:], y[2:]):
                seen[i][a, b, c] += 1
        for a, b in zip(texts[0][10:], texts[1][10:]):
            cross[a, b] += 1
    z = lambda stat, dof: (stat - dof) / math.sqrt(2 * dof)
    out = []
    for i, p in enumerate(probs):
        total = seen[i].sum(-1, keepdim=True)
        e = total * p
        big = e >= 5
        assert int(seen[i][p <= 0].sum()) == 0, "a zero-probability token was emitted"
        out.append(z(float(((seen[i] - e) ** 2 / e)[big].sum()), int(big.sum()) - int((total > 0).sum())))
    e = cross.sum(1, keepdim=True) * cross.sum(0, keepdim=True) / cross.sum()
    out.append(z(float(((cross - e) ** 2 / e)[e > 0].sum()), (V - 1) ** 2))
    return out


def test_a_seed_has_the_text_of_plain_decoding():
    bad, kept = seeded_differences()
    assert bad == 0 and kept > 200


def test_a_reused_draw_changes_seeded_texts(monkeypatch):
    reuse_a_draw(monkeypatch)
    assert seeded_differences()[0] > 0


def test_drafted_lanes_follow_the_law_of_plain_decoding():
    z = law_excess(300)
    assert max(z) < 4.5, z


def test_the_law_check_sees_a_reused_draw(monkeypatch):
    reuse_a_draw(monkeypatch)
    z = law_excess(150)
    assert min(z[:3]) > 8, z
