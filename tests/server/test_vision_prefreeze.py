"""Image prompts on the multi-slot serve path, CPU: a 1-D-rope VLM (the graph has no rope_pos input) counts every prompt row it reads, keeps the
taps of an image slice longer than the pool's chunk, and the config-driven ViT bounds the score memory of one attention call."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph import vision as GV  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.vision.graph_hook import VisionRun  # noqa: E402
from tests.graph.test_vision_compose import O as NUMPY_OPS  # noqa: E402
from tests.server.test_batch_vision import CpuTiny, image_request, tower  # noqa: E402
from tests.vision.test_mrope import W, rope_graph  # noqa: E402

TEXT = [4, 2, 6, 1, 3, 3, 7, 8, 2, 1, 1, 5]


class Tiny1D(CpuTiny):
    """RopeTiny on 1-D positions: the three rope sections all read pos"""
    def rope_heads(self, x, pos, **kw):
        return super().rope_heads(x, pos if pos.ndim == 2 else pos.expand(3, -1), **kw)


def graph_1d():
    g = rope_graph(with_rope=False)
    g.outputs = ("logits", "a")                                         # "a" stands for the drafter's taps
    return g


def pool_1d(w, **kw):
    return SessionPool(graph_1d(), Tiny1D(), w.get, lambda slot, spec: {}, max_ctx=256, max_sessions=2, **kw)


def image_session(p, ids, spans):
    sid = p.open()
    p.sess[sid]["ex"].vision = VisionRun(spans, None, start=0, end=len(ids))
    return sid


def reference(w, v, real, spans):
    """last-row logits of one full run, the tower rows overlaid by hand"""
    ex = Executor(graph_1d(), Tiny1D(), w.get, lambda slot, spec: {})
    emb = w["emb"][torch.tensor(real)].clone()
    for s in spans:
        emb[s.start:s.end] = torch.from_numpy(np.array(v.rows(s.plan)))
    ex.patch = {"embed": lambda o: emb}
    ex.state = {"kv": {}}
    return ex.run(tokens=torch.tensor(real), pos=torch.arange(len(real)), head_rows="all")["logits"][-1]


def test_1d_rope_image_prompt_beside_a_text_user_counts_every_row(tmp_path):
    v, w = tower(tmp_path), W()
    ids, spans, real = image_request(v, tail=(3, 4, 5, 6, 8, 9))
    p = pool_1d(w)
    a = image_session(p, ids, spans)
    b = p.open()
    ex = p.sess[a]["ex"]
    assert not ex._rope_in
    s0, s1 = spans[0].start, spans[-1].end
    cuts = [0, s0, s1, s1 + 3, len(real)]                              # text before the image, the image, text after it, the end
    text_cuts = [0, 4, 8, 10, len(TEXT)]
    for i in range(4):
        lo, hi = cuts[i], cuts[i + 1]
        lg = p.step_mixed([(a, real[lo:hi], i == 3), (b, TEXT[text_cuts[i]:text_cuts[i + 1]], i == 3)])
        assert ex.vision.at == hi == p.sess[a]["pos"]
    assert ex.vision.done and ex.vision.at == len(ids)
    torch.testing.assert_close(lg[a], reference(w, v, real, spans), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lg[b], reference(w, v, TEXT, ()), atol=1e-5, rtol=1e-5)


def test_one_row_text_slice_before_an_image_is_not_replayed(tmp_path, monkeypatch):
    v, w = tower(tmp_path), W()
    ids, spans, real = image_request(v)
    p = pool_1d(w)
    a = image_session(p, ids, spans)
    ex = p.sess[a]["ex"]
    assert spans[0].start >= 3
    p.step_mixed([(a, real[:2], False)])
    monkeypatch.setattr(p, "_graph_ok", lambda rows=0: True)            # captured steps are there: only the vision context refuses
    monkeypatch.setattr(p, "_held_steps", lambda sids: [])
    item = [(a, real[2:3], False)]
    run, ex.vision = ex.vision, None
    assert p._rows_replay(item)                                         # control: a text prompt's row is replayed
    ex.vision = run
    assert not p._rows_replay(item)
    p.step_mixed(item)
    assert ex.vision.at == p.sess[a]["pos"] == 3


def test_image_slice_longer_than_the_chunk_keeps_every_rows_taps(tmp_path, monkeypatch):
    v, w = tower(tmp_path), W()
    ids, spans, real = image_request(v)
    p = pool_1d(w, chunk=4)
    p.spec_head = (None, ["a"])
    a = image_session(p, ids, spans)
    assert len(real) > p.chunk
    asked, prefill = [], p.prefill
    monkeypatch.setattr(p, "prefill", lambda sid, part, **kw: (asked.append((len(part), kw.get("chunk"))), prefill(sid, part, **kw))[1])
    lg = p.step_mixed([(a, real, True)])
    assert asked == [(len(real), len(real))]
    assert p._last_taps[a].shape[0] == len(real)                        # tick._run_packed drops a drafter with fewer
    torch.testing.assert_close(lg[a], reference(w, v, real, spans), atol=1e-5, rtol=1e-5)


def vit(ops, block):
    tw = GV.VitTowerBase.__new__(GV.VitTowerBase)
    tw.o, tw.cfg = ops, SimpleNamespace(attn_block=block)
    tw.sdpa = lambda q, k, v: ops.sdpa(q, k, v, scale=q.shape[-1] ** -0.5)
    tw.flash = lambda q: False                                         # a score matrix is built: the cap holds
    return tw


@pytest.mark.parametrize("ops", [get_ops("torch"), NUMPY_OPS], ids=["torch", "numpy"])
@pytest.mark.parametrize("block", [0, 4096, 3])
def test_vit_attention_blocks_are_bounded_and_exact(monkeypatch, ops, block):
    t, heads, n, d = 2, 4, 50, 8
    rng = np.random.default_rng(0)
    q, k, v = (ops.asarray(rng.standard_normal((t, heads, n, d)).astype(np.float32)) for _ in range(3))
    tw = vit(ops, block)
    whole = np.asarray(tw.sdpa(q, k, v))
    seen, sdpa = [], tw.sdpa
    tw.sdpa = lambda a, b, c: (seen.append(a.shape[2]), sdpa(a, b, c))[1]
    cap = t * heads * n * 7                                             # 7 query rows fit
    monkeypatch.setattr(GV, "_SCORE_ELEMS", cap)
    got = np.asarray(tw.attn(q, k, v))
    assert len(seen) > 1 and sum(seen) == n and max(seen) == min(block or n, 7)
    assert all(t * heads * rows * n <= cap for rows in seen)
    np.testing.assert_allclose(got, whole, atol=1e-5)


def test_vit_attention_of_a_huge_photo_stays_under_the_default_cap():
    heads, n = 16, 10400
    tw = vit(get_ops("torch"), 4096)
    seen = []
    tw.sdpa = lambda q, k, v: (seen.append(q.shape[2]), q)[1]           # shapes only: no score table is computed
    q = torch.zeros(1, heads, n, 1)
    assert tw.attn(q, q, q).shape == q.shape
    assert sum(seen) == n and max(seen) * heads * n <= GV._SCORE_ELEMS == 1 << 25
