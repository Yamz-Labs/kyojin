# SPDX-License-Identifier: MIT
"""The batched round's draft launched behind its verify pass (head.draft_behind_many): from the pass's device values it feeds every lane's kept rows
and drafts the next block. It is taken only when the host's rows and anchors agree, and then it gives what feeding and drafting afterwards give."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from tests.spec import block_pack as BP  # noqa: E402
from tests.spec.test_block_draft_together import CUDA, _cuda_slots  # noqa: E402
from tests.spec.test_torch_block_drafter import _ctx  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.spec import head_ops as HO  # noqa: E402
from kyojin_core.spec.batch_spec import LoopBatchDraft  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402


def _twin(h, d):
    t = ContextDrafter(h)
    t.ids = list(d.ids)
    st, src = t.state, d.state
    for i in range(len(h.layers)):
        st.k[i].copy_(src.k[i])
        st.v[i].copy_(src.v[i])
        st.p[i].copy_(src.p[i])
    st.n_ctx = src.n_ctx
    return t


def _round(tmp_path, monkeypatch, name, kept=(None, 2, 1)):
    """three lanes draft, then a verify pass as the engine would see it: lane 0 keeps every draft, lane 1 one, lane 2 had none"""
    h, ds = _cuda_slots(tmp_path, name, (23, 7, 40))
    o = get_ops("torch")
    if not o.draft_launches():
        pytest.skip("this card does not serve the joint passes")
    h._capt = True
    for d in ds:
        d.depth = h.max_draft
    bd = LoopBatchDraft(ds)
    bd.want_ps = True
    dd = bd.run([d.pending() for d in ds])
    W = int(dd.shape[1])
    ks = [W, 3, 0]
    keep = [W + 1 if k is None else k for k in kept]
    rows = dd.tolist()
    other = lambda t: (t + 1) % BP.V
    target = [rows[0][:W] + [5], [rows[1][0], other(rows[1][1]), rows[1][2], 7], [9]]
    starts = [sum(k + 1 for k in ks[:r]) for r in range(3)]
    hn = _ctx(np.random.default_rng(31).standard_normal((sum(k + 1 for k in ks), 2 * BP.D)).astype(np.float32), "cuda")
    flat = torch.tensor([t for x in target for t in x], device="cuda")
    calls = []
    real = h._replay_many
    monkeypatch.setattr(h, "_replay_many", lambda *a: calls.append(1) or real(*a))

    def launch():
        h.draft_behind_many([d.state for d in ds], hn, starts, dd, flat, list(starts), ks)
        assert h._many is not None

    def commit(drafters, n=None, emitted=None):
        for r, d in enumerate(drafters):
            d.feed(hn[starts[r]:starts[r] + (n or keep)[r]])
            d.push((emitted or target)[r][:(n or keep)[r]])

    def check(lanes, refs, hit):
        calls.clear()
        HO.flush_together(lanes)
        got, ps = run(lanes)
        assert (not calls) == hit
        calls.clear()
        with monkeypatch.context() as m:
            m.setattr(h, "_folds", lambda o, N: False)                  # the references draft as before: a pass that takes no rows
            want, ps_ref = run(refs)
        assert got.tolist() == want.tolist()
        np.testing.assert_allclose(np.array(ps), np.array(ps_ref), atol=2e-2)
        for d, t in zip(lanes, refs):
            a, b = d.state, t.state
            assert int(a.n_ctx) == int(b.n_ctx)
            for i in range(len(h.layers)):
                live = b.p[i] >= 0
                torch.testing.assert_close(a.p[i][live], b.p[i][live], atol=0, rtol=0)
                torch.testing.assert_close(a.k[i][:, live].float(), b.k[i][:, live].float(), atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(a.v[i][:, live].float(), b.v[i][:, live].float(), atol=2e-2, rtol=2e-2)

    def run(lanes):
        b = LoopBatchDraft(lanes)
        b.want_ps = True
        return b.run([d.pending() for d in lanes]), b.last_ps

    return h, ds, launch, commit, check


@CUDA
@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_behind_is_the_draft_made_after(tmp_path, monkeypatch, name):
    h, ds, launch, commit, check = _round(tmp_path, monkeypatch, name)
    refs = [_twin(h, d) for d in ds]
    commit(refs)
    launch()
    commit(ds)
    check(ds, refs, hit=True)


@CUDA
@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_a_lane_that_left_keeps_the_others_drafts(tmp_path, monkeypatch, name):
    h, ds, launch, commit, check = _round(tmp_path, monkeypatch, name)
    refs = [_twin(h, d) for d in ds]
    commit(refs)
    launch()
    commit(ds)
    check([ds[0], ds[2]], [refs[0], refs[2]], hit=True)


@CUDA
@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_another_token_on_the_host_drafts_again(tmp_path, monkeypatch, name):
    """a row drawn again after the read: the same rows kept, another anchor"""
    h, ds, launch, commit, check = _round(tmp_path, monkeypatch, name)
    refs = [_twin(h, d) for d in ds]
    W = h.max_draft
    launch()
    emitted = [[1] * (W + 1), [3, 4], [2]]
    commit(refs, emitted=emitted)
    commit(ds, emitted=emitted)
    check(ds, refs, hit=False)


@CUDA
@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_fewer_rows_kept_on_the_host_are_fed_again(tmp_path, monkeypatch, name):
    h, ds, launch, commit, check = _round(tmp_path, monkeypatch, name)
    refs = [_twin(h, d) for d in ds]
    launch()
    n = [2, 1, 1]
    commit(refs, n=n)
    commit(ds, n=n)
    check(ds, refs, hit=False)


@CUDA
@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_one_captured_pass_a_set_of_lanes(tmp_path, monkeypatch, name):
    """rounds in a row, past the graph's eager warm-up, hits and misses by turns: the same drafts and rings as the separate passes, and one batched
    graph for the set of lanes whether it takes rows or not"""
    h, ds = _cuda_slots(tmp_path, name, (23, 7, 40))
    o = get_ops("torch")
    if not o.draft_launches():
        pytest.skip("this card does not serve the joint passes")
    h._capt = True
    for d in ds:
        d.depth = h.max_draft
    refs = [_twin(h, d) for d in ds]

    def run(lanes, folded):
        with monkeypatch.context() as m:
            if not folded:
                m.setattr(h, "_folds", lambda o, N: False)
            HO.flush_together(lanes)
            b = LoopBatchDraft(lanes)
            return b.run([d.pending() for d in lanes])

    W, rng = h.max_draft, np.random.default_rng(5)
    dd, want = run(ds, True), run(refs, False)
    for it in range(10):
        assert dd.tolist() == want.tolist()
        rows = dd.tolist()
        kept = [int(x) for x in rng.integers(0, W + 1, 3)]                  # drafts that match, then the model's own token
        target = [rows[r][:kept[r]] + [(rows[r][kept[r]] + 1) % BP.V] * (W + 1 - kept[r]) if kept[r] < W else rows[r][:W] + [3]
                  for r in range(3)]
        starts = [r * (W + 1) for r in range(3)]
        hn = _ctx(rng.standard_normal((3 * (W + 1), 2 * BP.D)).astype(np.float32), "cuda")
        flat = torch.tensor([t for x in target for t in x], device="cuda")
        if it % 3 != 2:                                                     # every third round nothing is launched behind: a miss
            h.draft_behind_many([d.state for d in ds], hn, starts, dd, flat, starts, [W] * 3)
            assert h._many is not None
        for lanes in (ds, refs):
            for r, d in enumerate(lanes):
                d.feed(hn[starts[r]:starts[r] + kept[r] + 1])
                d.push(target[r][:kept[r] + 1])
        dd, want = run(ds, True), run(refs, False)
        for d, t in zip(ds, refs):
            assert int(d.state.n_ctx) == int(t.state.n_ctx)
            for i in range(len(h.layers)):
                a, b = d.state, t.state
                live = (b.p[i] >= 0) & (b.p[i] < b.n_ctx)
                torch.testing.assert_close(a.p[i][live], b.p[i][live], atol=0, rtol=0)
                torch.testing.assert_close(a.k[i][:, live].float(), b.k[i][:, live].float(), atol=2e-2, rtol=2e-2)
    mine = [(key, g) for key, (g, _) in h._g.items() if key[1][0] == ds[0].state.k[0].data_ptr()]        # not the references' graphs
    assert [key[0][0] for key, _ in mine if key[0][0] != "feed"] == ["fold"]             # no batched draft graph beside the folded one
    folded = [g for key, g in mine if key[0][0] == "fold"]
    assert len(folded) == 1 and folded[0].n_replay >= 6                   # one graph for these three lanes, replayed with rows and without


@CUDA
def test_folded_graphs_read_one_pair_of_inputs(tmp_path, monkeypatch):
    """more lanes later: the pair grows and the graphs over the old one go, so the inputs are held once"""
    h, ds = _cuda_slots(tmp_path, next(iter(BP.SCENARIOS)), (23, 7, 40))
    o = get_ops("torch")
    if not o.draft_launches():
        pytest.skip("this card does not serve the joint passes")
    h._capt = True
    for d in ds:
        d.depth = h.max_draft
    F = h.max_draft + 1
    for lanes in (ds[:1], ds[:1], ds[:1], ds[:2], ds[:2], ds[:2], ds, ds, ds, ds[:2], ds[:2], ds[:2]):   # a lone graph is held when the pair grows
        HO.flush_together(lanes)
        if len(lanes) == 1:
            lanes[0].propose(h.max_draft)
            continue
        b = LoopBatchDraft(lanes)
        b.run([d.pending() for d in lanes])
    assert int(h._fold_in[0].shape[0]) == 3 * F
    folds = lambda: [(k, v) for k, v in h._g.items() if isinstance(k[0], tuple) and k[0][0] == "fold"]
    bufs = [v[1] for _, v in folds()]
    assert len(bufs) == 2                                                 # one graph for two lanes, one for three
    assert {x[1].untyped_storage().data_ptr() for x in bufs} == {h._fold_in[0].untyped_storage().data_ptr()}
