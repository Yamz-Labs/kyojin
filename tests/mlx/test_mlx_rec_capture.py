"""Capture rollback of recurrent blocks (spec/kda_rec): a multi-row verify step of the compiled Stepper returns the gdn captures as explicit
outputs; rewind_states then re-runs only the recurrence on the kept rows (no restore + replay of the whole model). Gate on a tiny Qwen3.5-MoE graph (3 gdn
layers + 1 attention layer, fixed states, mx.cpu): the rewound states and the next decode logits equal the restore + replay path, for keep = 1, 2, 3 rows
of a 4-row verify; without a capture the kind still says "replay"."""
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3_5_moe")

from tests.mlx.test_qwen3_5_moe_builder import TC  # noqa: E402


def _weights():
    from kyojin_core.weights.names import load_table
    mx.set_default_device(mx.cpu)
    import mlx_lm.models.qwen3_5_moe as mlm
    from mlx.utils import tree_flatten
    mx.random.seed(3)
    m = mlm.Model(mlm.ModelArgs.from_dict({"model_type": "qwen3_5_moe", "text_config": dict(TC)}))
    rs = np.random.RandomState(5)
    tab = load_table("qwen3_5_moe")
    W = {}
    for k, v in tree_flatten(m.parameters()):
        a = rs.normal(0, 0.08, v.shape).astype(np.float32)
        if k.endswith("A_log"):
            a = np.log(rs.uniform(1, 8, v.shape)).astype(np.float32)
        if k.endswith("dt_bias"):
            a = rs.uniform(-1, 1, v.shape).astype(np.float32)
        if k.endswith("embed_tokens.weight"):
            a = rs.normal(0, 1.0, v.shape).astype(np.float32)
        if "conv1d.weight" in k:
            a = np.moveaxis(a, 2, 1)
        hk = k.replace("language_model.model.", "model.language_model.").replace("language_model.lm_head", "lm_head")
        c = tab.map("hf", hk)
        assert c, hk
        W[c] = mx.array(a)
    return W


@pytest.fixture(scope="module")
def W():
    return _weights()


DEV = {"dev": "cpu"}


def _stepper(W):
    from kyojin_core.engine import state_kinds  # noqa: F401
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph import Executor
    from kyojin_core.graph.builders import build
    mx.set_default_device(mx.gpu if DEV["dev"] == "gpu" else mx.cpu)
    g = build(dict(TC, model_type="qwen3_5_moe"), set(W))
    return Stepper(Executor(g, MLXBackend(), lambda n: W.get(n), new_state_fixed(64)), chunk=8, compile=True)


PROMPT = [5, 9, 2, 33, 41, 7, 18, 60, 3, 11]
VERIFY = [12, 44, 8, 70]


def _round(W, keep, capture, monkeypatch):
    """prefill, one 4-row verify step, cut back to `keep` rows (rewind or restore + replay), then 4 decode steps: (logits rows, final states, how)"""
    from kyojin_core.spec.state_iface import restore_states, rewind_states, snapshot_states
    st = _stepper(W)
    st.prefill(PROMPT)
    n0 = st.n
    snap = snapshot_states(st.ex.state)
    st.step(VERIFY, rows="all")
    if not capture:
        st.drop_caps()                                                   # no capture on the states: the kind says replay (the restore + replay oracle)
    how = "rewind"
    if keep < len(VERIFY):
        if not rewind_states(st.ex.state, snap, keep):
            how = "replay"
            restore_states(st.ex.state, snap)
            st.n = n0
            st.step(VERIFY[:keep], rows="all")
    st.n = n0 + keep
    st.drop_caps()
    rows = []
    t = VERIFY[keep - 1] + 1
    for _ in range(4):
        lg = st.step([t])
        rows.append(np.array(lg[-1].astype(mx.float32)))
        t = int(np.argmax(rows[-1]))
    rec = {k: (np.array(v["hist"]), np.array(v["S"])) for k, v in st.ex.state.items() if type(v).__name__ == "FixedRecState"}
    return rows, rec, how, st


GPU = pytest.mark.skipif(os.environ.get("KYOJIN_TEST_GPU") != "1" or not mx.metal.is_available(),
                         reason="GPU arm (mx.fast.gated_delta_update path) only with KYOJIN_TEST_GPU=1 (no GPU work during benches)")


@pytest.mark.parametrize("dev", ["cpu", pytest.param("gpu", marks=GPU)])
@pytest.mark.parametrize("keep", [1, 2, 3])
def test_capture_rewind_equals_restore_replay(W, keep, dev, monkeypatch):
    monkeypatch.setitem(DEV, "dev", dev)
    tol = 1e-4 if dev == "cpu" else 2e-3                               # GPU: the replay re-runs the projections on keep rows (other GEMM shapes)
    rows_c, rec_c, how_c, st = _round(W, keep, True, monkeypatch)
    rows_r, rec_r, how_r, _ = _round(W, keep, False, monkeypatch)
    assert (how_c, how_r) == ("rewind", "replay")
    assert len(rec_c) == 3 and set(rec_c) == set(rec_r)
    for k in rec_c:
        hist_c, hist_r = rec_c[k][0], rec_r[k][0]
        step = 0.0                                                       # GPU: the replayed fp16 hist rows may land one fp16 step away
        if dev == "gpu":
            step = np.spacing(np.maximum(np.abs(hist_c), np.abs(hist_r)).astype(np.float16)).astype(np.float64)
        assert hist_c.shape == hist_r.shape
        assert np.all(np.abs(hist_c.astype(np.float64) - hist_r.astype(np.float64)) <= np.maximum(1.5e-3 if dev == "gpu" else tol / 10, step))
        np.testing.assert_allclose(rec_c[k][1], rec_r[k][1], rtol=0, atol=tol / 10)
    for a, b in zip(rows_c, rows_r):
        np.testing.assert_allclose(a, b, rtol=0, atol=tol)
        assert int(np.argmax(a)) == int(np.argmax(b))
    caps = [e[2][0] for k, e in st.progs.items() if k[0] == len(VERIFY)]
    assert caps and len(caps[0]) == 3                                    # the 4-row verify program returns the 3 gdn captures
    assert all("_cap" not in v for v in st.ex.state.values() if isinstance(v, dict))


def test_full_accept_and_cap_lifetime(W, monkeypatch):
    """keep = all rows: no rewind needed, the captures are dropped by the next step; a rewind without a capture still says replay"""
    from kyojin_core.spec import kda_rec as RC
    st = _stepper(W)
    st.prefill(PROMPT)
    st.step(VERIFY, rows="all")
    recs = [v for v in st.ex.state.values() if type(v).__name__ == "FixedRecState"]
    assert all(RC.get(v) is not None for v in recs)
    st.step([3])
    assert all(RC.get(v) is None for v in recs)
    assert RC.rewind(recs[0], 1, dict(recs[0])) is False


def test_batched_verify_captures_every_lane(W, monkeypatch):
    """a BATCHED verify (mlx_batch_decode.batch_verify, 3 lanes x 4 rows) records each lane's recurrent captures on its own states: every lane
    cuts back to its own keep in place (no restore + replay of the lane), to the states the restore + replay path gives"""
    from kyojin_core.backends.mlx_batch_decode import batch_verify
    from kyojin_core.spec.state_iface import restore_states, rewind_states, snapshot_states
    prompts = [PROMPT, PROMPT[3:] + [21, 22], PROMPT[::-1]]
    rows = [VERIFY, [v + 1 for v in VERIFY], [v + 2 for v in VERIFY]]
    keeps = [1, 3, 2]

    def rec(st):
        return {k: (np.array(v["hist"]), np.array(v["S"])) for k, v in st.ex.state.items() if type(v).__name__ == "FixedRecState"}
    lanes = [_stepper(W) for _ in prompts]
    for st, p in zip(lanes, prompts):
        st.prefill(p)
    snaps = [snapshot_states(st.ex.state) for st in lanes]
    batch_verify(lanes, rows)
    got = []
    for st, s, k in zip(lanes, snaps, keeps):
        assert rewind_states(st.ex.state, s, k)                            # in place: the batched step left this lane's captures
        st.drop_caps()
        got.append(rec(st))
    for p, r, k, g in zip(prompts, rows, keeps, got):
        ref = _stepper(W)
        ref.prefill(p)
        snap = snapshot_states(ref.ex.state)
        ref.step(r, rows="all")
        restore_states(ref.ex.state, snap)
        ref.n -= len(r)
        ref.step(r[:k], rows="all")
        want = rec(ref)
        assert len(g) == 3 and set(g) == set(want)
        for nm in g:
            np.testing.assert_allclose(g[nm][0], want[nm][0], rtol=2e-3, atol=1e-4)   # fp16 hist: one ulp of the batched vs solo projection
            np.testing.assert_allclose(g[nm][1], want[nm][1], rtol=2e-3, atol=1e-4)
