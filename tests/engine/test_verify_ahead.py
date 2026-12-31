# SPDX-License-Identifier: MIT
"""engine/verify_ahead: the verify pass built during the drafter's wait is the pass step() would have run (mx.cpu, toy recurrent + attention layers, compiled
programs): same text as plain decode and as rounds built on demand, a pass prepared for other tokens is dropped and leaves the states untouched."""
import importlib.util
import pathlib

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

_spec = importlib.util.spec_from_file_location("_mtp_toys", pathlib.Path(__file__).parents[1] / "backends" / "test_mlx_graph_mtp.py")
TOY = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TOY)

from kyojin_core.engine import verify_ahead as VA  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")
    mx.set_default_device(mx.cpu)


def _stepper(w, spec=True):
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.exec import Executor
    mx.set_default_device(mx.cpu)
    be = TOY.MLXBackend()
    hd = TOY.MH.mtp_layer_head("mlx", TOY.CFG, be, w) if spec else None
    s = Stepper(Executor(build(TOY.CFG, w.names()), be, w, new_state_fixed(256)), chunk=8, compile=True, aux=(hd.tap,) if hd else ())
    if hd:
        s.drafter, s.spec_depth, s.tap_window = TOY.GM.ConfMtpDrafter(hd), 3, 4096
    return s


def _text(w, spec, prompts, n=40):
    from kyojin_core.server.mlx_engine import MlxEngine
    eng = MlxEngine(lambda: _stepper(w, spec), ctx=200, log=lambda *a: None)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        return [TOY._serve(eng, p, n)[0] for p in prompts]
    finally:
        eng.stop()


def test_text_is_the_plain_text_and_prepared_passes_run(tmp_path, monkeypatch):
    from kyojin_core.spec import policy as P
    monkeypatch.setattr(P, "_SHARED", {})
    monkeypatch.setattr(P, "COST_SOURCE", {})
    monkeypatch.delenv("KYOJIN_SPEC_POLICY", raising=False)
    monkeypatch.setenv("KYOJIN_SPEC_POLICY_FROZEN", TOY._table(tmp_path, {1: 1.0, 2: 1.0001, 3: 1.0002, 4: 1.0003}, 1e-5, 1e-5))      # random drafts, priced so they are tried
    w, _, _ = TOY._weights()
    prompts = [[int(t) for t in np.random.default_rng(4).integers(0, TOY.V, 21)], [3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4]]
    plain, used, take = _text(w, False, prompts), [], VA.take
    from kyojin_core.engine import stepper_ops as SO

    def counted(st, *a):
        held = bool(st.ahead)
        out = take(st, *a)
        used.append((held, out is not None))
        return out
    monkeypatch.setattr(SO, "take", counted)
    assert _text(w, True, prompts) == plain
    assert sum(hit for _, hit in used) > 0, used
    monkeypatch.setattr(SO, "prepare", lambda *a, **k: None)
    assert _text(w, True, prompts) == plain


def test_prepared_pass_equals_step_and_a_dropped_one_changes_nothing():
    w, _, _ = TOY._weights()
    ids = [int(t) for t in np.random.default_rng(1).integers(0, TOY.V, 12)]
    a, b = _stepper(w), _stepper(w)
    for s in (a, b):
        s.prefill(ids)
        s.step([1, 2, 3], rows="all", return_argmax=True)                     # traces the 3-row program
    assert a.verify_ahead(5, [mx.array([6.0])]) is None                       # 2 rows: never traced
    dropped = a.verify_ahead(5, [mx.array([9.0]), mx.array([9.0])])
    dropped.ids = [5, 9, 9]
    kept = a.verify_ahead(5, [mx.array([6.0]), mx.array([7.0])])
    kept.ids = [5, 6, 7]
    assert a.n == b.n
    for toks in ([5, 6, 7], [8, 9, 10], [11, 12, 13]):                        # prepared; then none is held
        (x, tx), (y, ty) = (s.step(list(toks), rows="all", return_argmax=True) for s in (a, b))
        assert x == y and a.n == b.n and not a.ahead
        assert mx.array_equal(tx, ty)
    other = a.verify_ahead(5, [mx.array([9.0]), mx.array([9.0])])
    other.ids = [5, 9, 9]
    (x, tx), (y, ty) = (s.step([5, 6, 7], rows="all", return_argmax=True) for s in (a, b))
    assert x == y and mx.array_equal(tx, ty)


def test_launched_pass_equals_step_and_a_dropped_one_is_taken_back():
    w, _, _ = TOY._weights()
    ids = [int(t) for t in np.random.default_rng(1).integers(0, TOY.V, 12)]
    a, b = _stepper(w), _stepper(w)
    for s in (a, b):
        s.prefill(ids)
        s.step([1, 2, 3], rows="all", return_argmax=True)                     # traces the 3-row program
    assert VA.restorable(a.ex.state) and VA.before(a) is None
    for toks, held in (([5, 6, 7], [5, 6, 7]), ([8, 9, 10], [8, 1, 1]), ([11, 12, 13], [11, 12, 13])):      # the second is launched for other tokens
        p = a.verify_ahead(held[0], [mx.array([float(t)]) for t in held[1:]], True)
        p.ids = held
        assert a.n == b.n and VA.before(a) is p.snaps
        (x, tx), (y, ty) = (s.step(list(toks), rows="all", return_argmax=True) for s in (a, b))
        assert x == y and a.n == b.n and not a.ahead and mx.array_equal(tx, ty)
    a.verify_ahead(4, [mx.array([1.0]), mx.array([2.0])], True).ids = [4, 1, 2]
    for s in (a, b):                                                          # a plain launch instead of the round
        VA.drop(s)
    assert a.step([4], rows="last", return_argmax=True) == b.step([4], rows="last", return_argmax=True)


def test_whole_rounds_give_the_plain_text(tmp_path, monkeypatch):
    from kyojin_core.spec import policy as P
    monkeypatch.setattr(P, "_SHARED", {})
    monkeypatch.setattr(P, "COST_SOURCE", {})
    monkeypatch.delenv("KYOJIN_SPEC_POLICY", raising=False)
    monkeypatch.setenv("KYOJIN_SPEC_POLICY_FROZEN", TOY._table(tmp_path, {1: 1.0, 2: 1.0001, 3: 1.0002, 4: 1.0003}, 1e-5, 1e-5))
    w, _, _ = TOY._weights()
    prompts = [[int(t) for t in np.random.default_rng(4).integers(0, TOY.V, 21)], [3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4]]
    whole, launched, draft, prep = [], [], P.SpecController._draft_whole, VA.prepare
    monkeypatch.setattr(P.SpecController, "_draft_whole", lambda self, dr, k: whole.append(k) or draft(self, dr, k))
    from kyojin_core.engine import stepper_ops as SO

    def counted(*a):
        out = prep(*a)
        launched.append(out is not None and out.snaps is not None)
        return out
    monkeypatch.setattr(SO, "prepare", counted)
    assert _text(w, True, prompts) == _text(w, False, prompts)
    assert whole and sum(launched) > 0, (whole, launched)
