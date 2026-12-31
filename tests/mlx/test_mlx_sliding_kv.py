"""a sliding-window GQA layer in the Stepper's fixed store holds the window, not the whole session, and reads the same keys: identical outputs to the
full-length store through long prompts, one-row steps, verify rewinds and a snapshot / restore"""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph import mla_state as MS  # noqa: E402


def _stepper(window, cap, slide):
    from kyojin_core.backends import mlx as M
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.graph.builders.blocks import GB, gqa
    from kyojin_core.graph.exec import Executor
    mx.random.seed(0)
    nh, nkv, hd, V = 4, 2, 32, 64
    D = nh * hd
    b = GB()
    x = b.embed("embed.weight")
    for i, win in enumerate((window, 0)):                       # one sliding layer, one full
        b.states[f"kv{i}"] = {"kind": "kv", "n_kv": nkv, "head_dim": hd, "window": win}
        x = b.add(f"r{i}", "add", [x, gqa(b, f"l{i}", x, f"l{i}", f"kv{i}", nh, nkv, hd, window=win)], [f"r{i}"])
    b.head(x, "head.weight", V)
    g = b.graph("sliding", {}, ("tokens", "pos"))
    w = {}
    for n in g.nodes:
        for name in n.weights.values():
            shape = (V, D) if name in ("embed.weight", "head.weight") else (nkv * hd if name.endswith((".k.weight", ".v.weight")) else D, D)
            w[name] = (mx.random.normal(shape) * D ** -0.5).astype(mx.float16)
    if not slide:
        g.states["kv0"] = dict(g.states["kv0"])
    ex = Executor(g, M.MLXBackend(), w.__getitem__, new_state=new_state_fixed(cap))
    st = Stepper(ex, chunk=512, compile=True)
    if not slide:
        ex.state["kv0"].window = 0
    return st


def _drive(st):
    out, snap = [], None
    toks = [(7 * i + i // 11) % 64 for i in range(3000)]
    st.prefill(toks[:900])
    st.prefill(toks[900:2600])
    for i in range(700):                                        # past the next shift, one row at a time
        out.append(st.step_argmax([toks[i]]))
        if i % 97 == 0:                                         # a speculative pass and its rewind
            n = st.n
            st.verify_rows(toks[:12])
            st.rewind(n + 3)
            out.append(st.step_argmax([5]))
        if i == 300:
            snap = st.snapshot()
    st.restore(snap)
    out += [st.step_argmax([t]) for t in toks[:40]]
    return out


def test_sliding_store_is_bounded_and_exact(monkeypatch):
    monkeypatch.setattr(MS, "SLIDE_SLACK", 768)
    monkeypatch.setattr(MS, "SLIDE_ALIGN", 256)
    full, slid = _stepper(128, 8192, False), _stepper(128, 8192, True)
    a, b = _drive(full), _drive(slid)
    assert a == b
    s = slid.ex.state["kv0"]
    assert s.base > 0 and s["k"].shape[2] <= s.window_cap < full.ex.state["kv0"]["k"].shape[2]
    assert slid.ex.state["kv1"]["k"].shape[2] == full.ex.state["kv1"]["k"].shape[2]


def test_batched_lanes_on_sliding_stores_match(monkeypatch):
    from kyojin_core.backends.mlx_batch_decode import batch_step, batch_verify, flush_pool
    monkeypatch.setattr(MS, "SLIDE_SLACK", 768)
    monkeypatch.setattr(MS, "SLIDE_ALIGN", 256)

    def run(slide):
        a = _stepper(128, 8192, slide)
        b = type(a)(type(a.ex)(a.ex.g, a.ex.be, a.ex.w, new_state=a.ex.new_state), chunk=512, compile=True)
        if not slide:
            b.ex.state["kv0"].window = 0
        lanes, out = [a, b], []
        a.prefill([i % 64 for i in range(1500)])
        b.prefill([(3 * i) % 64 for i in range(60)])                # one lane far past the shift, one that never does
        for i in range(1100):
            out.append(list(batch_step(lanes, [i % 64, (i * 5) % 64])[0].tolist()))
            if i % 101 == 0:
                out.append(batch_verify(lanes, [[1, 2, 3, 4], [4, 3, 2, 1]])[0])
        flush_pool()
        return out, a.ex.state["kv0"].base

    (full, base0), (slid, base1) = run(False), run(True)
    assert full == slid and base0 == 0 and base1 > 0


def test_shifted_store_survives_the_disk_tier(tmp_path, monkeypatch):
    from kyojin_core.engine import kv_disk as K
    from kyojin_core.engine.kv_disk_adapters import mlx_dump, mlx_restore, mlx_template
    monkeypatch.setattr(MS, "SLIDE_SLACK", 768)
    monkeypatch.setattr(MS, "SLIDE_ALIGN", 256)
    st = _stepper(128, 8192, True)
    empty = st.snapshot()
    ids = [i % 64 for i in range(2600)]
    st.prefill(ids)
    assert st.ex.state["kv0"].base > 0
    d = K.KvDisk(str(tmp_path), {"t": 1}, writer=False)
    assert d.save(ids, len(ids), mlx_dump(st.snapshot())[0])
    want = [st.step_argmax([i]) for i in range(30)]
    st.restore(empty)
    hit = d.load(ids, len(ids), template=mlx_template(empty))
    st.restore(mlx_restore(hit[0] if isinstance(hit, tuple) else hit))
    assert st.ex.state["kv0"].base > 0 and [st.step_argmax([i]) for i in range(30)] == want


def test_a_shifted_store_still_cuts_back(monkeypatch):
    """an identical or lightly edited resend restarts near the end (no re-read), below the held rows at a kept point, and reads the same"""
    monkeypatch.setattr(MS, "SLIDE_SLACK", 768)
    monkeypatch.setattr(MS, "SLIDE_ALIGN", 256)
    ids = [(5 * i + i // 13) % 64 for i in range(2600)]

    def read(slide, upto):
        st = _stepper(128, 8192, slide)
        if not slide:
            st.ex.state["kv0"].window = 0
        st.prefill(ids[:upto])
        return [st.step_argmax([i]) for i in ids[upto:upto + 20]]

    st = _stepper(128, 8192, True)
    st.prefill(ids[:900])
    st.snapshot()
    st.prefill(ids[900:])
    snap, low = st.snapshot(), st._floor()
    assert 900 < low < 2599 and st.cut_point(2599) == 2599 and st.cut_point(2599, snap) == 2599
    st.cut(2599)
    assert [st.step_argmax([i]) for i in ids[2599:2600]] and st.n == 2600
    n = st.cut_point(1000)                                      # older than the held rows: the point kept at 900
    assert n == 900
    st.cut(n)
    st.prefill(ids[900:1200])
    assert [st.step_argmax([i]) for i in ids[1200:1220]] == read(False, 1200)
