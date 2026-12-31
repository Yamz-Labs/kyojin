# SPDX-License-Identifier: MIT
"""MLX rows through the graph executors: rope_heads nodes of an mrope graph read `rope_pos`, text rows stay bit for bit the 1-D rope."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.graph.builders.blocks import GB, inputs_of, rope_qk

SEC = [2, 3, 3]
CFG = {"rope_parameters": {"mrope_section": SEC, "mrope_interleaved": True, "rope_theta": 1e6}}
HD, DIMS = 32, 16
P = {"dims": DIMS, "base": 1e6, "head_dim": HD, "mode": "neox"}


def _graph(cfg):
    b = GB()
    rope_qk(b, "t", "q", "k", P)
    return b.graph("toy", dict(cfg), inputs_of(cfg, "q", "k", "pos"), ("t.qr", "t.kr"))


def _executor(cfg):
    from kyojin_core.backends.mlx_sparse_mla import SparseMlaBlocks
    from kyojin_core.graph.exec import Executor
    return Executor(_graph(cfg), SparseMlaBlocks(), {})


def _rows(n):
    return (mx.random.normal((n, 2 * HD), key=mx.random.key(s)).astype(mx.bfloat16) for s in (1, 2))


def _image_pos():
    from kyojin_core.vision import mrope
    return mrope.rope_index(10, [(2, (1, 4, 6))], 2)                      # 2 x 3 image at rows 2..7


def _bits(a):
    return np.array(a.astype(mx.float32)).view(np.uint32)


def _expected(q, pos):
    from kyojin_core.backends.mlx_sparse_mla import SparseMlaBlocks
    ref = SparseMlaBlocks()
    ref._mrope_prompt = True                                                  # look at the 3 axes
    return ref.rope_heads(q, mx.arange(q.shape[0]), mx.array(pos), **P, mrope_section=SEC)


def test_image_rows_rope_at_rope_pos():
    from kyojin_core.vision import mrope
    from kyojin_core.vision.graph_hook import VisionRun
    pos, delta = _image_pos()
    ex, (q, k) = _executor(CFG), _rows(10)
    want_q, want_k = _expected(q, pos), _expected(k, pos)
    ex.vision = VisionRun([], mrope.PromptRope(pos), start=0, end=10)
    out = ex.run(q=q, k=k, pos=mx.arange(10))
    assert np.array_equal(_bits(out["t.qr"]), _bits(want_q)) and np.array_equal(_bits(out["t.kr"]), _bits(want_k))
    plain = _executor({}).run(q=q, k=k, pos=mx.arange(10))
    assert not np.array_equal(_bits(out["t.qr"]), _bits(plain["t.qr"]))
    # the prompt is read: decode rows rope at pos + delta
    assert delta == -3
    got = ex.run(q=q[:1], k=k[:1], pos=mx.arange(10, 11))
    want = _executor({}).run(q=q[:1], k=k[:1], pos=mx.arange(7, 8))
    assert np.array_equal(_bits(got["t.qr"]), _bits(want["t.qr"]))
    assert not ex.be._mrope_prompt


def test_compiled_step_consumes_rope_pos():
    """the stepper's program input: text rows at pos + delta, taken without looking"""
    ex, (q, k) = _executor(CFG), _rows(1)
    step = mx.compile(lambda q, k, p, r: ex.run(q=q, k=k, pos=p, rope_pos=r)["t.qr"])
    plain = _executor({})
    for p, d in ((10, -3), (11, 0)):
        got = step(q, k, mx.array([p]), mx.broadcast_to(mx.array([[p + d]]), (3, 1)))
        assert np.array_equal(_bits(got), _bits(plain.run(q=q, k=k, pos=mx.array([p + d]))["t.qr"]))


def test_text_rows_bitwise():
    ex, plain, (q, k) = _executor(CFG), _executor({}), _rows(9)
    pos = mx.arange(5, 14)
    a, b = ex.run(q=q, k=k, pos=pos), plain.run(q=q, k=k, pos=pos)
    for name in ("t.qr", "t.kr"):
        assert np.array_equal(_bits(a[name]), _bits(b[name]))


def test_batched_walker_ropes_each_session_at_its_delta():
    from kyojin_core.graph.batch import run_batch
    execs = [_executor(CFG), _executor(CFG)]
    execs[1].be, execs[0].rope_delta, execs[1].rope_delta = execs[0].be, -3, 0
    q, k = _rows(2)
    out = run_batch(execs, q=q, k=k, pos=mx.array([10, 4], dtype=mx.int32), rows=1)
    want = _executor({}).run(q=q[:1], k=k[:1], pos=mx.array([7]))
    assert np.array_equal(_bits(out["t.qr"][:1]), _bits(want["t.qr"]))
    want = _executor({}).run(q=q[1:], k=k[1:], pos=mx.array([4]))
    assert np.array_equal(_bits(out["t.qr"][1:]), _bits(want["t.qr"]))


def test_disk_namespace_is_salted_for_mrope_packs(monkeypatch):
    from kyojin_core.engine import stepper_start as ss

    class Eng(ss.StepperStartMixin):
        runtime_key, pc_on, disk, chunk_override, _state_cap = "mlx", False, None, None, 64

        def _prefix_ns(self):
            return None

    got = []
    monkeypatch.setattr(ss, "open_kv_disk", lambda eng, args, kw, on=True: got.append(kw["mrope"]))
    for cfg in (CFG, {}):
        eng = Eng()
        eng._cfg = cfg
        eng.open_disk(None)
    assert got == ["rope_pos", None]
