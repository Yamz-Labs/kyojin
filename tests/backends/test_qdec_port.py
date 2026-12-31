"""The tensor-core packed-KV kernels (ext/attn_fn/qdec.py + cu/, qdec.hip): triton_paged falls back to its Triton split kernel; these checks keep the module importable and the Q27 verify shapes routed to the many-row kernel."""
import importlib
import os
import sys

import pytest

pytest.importorskip("triton")
import torch  # noqa: E402

from kyojin_core.ext.attn_fn import qdec as QD  # noqa: E402

Q27 = dict(n_q_heads=24, n_kv_heads=4, head_dim=256, k_bits=4, v_bits=4, page_size=256)


@pytest.fixture(autouse=True)
def _cuda_tables(monkeypatch):
    """the CUDA plan and policy, on any machine (tests that touch a real kernel are in test_qdec_shared_format)"""
    monkeypatch.setattr(QD, "HIP", False)


def cfg(q_len, block_rows=32, **kw):
    a = dict(Q27, **kw)
    return QD.make_cfg(q_len, a["n_q_heads"], a["n_kv_heads"], a["head_dim"], a["k_bits"], a["v_bits"], a["page_size"], 0.0625, block_rows=block_rows)


def test_sources_ship_with_the_module():
    for f in (*QD.SOURCES.values(), QD._COMMON, QD._FORMAT):
        assert os.path.isfile(f), f


def test_triton_paged_imports_it():
    from kyojin_core.ext.attn_fn import triton_paged
    assert triton_paged._KIT.native_route is QD.route


@pytest.mark.parametrize("q_len", [2, 3, 4, 5, 6, 8])
def test_q27_verify_rows_take_the_many_row_kernel(monkeypatch, q_len):
    monkeypatch.setattr(QD, "ENABLED", True)
    c = cfg(q_len)
    assert c is not None and c.get("rows_kernel") and c["block_rows"] >= q_len * 6


def test_q27_one_row_takes_qdec_split(monkeypatch):
    monkeypatch.setattr(QD, "ENABLED", True)
    c = cfg(1, block_rows=16)
    assert c is not None and not c.get("rows_kernel")


@pytest.mark.parametrize("kw", [dict(k_bits=0), dict(head_dim=320)])
def test_unsupported_shapes_fall_back(monkeypatch, kw):
    monkeypatch.setattr(QD, "ENABLED", True)
    assert cfg(4, **kw) is None


def test_kill_switch(monkeypatch):
    monkeypatch.setattr(QD, "ENABLED", False)
    assert cfg(4) is None


def test_disabled_on_rocm_builds():
    assert QD.NATIVE_OK == (not torch.version.hip and not QD._NO_BINDINGS) and (QD.NATIVE_OK or QD.tq_cfg() is None)


def test_missing_cuda_python_keeps_triton(monkeypatch, capsys):
    """no cuda.bindings (cuda-python is an optional extra): import still works, qdec is off with one log line, make_cfg -> None (Triton)"""
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setitem(sys.modules, "cuda", None)
    monkeypatch.setitem(sys.modules, "cuda.bindings", None)
    monkeypatch.delenv("EXL3_QDEC", raising=False)
    try:
        m = importlib.reload(QD)
        assert m._NO_BINDINGS.startswith("cuda-python missing") and not m.ENABLED
        assert cfg(4) is None
        err = capsys.readouterr().err
        assert err.count("qdec off: cuda-python missing") == 1 and "Triton split" in err
    finally:
        monkeypatch.undo()
        importlib.reload(QD)


def test_build_failure_falls_back_once(monkeypatch, capsys):
    """no GPU needed: the capture probe is stubbed (it initialises CUDA) and the one-line-per-reason memory starts empty"""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(QD, "_said", set())

    def boom(c, device):
        calls.append(c)
        raise RuntimeError("nvrtc: compile error")
    monkeypatch.setattr(QD, "_Kernel", boom)
    monkeypatch.setattr(QD, "_kernels", {})
    monkeypatch.setattr(QD, "STATS", {"built": 0, "failed": 0, "capture_miss": 0})
    c = dict(hd=256, kb=4, vb=4, nkv=4, nqh=24, qlen=4, page=256, nw=4, st=2, causal=True, scale=0.0625, block_rows=32)
    assert QD.get_kernel(c) is None and QD.get_kernel(dict(c)) is None
    assert len(calls) == 1 and QD.STATS["failed"] == 1        # cached per cfg: never retried
    err = capsys.readouterr().err
    assert err.count("qdec off:") == 1 and "build failed" in err and "Triton split" in err


def test_no_build_inside_a_graph_capture(monkeypatch):
    built = []
    monkeypatch.setattr(QD, "_Kernel", lambda c, device: built.append(c) or "K")
    monkeypatch.setattr(QD, "_kernels", {})
    monkeypatch.setattr(QD, "STATS", {"built": 0, "failed": 0, "capture_miss": 0})
    c = dict(hd=256, kb=4, vb=4, nkv=4, nqh=24, qlen=5, page=256, nw=4, st=2, causal=True, scale=0.0625, block_rows=32)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert QD.get_kernel(c) is None and not built and QD.STATS["capture_miss"] == 1
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert QD.get_kernel(c) == "K" and len(built) == 1        # not cached as a failure: the eager pass builds it
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert QD.get_kernel(c) == "K"                            # built before the capture: served inside it


def _call(**kw):
    """a packed decode call (q 3 rows, 24 / 4 heads of 256) with stub tensors on the CPU"""
    from types import SimpleNamespace as NS
    z = lambda *s, d=torch.int32: torch.zeros(s, dtype=d)
    c = NS(q=z(1, 3, 24, 256, d=torch.float16), k_cache=z(1, 256, 128), v_cache=z(1, 256, 128), block_table=z(1, 1), cache_seqlens=z(1),
           qc=(z(1, 256, 32, d=torch.float16), z(1, 256, 32, d=torch.float16), 4, 4), n_kv_heads=4, hd_pad=256, scale=0.0625, key_lo=0, extra=0)
    return NS(**dict(vars(c), **kw))


def test_no_kernel_means_no_route(monkeypatch):
    """a failed build, a kill switch or strided words: the route is None and paged.decode runs the Triton split kernel"""
    from types import SimpleNamespace as NS
    from kyojin_core.kv import packed_plan as PP
    kit, c = NS(row_layout=lambda *a: PP.decode_row_layout(*a, pad_stride=QD.HIP)), _call()
    monkeypatch.setattr(QD, "ENABLED", True)
    monkeypatch.setattr(QD, "runs_on", lambda device=None: True)
    asked = []
    monkeypatch.setattr(QD, "get_kernel", lambda cfg, device=None: asked.append(cfg))
    assert QD.route(kit, c, 256) is None and len(asked) == 1
    assert QD.route(kit, _call(k_cache=c.k_cache.expand(2, 256, 128)), 256) is None and len(asked) == 1
    monkeypatch.setattr(QD, "ENABLED", False)
    assert QD.route(kit, c, 256) is None and len(asked) == 1
