"""Qwen4-style QSA + attn_gqa batch verify: qsa_indexer_batch returns one BlockRows per SESSION (a list len N), and the
per-session executor must hand each attention lane its own descriptor when R > 1 (the regression: the whole list was passed to attn_gqa)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3_5_moe")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402

D, NH, NKV, HD, QNH, QHD, V, CAP = 8, 2, 1, 4, 2, 4, 16, 64


def _graph():
    nodes = [
        Node("e", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "embed"}),
        Node("qsa", "qsa_indexer", ("e", "pos"), ("allow",),
             {"n_head": QNH, "head_dim": QHD, "budget": 1, "compress_ratio": 2, "rope_dim": 4, "rope_base": 10000.0, "eps": 1e-6},
             {"qk": "qk", "q_norm": "qn", "k_norm": "kn"}, state="qsa0"),
        Node("q", "linear", ("e",), ("q",), {}, {"weight": "wq"}),
        Node("k", "linear", ("e",), ("k",), {}, {"weight": "wk"}),
        Node("v", "linear", ("e",), ("v",), {}, {"weight": "wv"}),
        Node("a", "attn_gqa", ("q", "k", "v", "pos", "allow"), ("a",),
             {"n_head": NH, "n_kv": NKV, "head_dim": HD, "window": 0}, {}, state="kv0"),
        Node("o", "linear", ("a",), ("o",), {}, {"weight": "wo"}),
        Node("h", "lm_head", ("o",), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "wh"}),
    ]
    return Graph("qsa_test", {}, ("tokens", "pos"), ("logits",), nodes,
                 {"qsa0": {"kind": "qsa"}, "kv0": {"kind": "kv", "n_kv": NKV, "head_dim": HD}})


def _weights():
    rs = np.random.RandomState(7)
    return {
        "embed": mx.array(rs.normal(0, 0.2, (V, D)).astype(np.float32)),
        "qk": mx.array(rs.normal(0, 0.1, ((QNH + 1) * QHD, D)).astype(np.float32)),
        "qn": mx.array(rs.normal(0, 0.1, (QHD,)).astype(np.float32)),
        "kn": mx.array(rs.normal(0, 0.1, (QHD,)).astype(np.float32)),
        "wq": mx.array(rs.normal(0, 0.1, (NH * HD, D)).astype(np.float32)),
        "wk": mx.array(rs.normal(0, 0.1, (NKV * HD, D)).astype(np.float32)),
        "wv": mx.array(rs.normal(0, 0.1, (NKV * HD, D)).astype(np.float32)),
        "wo": mx.array(rs.normal(0, 0.1, (D, NH * HD)).astype(np.float32)),
        "wh": mx.array(rs.normal(0, 0.1, (V, D)).astype(np.float32)),
    }


def _mk(wget, compile_):
    mx.set_default_device(mx.cpu)
    return Stepper(Executor(_graph(), MLXBackend(), wget, new_state_fixed(CAP)), chunk=8, compile=compile_)


def test_qsa_allow_verify_r3_eager_and_compiled(monkeypatch):
    import kyojin_core.backends.mlx_batch_decode as BD
    wget = _weights().get
    ref, lanes = [_mk(wget, False), _mk(wget, False)], [_mk(wget, True), _mk(wget, True)]
    for st in ref + lanes:
        st.prefill([1, 2, 3, 4, 5, 6, 7])
    rows = [[8, 9, 10], [11, 12, 13]]
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", False)
    a_ref = BD.batch_verify(ref, rows)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    BD.ROUNDS._VPROGS.clear(); BD.ROUNDS._VSEEN.clear(); BD.ROUNDS._VNO.clear()
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    a_c = BD.batch_verify(lanes, rows)
    assert a_c[0] == a_ref[0]
    assert len(BD.ROUNDS._VPROGS) == 1 and not BD.ROUNDS._VNO
