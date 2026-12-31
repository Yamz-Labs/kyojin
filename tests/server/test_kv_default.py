"""served-default KV format (torch_serve.Runtime.kv_default): NONE on CUDA / hip / generic (the packed 4-bit store is a fit-driven fallback of the id's kv_gate,
engine/ctx_plan, never a default); the mechanism stays for a runtime that declares one; the caller's KYOJIN_KV_BITS / KYOJIN_TQ wins; a graph the default packed store cannot hold keeps fp16 (a caller's value still raises); each store's default (GQA packed / TurboQuant,
MLA latent) only when the caller set no format for that store; the hip build and the generic runtime set nothing (q8 MLA latent stays opt-in)."""
import types

import pytest

from kyojin_core.server import graph_engine as ge

KEYS = ("KYOJIN_KV_BITS", "KYOJIN_TQ", "KYOJIN_MLA_KV")


def _cuda_default(monkeypatch):
    from kyojin_core.backends import torch_serve
    monkeypatch.setattr(torch_serve.CUDA, "kv_default", {"KYOJIN_KV_BITS": "4,4"})


def _clear(monkeypatch, hip=None):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    for k in KEYS:
        monkeypatch.setenv(k, "x")                                  # recorded as absent before -> restored after (the code writes os.environ)
        monkeypatch.delenv(k)


def test_cuda_sets_no_default_kv_store(monkeypatch):
    """packed KV 4,4 on CUDA is a fit-driven fallback (ctx_plan), not a served default: fp16 when it fits"""
    _clear(monkeypatch)
    assert ge.apply_kv_default("cuda") == {}
    assert not any(k in __import__("os").environ for k in KEYS)


@pytest.mark.parametrize("k,v", [("KYOJIN_KV_BITS", "16"), ("KYOJIN_KV_BITS", "8,8"), ("KYOJIN_TQ", "4:4:4:256")])
def test_caller_format_wins(monkeypatch, k, v):
    import os
    _clear(monkeypatch)
    monkeypatch.setenv(k, v)
    assert ge.apply_kv_default("cuda") == {}
    assert os.environ[k] == v and (k == "KYOJIN_KV_BITS" or "KYOJIN_KV_BITS" not in os.environ)


def test_hip_and_generic_set_nothing(monkeypatch):
    """the hip build sets no served-default KV store (its packed stores are opt-in / fit-driven); the generic runtime: none"""
    import os
    _clear(monkeypatch, hip="7.0")
    assert ge.apply_kv_default("cuda") == {}
    assert not any(k in os.environ for k in KEYS)
    _clear(monkeypatch)
    assert ge.apply_kv_default("cpu") == {}
    assert not any(k in os.environ for k in KEYS)


def _both(monkeypatch):
    from kyojin_core.backends import torch_serve
    monkeypatch.setattr(torch_serve.CUDA, "kv_default", {"KYOJIN_KV_BITS": "4,4", "KYOJIN_MLA_KV": "q8", "KYOJIN_OTHER": "1"})


def test_runtime_default_sets_every_known_store(monkeypatch):
    import os
    _clear(monkeypatch)
    _both(monkeypatch)
    assert ge.apply_kv_default("cuda") == {"KYOJIN_KV_BITS": "4,4", "KYOJIN_MLA_KV": "q8"}          # an unknown knob is never set
    assert os.environ["KYOJIN_MLA_KV"] == "q8" and "KYOJIN_OTHER" not in os.environ


@pytest.mark.parametrize("k,v,left", [("KYOJIN_MLA_KV", "fp16", "KYOJIN_KV_BITS"), ("KYOJIN_KV_BITS", "16", "KYOJIN_MLA_KV"),
                                      ("KYOJIN_TQ", "4:4:4:256", "KYOJIN_MLA_KV")])
def test_stores_are_independent(monkeypatch, k, v, left):
    """a caller's format for one store keeps that store as set and leaves the other store's default in place"""
    import os
    _clear(monkeypatch)
    _both(monkeypatch)
    monkeypatch.setenv(k, v)
    assert set(ge.apply_kv_default("cuda")) == {left}
    assert os.environ[k] == v


def _graph(hd, ins=("q", "k", "v", "pos"), block="attn_gqa", **params):
    return types.SimpleNamespace(nodes=[types.SimpleNamespace(block=block, id="l0.attn", ins=ins, params={"head_dim": hd, "n_kv": 2, **params},
                                                              weights={})])


def test_default_skips_graphs_it_does_not_serve(monkeypatch):
    _cuda_default(monkeypatch)
    """the DEFAULT packed store is dropped (fp16 KV, fit-driven plan) for a graph with no full-attention GQA layer (MLA / windowed only) or with
    a selection-fed one (QSA / kpool: only the selected rows are read; Strix QSA pack KL .020 at 4,4), and for relbias + sink layers (fp16 under
    the default like any sink layer: Strix KL .0043 at 4,4 vs an fp16 floor of .0013); kept on dense GQA; a caller's KYOJIN_KV_BITS is kept"""
    import os
    from kyojin_core.kv import qc_static as QC
    assert QC.default_skip(_graph(256)) == ""
    assert QC.default_skip(_graph(128, ins=("q", "k", "v", "t", "s", "pos"), block="attn_gqa_bias_sink", glob=True, window=0)) == \
        "no full-attention GQA layer"
    assert QC.default_skip(_graph(128, block="attn_gqa_bias_sink", glob=False, window=1024)) == "no full-attention GQA layer"
    assert QC.default_skip(_graph(256, window=4096)) == "no full-attention GQA layer"
    assert QC.default_skip(types.SimpleNamespace(nodes=[types.SimpleNamespace(block="attn_mla", ins=(), params={}, weights={})]))
    sparse = _graph(256, ins=("q", "k", "v", "pos", "allow"))
    assert "selection" in QC.default_skip(sparse)
    _clear(monkeypatch)
    applied = ge.apply_kv_default("cuda")
    ge._check_kv(types.SimpleNamespace(graph=sparse, backend=None), applied)
    assert "KYOJIN_KV_BITS" not in os.environ and applied == {}
    _clear(monkeypatch)
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    applied = ge.apply_kv_default("cuda")
    ge._check_kv(types.SimpleNamespace(graph=sparse, backend=None), applied)
    assert os.environ["KYOJIN_KV_BITS"] == "4,4"                                     # the caller's choice packs it anyway


def test_default_falls_back_to_fp16_on_a_graph_it_cannot_hold(monkeypatch):
    _cuda_default(monkeypatch)
    import os
    _clear(monkeypatch)
    applied = ge.apply_kv_default("cuda")
    ge._check_kv(types.SimpleNamespace(graph=_graph(80), backend=None), applied)
    assert "KYOJIN_KV_BITS" not in os.environ and applied == {}
    applied = ge.apply_kv_default("cuda")
    ge._check_kv(types.SimpleNamespace(graph=_graph(128), backend=None), applied)
    assert os.environ["KYOJIN_KV_BITS"] == "4,4"


def test_caller_value_still_raises(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    with pytest.raises(ValueError):
        ge._check_kv(types.SimpleNamespace(graph=_graph(80), backend=None), ge.apply_kv_default("cuda"))


def _fake_pack(monkeypatch, nodes):
    """load_pack on a registered full loader (hc_hybrid_exl3-style: it builds graph + backend itself), no files read"""
    from kyojin_core.add import source
    monkeypatch.setattr(source, "detect_format", lambda pack: "exl3")
    monkeypatch.setattr(source, "read_config", lambda pack, fmt: {"model_type": "arch_ld", "format": "exl3", "raw": {}})
    monkeypatch.setattr(ge, "backend_row", lambda *a, **k: None)
    monkeypatch.setattr(ge, "apply_profile_env", lambda mt, device: {})

    def loader(p, pack, device, arch):
        p.graph, p.backend = types.SimpleNamespace(nodes=nodes), None
        return p
    monkeypatch.setattr(ge, "loader_for", lambda mt, device: ("arch_ld", "x", loader))


def test_registered_loader_goes_through_the_kv_gate(monkeypatch):
    _cuda_default(monkeypatch)
    """a pack taken by a registered loader returns from load_pack through _check_kv too: the runtime's DEFAULT packed store is dropped on a
    graph it does not serve (MLA / windowed only), kept on a dense GQA one; a caller's KYOJIN_KV_BITS is kept"""
    import os
    mla = [types.SimpleNamespace(id="a0", block="attn_mla", ins=(), params={}, weights={})]
    gqa = _graph(128).nodes
    _clear(monkeypatch)
    _fake_pack(monkeypatch, mla)
    p = ge.load_pack("/nonexistent", "cuda")
    assert "KYOJIN_KV_BITS" not in os.environ and "KYOJIN_KV_BITS" not in p.profile_env
    _clear(monkeypatch)
    _fake_pack(monkeypatch, gqa)
    p = ge.load_pack("/nonexistent", "cuda")
    assert os.environ["KYOJIN_KV_BITS"] == "4,4" and p.profile_env["KYOJIN_KV_BITS"] == "4,4"
    _clear(monkeypatch)
    monkeypatch.setenv("KYOJIN_KV_BITS", "8,8")
    _fake_pack(monkeypatch, mla)
    ge.load_pack("/nonexistent", "cuda")
    assert os.environ["KYOJIN_KV_BITS"] == "8,8"
