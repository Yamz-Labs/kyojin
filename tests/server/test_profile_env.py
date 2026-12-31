"""served-default env profiles (backends/torch_serve.PROFILE_ENV): scoped to the exact (model_type, runtime) they were gated on; the caller's env wins."""
import json
import os

import pytest

from kyojin_core.server import graph_engine as ge

KEYS = ("KYOJIN_PREFILL_CHUNK", "KYOJIN_PREFILL_BUDGET", "KYOJIN_SPEC_POLICY_FROZEN")
Q27_TABLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ge.__file__))), "spec", "tables", "gdn_dense_lr4096_cuda_rtx3090.json")
Q27 = {"KYOJIN_PREFILL_CHUNK": "4096", "KYOJIN_PREFILL_BUDGET": "4096", "KYOJIN_SPEC_POLICY_FROZEN": Q27_TABLE}


def _build(monkeypatch, hip):
    """the torch build behind a cuda device: a CUDA build (hip None) or a HIP build"""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)


def _clear(monkeypatch):
    for k in KEYS:
        monkeypatch.setenv(k, "x")                                  # recorded as absent before -> restored as absent after the test
        monkeypatch.delenv(k)                                       # (apply_profile_env writes os.environ directly: no leak into later tests)


def test_q27_cuda_profile(monkeypatch):
    _clear(monkeypatch)
    _build(monkeypatch, None)
    assert ge.profile_env("qwen3_5", "cuda") == Q27
    assert ge.profile_env("qwen3_5_text", "cuda")["KYOJIN_PREFILL_BUDGET"] == "4096"


def test_q27_shipped_cost_table_is_complete():
    """the frozen table the profile ships: present, frozen, plain-step units (row 1 = 1.0), verify rows 1 .. 8 (vdepth + 1 for depth <= 7), fill / step"""
    t = json.load(open(Q27_TABLE))
    assert t["frozen"] is True and t["verify"]["1"] == 1.0
    assert {int(r) for r in t["verify"]} >= set(range(1, 9))
    assert t["fill"] > 0 and t["step"] > 0
    vs = [t["verify"][str(r)] for r in range(1, 9)]
    assert vs == sorted(vs)                                         # more rows never cheaper


def test_scoped_to_the_gated_cell(monkeypatch):
    _clear(monkeypatch)
    _build(monkeypatch, None)
    for mt in ("qwen3_5_moe", "qwen3_moe", "glm4_moe", "llama"):
        assert ge.profile_env(mt, "cuda") == {}, mt                # the qwen3_5* kernel-row prefix match does NOT carry the profile
    assert ge.profile_env("inkling2", "cuda") == {}                 # Inkling 2: its 8192-row chunk is the raw GGUF MoE rule (graph_spec.raw_moe_chunk), no profile
    _build(monkeypatch, "7.1")
    assert ge.profile_env("qwen3_5", "cuda") == {}                  # Strix: not gated there


def test_env_wins_and_kill_switch(monkeypatch):
    _clear(monkeypatch)
    _build(monkeypatch, None)
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "2048")
    monkeypatch.setenv("KYOJIN_SPEC_POLICY_FROZEN", "0")             # opt-out of the frozen table: adaptive
    got = ge.apply_profile_env("qwen3_5", "cuda")
    assert "KYOJIN_PREFILL_CHUNK" not in got and os.environ["KYOJIN_PREFILL_CHUNK"] == "2048"
    assert "KYOJIN_SPEC_POLICY_FROZEN" not in got and os.environ["KYOJIN_SPEC_POLICY_FROZEN"] == "0"
    assert got == {"KYOJIN_PREFILL_BUDGET": "4096"}
    from kyojin_core.spec.policy import frozen_mode
    assert frozen_mode() is None


def test_profile_turns_frozen_on(monkeypatch):
    _clear(monkeypatch)
    _build(monkeypatch, None)
    ge.apply_profile_env("qwen3_5", "cuda")
    from kyojin_core.spec.policy import frozen_mode
    assert frozen_mode() == Q27_TABLE
