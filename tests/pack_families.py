# SPDX-License-Identifier: MIT
"""CPU toy pack registry: one entry per pack family, the single source the R15 invariant tests parametrise from (no list by hand).

Each builder returns (pool_factory, ids) where pool_factory(chunk, max_ctx, max_sessions) -> SessionPool on TorchRef with a tiny random model of
that family's graph. Families and their toy builders live together here so a new family is covered by adding its entry, not by editing a test.
"""
from __future__ import annotations

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _qwen3_5(monkeypatch=None):
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.sessions import SessionPool
    from tests.graph.test_prefix_snapshot import QCFG, V, _qweights, _toks
    g = build(QCFG, None)

    def make(chunk=16, max_ctx=512, max_sessions=1):
        return SessionPool(g, TorchRef(), _qweights(), new_state, max_ctx=max_ctx, max_sessions=max_sessions, chunk=chunk)
    return make, _toks(40, 3)


def _qwen3_5_qsa(monkeypatch=None):
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    from kyojin_core.graph.sessions import SessionPool
    from tests.graph.test_prefix_qsa_pool import _graph, _weights
    from tests.graph.test_prefix_snapshot import _toks
    g = _graph()

    def make(chunk=16, max_ctx=512, max_sessions=1):
        return SessionPool(g, TorchRef(), _weights(), new_state, max_ctx=max_ctx, max_sessions=max_sessions, chunk=chunk)
    return make, _toks(40, 5)


def _ernie5_5_moe(monkeypatch=None):
    import torch
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.builders import hc_hybrid as B55
    from kyojin_core.graph.sessions import SessionPool
    if monkeypatch is not None:
        monkeypatch.setattr(B55, "map_config", lambda c: None)          # the strict checks pin the full-size model
    import sys
    sys.path.insert(0, os.path.join(ROOT, "tests", "ernie55"))
    import synth
    c = synth.config()
    g = build(c)
    W = synth.weights(c)

    def run(ex, ids, p0):
        out = ex.run(tokens=torch.tensor(ids), pos=torch.arange(p0, p0 + len(ids)))["logits"]
        return out.reshape(-1, out.shape[-1])[-1]

    def make(chunk=16, max_ctx=512, max_sessions=1):
        return SessionPool(g, TorchRef(), W, new_state, max_ctx=max_ctx, max_sessions=max_sessions, run=run, chunk=chunk)
    return make, torch.randint(0, 90, (40,), generator=torch.Generator().manual_seed(11)).tolist()


def _mistral_large5(monkeypatch=None):
    import torch
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.sessions import SessionPool
    m = _load("tests/models/test_mistral_large5.py", "_toy_mistral5")
    W = m._weights()
    C = m._canonical(W)
    g = build(dict(m.CFG))

    def run(ex, ids, p0):
        out = ex.run(tokens=torch.tensor(ids), pos=torch.arange(p0, p0 + len(ids)))["logits"]
        return out.reshape(-1, out.shape[-1])[-1].float()

    def make(chunk=4, max_ctx=128, max_sessions=1):
        return SessionPool(g, TorchRef(), C.get, new_state, max_ctx=max_ctx, max_sessions=max_sessions, run=run, chunk=chunk)
    return make, torch.randint(1, 47, (24,), generator=torch.Generator().manual_seed(13)).tolist()


REGISTRY = {
    "qwen3_5": _qwen3_5,
    "qwen3_5_qsa": _qwen3_5_qsa,
    "ernie5_5_moe": _ernie5_5_moe,
    "mistral_large5": _mistral_large5,
}


def families() -> list[str]:
    return sorted(REGISTRY)


def build(family: str, monkeypatch=None):
    return REGISTRY[family](monkeypatch)


def gpu_pack(family: str):
    """Path of a real pack of `family` installed on this machine (the GPU form of the R15 invariants), or None.
    Packs are looked up in the colon-separated $KYOJIN_GPU_PACKS directories (default ~/models); a pack belongs to the family
    whose weight table declares its config's model_type (weights/names.family_for_model_type), so no pack name is listed here."""
    from kyojin_core.add import source
    from kyojin_core.weights.names import family_for_model_type
    roots = os.environ.get("KYOJIN_GPU_PACKS", "").split(os.pathsep) if os.environ.get("KYOJIN_GPU_PACKS") else [os.path.expanduser("~/models")]
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            p = os.path.join(root, name)
            if not os.path.isdir(p):
                continue
            try:
                cfg = source.read_config(p, source.detect_format(p))
                if family_for_model_type(str(cfg.get("model_type", ""))) == family:
                    return p
            except Exception:
                continue
    return None
