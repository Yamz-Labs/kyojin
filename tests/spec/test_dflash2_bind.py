"""Generic DFlash2 serving wiring: bind a DF2P .pack from --draft-pack / manifest declaration,
expose the pack's target-layer taps as graph outputs (stream mix on mHC graphs), and run the
torch head's target embedding / lm_head through the target pack's backend ops."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph.spec import Graph, Node
from kyojin_core.spec import binder as B
from kyojin_core.spec.heads import df2p_head as TD
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402
from kyojin_core.spec.dflash2_pack import DFlash2Pack
from tests.spec.test_dflash2 import CFG, _build_pack


class _Be:
    def __init__(self, embed, head):
        self.embed_w, self.head_w = embed, head

    def embed(self, ids, **kw):
        return self.embed_w.to(ids.device)[ids.long()]          # a backend returns rows on the device of its input

    def lm_head(self, x, **kw):
        return x.float() @ self.head_w.to(x.device).float().T


def _target_graph():
    nodes = [
        Node("embed", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "embed.weight"}),
        Node("streams", "expand_streams", ("e",), ("x0",), {"hc": 2}),
    ]
    prev = "x0"
    for i in range(6):
        nodes.append(Node(f"l{i}.hca", "hc_gated_mix", (prev,), (f"l{i}.xa", f"l{i}.ia"), {"hc": 2, "eps": 1e-6}))
        nodes.append(Node(f"l{i}.out", "hc_residual", (prev, f"l{i}.ia"), (f"l{i}.out",), {}))
        prev = f"l{i}.out"
    nodes.append(Node("head", "lm_head", (prev,), ("logits",), {"vocab": 32, "softcap": 0.0}, {"weight": "head.weight"}))
    return Graph("qwen4_moe", {}, ("tokens",), ("logits",), nodes)


def _target_pack(tmp_path, embed, head, cfg=None):
    g = _target_graph()
    ts = lambda n: torch.from_numpy(np.asarray((embed if n == "embed.weight" else head), dtype=np.float32))  # noqa: E731
    be = _Be(None, None)
    W = lambda name: ts(name)  # noqa: E731
    be.embed_w, be.head_w = ts("embed.weight"), ts("head.weight")
    return SimpleNamespace(graph=g, backend=be, weights=W, path=str(tmp_path), tok_dir=str(tmp_path), config={"raw": cfg or {}})


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_HEAD", "KYOJIN_DRAFT_DIR", "KYOJIN_DRAFT_PACK"):
        monkeypatch.delenv(k, raising=False)


def test_draft_pack_env_binds_dflash2_and_exposes_generic_taps(tmp_path, monkeypatch):
    pack_path = tmp_path / "tiny.pack"
    _, embed, head = _build_pack(pack_path)
    monkeypatch.setenv("KYOJIN_DRAFT_PACK", str(pack_path))
    p = _target_pack(tmp_path, embed, head)
    r = B.bind_pool_head(p, {})
    assert r is not None
    mk, taps = r
    assert taps == ["l1.xa", "l2.xa", "l3.xa", "l4.xa", "l5.xa"]
    assert all(t in p.graph.outputs for t in taps)
    d = mk()
    assert isinstance(d, ContextDrafter) and d.bound_kind == "dflash2" and d.tap_names == taps
    assert len(d.tap_names) == len(CFG["taps"].split(","))
    # the target embed / lm_head path works through the fake backend (no dense target tensors)
    d.reset([1, 2, 3])
    assert d.propose(3) == []
    d.feed(torch.zeros((2, 5 * 64), dtype=torch.float16))
    assert len(d.propose(3)) == 3
    # generic by topology: tap names come from the pack's layer list, not a model name
    assert TD.target_tap_names(TD.DFlash2Config.from_pack(DFlash2Pack(str(pack_path))), p.graph) == tuple(taps)


def test_manifest_declaration_binds_without_env(tmp_path):
    pack_path = tmp_path / "tiny.pack"
    _, embed, head = _build_pack(pack_path)
    (tmp_path / "manifest.json").write_text('{"draft_pack": "tiny.pack"}\n')
    p = _target_pack(tmp_path, embed, head)
    r = B.bind_pool_head(p, {})
    assert r is not None
    mk, taps = r
    assert taps == ["l1.xa", "l2.xa", "l3.xa", "l4.xa", "l5.xa"]
    assert mk().bound_kind == "dflash2"


def test_config_declaration_binds_without_env(tmp_path):
    pack_path = tmp_path / "tiny.pack"
    _, embed, head = _build_pack(pack_path)
    cfg = {"draft_pack": "tiny.pack"}
    p = _target_pack(tmp_path, embed, head, cfg)
    r = B.bind_pool_head(p, cfg)
    assert r is not None and r[1] == ["l1.xa", "l2.xa", "l3.xa", "l4.xa", "l5.xa"]


def test_target_tap_names_plain_graph_is_layer_output(tmp_path):
    pack_path = tmp_path / "tiny.pack"
    _, embed, head = _build_pack(pack_path)
    nodes = [Node("embed", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "embed.weight"})]
    prev = "e"
    for i in range(5):
        nodes.append(Node(f"l{i}", "linear", (prev,), (f"l{i}.out",), {}, {}))
        prev = f"l{i}.out"
    g = Graph("plain", {}, ("tokens",), ("logits",), nodes)
    assert TD.target_tap_names(TD.DFlash2Config.from_pack(DFlash2Pack(str(pack_path))), g) == tuple(f"l{i}.out" for i in range(5))
