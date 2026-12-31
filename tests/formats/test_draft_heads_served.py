"""Trunk x draft head through the MLX server path, one user then two at once: a GGUF trunk whose residual is parallel streams (hyper-connections) or one row, with the
draft layer in its own file or an external block drafter. The draft layer of a stream trunk reads every stream of the tapped layer, the block drafter their mix.
Served tokens do not depend on the drafts, so they are compared with the same pack served without speculation."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)

from tests.formats import serve as S  # noqa: E402
from tests.mlx import test_mlx_block_drafter as BP  # noqa: E402  (a tiny block drafter)
from tests.weights import test_gguf_qwen35 as R  # noqa: E402  (the tiny one-row trunk with a draft layer)
from tests.weights import test_gguf_qwen4exp as T  # noqa: E402  (the tiny stream trunk and its GGUF names)

IDS = [[(i * k + 5) % 40 for i in range(n)] for k, n in ((7, 40), (11, 23))]
NEW = 12


def _streams(root) -> None:
    """the 4-layer stream trunk + one draft block (the last trunk layer's shapes) and its input projection, norms and stream mix"""
    L, H, S_, lr = T.C["L"], T.C["H"], T.C["hc"] * T.C["H"], T.C["lr"]
    gg = T._convert(T._hf())
    r = np.random.default_rng(3)
    q = lambda *s: (r.integers(-24, 25, s) / 64).astype(np.float32)  # noqa: E731
    gg.update({k.replace(f"blk.{L - 1}.", f"blk.{L}."): v for k, v in T._convert(T._hf(seed=1)).items() if k.startswith(f"blk.{L - 1}.")})
    n = f"blk.{L}.nextn."
    gg.update({n + "eh_embedding.weight": q(H, H), n + "eh_hidden.weight": q(H, H), n + "enorm.weight": 1 + q(H), n + "hnorm.weight": 1 + q(S_), n + "hc_head_norm.weight": 1 + q(S_),
               n + "hc_head_down.weight": q(lr, S_), n + "hc_head_up.weight": q(S_, lr)})
    p = "qwen4exp."
    kv = T._kv(**{p + "block_count": L + 1, p + "nextn_predict_layers": 1, p + "attention.compress_ratios": [0, 0, 0, 4, 4]})
    T.A._write_gguf(os.path.join(root, "model.gguf"), kv, gg)


TRUNKS = {"streams": _streams, "one_row": lambda root: R._write(os.path.join(root, "model.gguf"), R._hf_qwen35())}


def write(root, trunk: str) -> str:
    from tests.formats.packs import _tokenizer
    os.makedirs(root)
    TRUNKS[trunk](root)
    _tokenizer(root)
    return str(root)


def serve(path, prompts):
    """-> (the tokens of each prompt alone, then of all of them at once, the bound drafter's stats)"""
    from kyojin_core.server.mlx_engine import MlxEngine
    from kyojin_core.server.mlx_meta import load_meta
    log = []
    eng = MlxEngine.from_pack(load_meta(path), ctx=S.CTX, slots=2, log=log.append)
    eng.start()

    def read(h):
        out = []
        while True:
            ev = h.events.get(timeout=120)
            if ev[0] == "tok":
                out.append(int(ev[1]))
            elif ev[0] == "done":
                assert ev[1] == "length", (ev, "\n".join(map(str, log))[-3000:])
                return out
    try:
        eng.ready.wait(120)
        assert not eng.load_error, eng.load_error
        alone = [read(eng.submit(p, max_new=NEW)) for p in prompts]
        both = [read(h) for h in [eng.submit(p, max_new=NEW) for p in prompts]]
        return alone, both, "\n".join(map(str, log)), dict(eng.stats)
    finally:
        eng.stop()


@pytest.mark.parametrize("head", ["own_layer", "block_drafter"])
@pytest.mark.parametrize("trunk", list(TRUNKS))
def test_every_trunk_serves_with_every_draft_head(tmp_path, monkeypatch, capfd, trunk, head):
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "0")                                  # a fixed depth: the measured controller may decide not to draft
    path = write(tmp_path / "q", trunk)
    if head == "block_drafter":
        monkeypatch.setattr(BP, "V", T.C["V"])
        monkeypatch.setattr(BP, "BB", dict(BP.BB, vocab_size=T.C["V"]))
        (tmp_path / "d").mkdir()
        BP._dflash_pack(tmp_path / "d", window=12)
        cfg = json.loads((tmp_path / "d" / "config.json").read_text())
        cfg["dflash_config"]["target_layer_ids"] = [1, 2]                         # layers whose output the next site mixes down: a stream trunk refuses the others
        (tmp_path / "d" / "config.json").write_text(json.dumps(cfg))
        monkeypatch.setenv("KYOJIN_DRAFT_DIR", str(tmp_path / "d"))
    alone, both, log, stats = serve(path, IDS)
    err = "".join(capfd.readouterr())
    assert {"own_layer": "bound MTP layer graph", "block_drafter": "bound external block drafter"}[head] in log, log
    assert "warm-up failed" not in log + err and "trace failed" not in log + err, log + err
    assert stats["spec_drafted"] > 0 and stats["batch_spec_rounds"] > 0, stats
    monkeypatch.setenv("KYOJIN_MAC_SPEC", "0")
    plain, plain2, log, _ = serve(path, IDS)
    err = "".join(capfd.readouterr())
    assert "speculation OFF" in log and "trace failed" not in log + err, log + err
    assert alone == plain and both == plain2
