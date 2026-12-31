"""A .gguf model without nextn blocks finds its draft-head file next to it (gguf.mtp_sibling, the llama.cpp converters' mtp-<model>.gguf):
same architecture, only the last nextn_predict_layers blocks, trunk depth = the model's block count. Found by content, not by model name;
weights/source.mtp_side_dir returns it (KYOJIN_MTP_DIR still wins, =0 turns the lookup off), so open_weights overlays the head on any backend."""
import os

import numpy as np
import pytest

from kyojin_core.weights import gguf as G
from kyojin_core.weights import source as S
from tests.weights.foreign_synth import write_gguf

ARCH, TRUNK = "toyarch", 3


def _t(name, n=4):
    return (name, (n,), "F32", np.zeros(n, np.float32))


def _file(path, blocks, block_count, nextn=0, arch=ARCH, pad=0):
    kv = {"general.architecture": arch, "general.type": "model", f"{arch}.block_count": block_count}
    if nextn:
        kv[f"{arch}.nextn_predict_layers"] = nextn
    write_gguf(str(path), kv, [_t("token_embd.weight"), _t("output.weight", 4 + pad)] + [_t(f"blk.{b}.attn_q.weight") for b in blocks])
    return str(path)


def _body(d, name="M-Q4_K_M.gguf"):
    return _file(d / name, range(TRUNK), TRUNK)


def _head(d, name, **kw):
    return _file(d / name, [TRUNK], TRUNK + 1, nextn=1, **kw)


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("KYOJIN_MTP_DIR", raising=False)


def test_sibling_head_is_found(tmp_path):
    body = _body(tmp_path)
    head = _head(tmp_path, "mtp-M-Q4_K_M.gguf")
    write_gguf(str(tmp_path / "mmproj-F16.gguf"), {"general.architecture": "clip", "general.type": "mmproj"}, [_t("mm.0.weight")])
    assert G.nextn_only(head) and not G.nextn_only(body)
    assert G.mtp_sibling(body) == head
    assert S.mtp_side_dir(body) == head


def test_the_model_stem_wins_then_the_smallest(tmp_path):
    body = _body(tmp_path)
    q8 = _head(tmp_path, "mtp-M-Q8_0.gguf", pad=64)
    own = _head(tmp_path, "mtp-M-Q4_K_M.gguf", pad=128)          # bigger, but published for this quantisation
    assert G.mtp_sibling(body) == own
    os.remove(own)
    small = _head(tmp_path, "draft-small.gguf")
    assert G.mtp_sibling(body) == small and os.path.getsize(small) < os.path.getsize(q8)


def test_no_head_for_another_model(tmp_path):
    body = _body(tmp_path)
    _head(tmp_path, "mtp-other-arch.gguf", arch="otherarch")
    _file(tmp_path / "mtp-deeper.gguf", [TRUNK + 1], TRUNK + 2, nextn=1)   # a head for a 4-block trunk
    _file(tmp_path / "M-Q8_0.gguf", range(TRUNK), TRUNK)                   # another quantisation of the model: not a head
    assert G.mtp_sibling(body) is None and S.mtp_side_dir(body) is None


def test_a_model_with_its_own_head_takes_no_sibling(tmp_path):
    body = _file(tmp_path / "M.gguf", range(TRUNK + 1), TRUNK + 1, nextn=1)
    _head(tmp_path, "mtp-M.gguf")
    assert G.mtp_sibling(body) is None


def test_env_still_wins_and_turns_it_off(tmp_path, monkeypatch):
    body = _body(tmp_path)
    _head(tmp_path, "mtp-M-Q4_K_M.gguf")
    (tmp_path / "x").mkdir()
    other = _head(tmp_path / "x", "explicit-head.gguf")
    monkeypatch.setenv("KYOJIN_MTP_DIR", other)
    assert S.mtp_side_dir(body) == other
    monkeypatch.setenv("KYOJIN_MTP_DIR", "0")
    assert S.mtp_side_dir(body) is None

