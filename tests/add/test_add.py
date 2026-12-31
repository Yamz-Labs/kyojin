import json
import os
import struct

import numpy as np
import pytest

from kyojin_core.add import MissingBlockError, run_add
from kyojin_core.add import fullcheck, reference, source
from kyojin_core.add.catalog import Catalog

V = 16


class Fake(object):
    """Tiny deterministic model: logits depend on the previous token."""
    def __init__(self, noise=0.0, seed=0):
        r = np.random.RandomState(1)
        self.w = r.randn(V, V) * 3
        self.noise = noise
        self.rn = np.random.RandomState(seed)

    def tokenize(self, s):
        return [ord(c) % V for c in s][:20]

    def logits(self, ids):
        out = self.w[ids]
        return out + self.rn.randn(*out.shape) * self.noise if self.noise else out

    def generate(self, ids, n):
        out, t = [], ids[-1]
        for _ in range(n):
            t = int(np.argmax(self.w[t]))
            out.append(t)
        return out


def mkdir_model(tmp_path, mt="llama", fmt="safetensors"):
    d = tmp_path / "m"
    d.mkdir()
    if fmt == "safetensors":
        (d / "config.json").write_text(json.dumps({"model_type": mt}))
        (d / "model.safetensors").write_bytes(b"x")
    else:
        with open(d / "m.gguf", "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
            k = b"general.architecture"
            f.write(struct.pack("<Q", len(k)) + k + struct.pack("<I", 8) + struct.pack("<Q", len(mt)) + mt.encode())
    return str(d)


CAT = Catalog(blocks={"gqa", "mlp", "rmsnorm"}, requirements={"llama": {"gqa", "mlp", "rmsnorm"}, "glm": {"mla", "moe"}})


def test_kld_top1_identity_and_noise():
    a = Fake().logits([1, 2, 3])
    assert reference.kld(a, a) == pytest.approx(0, abs=1e-12)
    assert reference.top1_agreement(a, a) == 1.0
    b = a + np.random.RandomState(3).randn(*a.shape) * 5
    assert reference.kld(a, b) > 0.1


def test_compare_pass_and_fail():
    ref = Fake()
    assert reference.compare(Fake(), ref, ref.tokenize)["ok"]
    bad = reference.compare(Fake(noise=8.0), ref, ref.tokenize)
    assert not bad["ok"] and bad["kld"] > 0.02


def test_pipeline_full_ok(tmp_path):
    path = mkdir_model(tmp_path)
    stopped = []
    summary = {"rows": [{"phase": "P1", "name": "decode", "ok": True, "detail": "52.0 tok/s"}]}
    rep = run_add(path, str(tmp_path / "out"), CAT, model_factory=lambda g, p, c: Fake(),
                  reference_factory=lambda p, f: Fake(), autotune=lambda g, c: {"k": 1},
                  serve=lambda g, p, c: ("http://x", "m", lambda: stopped.append(1)),
                  fullcheck_run=lambda cmd: summary, rivals={"llama.cpp": 40.0})
    assert rep.verified and stopped == [1]
    assert [s["name"] for s in rep.steps][-1] == "rivals"
    md = open(tmp_path / "out" / "ADD_REPORT.md").read()
    assert "PASS" in md and "1.30x" in md
    assert os.path.exists(tmp_path / "out" / "add_report.json")


def test_missing_block_stops_with_message(tmp_path):
    path = mkdir_model(tmp_path, mt="glm")
    rep = run_add(path, str(tmp_path / "out"), CAT)
    assert not rep.ok and rep.steps[-1]["name"] == "blocks"
    assert "mla" in rep.steps[-1]["detail"] and "missing from the catalog" in rep.steps[-1]["detail"]
    with pytest.raises(MissingBlockError):
        from kyojin_core.add.catalog import check_blocks
        check_blocks(CAT, {"model_type": "glm"})


def test_unknown_model_type_stops(tmp_path):
    rep = run_add(mkdir_model(tmp_path, mt="newarch"), str(tmp_path / "o"), CAT)
    assert not rep.ok and "newarch" in rep.steps[-1]["detail"]


def test_wrong_model_stops_before_full_check(tmp_path):
    called = []
    rep = run_add(mkdir_model(tmp_path), str(tmp_path / "o"), CAT, model_factory=lambda g, p, c: Fake(noise=8.0),
                  reference_factory=lambda p, f: Fake(), serve=lambda *a: called.append(1))
    assert not rep.ok and rep.steps[-1]["name"] == "reference" and not called


def test_skipped_steps_not_verified(tmp_path):
    rep = run_add(mkdir_model(tmp_path), str(tmp_path / "o"), CAT)
    assert rep.ok and not rep.verified
    assert "INCOMPLETE" in rep.to_markdown()


def test_gguf_config(tmp_path):
    path = mkdir_model(tmp_path, mt="qwen3", fmt="gguf")
    assert source.detect_format(path) == "gguf"
    assert source.read_config(path, "gguf")["model_type"] == "qwen3"


def test_download_failure_message(tmp_path):
    def boom(*a):
        raise OSError("404")
    rep = run_add("org/none", str(tmp_path / "o"), CAT, fetch=boom)
    assert rep.steps[0]["status"] == "fail" and "download" in rep.steps[0]["detail"]


def test_empty_dir_has_no_format(tmp_path):
    (tmp_path / "e").mkdir()
    rep = run_add(str(tmp_path / "e"), str(tmp_path / "o"), CAT)
    assert not rep.ok and "safetensors" in rep.steps[0]["detail"]


def test_fullcheck_command_quick():
    c = fullcheck.command("http://b", "m", "lane", "/o", harness="/h/full_check.py")
    assert "P0,P1,P3,P5" in c and c[c.index("--long-max") + 1] == "32768"
    assert fullcheck.command("b", "m", "l", "/o", long_max=1000)[-1] == "1000"


def test_directory_gguf_is_the_model_not_its_sidecar(tmp_path):
    """every reader of a GGUF directory opens the file the weight source opens: `mmproj-*` sorts before a lower-case model name and used to be taken"""
    from kyojin_core.add import source, wire
    from tests.weights.synth import write_gguf
    write_gguf(str(tmp_path / "mmproj-f16.gguf"), {"general.architecture": "clip"}, [("v.weight", [4, 2], 0, bytes(32))])
    write_gguf(str(tmp_path / "toy-f32.gguf"), {"general.architecture": "llama"}, [("token_embd.weight", [4, 7], 0, bytes(112))])
    cfg = source.read_config(str(tmp_path), "gguf")
    assert cfg["model_type"] == "llama" and wire._gguf_vocab(str(tmp_path)) == 7
    ws = wire.open_ws(str(tmp_path), cfg)
    assert [ws.get(n).native for n in ws.names()] == ["token_embd.weight"]
