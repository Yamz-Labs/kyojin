"""conv_generic --reuse-experts-from on a tiny ERNIE: pack A (all experts K3), then a per-expert plan converted (1) from scratch and (2) reusing the
experts of A that keep their K. (2) must equal (1) byte for byte (all tensors + conv_report.json), and unchanged experts must equal A (determinism).
Needs ERNIE_REF_DIR (dir with tiny_config.json + ref_tiny.py). Tiny GPU run, < 1 GB. Run: ERNIE_REF_DIR=... python -m pytest tests/test_conv_reuse.py --noconftest -q"""
import importlib, json, os, struct, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
REF = os.environ.get("ERNIE_REF_DIR")
pytestmark = pytest.mark.skipif(not REF or not os.path.exists(os.path.join(REF or "", "tiny_config.json")), reason="ERNIE_REF_DIR not set")


def raw(p):
    b = open(p, "rb").read(); n = struct.unpack("<Q", b[:8])[0]; h = json.loads(b[8:8 + n]); d = b[8 + n:]
    return {k: (v["dtype"], v["shape"], d[v["data_offsets"][0]:v["data_offsets"][1]]) for k, v in h.items() if k != "__metadata__"}


def test_reuse_equals_full_requant(tmp_path, monkeypatch):
    mk, gen = importlib.import_module("make_tiny_ernie"), importlib.import_module("conv_generic")
    src, cal = tmp_path / "src", tmp_path / "cal.safetensors"
    monkeypatch.setattr(sys, "argv", ["mk", str(src), "--ref-dir", REF, "--cal", str(cal), "--rows", "32", "--cols", "128"])
    mk.main()
    eb = tmp_path / "eb.json"
    eb.write_text('{"1":{"0":2,"3":4},"2":{"5":2,"6":3},"3":{"1":4}}')
    base = ["--cal", str(cal), "--rows", "32", "--cols", "128", "--k-attn", "4", "--k-mlp", "4", "--k-expert", "3", "--head-bits", "6", "--fp-prefix", "--expert-mode", "routed",
            "--dtype", "float32", "--min-expert-tokens", "4", "--bs", "8", "--hessian-weight", "gate", "--keep-ckpt", "--layer-resume"]

    def run(out, *extra):
        monkeypatch.setattr(sys, "argv", ["conv", str(src), str(out), *base, *extra])
        gen.main()
        return raw(out / "model.safetensors")
    A = run(tmp_path / "A")
    C = run(tmp_path / "C", "--expert-bits", str(eb))
    B = run(tmp_path / "B", "--expert-bits", str(eb), "--reuse-experts-from", str(tmp_path / "A"))
    assert B == C and json.load(open(tmp_path / "B/conv_report.json")) == json.load(open(tmp_path / "C/conv_report.json"))
    changed = {k.rsplit(".", 1)[0] for k in B if k.endswith(".trellis") and ".experts." in k and B[k] != A[k]}
    assert len(changed) == 12                                                  # (1,0) (1,3) (2,5) (3,1) x w1 w2 w3; (2,6) stays K3
    assert all(B[k] == A[k] for k in B if ".experts." in k and k.rsplit(".", 1)[0] not in changed)
