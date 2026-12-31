"""--ablation on MLX (F15, V1 kyojin-mac parity), mx.cpu, no torch: the refusal-direction projection y <- y - w R^T (R y) as runtime
patches on the stepper's graph executor (ablit.load_patches, MlxEngine._arm_ablation).

- hook points: ablit.sites finds every residual write of the graph the MLX Executor really runs (fuse_mhc fused hc_residual_pre_norm forms included),
  the same (layer, kind, node) as the unfused graph torch runs, so one spec file serves both;
- exactness: the patched model == the model whose writer matrices are edited W' = W - w R^T (R W) (the projection is linear in the writer output), on
  prefill and on compiled decode;
- the engine arms the spec on the stepper it builds and on every rebuild, a spec for another model is a load error, off = nothing patched;
- the disk KV namespace carries the spec signature (a checkpoint of another spec, or of none, is never restored)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

from tests.server.test_mlx_engine_smoke import CAP, CHUNK, _cfg  # noqa: E402
from tests.ernie55.test_mac_spec_suspects import _weights  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HID = 64


def _graph():
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.builders import hc_hybrid as B55
    keep = B55.map_config
    B55.map_config = lambda c: None
    try:
        return build(_cfg())
    finally:
        B55.map_config = keep


def _stepper(W=None, patch_spec=None):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph.exec import Executor
    mx.set_default_device(mx.cpu)
    st = Stepper(Executor(_graph(), MLXBackend(), W or _weights(_cfg(), mx.float32), new_state_fixed(CAP)), chunk=CHUNK)
    if patch_spec:
        from kyojin_core import ablit
        st.ex.patch = ablit.load_patches(patch_spec, st.ex.g)[0]
    return st


def _spec(tmp_path, attn_w=(2.0, 1.5), mlp_w=(1.0, 0.0), K=2, seed=0, name="ablit.json", n_layers=2):
    from safetensors.numpy import save_file
    R = np.random.default_rng(seed).standard_normal((K, HID)).astype(np.float32)
    R = np.ascontiguousarray(np.linalg.qr(R.T)[0].T, dtype=np.float32)    # orthonormal rows; C order (safetensors.numpy writes the memory buffer as is)
    p = str(tmp_path / name)
    save_file({"R": R}, p + ".safetensors")
    json.dump({"hidden": HID, "n_layers": n_layers, "attn_w": list(attn_w)[:n_layers] + [0.0] * (n_layers - len(attn_w)),
               "mlp_w": list(mlp_w)[:n_layers] + [0.0] * (n_layers - len(mlp_w))}, open(p, "w"))
    return p, R


def _run(st, ids, n=6):
    lg = st.prefill(ids)
    first = np.array(lg[-1].astype(mx.float32))
    out = [int(mx.argmax(lg[-1]).item())]
    rows = [first]
    while len(out) < n:
        r = st.step([out[-1]])[-1]
        rows.append(np.array(r.astype(mx.float32)))
        out.append(int(mx.argmax(r).item()))
    return out, rows


def _ids(n=21, seed=4):
    return np.random.default_rng(seed).integers(1, 90, n).tolist()


def test_the_package_needs_no_torch():
    code = ("import sys\nimport kyojin_core.ablit, kyojin_core.backends.mlx_graph_ops, kyojin_core.server.ablation\n"
            "from kyojin_core import ablit\nablit.sites\nassert 'torch' not in sys.modules\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-600:]


def test_sites_on_the_fused_graph_the_mlx_executor_runs():
    from kyojin_core import ablit
    st = _stepper()
    blocks = {n.block for n in st.ex.g.nodes}
    assert "hc_residual_pre_norm" in blocks                                  # the MLX executor runs the fuse_mhc form
    want = [(0, "attn", "l0.ob"), (0, "mlp", "l0.mlp"), (1, "attn", "l1.o"), (1, "mlp", "l1.ffn")]
    assert ablit.sites(st.ex.g) == want
    assert ablit.sites(_graph()) == want                                     # the unfused graph (torch): same hook points, one spec for both


def _folded_weights(R, attn_w, mlp_w):
    """the reference: writer matrices edited in place (W' = W - w R^T (R W) along their residual axis), no runtime patch"""
    base = _weights(_cfg(), mx.float32)
    _run(_stepper(W=base), _ids(), n=2)                                      # the toy draws each weight on its first read: let the model read them in its order
    g = _graph()
    nodes = {n.id: n for n in g.nodes}
    from kyojin_core import ablit
    edit = {}
    for L, kind, nid in ablit.sites(g):
        w = (attn_w if kind == "attn" else mlp_w)[L]
        if not w:
            continue
        names = ablit._writer_names(nodes[nid])
        assert names, nid
        for nm in names:
            W = np.array(base(nm).astype(mx.float32))
            if W.shape[-2] == HID:
                W = W - w * (R.T @ (R @ W))
            else:
                assert W.shape[-1] == HID
                W = W - w * ((W @ R.T) @ R)
            edit[nm] = mx.array(W.astype(np.float32))
    return lambda nm: edit[nm] if nm in edit else base(nm)


def test_patched_model_equals_edited_writer_weights(tmp_path):
    attn_w, mlp_w = (2.0, 1.5), (1.0, 0.0)                                   # l1.ffn (routed + shared MoE add) left out: its writers are many
    p, R = _spec(tmp_path, attn_w, mlp_w)
    ids = _ids()
    got, got_rows = _run(_stepper(patch_spec=p), ids)
    ref, ref_rows = _run(_stepper(W=_folded_weights(R, attn_w, mlp_w)), ids)
    plain, plain_rows = _run(_stepper(), ids)
    for a, b in zip(got_rows, ref_rows):                                     # prefill row + compiled decode rows (fp32 projection vs folded weights: ~3e-4)
        np.testing.assert_allclose(a, b, rtol=5e-4, atol=5e-4)
    assert got == ref
    assert max(float(np.abs(a - b).max()) for a, b in zip(got_rows, plain_rows)) > 1e-2   # the hook changes the model


def test_moe_site_and_per_layer_directions(tmp_path):
    """the MoE output site (routed + shared add) and a per-layer R [L, K, d]: the projection of the site output itself (no writer to fold)"""
    from safetensors.numpy import save_file
    from kyojin_core import ablit
    p, _ = _spec(tmp_path, (0.0, 0.0), (0.0, 3.0))
    R = np.ascontiguousarray(np.stack([np.linalg.qr(np.random.default_rng(s).standard_normal((HID, 1)))[0].T for s in (1, 2)]), dtype=np.float32)
    save_file({"R": R}, p + ".safetensors")
    st = _stepper()
    patches, rep = ablit.load_patches(p, st.ex.g)
    assert list(patches) == ["l1.ffn"] and rep["hook_sites"] == 1
    y = mx.array(np.random.default_rng(3).standard_normal((5, HID)).astype(np.float32))
    out = np.array(patches["l1.ffn"](y))
    r = R[1]
    np.testing.assert_allclose(out, np.array(y) - 3.0 * (np.array(y) @ r.T) @ r, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out @ r.T, -2 * (np.array(y) @ r.T), rtol=1e-4, atol=1e-5)   # w = 1 nulls the direction, w = 3 flips it: R y' = -2 R y


def test_spec_for_another_model_is_refused(tmp_path):
    from kyojin_core import ablit
    p, _ = _spec(tmp_path, n_layers=3)
    with pytest.raises(ValueError, match="layer weights"):
        ablit.load_patches(p, _stepper().ex.g)


# ------------------------------------------------------------------------------------------------ engine + server switch
def _engine(spec=None, logs=None):
    from kyojin_core.server.mlx_engine import MlxEngine
    eng = MlxEngine(_stepper, ctx=CAP - CHUNK, log=(logs.append if logs is not None else lambda *a: None), chunk=CHUNK, cfg=_cfg())
    eng.pc_on = False
    if spec:
        eng.ablation = spec
    return eng


def _serve(eng, ids, n=6):
    eng.start()
    try:
        eng.ready.wait(60)
        assert eng.load_error is None, eng.load_error
        h = eng.submit(ids, max_new=n)
        toks = []
        while True:
            ev = h.events.get(timeout=60)
            if ev[0] != "tok":
                break
            toks.append(ev[1])
        return toks
    finally:
        eng.stop()


def test_engine_arms_the_spec_and_serves_the_patched_model(tmp_path):
    p, R = _spec(tmp_path)
    ids = _ids()
    logs = []
    eng = _engine(p, logs)
    toks = _serve(eng, ids)
    assert toks == _run(_stepper(patch_spec=p), ids)[0]
    assert set(eng.st.ex.patch) == {"l0.ob", "l0.mlp", "l1.o"} and eng.ablation_report["hook_sites"] == 3
    assert any("ablation armed on MLX" in m for m in logs)
    off = _engine()
    assert _serve(off, ids) == _run(_stepper(), ids)[0] and not off.st.ex.patch


def test_engine_rearms_on_rebuild(tmp_path):
    p, _ = _spec(tmp_path)
    eng = _engine(p)

    def mk():
        st = _stepper()
        st.rebuild = mk
        return st
    eng.make_stepper = mk
    _serve(eng, _ids())
    old = eng.st
    eng._rebuild_for_flags()                                                           # /admin/flags: new stepper, compiled programs re-traced
    assert eng.st is not old and set(eng.st.ex.patch) == {"l0.ob", "l0.mlp", "l1.o"}


@pytest.mark.parametrize("kind,why", [("layers", "layer weights"), ("zero", "hooks no site")])
def test_a_spec_that_does_not_fit_is_a_load_error(tmp_path, kind, why):
    p, _ = _spec(tmp_path, n_layers=3) if kind == "layers" else _spec(tmp_path, (0.0, 0.0), (0.0, 0.0))
    eng = _engine(p)
    eng.start()
    try:
        eng.ready.wait(60)
        assert eng.load_error and why in eng.load_error
    finally:
        eng.stop()


def test_server_switch_and_disk_namespace(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kyojin_core.engine import kv_disk as K
    from kyojin_core.server import ablation
    monkeypatch.delenv(ablation.SIG_ENV, raising=False)
    p, _ = _spec(tmp_path)
    base = K.namespace("mlx", None, CHUNK)
    monkeypatch.setenv(ablation.SIG_ENV, "stale")                            # e.g. inherited from a shell that served an ablated pack
    assert ablation.prepare_mlx(SimpleNamespace(ablation="off"), str(tmp_path)) is None and ablation.SIG_ENV not in os.environ
    assert ablation.prepare_mlx(SimpleNamespace(ablation=p), str(tmp_path)) == p
    sig = os.environ[ablation.SIG_ENV]
    armed = K.namespace("mlx", None, CHUNK)
    assert armed != base and armed["env"]["KYOJIN_ABLATION_SIG"] == sig
    p2, _ = _spec(tmp_path, seed=9, name="other.json")
    ablation.prepare_mlx(SimpleNamespace(ablation=p2), str(tmp_path))
    assert K.namespace("mlx", None, CHUNK) not in (base, armed)              # another spec: another namespace
    os.makedirs(tmp_path / "pack" / "decensor")
    for f in ("ablit.json", "ablit.json.safetensors"):
        os.replace(tmp_path / f, tmp_path / "pack" / "decensor" / f)
    assert ablation.prepare_mlx(SimpleNamespace(ablation="auto"), str(tmp_path / "pack")).endswith("decensor/ablit.json")
    with pytest.raises(SystemExit, match="ships no"):
        ablation.prepare_mlx(SimpleNamespace(ablation="auto"), str(tmp_path))
    eng = SimpleNamespace(ablation=None)
    ablation.install_mlx(eng, p)
    assert eng.ablation == p
    monkeypatch.delenv(ablation.SIG_ENV, raising=False)
