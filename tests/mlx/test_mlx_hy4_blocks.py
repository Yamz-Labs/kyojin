"""W4: Hy4 stream blocks + catalog-layout MLA on MLX vs numpy (synthetic, no model); MLX-form Hy4 graph transform (no GPU)."""
import json, os
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backend import get_backend  # noqa: E402

PATH = os.environ.get("KYOJIN_MLX_PATH", os.path.expanduser("~/work/ink2wt_f2"))
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(PATH, "kyojin_mlx")), reason="kyojin_mlx tree not found (KYOJIN_MLX_PATH)")
os.environ.setdefault("KYOJIN_MLX_PATH", PATH)


def cos(a, b):
    a, b = np.float64(a).ravel(), np.float64(b).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_hyper_connection_and_residual_numpy():
    be, r = get_backend("mlx"), np.random.default_rng(0)
    T, hc, D = 3, 4, 64
    x = r.standard_normal((T, hc, D)).astype(np.float32)
    fn = (r.standard_normal((2 * hc, hc * D)) * 0.02).astype(np.float32); base = r.standard_normal(2 * hc).astype(np.float32); scale = np.array([0.5, 0.7], np.float32)
    norm = r.uniform(0.5, 1.5, D).astype(np.float32)
    eps, hce, mag = 1e-5, 1e-6, 2.0
    post, cur = be.hyper_connection(mx.array(x), hc=hc, eps=eps, hc_eps=hce, magnitude=mag, fn=mx.array(fn), base=mx.array(base), scale=mx.array(scale), norm=mx.array(norm))
    flat = x.reshape(T, -1); m = (flat / np.sqrt((flat ** 2).mean(-1, keepdims=True) + eps)) @ fn.T
    sg = lambda v: 1 / (1 + np.exp(-v))
    pre = sg(m[:, :hc] * scale[0] + base[:hc]) + hce; pst = mag * sg(m[:, hc:] * scale[1] + base[hc:]) + hce
    c = (pre[..., None] * x).sum(1); c = c / np.sqrt((c ** 2).mean(-1, keepdims=True) + eps) * norm
    assert cos(post, pst) > 0.99999 and cos(cur, c) > 0.99999
    out = np.array(be.hc_residual(mx.array(x), post, cur))
    assert cos(out, x + np.array(post)[..., None] * np.array(cur)[:, None, :]) > 0.99999
    assert np.array(be.expand_streams(mx.array(x[:, 0]), hc=hc)).shape == (T, hc, D)
    assert np.array(be.hyper_head(mx.array(x), hc=hc, eps=eps, hc_eps=hce, fn=mx.array(fn[:hc]), base=mx.array(base[:hc]), scale=mx.array(scale[:1]), norm=mx.array(norm))).shape == (T, D)


def test_mla_graph_block_numpy():
    be, r = get_backend("mlx"), np.random.default_rng(1)
    from kyojin_core.backends.mlx_mla import MlaKV
    T, nh, kv, rd, nope, vd = 6, 2, 32, 16, 24, 16
    q = r.standard_normal((T, nh * (nope + rd))).astype(np.float32); kva = r.standard_normal((T, kv + rd)).astype(np.float32)
    kb = (r.standard_normal((nh, kv, nope)) * 0.2).astype(np.float32); vb = (r.standard_normal((nh, vd, kv)) * 0.2).astype(np.float32)
    st = MlaKV()
    o = np.array(be.attn_mla_absorbed(mx.array(q), mx.array(kva), mx.arange(T), n_head=nh, kv_lora=kv, rope_dim=rd, window=0, rope_base=10000.0, k_b=mx.array(kb), v_b=mx.array(vb), sinks=None, state=st))
    # numpy: no rope on position 0 only is not enough, so compare against the same math with mx.fast.rope done in numpy (traditional pairs)
    def rope(v, pos):
        i = np.arange(rd // 2); th = pos[:, None] / (10000.0 ** (2 * i / rd)); c, s = np.cos(th), np.sin(th)
        a, b = v[..., 0::2], v[..., 1::2]; out = np.empty_like(v); out[..., 0::2] = a * c - b * s; out[..., 1::2] = a * s + b * c; return out
    pos = np.arange(T)
    qh = q.reshape(T, nh, nope + rd); qn, qp = qh[..., :nope], np.stack([rope(qh[:, h, nope:], pos) for h in range(nh)], 1)
    lat, kp = kva[:, :kv], rope(kva[:, kv:], pos)
    ref = np.zeros((T, nh, vd))
    for h in range(nh):
        sc = ((qn[:, h] @ kb[h].T) @ lat.T + qp[:, h] @ kp.T) * (nope + rd) ** -0.5
        sc = np.where(np.arange(T)[None] <= np.arange(T)[:, None], sc, -np.inf); p = np.exp(sc - sc.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        ref[:, h] = (p @ lat) @ vb[h].T
    assert cos(o, ref.reshape(T, -1)) > 0.99999
    assert st.n == T


def test_hy4_mlx_form_graph():
    from kyojin_core.graph import build
    d = os.path.join(os.path.dirname(__file__), "..", "graph")
    meta = json.load(open(os.path.join(d, "hy4_flash_meta.json")))
    names = {l.strip() for l in open(os.path.join(d, "hy4_flash_tensors.txt")) if l.strip()}
    cfg = {k.split(".", 1)[1]: v for k, v in meta.items() if k.startswith("hy_v4_flash.")}
    g = build({**cfg, "model_type": "hy_v4_flash"}, names)
    assert "rope" not in g.required_blocks()
    assert all("rope_base" in n.params for n in g.nodes if n.block == "attn_mla_absorbed")
