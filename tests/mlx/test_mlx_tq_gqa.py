"""Shared TurboQuant KV on the MLX graph GQA attention (backends/mlx_tq_kv): eligibility on shapes, attn_gqa routing, numerics vs the unquantized
cache and vs the TQ cache driven directly, spec rewind / restore, disk-tier round trip, engine KV bytes and KV_INFO."""
import copy

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.kv import tq_format as F  # noqa: E402
from kyojin_core.backends import mlx_tq_kv as TK  # noqa: E402
from kyojin_core.backends.mlx_gqa_gdn import GqaGdnBlocks  # noqa: E402
from kyojin_core.backends.mlx_mla import MlaKV, new_state, new_state_fixed  # noqa: E402

H, KVH, HD = 8, 2, 128
SPEC = {"kind": "kv", "n_kv": KVH, "head_dim": HD}


def _rows(T, seed):
    r = np.random.default_rng(seed)
    q = mx.array(r.standard_normal((T, H * HD)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(r.standard_normal((T, KVH * HD)).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array(r.standard_normal((T, KVH * HD)).astype(np.float32)).astype(mx.bfloat16)
    return q, k, v


def _attn(be, st, q, k, v, pos0):
    pos = mx.arange(pos0, pos0 + q.shape[0], dtype=mx.int32)
    return be.attn_gqa(q, k, v, pos, n_head=H, n_kv=KVH, head_dim=HD, window=0, state=st)


def _cos(a, b):
    a, b = np.array(a.astype(mx.float32)).ravel(), np.array(b.astype(mx.float32)).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@pytest.fixture
def tq_env(monkeypatch):
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:64")
    return TK.tq_config()


def test_config_and_eligibility(monkeypatch):
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    assert TK.tq_config() is None
    for bad in ("3:3:4:256", "6:6:4", "a:b:c:d"):
        monkeypatch.setenv("KYOJIN_TQ", bad)
        with pytest.raises(ValueError):
            TK.tq_config()
    cfg = dict(kbits=5, vbits=6, sink=4, window=256)
    assert TK.eligible({"kind": "kv", "n_kv": 4, "head_dim": 256}, cfg)
    assert TK.eligible({"kind": "kv", "n_kv": 2, "head_dim": 64}, cfg)
    for spec in ({"kind": "kv", "n_kv": 4, "head_dim": 96}, {"kind": "kv", "n_kv": 4, "head_dim": 128, "window": 4096},
                 {"kind": "kv", "n_kv": 4, "head_dim": 128, "bias_sink": True}, {"kind": "kv", "kv_lora": 512},
                 {"kind": "kv", "n_kv": 4, "head_dim": 128, "mla_dsa": {}}, {"kind": "recurrent"}):
        assert not TK.eligible(spec, cfg), spec
    assert not TK.eligible({"kind": "kv", "n_kv": 4, "head_dim": 128}, None)


def test_state_factories(tq_env, monkeypatch):
    assert isinstance(new_state("kv0", SPEC), TK.TqGqaKV)
    assert isinstance(new_state_fixed(512)("kv0", SPEC), TK.FixedTqKV)
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:0")                         # no fp16 window: growing state (the fused kernel needs the ring for T > 1)
    assert isinstance(new_state_fixed(512)("kv0", SPEC), TK.TqGqaKV)
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:64")
    assert not isinstance(new_state("kv0", {**SPEC, "window": 128}), TK.TqGqaKV)
    monkeypatch.delenv("KYOJIN_TQ")
    assert isinstance(new_state("kv0", SPEC), MlaKV)


def test_attn_matches_direct_cache_and_fp16(tq_env):
    """prefill 300 rows + 6 decode rows + a 4-row verify: bitwise the TQ cache driven by hand, close to the unquantized cache"""
    from kyojin_core.ext.mlx.tq import TQKVCache
    be = GqaGdnBlocks()
    st, ref, ctl = TK.TqGqaKV(SPEC, tq_env), MlaKV(dict(SPEC)), TQKVCache(**tq_env)
    pos = 0
    for i, T in enumerate((300, 1, 1, 1, 1, 1, 1, 4)):
        q, k, v = _rows(T, i)
        o = _attn(be, st, q, k, v, pos)
        o_ref = _attn(be, ref, q, k, v, pos)
        ctl.update_and_fetch(k.reshape(1, T, KVH, HD).transpose(0, 2, 1, 3), v.reshape(1, T, KVH, HD).transpose(0, 2, 1, 3))
        o_ctl = ctl.attend(q.reshape(1, T, H, HD).transpose(0, 2, 1, 3), HD ** -0.5)[0].transpose(1, 0, 2).reshape(T, -1)
        mx.eval(o, o_ref, o_ctl)
        assert o.shape == (T, H * HD) and o.dtype == q.dtype
        assert mx.array_equal(o, o_ctl.astype(o.dtype)).item(), f"step {i}"
        assert _cos(o, o_ref) > 0.995, (i, _cos(o, o_ref))
        pos += T
    assert st.n == pos


def test_rewind_restore_and_deepcopy(tq_env):
    from kyojin_core.engine.state_kinds import TqGqa
    be, kind = GqaGdnBlocks(), TqGqa()
    st = TK.TqGqaKV(SPEC, tq_env)
    q, k, v = _rows(200, 1)
    _attn(be, st, q, k, v, 0)
    snap = kind.snapshot(st)
    cp = copy.deepcopy(st)
    q4, k4, v4 = _rows(4, 2)
    _attn(be, st, q4, k4, v4, 200)
    assert kind.matches(st) and kind.rewind(st, snap, 1) and st.n == 201
    q1, k1, v1 = _rows(1, 3)
    o_a = _attn(be, st, q1, k1, v1, 201)
    kind.restore(st, snap)
    assert st.n == 200
    _attn(be, st, q4[:1], k4[:1], v4[:1], 200)
    o_b = _attn(be, st, q1, k1, v1, 201)
    _attn(be, cp, q4[:1], k4[:1], v4[:1], 200)
    o_c = _attn(be, cp, q1, k1, v1, 201)
    assert mx.array_equal(o_a, o_b).item() and mx.array_equal(o_a, o_c).item()
    # restore after more rows than the fp16 rollback margin: exact (the fork), not the lossy refill of a trim
    snap2, cp2 = kind.snapshot(st), copy.deepcopy(st)
    qx, kx, vx = _rows(100, 6)
    _attn(be, st, qx, kx, vx, 202)
    kind.restore(st, snap2)
    assert st.n == 202
    assert mx.array_equal(_attn(be, st, q1, k1, v1, 202), _attn(be, cp2, q1, k1, v1, 202)).item()


def test_disk_tier_round_trip(tq_env):
    from kyojin_core.engine import kv_disk
    be = GqaGdnBlocks()
    st = TK.TqGqaKV(SPEC, tq_env)
    q, k, v = _rows(150, 4)
    _attn(be, st, q, k, v, 0)
    mx.eval(st.c.kq, st.c.vq)
    skel, blobs = kv_disk.encode({"kv0": st})
    back = kv_disk.decode(skel, dict(blobs), template={"kv0": TK.TqGqaKV(SPEC, tq_env)})["kv0"]
    q1, k1, v1 = _rows(1, 5)
    assert mx.array_equal(_attn(be, st, q1, k1, v1, 150), _attn(be, back, q1, k1, v1, 150)).item()


def test_engine_kv_bytes_and_info(monkeypatch):
    from kyojin_core.engine.ctx_plan import config_per_token
    from kyojin_core.server import mlx_meta
    cfg = {"num_hidden_layers": 64, "full_attention_interval": 4, "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256}
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    fp16 = config_per_token(cfg)
    assert fp16 == 16 * 2 * 4 * 256 * 2
    mlx_meta.kv_format_notes(cfg=cfg)
    assert mlx_meta.KV_INFO["kv_format"] == "unquantized" and not mlx_meta.KV_INFO["kv_ignored"]
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:256")
    tq = config_per_token(cfg, mlx_meta.current_kv_format())
    assert tq == 16 * 4 * (12 * 256 // 8 + 4) and 0.37 < tq / fp16 < 0.39
    assert mlx_meta.kv_format_notes(cfg=cfg) == [] and mlx_meta.KV_INFO["kv_format"] == "tq k6v6 sink4 window256"
    mla = {"num_hidden_layers": 4, "num_attention_heads": 8, "kv_lora_rank": 512, "qk_rope_head_dim": 64}
    assert config_per_token(mla, mlx_meta.current_kv_format()) == 4 * 576 * 2
    notes = mlx_meta.kv_format_notes(cfg=mla)
    assert len(notes) == 1 and mlx_meta.KV_INFO["kv_format"] == "unquantized" and mlx_meta.KV_INFO["kv_ignored"] == ["KYOJIN_TQ=6:6:4:256"]
    monkeypatch.setenv("KYOJIN_KVWIN", "4:4:64:4:128")
    assert any("KYOJIN_KVWIN" in n for n in mlx_meta.kv_format_notes(cfg=cfg))


def test_graph_states_fixed(tq_env, monkeypatch):
    from kyojin_core.server.mlx_meta import _all_states_fixed

    class G:
        states = {"kv3": dict(SPEC), "rec0": {"kind": "recurrent"}}
    assert TK.graph_states(G, TK.tq_config())[1] == ["kv3"]
    assert _all_states_fixed(G) is True
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:0")
    assert _all_states_fixed(G) is False


def _close(a, b, tol=2e-3):
    a, b = np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-9)) < tol and _cos(mx.array(a), mx.array(b)) > 0.99999


SEQ = (300, 1, 1, 1, 4, 1, 37, 1, 8, 1)                                 # prompt, decode, verify, a short prompt piece, ...


def test_fixed_matches_growing(tq_env):
    be = GqaGdnBlocks()
    gr, fx = TK.TqGqaKV(SPEC, tq_env), TK.FixedTqKV(1024, SPEC, tq_env)
    pos = 0
    for i, T in enumerate(SEQ):
        q, k, v = _rows(T, 10 + i)
        fx.live = None if i % 2 else 512
        o_g, o_f = _attn(be, gr, q, k, v, pos), _attn(be, fx, q, k, v, pos)
        assert o_f.shape == (T, H * HD) and o_f.dtype == q.dtype
        assert _close(o_f, o_g), (i, T)
        pos += T
    assert int(fx["n"].item()) == pos == gr.n


def test_fixed_compiled_decode(tq_env):
    """the Stepper's pattern: mx.compile(step, inputs=state, outputs=state), the position an input array -> same rows as eager"""
    be = GqaGdnBlocks()
    a, b = TK.FixedTqKV(1024, SPEC, tq_env), TK.FixedTqKV(1024, SPEC, tq_env)
    q, k, v = _rows(300, 1)
    _attn(be, a, q, k, v, 0); _attn(be, b, q, k, v, 0)
    a.live = b.live = 512
    st = {"kv": b}

    def step(q1, k1, v1, p):
        return be.attn_gqa(q1, k1, v1, p, n_head=H, n_kv=KVH, head_dim=HD, window=0, state=st["kv"])
    prog = mx.compile(step, inputs=st, outputs=st)
    for i in range(6):
        q1, k1, v1 = _rows(1, 50 + i)
        o_e = _attn(be, a, q1, k1, v1, 300 + i)
        o_c = prog(q1, k1, v1, mx.array([300 + i], dtype=mx.int32))
        mx.eval(o_c, b)
        assert mx.array_equal(o_e, o_c).item(), i
    assert int(b["n"].item()) == 306


def test_fixed_rewind_and_restore(tq_env):
    from kyojin_core.engine.state_kinds import FixedTq
    be, kind = GqaGdnBlocks(), FixedTq()
    fx, ref = TK.FixedTqKV(1024, SPEC, tq_env), TK.FixedTqKV(1024, SPEC, tq_env)
    q, k, v = _rows(400, 2)
    _attn(be, fx, q, k, v, 0); _attn(be, ref, q, k, v, 0)
    snap = kind.snapshot(fx)
    q4, k4, v4 = _rows(4, 3)
    _attn(be, fx, q4, k4, v4, 400)                                      # verify 4 rows, keep 1
    assert kind.matches(fx) and kind.rewind(fx, kind.snapshot_light(fx) | {"n": snap["n"]}, 1)
    _attn(be, ref, q4[:1], k4[:1], v4[:1], 400)
    for i in range(3):
        q1, k1, v1 = _rows(1, 60 + i)
        assert mx.array_equal(_attn(be, fx, q1, k1, v1, 401 + i), _attn(be, ref, q1, k1, v1, 401 + i)).item(), i
    kind.restore(fx, snap)
    assert int(fx["n"].item()) == 400
    ref2 = TK.FixedTqKV(1024, SPEC, tq_env)
    _attn(be, ref2, q, k, v, 0)
    q1, k1, v1 = _rows(1, 70)
    assert mx.array_equal(_attn(be, fx, q1, k1, v1, 400), _attn(be, ref2, q1, k1, v1, 400)).item()


def test_fixed_mixed_dtypes(tq_env):
    """fp32 prompt rows then fp16 decode rows (graphs whose prompt path keeps K / V in fp32): one fp16 state, the kernels see one dtype"""
    be = GqaGdnBlocks()
    fx = TK.FixedTqKV(1024, SPEC, tq_env)
    q, k, v = _rows(300, 1)
    o = _attn(be, fx, q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), 0)
    assert o.dtype == mx.float32 and fx["rk"].dtype == mx.float16 == fx["sk"].dtype
    for i in range(3):
        q1, k1, v1 = _rows(1, 80 + i)
        o = _attn(be, fx, q1.astype(mx.float16), k1.astype(mx.float16), v1.astype(mx.float16), 300 + i)
        mx.eval(o)
        assert fx["rk"].dtype == mx.float16 and o.dtype == mx.float16
    q1, k1, v1 = _rows(1, 90)
    mx.eval(_attn(be, fx, q1, k1, v1, 303))                              # bf16 rows into the fp16 state


class _TqOracle:
    """fp64 reference of TQ attention (numpy): rotation y = H diag(s) x / sqrt(D) in fp64; key / value j of query row pr is the fp16-rounded rotated row when
    j < sink or j > pr - window, else its pool version (codebook codes of y / |y|, fp16 scale |y| / |c|); softmax in fp64; output unrotated."""

    def __init__(self, cfg, h, kvh, hd):
        from kyojin_core.ext.mlx import tq as TQ
        hm = np.ones((1, 1))
        while hm.shape[0] < hd:
            hm = np.block([[hm, hm], [hm, -hm]])
        self.M = hm / np.sqrt(hd) * np.array([1.0 if c == "1" else -1.0 for c in TQ.SIGNS[:hd]])
        self.cfg, self.h, self.kvh, self.hd = cfg, h, kvh, hd
        self.cb = {b: TQ.codebook(hd, b).astype(np.float64) for b in (cfg["kbits"], cfg["vbits"])}
        self.mid = {b: TQ.midpoints(hd, b).astype(np.float64) for b in self.cb}
        self.rows = []                                                  # per position: (k16, kpool, v16, vpool) [kvh, hd]

    def _both(self, x, bits):
        y = x @ self.M.T
        nrm = np.sqrt((y * y).sum(-1, keepdims=True))
        c = self.cb[bits][np.searchsorted(self.mid[bits], y / nrm, side="left")]
        sc = (nrm / np.sqrt((c * c).sum(-1, keepdims=True))).astype(np.float16).astype(np.float64)
        return y.astype(np.float16).astype(np.float64), c * sc

    def __call__(self, q, k, v, pos):
        f = lambda a, n: np.array(a.astype(mx.float32)).astype(np.float64).reshape(a.shape[0], n, self.hd)
        q, k, v = f(q, self.h), f(k, self.kvh), f(v, self.kvh)
        sink, win, rep = self.cfg["sink"], self.cfg["window"], self.h // self.kvh
        out = []
        for t in range(q.shape[0]):
            self.rows.append(self._both(k[t], self.cfg["kbits"]) + self._both(v[t], self.cfg["vbits"]))
            pr = pos + t
            fp = [j < sink or j > pr - win for j in range(pr + 1)]
            K = np.stack([self.rows[j][0 if fp[j] else 1] for j in range(pr + 1)], 1)    # [kvh, pr + 1, hd]
            V = np.stack([self.rows[j][2 if fp[j] else 3] for j in range(pr + 1)], 1)
            qr = (q[t] @ self.M.T).reshape(self.kvh, rep, self.hd)
            s = np.einsum("grd,gjd->grj", qr, K) / np.sqrt(self.hd)
            p = np.exp(s - s.max(-1, keepdims=True))
            o = np.einsum("grj,gjd->grd", p / p.sum(-1, keepdims=True), V)
            out.append((o.reshape(self.h, self.hd) @ self.M).reshape(-1))
        return np.stack(out)


def _err(o, ref):
    a = np.array(o.astype(mx.float32)).astype(np.float64)
    a = a.reshape(ref.shape)
    rel = float(np.abs(a - ref).max() / np.abs(ref).max())
    cos = float((a * ref).sum() / (np.linalg.norm(a) * np.linalg.norm(ref)))
    return rel, cos


def test_fixed_decode_rows_past_the_window(tq_env):
    """decode / verify rows only, from position 0 (sink rows written on device) to past the fp16 window (pool rows written by the row path then read).
    Each state against the fp64 oracle, not against each other: the fixed state's row write rotates by FWHT and the growing state by a matmul, both within
    rounding of the fp64 rotation (codes equal, fp16 rows within 1 ulp), so their bf16 outputs differ by output-rounding flips. Bound = the floor measured with
    the matmul rotation in both states (rel 4.8e-3, cos 0.9999953 on cpu and gpu, 4 and 6 bits) plus margin; a wrong key / row costs > 1e-2."""
    be = GqaGdnBlocks()
    gr, fx = TK.TqGqaKV(SPEC, tq_env), TK.FixedTqKV(512, SPEC, tq_env)
    orc = _TqOracle(tq_env, H, KVH, HD)
    pos, i = 0, 0
    while pos < 110:
        T = (1, 2, 1, 3)[i % 4]
        q, k, v = _rows(T, 200 + i)
        ref = orc(q, k, v, pos)
        (rg, cg), (rf, cf) = _err(_attn(be, gr, q, k, v, pos), ref), _err(_attn(be, fx, q, k, v, pos), ref)
        assert rg <= 6e-3 and cg >= 0.99999, ("growing", pos, T, rg, cg)
        assert rf <= 6e-3 and cf >= 0.99999 and rf <= rg + 1e-3, ("fixed", pos, T, rf, cf, rg)
        pos, i = pos + T, i + 1


@pytest.mark.parametrize("bits,hd,kvh,h", [(4, 256, 2, 16), (6, 128, 2, 8), (5, 64, 4, 8)])
def test_decode_new_row_matches_write_then_decode(monkeypatch, bits, hd, kvh, h):
    """T = 1 decode takes the new k / v row as a kernel input (reads the buffers before the step's write): same rows as writing first and attending the written
    buffers (rotation by FWHT in the kernel vs the matmul: fp16 rounding of one row only), at every position class: sink, inside the window, past it, tile edges"""
    monkeypatch.setenv("KYOJIN_TQ", f"{bits}:{bits}:4:64")
    cfg = TK.tq_config()
    spec = {"kind": "kv", "n_kv": kvh, "head_dim": hd}
    st = TK.FixedTqKV(512, spec, cfg)
    st._alloc(kvh, hd, mx.float16)
    st.live = 512
    r = np.random.default_rng(7)
    rows = lambda *s: mx.array(r.standard_normal(s).astype(np.float32)).astype(mx.float16)
    for p in range(0, 200):
        q, k, v = rows(1, h, 1, hd), rows(1, kvh, 1, hd), rows(1, kvh, 1, hd)
        pos = mx.array([p], dtype=mx.int32)
        before = {kk: st[kk] for kk in st}
        o_new = TK.S_.fixed_attend(TK.KIT.o, TK.KIT, st, q, k, v, pos, hd ** -0.5)    # the decode path (new row as input)
        after = {kk: st[kk] for kk in st}
        for kk, vv in before.items():                                   # reference: the write program, then the kernel over the written buffers
            st[kk] = vv
        prog = TK.S_.row_program(TK.KIT, 1, bits, bits, st.NS, st.R, 4, 64, st.capT)
        keys = ("kw", "ks", "vw", "vs", "sk", "sv", "rk", "rv")
        out = prog(*(st[kk] for kk in keys), k, v, pos)
        sh = st.shell()
        sh.kq, sh.vq = (out[0], out[1]), (out[2], out[3])
        sh.sk, sh.sv, sh.rk, sh.rv = out[4:8]
        o_ref = sh._decode(q, hd ** -0.5, dyn=(out[9], 512))
        sh.kq = sh.vq = sh.sk = sh.sv = sh.rk = sh.rv = None
        for kk, vv in after.items():
            st[kk] = vv
        for kk, vv in zip(keys, out[:8]):                               # the state the decode path left = the write program's state, bit for bit
            assert mx.array_equal(st[kk], vv).item(), (p, kk)
        a, b = np.array(o_new.astype(mx.float32)), np.array(o_ref.astype(mx.float32))
        assert np.abs(a - b).max() / np.abs(b).max() <= 4e-3, p
        assert _cos(o_new, o_ref) >= 0.99998, p


@pytest.mark.parametrize("bits,hd,kvh,T,p0", [(4, 256, 2, 1, 0), (4, 256, 2, 1, 300), (6, 256, 4, 3, 2), (5, 128, 2, 8, 97), (6, 64, 8, 1, 3), (4, 128, 4, 5, 40)])
def test_row_write_kernel_matches_ops(bits, hd, kvh, T, p0):
    """ext/mlx/tq.tq_row_write (one dispatch) = rotate + tq_write done with separate ops: codes equal except rare adjacent codes (fp32 FWHT vs matmul
    rounding), scales and fp16 rows within 1 fp16 ulp, in the ring slots p % R and the sink; every other ring / sink row copied exactly"""
    from kyojin_core.ext.mlx import tq as TQ
    r = np.random.default_rng(bits * 1000 + hd + T + p0)
    f16 = mx.float16
    kn = mx.array(r.standard_normal((kvh, T, hd)).astype(np.float32)).astype(mx.bfloat16)
    vn = mx.array(r.standard_normal((kvh, T, hd)).astype(np.float32)).astype(mx.bfloat16)
    R, NS = 64 + 80, 5
    old = [mx.array(r.standard_normal((1, kvh, n, hd)).astype(np.float32)).astype(f16) for n in (R, R, NS, NS)]      # ring k / v, sink k / v
    got = TQ.tq_row_write(kn, vn, *old, mx.array([p0], dtype=mx.int32), bits, bits)
    f32 = lambda a: np.array(a.astype(mx.float32))[0]
    p = np.arange(p0, p0 + T)
    for i, x in enumerate((kn, vn)):
        words, scales = got[2 * i:2 * i + 2]
        y = TQ.TQKVCache().rot(x.reshape(-1, hd))                               # [H * T, D] fp32
        w_ref, s_ref = TQ.tq_write(y, bits)
        c_got = F.unpack(np.array(words).reshape(-1, bits), bits).reshape(-1)
        c_ref = F.unpack(np.array(w_ref).reshape(-1, bits), bits).reshape(-1)
        diff = c_got != c_ref
        assert diff.sum() <= max(1, 1e-4 * diff.size) and (np.abs(c_got[diff].astype(int) - c_ref[diff].astype(int)) <= 1).all()
        np.testing.assert_allclose(np.array(scales).reshape(-1).astype(np.float32), np.array(s_ref).astype(np.float32), rtol=1e-3)
        yr = np.array(y.astype(f16).astype(mx.float32)).reshape(kvh, T, hd)
        for new, was, slots, rows in ((got[4 + i], old[i], p % R, yr), (got[6 + i], old[2 + i], p[p < NS], yr[:, p < NS])):
            new, ref = f32(new), f32(was).copy()
            np.testing.assert_allclose(new[:, slots], rows, rtol=1e-3, atol=1e-3)
            ref[:, slots] = new[:, slots]
            np.testing.assert_array_equal(new, ref)


@pytest.mark.parametrize("win", [32, 64])
def test_fixed_long_chunk_after_a_rewind(win):
    """the ring rows older than the window that a rewind lost come back from the pool: a prompt chunk reads them (it read zero rows)"""
    be, cfg = GqaGdnBlocks(), dict(kbits=6, vbits=6, sink=4, window=win)
    a, b = TK.FixedTqKV(1024, SPEC, cfg), TK.FixedTqKV(1024, SPEC, cfg)
    q, k, v = _rows(300, 1)
    _attn(be, a, q, k, v, 0); _attn(be, b, q, k, v, 0)
    q4, k4, v4 = _rows(4, 2)
    _attn(be, a, q4, k4, v4, 300)
    a.rewind(301)
    _attn(be, b, q4[:1], k4[:1], v4[:1], 300)
    qc, kc, vc = _rows(40, 3)
    rel, cos = _err(_attn(be, a, qc, kc, vc, 301), np.array(_attn(be, b, qc, kc, vc, 301).astype(mx.float32)).astype(np.float64))
    assert rel < 5e-2 and cos > 0.9995, (rel, cos)


def test_live_buckets_cover_every_set_live_bucket():
    from kyojin_core.engine.scheduler import live_bucket, live_buckets
    cap = 40000
    bs = live_buckets(cap)
    assert bs == sorted(set(bs)) and bs[0] == 4096 and bs[-1] == cap
    assert {min(live_bucket(n, 4), cap) for n in range(1, cap + 1, 37)} <= set(bs)
    assert live_buckets(3000) == [3000]


def test_engine_warms_every_tq_bucket_and_width_then_resets():
    """a TQ store compiles a kernel per (rows, splits): the engine warm-up steps every live bucket at every verify width, so no client step is first-seen"""
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.server import mlx_meta
    from kyojin_core.engine.scheduler import live_buckets

    class _Store:
        fixed = True
        cap = 20000
        cfg = {"kbits": 4, "vbits": 4}

    class _Ex:
        state = {"k0": _Store(), "other": object()}

    class _St:
        ex = _Ex()
        n = 0
        seen = []

        def step(self, ids, rows="last", return_argmax=False):
            self.seen.append((self.n, len(ids)))
            self.n += len(ids)
            return 0

        def snapshot(self):
            return 0

        def restore(self, snap):
            self.n = 0

    st = _St()
    eng = ME.MlxEngine(lambda: st, ctx=64, chunk=8, warm_ids=[5, 6], log=lambda *a, **k: None)
    eng.st, eng.empty, eng.drafter, eng.spec_depth = st, 0, None, 3
    st.seen.clear()
    eng._warm_tq_variants()
    bs = live_buckets(20000)
    assert sorted({b for (n0, T) in st.seen for b in [n0 + T]}) == bs
    assert {T for (_, T) in st.seen} == {1, 2, 3, 4} and len(st.seen) == 4 * len(bs)
    assert st.n == 0                                                    # reset after the sweep
    st.ex.state = {"k0": object()}                                      # no TQ store: nothing to warm
    st.seen.clear()
    eng._warm_tq_variants()
    assert st.seen == []


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("T_dec", [1, 4])
def test_qsa_allow_under_tq(tq_env, fixed, T_dec):
    """a QSA block-sparse allow (DenseAllow / BlockRows) on a TurboQuant store used to raise "takes no tree mask" (q35 KYOJIN_TQ approx_eval 200/200 errors):
    causal-only masks equal the unmasked TQ attention, a sparse mask equals fp16 masked attention up to the TQ codes"""
    from kyojin_core.backends.mlx_hc_qsa_ple import DenseAllow
    be = GqaGdnBlocks()
    mk = (lambda: TK.FixedTqKV(1024, SPEC, tq_env)) if fixed else (lambda: TK.TqGqaKV(SPEC, tq_env))
    ref, st, fp = mk(), mk(), new_state_fixed(1024)("kv0", {**SPEC}) if False else None
    P0 = 300                                                           # prompt chunk > 8 rows, past sink + window (64)
    q, k, v = _rows(P0, 1)
    j = mx.arange(P0)[None, :]
    causal = j <= mx.arange(P0)[:, None]
    o_ref = _attn(be, ref, q, k, v, 0)
    o = be.attn_gqa(q, k, v, mx.arange(P0, dtype=mx.int32), DenseAllow(causal), n_head=H, n_kv=KVH, head_dim=HD, window=0, state=st)
    assert _cos(o, o_ref) > 0.999
    qd, kd, vd = _rows(T_dec, 2)
    S = P0 + T_dec
    pos = mx.arange(P0, S, dtype=mx.int32)
    jj = mx.arange(S)[None, :]
    full = jj <= pos[:, None]
    sparse = full & ((jj % 2 == 0) | (jj >= S - 40))                   # drop every odd key but the newest 40
    o_ref = _attn(be, ref, qd, kd, vd, P0)
    o_full = be.attn_gqa(qd, kd, vd, pos, DenseAllow(full), n_head=H, n_kv=KVH, head_dim=HD, window=0, state=copy.deepcopy(st))
    assert _cos(o_full, o_ref) > 0.999
    o_sp = be.attn_gqa(qd, kd, vd, pos, DenseAllow(sparse), n_head=H, n_kv=KVH, head_dim=HD, window=0, state=st)
    assert not np.isnan(np.array(o_sp.astype(mx.float32))).any()
    assert _cos(o_sp, o_ref) < 0.9999                                  # the selection changed the result (mask really applied)
    # fp16 masked reference over the same rows
    K = mx.concatenate([k, kd]).reshape(S, KVH, HD).transpose(1, 0, 2).astype(mx.float32)
    V = mx.concatenate([v, vd]).reshape(S, KVH, HD).transpose(1, 0, 2).astype(mx.float32)
    Q = qd.reshape(T_dec, H, HD).transpose(1, 0, 2).astype(mx.float32)
    Kr, Vr = mx.repeat(K, H // KVH, axis=0), mx.repeat(V, H // KVH, axis=0)
    sc = mx.where(sparse[None], (Q @ Kr.swapaxes(-1, -2)) * HD ** -0.5, -mx.inf)
    o_fp = (mx.softmax(sc, axis=-1) @ Vr).transpose(1, 0, 2).reshape(T_dec, -1)
    assert _cos(o_sp, o_fp) > 0.99


def test_qsa_allow_compiled_decode_matches_eager(tq_env):
    """the Stepper's compiled decode with a QSA DenseAllow on a FixedTqKV (device live length, no host sync): same rows as eager"""
    from kyojin_core.backends.mlx_hc_qsa_ple import DenseAllow
    be = GqaGdnBlocks()
    a, b = TK.FixedTqKV(1024, SPEC, tq_env), TK.FixedTqKV(1024, SPEC, tq_env)
    q, k, v = _rows(300, 1)
    _attn(be, a, q, k, v, 0); _attn(be, b, q, k, v, 0)
    a.live = b.live = 512
    st = {"kv": b}
    W = 320
    jj = mx.arange(W)[None, :]

    def allow(p):
        return DenseAllow((jj <= p) & ((jj % 3 != 1) | (jj >= p - 40)))

    def step(q1, k1, v1, p):
        return be.attn_gqa(q1, k1, v1, p, allow(p[:1, None]), n_head=H, n_kv=KVH, head_dim=HD, window=0, state=st["kv"])
    prog = mx.compile(step, inputs=st, outputs=st)
    for i in range(6):
        q1, k1, v1 = _rows(1, 50 + i)
        p = mx.array([300 + i], dtype=mx.int32)
        o_e = be.attn_gqa(q1, k1, v1, p, allow(p[:1, None]), n_head=H, n_kv=KVH, head_dim=HD, window=0, state=a)
        o_c = prog(q1, k1, v1, p)
        mx.eval(o_c, b)
        assert _cos(o_e, o_c) > 0.9999, i


@pytest.mark.parametrize("cc_blocks", [200, 40])                   # 200: block-top-k selection active; 40 <= B_sel: the dense (all rows) case of the descriptor
def test_qsa_block_allow_gather_matches_dense_mask(tq_env, cc_blocks):
    """a one-row BlockRows on a FixedTqKV (compiled-decode gather of B_sel * r + r rows) = the dense-mask attention of the same descriptor; a prompt chunk's
    BlockRows (gathered block-top-k kernel over the dequantized rows) = its dense mask"""
    from kyojin_core.backends.mlx_hc_qsa_ple import _OPS
    from kyojin_core.graph.qsa_allow import BlockRows
    be = GqaGdnBlocks()
    r, Bsel, P0 = 4, 64, 800
    a, b = TK.FixedTqKV(1024, SPEC, tq_env), TK.FixedTqKV(1024, SPEC, tq_env)
    q, k, v = _rows(P0, 1)
    _attn(be, a, q, k, v, 0); _attn(be, b, q, k, v, 0)
    q1, k1, v1 = _rows(1, 9)
    pos = P0 if cc_blocks == 200 else 120
    if cc_blocks != 200:                                               # position 120: cc = 30 blocks <= B_sel; rewind the state to 120 rows
        a, b = TK.FixedTqKV(1024, SPEC, tq_env), TK.FixedTqKV(1024, SPEC, tq_env)
        _attn(be, a, q[:pos], k[:pos], v[:pos], 0); _attn(be, b, q[:pos], k[:pos], v[:pos], 0)
    cc, qe = pos // r, pos + 1
    rng = np.random.default_rng(3)
    top = mx.array(np.sort(rng.choice(max(cc, Bsel + 1), size=Bsel, replace=False)).astype(np.int32))
    S = 1024
    blk = BlockRows(_OPS, top[None], mx.array([qe], dtype=mx.int32), S // r, r, S=S, cc=mx.array([cc], dtype=mx.int32))
    p = mx.array([pos], dtype=mx.int32)
    o_g = be.attn_gqa(q1, k1, v1, p, blk, n_head=H, n_kv=KVH, head_dim=HD, window=0, state=a)
    from kyojin_core.backends.mlx_hc_qsa_ple import DenseAllow
    o_d = be.attn_gqa(q1, k1, v1, p, DenseAllow(blk.mask), n_head=H, n_kv=KVH, head_dim=HD, window=0, state=b)
    assert _cos(o_g, o_d) > 0.9995
    # prompt chunk, gathered kernel vs dense mask
    c, c2 = TK.TqGqaKV(SPEC, tq_env), TK.TqGqaKV(SPEC, tq_env)
    n0, T = 1100, 64
    qa, ka, va = _rows(n0, 5)
    _attn(be, c, qa, ka, va, 0); _attn(be, c2, qa, ka, va, 0)
    qc, kc, vc = _rows(T, 6)
    posc = mx.arange(n0, n0 + T, dtype=mx.int32)
    ccs = posc // r
    tops = mx.array(np.stack([np.sort(rng.choice(int(x) + 1, size=2, replace=False)) for x in ccs]).astype(np.int32))
    ra = BlockRows(_OPS, tops, posc + 1, (n0 + T) // r, r, S=n0 + T, cc=ccs)
    o1 = be.attn_gqa(qc, kc, vc, posc, ra, n_head=H, n_kv=KVH, head_dim=HD, window=0, state=c)
    o2 = be.attn_gqa(qc, kc, vc, posc, DenseAllow(ra.mask), n_head=H, n_kv=KVH, head_dim=HD, window=0, state=c2)
    assert _cos(o1, o2) > 0.9995
