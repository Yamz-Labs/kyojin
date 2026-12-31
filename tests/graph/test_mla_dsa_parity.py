# SPDX-License-Identifier: MIT
"""graph/mla_dsa.py: the torch table (CPU) gives the MLX result on the same weights (window-only and compressed layers, two layers sharing one
cache: chunked prefill, decode rows, multi-row verify), and the engine state kind snapshots / rewinds the torch cache bit-exactly."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_ref  # noqa: E402
from kyojin_core.backends.torch_mla_dsa import MlaDsaState  # noqa: E402
from kyojin_core.graph.mla_dsa_state import MlaDsa  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402

H, HD, D, Q, IH, ID = 4, 128, 64, 32, 8, 64
CFG = {"compress_ratios": [4, 4], "kv_source_layer_ids": [0], "index_source_layer_ids": [0], "num_attention_heads": H, "head_dim": HD, "o_groups": 2,
       "sliding_window": 16, "qk_rope_head_dim": 32, "rms_norm_eps": 1e-6, "compress_rope_theta": 10000.0, "rope_theta": 10000.0, "rope_scaling": None,
       "index_n_heads": IH, "index_head_dim": ID, "index_topk": 4, "candidate_source_layer_id": -1}
CHUNKS = (7, 26, 1, 1, 3, 1)


def _weights(seed, compressed):
    r = np.random.default_rng(seed)

    def a(shape, scale=0.08, dtype=np.float16):
        return (r.standard_normal(shape) * scale).astype(dtype)

    ones = lambda n: np.ones(n, np.float16)  # noqa: E731
    w = {"q_a": a((Q, D)), "q_a_norm": ones(Q), "q_b": a((H * HD, Q)), "kv": a((HD, D)), "kv_a_norm": ones(HD),
         "sinks": a((H,), 0.1, np.float32), "o_a": a((2, 32, (H // 2) * HD), 0.03), "o_b": a((D, 2 * 32))}
    if compressed:
        w.update(compressor_kv=a((HD, D), dtype=np.float32), compressor_gate=a((HD, D), dtype=np.float32), compressor_norm=ones(HD),
                 indexer_k=a((ID, HD)), indexer_k_norm=ones(ID), indexer_proj=a((IH, D)), indexer_q_b=a((IH * ID, Q)))
    return w


def _inputs(n=sum(CHUNKS)):
    return np.random.default_rng(11).standard_normal((n, D)).astype(np.float16)


class _Torch:
    def __init__(self, cfg, weights):
        self.be = torch_ref.TorchRef("cpu")
        self.w = [{k: torch.from_numpy(v) for k, v in w.items()} for w in weights]
        self.st = [torch_ref.new_state(f"kv{i}", {"kind": "kv", "layer": i, "mla_dsa": cfg}) for i in range(len(weights))]

    def __call__(self, rows):
        x = torch.from_numpy(rows.copy())
        for i, st in enumerate(self.st):
            x = x + self.be.attn_mla_dsa(x, None, state=st, **self.w[i])
        return x.float().numpy()


class _Mlx:
    def __init__(self, cfg, weights):
        mx = self.mx = pytest.importorskip("mlx.core")
        from kyojin_core.backends import mlx_mla_dsa as M
        self.be = M.MlxAttnMlaDsa()
        self.w = []
        for w in weights:
            kw = {k: mx.array(v) for k, v in w.items()}
            o_a = kw["o_a"]
            kw["o_a"] = lambda x, m=o_a: mx.einsum("bgtk,gok->bgto", x, m)
            self.w.append(kw)
        M._SHARED.update(last=-1, cache=None)
        self.st = [M.MlaDsaState({"layer": i, "mla_dsa": cfg}) for i in range(len(weights))]

    def __call__(self, rows):
        x = self.mx.array(rows)
        for i, st in enumerate(self.st):
            x = x + self.be.attn_mla_dsa(x, None, state=st, **self.w[i])
        return np.array(x.astype(self.mx.float32))


@pytest.mark.parametrize("cfg", [CFG, {**CFG, "compress_ratios": [0, 4], "kv_source_layer_ids": [1], "index_source_layer_ids": [1]}])
def test_torch_equals_mlx(cfg):
    mx = pytest.importorskip("mlx.core")
    weights = [_weights(i, r > 0) for i, r in enumerate(cfg["compress_ratios"])]
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)                     # the composition alone: no Metal kernel route
    try:
        t, m, pos, x = _Torch(cfg, weights), _Mlx(cfg, weights), 0, _inputs()
        for n in CHUNKS:
            a, b = t(x[pos:pos + n]), m(x[pos:pos + n])
            pos += n
            assert np.abs(a - b).max() <= 2e-2 * max(1.0, np.abs(b).max()), (pos, n, np.abs(a - b).max())
    finally:
        mx.set_default_device(prev)


def test_long_rows_match_the_untiled_attention(monkeypatch):
    from kyojin_core.backends.torch_mla_dsa import TorchDsaOps
    weights = [_weights(i, True) for i in range(2)]
    x = _inputs(70)
    monkeypatch.setattr(TorchDsaOps, "attend_tile", 0)
    whole = _Torch(CFG, weights)(x)
    monkeypatch.setattr(TorchDsaOps, "attend_tile", 9)
    np.testing.assert_allclose(_Torch(CFG, weights)(x), whole, atol=2e-2)


@pytest.mark.parametrize("light", [False, True])
@pytest.mark.parametrize("keep", [0, 1, 3, 5])
def test_verify_rewind_equals_a_run_without_the_rejected_rows(light, keep):
    weights = [_weights(i, True) for i in range(2)]
    x, p0, M = _inputs(60), 29, 5
    run, ref = _Torch(CFG, weights), _Torch(CFG, weights)
    run(x[:p0])
    ref(x[:p0])
    kind = MlaDsa()
    assert isinstance(run.st[0], MlaDsaState) and kind.matches(run.st[0])
    snaps = [(kind.snapshot_light if light else kind.snapshot)(st) for st in run.st]
    run(x[p0:p0 + M])
    for st, snap in zip(run.st, snaps):
        assert kind.rewind(st, snap, keep)
    if keep:
        ref(x[p0:p0 + keep])
    tail = x[40:44]
    np.testing.assert_array_equal(run(tail), ref(tail))


def test_a_snapshot_restores_into_fresh_states():
    """a prefix-cache hit: the states of a new session are restored before their first forward"""
    weights = [_weights(i, True) for i in range(2)]
    x, kind = _inputs(48), MlaDsa()
    run = _Torch(CFG, weights)
    run(x[:29])
    snaps = [kind.snapshot(st) for st in run.st]
    fresh = _Torch(CFG, weights)
    for st, snap in zip(fresh.st, snaps):
        kind.restore(st, snap)
    np.testing.assert_array_equal(fresh(x[29:40]), run(x[29:40]))


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_batched_sessions_equal_the_per_session_loop(dev):
    """attn_mla_dsa_batch (graph/mla_dsa.DsaBlock): prefill, decode and verify rows of 3 sessions, shared projections vs one call per session"""
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    weights = [_weights(i, True) for i in range(2)]
    n_sess = 3

    def sessions():
        be = torch_ref.TorchRef(dev)
        sts = []
        for _ in range(n_sess):
            sts.append([torch_ref.new_state(f"kv{i}", {"kind": "kv", "layer": i, "mla_dsa": CFG}) for i in range(2)])
        return be, sts

    w = [{k: torch.from_numpy(v).to(dev) for k, v in d.items()} for d in weights]
    (be, solo), (be_b, bat), pos = sessions(), sessions(), 0
    x = torch.from_numpy(np.random.default_rng(5).standard_normal((n_sess, sum(CHUNKS), D)).astype(np.float16)).to(dev)
    for n in CHUNKS:
        ys, yb = x[:, pos:pos + n].clone(), x[:, pos:pos + n].reshape(n_sess * n, D).clone()
        for i in range(2):
            ys = torch.stack([ys[s] + be.attn_mla_dsa(ys[s], None, state=solo[s][i], **w[i]) for s in range(n_sess)])
            out = be_b.attn_mla_dsa_batch(yb, None, states=[bat[s][i] for s in range(n_sess)], rows=n, **w[i])
            assert out is not None
            yb = yb + out
        pos += n
        a, b = ys.reshape(n_sess * n, D).float(), yb.float()
        assert (a - b).abs().max().item() <= 2e-2 * max(1.0, a.abs().max().item()), (pos, n, (a - b).abs().max().item())


def _through_the_interface():
    """what a torch session does: snapshot, verify 5 rows, keep some, go on; then a reset for a new prompt"""
    weights, x = [_weights(i, True) for i in range(2)], _inputs(60)
    for light in (False, True):
        for keep in (0, 3):
            run, ref = _Torch(CFG, weights), _Torch(CFG, weights)
            states = {f"kv{i}": st for i, st in enumerate(run.st)}
            run(x[:29])
            ref(x[:29])
            snaps = SI.snapshot_states(states, light=light)
            run(x[29:34])
            assert SI.rewind_states(states, snaps, keep, rows=5)
            if keep:
                ref(x[29:29 + keep])
            np.testing.assert_array_equal(run(x[40:44]), ref(x[40:44]))
            SI.reset_states(states)
            assert [st.n for st in run.st] == [0, 0]
            np.testing.assert_array_equal(run(x[5:40]), _Torch(CFG, weights)(x[5:40]))


def test_the_state_interface_knows_the_cache_with_only_the_torch_side_loaded():
    """a torch server never imports the stepper's kinds (engine/state_kinds): the cache's kind comes with the cache"""
    import subprocess
    import sys
    code = ("import sys\nfrom tests.graph import test_mla_dsa_parity as P\nP._through_the_interface()\n"
            "assert 'kyojin_core.engine.state_kinds' not in sys.modules\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
