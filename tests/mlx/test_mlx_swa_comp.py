"""Fused compressor-state update of attn_swa_pool (backends/mlx_swa_comp.py) vs the op-by-op _small path, on the Metal GPU."""
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal GPU required", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends import mlx_swa_pool as SP, mlx_swa_comp as SC  # noqa: E402
from kyojin_core.graph import swa_block as SB  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

HD, R, RD, EPS, BASE = 128, 16, 32, 1e-6, 160000.0
YARN = {"factor": 16.0, "orig": 65536, "beta_fast": 32.0, "beta_slow": 1.0}


@pytest.fixture(autouse=True)
def _on_gpu(_restore_kernel_switches):
    """tests/mlx/conftest.py pins mx.cpu; the kernel (and SC.enabled) need the GPU as default device"""
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(mx.cpu)


def _entries(ape, nrm, cos, sin):
    def entries(k, s, starts):
        e = (k * mx.softmax(s + ape, axis=1, precise=True)).sum(1)
        e = mx.fast.rms_norm(e, nrm, EPS)
        return SP.SB.rope_pairs(SP._KIT.o, e[:, None, :], cos[starts], sin[starts], RD)[:, 0]
    return entries


@pytest.mark.parametrize("T", [1, 2, 5, 8])
@pytest.mark.parametrize("p0", [0, 7, 15, 16, 100, SP.POOL_CAP - 9])
def test_update_matches_small(T, p0):
    mx.random.seed(T * 1000 + p0)
    cos, sin = SP._KIT.tables(RD, BASE, YARN)
    P = SP.POOL_CAP // R + 1
    ape, nrm = mx.random.normal((R, HD)) * 0.3, 1 + 0.1 * mx.random.normal((HD,))
    st = {"pk": mx.random.normal((R, HD)), "ps": mx.random.normal((R, HD)), "pool": mx.random.normal((P, HD))}
    kvc, sc = mx.random.normal((T, HD)), mx.random.normal((T, HD))
    pos = mx.arange(p0, p0 + T, dtype=mx.int32)
    ref = dict(st)
    SB.slot_step(get_ops("mlx"), SP._KIT, ref, (kvc, sc), pos, _entries(ape, nrm, cos, sin), R)
    npk, nps, npool = SC.update(kvc, sc, pos, st["pk"], st["ps"], st["pool"], ape, nrm, cos, sin, eps=EPS, rope_dim=RD)
    for a, b in ((npk, ref["pk"]), (nps, ref["ps"]), (npool, ref["pool"])):
        assert mx.abs(a - b).max().item() < 2e-5


def _run(T_steps):
    be = MLXBackend()
    mx.random.seed(7)
    H, D = 4, 4 * HD
    w = dict(ckv=mx.random.normal((HD, D)).astype(mx.bfloat16) * 0.05, cgate=mx.random.normal((HD, D)).astype(mx.bfloat16) * 0.05,
             cape=mx.random.normal((R, HD)) * 0.3, cnorm=1 + 0.1 * mx.random.normal((HD,)), sinks=mx.random.normal((H,)))
    kw = dict(n_head=H, head_dim=HD, rope_dim=RD, window=R, ratio=R, eps=EPS, base=BASE, yarn=YARN)
    st, outs, n = {}, [], 0
    for T in T_steps:
        q, kv, x = mx.random.normal((T, H * HD)), mx.random.normal((T, HD)), mx.random.normal((T, D)).astype(mx.bfloat16)
        o = be.attn_swa_pool(q, kv, x, mx.arange(n, n + T, dtype=mx.int32), **kw, **w, state=st)
        mx.eval(o, st)
        outs.append(o); n += T
    return outs, st


def test_kernel_used_on_decode_rows(monkeypatch):
    calls = []
    orig = SC.update
    monkeypatch.setattr(SC, "update", lambda *a, **k: calls.append(1) or orig(*a, **k))
    _run([20, 1, 3])
    assert len(calls) == 2                       # the two decode / verify calls, not the prompt
