# SPDX-License-Identifier: MIT
"""graph/draft_screen: the sign copy of a draft head. The launch against its definition on each device, and the two stages against the full head."""
import numpy as np
import pytest

V, D = 5000, 512


def _head(seed=0):
    return (np.random.default_rng(seed).standard_normal((V, D)) * 0.02).astype(np.float32)


def _bits(w):
    b = (w >= 0).reshape(len(w), D // 32, 32)
    words = (b << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32).view(np.int32)
    return np.pad(words, ((0, -len(w) % 32), (0, 0))).reshape(-1, 32, D // 32).transpose(0, 2, 1)


def _rows(w, n):
    r = np.random.default_rng(3)
    return (w[r.integers(0, V, n)] * 60 + r.standard_normal((n, D)) * 0.3).astype(np.float32)


def _want(w, x):
    return (x @ np.where(w >= 0, 1.0, -1.0).T) * np.abs(w).mean(1)


@pytest.mark.parametrize("half", [False, True], ids=["fp32", "fp16"])
def test_sign_scores_on_metal(half):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal")
    from kyojin_core.ext.mlx.gpu_port_glue import sign_scores
    w = _head()
    x = _rows(w, 3)
    got = np.array(sign_scores(mx.array(np.ascontiguousarray(_bits(w))), mx.array(np.abs(w).mean(1)), mx.array(x).astype(mx.float16 if half else mx.float32)))
    assert got.shape == (3, V) and np.abs(got - _want(w, x)).max() < 2e-3 * np.abs(got).max()


@pytest.fixture
def torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("GPU")
    from kyojin_core.ext.portable_glue import LAUNCH
    if not LAUNCH.has("sign_scores"):
        pytest.skip("kyojin_ext")
    return torch


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_two_stages_keep_the_best_token(torch, dtype):
    from kyojin_core.ext.portable_glue import sign_scores
    from kyojin_core.graph import draft_screen as DS
    w = _head()
    x = _rows(w, 40)
    W, X = torch.from_numpy(w).cuda().to(torch.bfloat16), torch.from_numpy(x).cuda().to(getattr(torch, dtype))
    h = DS.make(W, chunk=1024)
    assert (h.bits.cpu().numpy() == _bits(W.float().cpu().numpy())).all()
    s = sign_scores(h.bits, h.scale, X).cpu().numpy()
    assert np.abs(s - _want(W.float().cpu().numpy(), X.float().cpu().numpy())).max() < 2e-3 * np.abs(s).max()
    got, full = DS.logits(X, h), X.float() @ W.float().T
    assert (got.argmax(-1) == full.argmax(-1)).all()
    assert torch.allclose(got.amax(-1), full.amax(-1), rtol=1e-4)
    n = 1300                                                     # a cut head: the same launches over its first rows
    here = full.argmax(-1) < n                                   # the other rows hold noise alone there: no token stands out
    assert here.any() and (DS.logits(X, h.first(n)).argmax(-1) == full[:, :n].argmax(-1))[here].all()


GROUPS = (2, 3, 4, 5, 7, 8, 12, 16, 32)


def _any(n, d, v=3000):
    r = np.random.default_rng(n + d)
    words = r.integers(-(1 << 31), 1 << 31, ((v + 31) // 32, 32, d // 32)).transpose(0, 2, 1)
    return np.ascontiguousarray(words.astype(np.int32)), (r.random(v) * 0.05).astype(np.float32), r.standard_normal((n, d)).astype(np.float32)


@pytest.mark.parametrize("d", [256, 1024, 3072, 4096])
def test_rows_drafted_together_score_like_one_alone(torch, d):
    """several rows share a block and its table: every row has the bits of its own launch"""
    from kyojin_core.ext.portable_glue import sign_scores
    bits, scale, x = (torch.from_numpy(a).cuda() for a in _any(32, d))
    scale = scale[:3000 - 7]                                        # a vocabulary that is no multiple of 32
    bits = bits[:-(-len(scale) // 32)]
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        X = x.to(dtype)
        alone = torch.cat([sign_scores(bits, scale, X[i:i + 1]) for i in range(32)])
        for n in GROUPS:
            assert torch.equal(sign_scores(bits, scale, X[:n]), alone[:n]), (d, n, dtype)


@pytest.mark.parametrize("d", [256, 3072, 4096])
def test_rows_scored_together_on_metal(d):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal")
    from kyojin_core.ext.mlx.gpu_port_glue import sign_scores
    bits, scale, x = _any(32, d)
    bits, scale = mx.array(bits), mx.array(scale[:3000 - 7])
    for dtype in (mx.float32, mx.float16):
        X = mx.array(x).astype(dtype)
        alone = mx.concatenate([sign_scores(bits, scale, X[i:i + 1]) for i in range(32)])
        for n in GROUPS:
            assert mx.array_equal(sign_scores(bits, scale, X[:n]), alone[:n]).item(), (d, n, dtype)


def test_the_copy_is_made_on_a_cpu_too():
    torch = pytest.importorskip("torch")
    from kyojin_core.graph import draft_screen as DS
    w = _head(1)
    h = DS.make(torch.from_numpy(w), chunk=992)
    assert (h.bits.numpy() == _bits(w)).all() and np.allclose(h.scale.numpy(), np.abs(w).mean(1))
    assert h.first(7).shape == (7, D) and DS.fits(h.w) and not DS.fits(torch.zeros(4, 8192))


def test_both_draft_heads_take_the_signs_first():
    """a trunk's MTP layer and a pack's MTP head ask one function: the signs where the backend has them for this head, else its packed copy"""
    from types import SimpleNamespace as NS

    from kyojin_core.spec.heads.mtp_head import draft_copy

    def packed(w, vocab, bits):
        return "packed", bits
    assert draft_copy(NS(draft_head_signs=lambda w, v: "signs", draft_head_q8=packed), None, 8, 4) == "signs"
    assert draft_copy(NS(draft_head_signs=lambda w, v: None, draft_head_q8=packed), None, 8, 4) == ("packed", 4)
    assert draft_copy(NS(draft_head_q8=packed), None, 8, 8) == ("packed", 8)
    assert draft_copy(NS(), None, 8, 4) is None


def test_one_sign_copy_a_head(monkeypatch):
    """every drafter of a server is built on its own: they read one copy of the head's signs"""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace as NS

    from kyojin_core.ext.portable_glue import LAUNCH
    from kyojin_core.graph import device_dense as DD
    monkeypatch.setattr(DD, "get_ops", lambda name: NS(DRAFT_SIGNS=True))
    monkeypatch.setattr(LAUNCH, "has", lambda name: True)
    be, w = NS(xp=torch), torch.from_numpy(_head()).to(torch.bfloat16)
    a = DD.draft_head_signs(be, w, V)
    assert DD.draft_head_signs(be, w, V) is a and DD.draft_head_signs(be, w, V - 32) is not a
