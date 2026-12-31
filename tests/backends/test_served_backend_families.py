# SPDX-License-Identifier: MIT
"""Every toy pack family runs on the backend classes the server builds, not only on the reference executor: same greedy ids as TorchRef, one session and
several in company. A block or hook a backend class does not pass on fails here on a CPU, before any card sees it."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_ref  # noqa: E402
from kyojin_core.backends.registry import backend_class  # noqa: E402
from tests import pack_families as PF  # noqa: E402

BACKENDS = {k: backend_class(k) for k in ("cuda", "rocm")}               # imported before TorchRef is swapped below


def _greedy(family, monkeypatch, make_be, n=10):
    with monkeypatch.context() as m:
        if make_be is not None:
            m.setattr(torch_ref, "TorchRef", make_be)
        make, ids = PF.build(family, m)
        am = lambda l: int(l.argmax())                                   # noqa: E731
        solo = make(max_sessions=1)
        one = solo.generate({solo.open(): ids}, n, am)
        pool = make(max_sessions=3)
        many = pool.generate({pool.open(): ids[:len(ids) - 3 * i] for i in range(3)}, n, am, batched=True)
        return list(one.values()), list(many.values())


@pytest.mark.parametrize("kind", sorted(BACKENDS))
@pytest.mark.parametrize("family", PF.families())
def test_family_on_the_served_backend_equals_the_reference(family, kind, monkeypatch):
    assert _greedy(family, monkeypatch, lambda: BACKENDS[kind]("cpu")) == _greedy(family, monkeypatch, None)


def test_every_op_of_the_stack_is_served():
    """CudaBackend holds its op stack in a separate object: an op the stack has a body for and the backend refuses is a hole"""
    from kyojin_core.backend import Backend
    from kyojin_core.backends.cuda.backend import CudaBackend, _FastRef
    ops = [n for n in vars(Backend) if not n.startswith("_") and callable(getattr(Backend, n))]
    assert "rmsnorm" in ops
    assert not [n for n in ops if getattr(CudaBackend, n) is getattr(Backend, n) and getattr(_FastRef, n, getattr(Backend, n)) is not getattr(Backend, n)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("T", [1, 5, 40])
def test_stack_ops_on_the_card_equal_the_reference(T):
    be, ref = BACKENDS["rocm" if torch.version.hip else "cuda"]("cuda"), torch_ref.TorchRef("cpu")
    g = torch.Generator().manual_seed(T)
    r = lambda *s: torch.randn(*s, generator=g)                          # noqa: E731
    hc, D, H, hd = 4, 64, 4, 32
    up = lambda k: {a: v.cuda() if torch.is_tensor(v) else v for a, v in k.items()}          # noqa: E731
    head = dict(hc=hc, eps=1e-6, hc_eps=1e-6, fn=r(hc, hc * D) * .05, base=r(hc), scale=torch.ones(1), norm=r(D), eps_mode="outside_sqrt")
    x = r(T, hc, D)
    torch.testing.assert_close(be.hyper_head(x.cuda(), **up(head)).cpu(), ref.hyper_head(x, **head), rtol=2e-5, atol=2e-5)
    rope = dict(n_head=H, head_dim=hd, rope_dim=16, base=10000.0, eps=1e-6, norm=True)
    q, pos = r(T, H * hd), torch.arange(7, 7 + T)
    torch.testing.assert_close(be.rope_head_norm(q.cuda(), pos.cuda(), **rope).float().cpu(), ref.rope_head_norm(q, pos, **rope).float(), rtol=2e-5, atol=2e-5)
