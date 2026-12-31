"""kv/qc_static.attend hands the prefill kernel the host-known past as max_kv_len (narrow staging + the FA2 path) only for 128 < head_dim <= 256
prefill rows with a host past; decode rows, hd <= 128 or a device-only position keep the whole-cap call. CPU, kernels faked."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.kv import qc_static as QC  # noqa: E402


class _TP:
    def __init__(self):
        self.calls = []

    def _call(self, kind, qh, kw):
        self.calls.append((kind, kw.get("max_kv_len")))
        return torch.zeros_like(qh)

    def paged_attn_triton_prefill(self, qh, **kw):
        return self._call("prefill", qh, kw)

    def paged_attn_triton_decode(self, qh, **kw):
        return self._call("decode", qh, kw)


@pytest.fixture
def tp(monkeypatch):
    t = _TP()
    monkeypatch.setattr(QC, "kernels", lambda: (None, t))
    monkeypatch.setattr(QC, "write", lambda state, k, v, n0, **kw: (None, None, None, None, None, None))
    return t


def _attend(T, hd, n0, past=None, n_head=4, n_kv=2):
    st = {"_kvfmt": (4, 4)}
    q = torch.zeros(T, n_head * hd)
    kv = torch.zeros(T, n_kv * hd)
    QC.attend(st, q, kv, kv, n0, n_head=n_head, n_kv=n_kv, head_dim=hd, past=past)


@pytest.mark.parametrize("T,hd,n0,past,want", [
    (64, 256, 512, None, ("prefill", 512)),               # host int position
    (64, 256, torch.tensor([512]), 512, ("prefill", 512)),  # device position + the caller's host past
    (64, 256, torch.tensor([512]), None, ("prefill", None)),  # device position only (no sync): whole-cap call
    (64, 128, 512, None, ("prefill", None)),              # hd 128: Triton kernel, whole-cap call bit for bit
    (64, 192, 0, None, ("prefill", 0)),
    (8, 256, 512, None, ("decode", None)),                # decode / verify rows
])
def test_max_kv_len(tp, T, hd, n0, past, want):
    _attend(T, hd, n0, past)
    assert tp.calls == [want]
