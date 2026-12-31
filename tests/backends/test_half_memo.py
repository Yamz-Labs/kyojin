"""cuda-glm-qwen fp16 input memo (_half): the cast of a normed row is reused by the next linear / gdn reading the same elements, including
a view of them (a stateful node gets its session's rows x[lo:hi]); any in-place write or other elements -> a fresh cast. CPU only."""
import pytest
pytest.importorskip("torch")

import torch


def _be(monkeypatch):
    import kyojin_core.backend as B
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as M
    M.register()
    C = B._REGISTRY["cuda-glm-qwen"]
    return C.__new__(C)


def test_half_memo_hits_a_view_of_the_same_rows(monkeypatch):
    be = _be(monkeypatch)
    x = torch.randn(1, 64)
    y = be._half(x)
    assert y.dtype == torch.float16 and torch.equal(y, x.half())
    assert be._half(x) is y
    assert be._half(x[0:1]) is y                                   # session rows view: same storage, shape, strides
    x.add_(1.0)                                                    # bumps the shared version counter
    y2 = be._half(x[0:1])
    assert y2 is not y and torch.equal(y2, x.half())


def test_half_memo_misses_other_elements(monkeypatch):
    be = _be(monkeypatch)
    x = torch.randn(2, 64)
    y = be._half(x)
    r = be._half(x[1:2])                                           # other rows of the same storage
    assert r is not y and torch.equal(r, x[1:2].half())
    z = torch.randn(2, 64)
    assert torch.equal(be._half(z[:, :32]), z[:, :32].half())      # other strides


def test_exl3_linear_rows_output_is_not_a_view(monkeypatch):
    from types import SimpleNamespace
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as M
    be = _be(monkeypatch)
    monkeypatch.setattr(M.Backend, "linear", lambda self, x, weight, bias=None: torch.zeros(x.shape[0], 8, dtype=torch.float16))
    w = SimpleNamespace(fmt="exl3")
    y2 = be.linear(torch.randn(3, 64), weight=w)
    assert y2.shape == (3, 8) and y2._base is None                 # a stateful node returning it is not copied by graph.batch._cat_rows
    y3 = be.linear(torch.randn(1, 3, 64), weight=w)
    assert y3.shape == (1, 3, 8)


def test_a_producer_twin_is_read_until_its_row_is_written(monkeypatch):
    from kyojin_core.graph import exl3_block as XB
    be = _be(monkeypatch)
    y16 = torch.randn(1, 64).half()
    y = XB.widened(y16)
    assert y.dtype == torch.float32 and torch.equal(y, y16.float())
    assert be._half(y) is y16 and XB.half_memo(be, y) is y16        # the attention wrote both: the output projection makes no cast launch
    assert XB.widened(y) is not None and XB.twin16(y) is y16        # already fp32: the twin stays
    assert XB.in_dtype(y, torch.float16) is y16 and XB.in_dtype(y, torch.float32) is y and XB.in_dtype(y, torch.bfloat16).dtype == torch.bfloat16
    y.add_(1.0)
    assert XB.twin16(y) is None and torch.equal(be._half(y), y.half())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("sessions", (0, 3))
def test_the_one_row_attention_writes_its_fp16_twin(sessions):
    triton_gqa = pytest.importorskip("kyojin_core.backends.triton_gqa")
    from kyojin_core.backends.torch_static_store import session_table
    from kyojin_core.graph.exl3_block import twin16
    H, KV, D, cap, N = 8, 2, 64, 1024, max(1, sessions)
    g = torch.Generator("cuda").manual_seed(0)
    r = lambda *s, dt=torch.float16: torch.randn(*s, generator=g, device="cuda", dtype=dt)
    stores = [(r(KV, cap, D), r(KV, cap, D)) for _ in range(N)]
    q, k, v = r(N, H * D, dt=torch.float32), r(N, KV * D), r(N, KV * D)
    pos = torch.full((N,), 700, device="cuda")
    if sessions:
        bases, tab = session_table([[s[0] for s in stores], [s[1] for s in stores]], q.device, [cap] * N)
        y = triton_gqa.attn_decode_sessions(q, k, v, pos, bases, tab, cap, H, KV, D)
    else:
        y = triton_gqa.attn_decode_static(q, k, v, pos, *stores[0], H, KV, D, fold=True)
    t = twin16(y)
    assert t is not None and t.dtype == torch.float16 and torch.equal(t, y.half()) and torch.equal(t.float(), y)
