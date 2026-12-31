"""A KV row counter can sit past its buffer (a position-addressed verify / decode write sets n = last position + 1; a stale high-water mark).
Growing such a buffer must copy only the rows it holds: copying [0, n) read past the old buffer (glm 32K spec verify on rocm-apu:
attn_kernels._grow, n 63617 > 63616 rows, RuntimeError). CPU-only."""
import pytest

torch = pytest.importorskip("torch")

ROWS, D = 63616, 4


def _buf():
    return torch.arange(ROWS * D, dtype=torch.float32).reshape(ROWS, D)


def test_grow_counter_past_buffer():
    from kyojin_core.backends.torch_ref import _O
    from kyojin_core.graph.mla_state import grow_rows
    b = _buf()
    nb = grow_rows(_O, b, ROWS + 1, 0, 40961)                                  # n one past the rows, nothing to add: the crash case
    assert nb.shape[0] >= ROWS + 1 and torch.equal(nb[:ROWS], b)
    nb = grow_rows(_O, b, ROWS + 1, 7, None)
    assert nb.shape[0] >= ROWS + 8 and torch.equal(nb[:ROWS], b)


def test_grow_k_fp16_store():
    from kyojin_core.backends.torch_ref import _O
    from kyojin_core.graph.mla_state import grow_latent
    b = _buf()
    st = {"k": b, "n": ROWS + 1, "max_ctx": 40960}
    grow_latent(_O, st, 0, st["max_ctx"] + 1)
    assert st["k"].shape[0] >= ROWS + 1 and torch.equal(st["k"][:ROWS], b)


def test_grow_normal_case_unchanged():
    from kyojin_core.backends.torch_ref import _O
    from kyojin_core.graph.mla_state import grow_rows
    b = torch.ones(300, D)
    assert grow_rows(_O, b, 100, 50) is b                                      # fits: same tensor
    nb = grow_rows(_O, b, 300, 1, 400)
    assert nb.shape[0] == 400 and torch.equal(nb[:300], b)             # doubling capped by cap


def test_ensure_rows_counter_past_buffer():
    from kyojin_core.kv.live import ensure_rows
    kk = torch.arange(2 * 64 * 3, dtype=torch.float32).reshape(2, 64, 3)
    st = {"kk": kk, "vv": kk.clone()}
    assert ensure_rows(st, ("kk", "vv"), 80, 65)                       # n_live 65 > 64 rows
    assert st["kk"].shape[1] >= 80 and torch.equal(st["kk"][:, :64], kk) and torch.equal(st["vv"][:, :64], kk)


def test_mla_q8_ensure_counter_past_buffer():
    from kyojin_core.kv import mla_q8
    k = torch.arange(64 * 8, dtype=torch.int32).reshape(64, 8).to(torch.int8)
    ks = torch.full((64, 2), 0.5, dtype=torch.float16)
    st = {"k": k, "ks": ks, "n": 65}
    mla_q8.ensure(st, 70)
    assert st["k"].shape[0] >= 70 and torch.equal(st["k"][:64], k) and torch.equal(st["ks"][:64], ks)


def test_graph_decode_grow_state_counter_past_buffer():
    gd = pytest.importorskip("kyojin_core.backends.cuda.graph_decode")
    b = torch.arange(64 * 3, dtype=torch.float32).reshape(64, 3)
    st = {"k": b, "n": 65, "max_ctx": 100}
    gd._grow_state(st, 65, 66)                                         # p 65 > 64 rows
    assert st["k"].shape[0] >= 66 and torch.equal(st["k"][:64], b) and st["n"] == 65
