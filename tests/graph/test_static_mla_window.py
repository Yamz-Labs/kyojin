"""The static latent store grows with the live rows, and a windowed layer's store stays bounded: same outputs as a store holding every row."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only (CUDA / ROCm kernels)")

from kyojin_core.graph import mla_state as MS  # noqa: E402

H, R, NOPE, P, VD, WIN = 64, 512, 64, 64, 64, 64


def _be():
    from kyojin_core.backends import attn_kernels as A
    from kyojin_core.backends.torch_ref import TorchRef

    class BE(A.AttnKernels, TorchRef):
        pass
    b = BE()
    b._mla_absorb_f16 = False
    return b


def _inputs(T, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return ((torch.randn(T, H * (NOPE + P), device="cuda", generator=g) * 0.5).half(),
            (torch.randn(T, R + P, device="cuda", generator=g) * 0.5).half())


def _weights():
    g = torch.Generator(device="cuda").manual_seed(1)
    return {"k_b": (torch.randn(H, R, NOPE, device="cuda", generator=g) * 0.05).half(),
            "v_b": (torch.randn(H, VD, R, device="cuda", generator=g) * 0.05).half()}


def _call(be, w, st, n, T, window):
    q, kva = _inputs(T, 100 + n)
    return be.attn_mla(q, kva, torch.arange(n, n + T, device="cuda"), None, n_head=H, kv_lora=R, rope_dim=P, window=window, hd=NOPE + P, vd=VD,
                       **w, state=st)


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.double().reshape(-1), b.double().reshape(-1), dim=0).item()


def _full_store(rows, max_ctx):
    return {"max_ctx": max_ctx, "n": 0, "k": torch.zeros(rows, R + P, dtype=torch.float16, device="cuda")}


@pytest.mark.parametrize("window", [0, WIN])
def test_store_starts_small_and_grows_with_the_rows(window):
    be, w = _be(), _weights()
    st, ref = {"max_ctx": 400000}, _full_store(4096, 400000)
    n = 0
    for T in (40, 1, 3, 1000, 1, 1200, 1, 8):
        a, b = _call(be, w, st, n, T, window), _call(be, w, ref, n, T, window)
        assert _cos(a, b) >= 0.99999, (n, T)
        n += T
        assert st["n"] == n and st["k"].shape[0] <= max(1024, 2 * n)
    assert st["k"].shape[0] < 8192


def test_windowed_store_is_bounded_and_exact(monkeypatch):
    monkeypatch.setattr(MS, "LATENT_BACK", 16)
    monkeypatch.setattr(MS, "SLIDE_ALIGN", 32)
    monkeypatch.setattr(MS, "window_store_rows", lambda win: win + 16 + 32 + 64)
    be, w = _be(), _weights()
    st, ref = {"max_ctx": 400000}, _full_store(2048, 400000)
    n = 0
    for T in [40] * 12 + [1, 1, 3, 8, 1] * 12:
        a, b = _call(be, w, st, n, T, WIN), _call(be, w, ref, n, T, WIN)
        assert _cos(a, b) >= 0.99999, (n, T)
        n += T
    assert n > 512 and st["k"].shape[0] <= WIN + 112 and st["_base"] > 0 and int(st["base"]) == st["_base"]


def test_captured_step_follows_a_shift_in_place(monkeypatch):
    """one captured decode step replays across shifts: the buffer and `base` keep their addresses"""
    from kyojin_core.backends.torch_mla_ops import MlaStoreOps
    monkeypatch.setattr(MS, "LATENT_BACK", 16)
    monkeypatch.setattr(MS, "SLIDE_ALIGN", 32)
    monkeypatch.setattr(MS, "window_store_rows", lambda win: win + 16 + 32 + 64)
    be, w = _be(), _weights()
    st, ref = {"max_ctx": 400000}, _full_store(2048, 400000)
    _call(be, w, st, 0, 100, WIN), _call(be, w, ref, 0, 100, WIN)
    q, kva = _inputs(1, 7)
    pos = torch.tensor([100], device="cuda")
    kw = dict(n_head=H, kv_lora=R, rope_dim=P, window=WIN, hd=NOPE + P, vd=VD, **w)
    _call(be, w, st, 100, 1, WIN), _call(be, w, ref, 100, 1, WIN)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        out = be.attn_mla(q, kva, pos, None, **kw, state=st)
    where, ops = st["k"].data_ptr(), MlaStoreOps(kva, R, P, 1e4, None, None)
    for n in range(101, 500):
        pos.fill_(n)
        ops.store_grow(st, 1)
        g.replay()
        st["n"] = n + 1
        want = be.attn_mla(q, kva, pos, None, **kw, state=ref)
        torch.cuda.synchronize()
        assert _cos(out, want) >= 0.99999, n
    assert st["_base"] > 0 and st["k"].data_ptr() == where


def test_reserve_keeps_the_floor_off_the_latent_store():
    from types import SimpleNamespace
    from kyojin_core.backends.cuda.graph_decode import reserve
    st = {"max_ctx": 400000, "n": 0, "_latent": 1, "k": torch.zeros(1024, 8, device="cuda")}
    reserve(SimpleNamespace(state={"kv0": st}), 400000, 2000)
    assert 2000 <= st["k"].shape[0] <= 4096


def test_pooled_keys_start_small():
    from kyojin_core.graph.kpool_plan import init_blocks
    assert init_blocks(400000, 4) == init_blocks(None, 4) == 256


def test_batched_indexer_takes_sessions_of_different_pooled_capacities():
    from kyojin_core.graph.kpool_block import grow_blocks
    from kyojin_core.graph.ops import get_ops
    from tests.backends import test_kpool_indexer_batch as KB
    be = KB._be()
    IDX, IW = KB._w()
    lens = [100, 5000]
    A = KB._sessions(be, IDX, IW, lens)
    grow_blocks(get_ops("torch"), A[1], 5000 // KB.K + 2, KB.K, A[1]["pk"])
    assert A[0]["pk"].shape[0] != A[1]["pk"].shape[0]
    B = [KB._clone(s) for s in A]
    g = torch.Generator(device="cuda").manual_seed(3)
    cur, qa = torch.randn(2, KB.D, generator=g, device="cuda").bfloat16(), torch.randn(2, KB.QL, generator=g, device="cuda").bfloat16()
    pos = torch.tensor(lens, device="cuda")
    be._batch_pos = pos
    got = be.kpool_indexer_batch(cur, qa, states=A, rows=1, **IDX, **IW)
    be._batch_pos = None
    assert got is not None
    for i in range(2):
        be._cur_pos = pos[i:i + 1]
        want = be.kpool_indexer(cur[i:i + 1], qa[i:i + 1], **IDX, **IW, state=B[i])
        assert len(KB._sel(got[i]) & KB._sel(want)) >= 0.99 * len(KB._sel(want))


def test_a_reserve_for_a_whole_generation_leaves_the_windowed_store_bounded():
    from types import SimpleNamespace
    from kyojin_core.backends.cuda.graph_decode import reserve
    lim = MS.window_store_rows(512)
    st = {"max_ctx": 400000, "n": 100, "_latent": 1, "_swin": 512, "_base": 0, "k": torch.zeros(1024, 8, device="cuda"),
          "base": torch.zeros(1, dtype=torch.int32, device="cuda")}
    reserve(SimpleNamespace(state={"kv0": st}), 300000)
    assert st["k"].shape[0] <= lim and st["_base"] == 0
