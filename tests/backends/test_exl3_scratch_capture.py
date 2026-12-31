"""EXL3 A_had scratch (ext/exl3_linear.a_had_scratch) vs CUDA graphs: calls inside a capture get their own flat buffer, never freed under the
graphs captured on it (grown x2, the outgrown ones kept); eager calls (prefill chunks) keep the free-on-growth buffer no graph holds.
The one shared buffer was freed when a prefill outgrew it while an MTP draft graph (40 MoE rows) still wrote A_had into it on every replay:
a CudaGroup pointer table later allocated there -> illegal address in exl3_mgemm (q35 served spec, request 5)."""
import gc

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.engine.exl3_state import AHadScratch  # noqa: E402
if not torch.cuda.is_available():
    pytest.skip("CUDA graphs", allow_module_level=True)
EL = pytest.importorskip("kyojin_core.graph.exl3_linear")


def _DEV():
    return torch.device("cuda", torch.cuda.current_device())     # one spelling: the scratch is keyed on str(device) ("cuda" != "cuda:0")


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(EL, "_a_had", AHadScratch())


def _capture(rows, kin, x):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        a = EL.a_had_scratch(x.device, rows, kin)
        a.copy_(x)                                                 # stands for the GEMM kernel's A_had write
    return g, a.data_ptr()


def _block_state(ptr):
    """caching-allocator state of the block holding ptr ('active_allocated' = some live tensor owns it)"""
    for seg in torch.cuda.memory_snapshot():
        for b in seg["blocks"]:
            if b["address"] <= ptr < b["address"] + b["size"]:
                return b["state"]
    return "released"


def test_eager_growth_never_frees_a_captured_buffer(fresh):
    dev, rows, kin = _DEV(), 40, 512
    x = torch.randn(rows, kin, device=dev, dtype=torch.float16)
    EL.a_had_scratch(dev, rows, kin).copy_(x)                     # eager first (the one shared buffer on trunk)
    torch.cuda.synchronize()
    g, cap_ptr = _capture(rows, kin, x)
    big = EL.a_had_scratch(dev, 4 * rows, kin)                    # eager growth (a prefill chunk)
    assert big.data_ptr() != cap_ptr
    gc.collect()                                                   # a cycle may hold the old buffer until the next collection
    torch.cuda.synchronize()
    assert _block_state(cap_ptr) == "active_allocated", "the buffer a graph writes was freed (the allocator hands it to the next tensor)"
    sentinels = [torch.zeros(rows * kin, dtype=torch.float16, device=dev) for _ in range(4)]   # whatever reuses freed blocks of that size
    torch.cuda.synchronize()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    assert all(s.data_ptr() != cap_ptr for s in sentinels), "a live tensor got the captured scratch's memory"
    assert all(int(torch.count_nonzero(s)) == 0 for s in sentinels), "a graph replay wrote into a live tensor"


def test_capture_growth_keeps_the_outgrown_buffer(fresh):
    dev, kin = _DEV(), 512
    x1 = torch.randn(40, kin, device=dev, dtype=torch.float16)
    x2 = torch.randn(100, kin, device=dev, dtype=torch.float16)
    g1, p1 = _capture(40, kin, x1)
    g2, p2 = _capture(100, kin, x2)                                # outgrows the capture buffer g1 writes
    assert _block_state(p1) == "active_allocated"
    assert p2 != p1 and [b.data_ptr() for b in EL._a_had.kept] == [p1]
    n, nbytes = EL.a_had_capture_bytes()
    assert n == 2 and nbytes == (40 + 100) * kin * 2               # live 100 rows (>= 2 x 40) + the kept 40 rows
    sentinels = [torch.zeros(40 * kin, dtype=torch.float16, device=dev) for _ in range(4)]
    g1.replay(); g2.replay(); torch.cuda.synchronize()
    assert all(int(torch.count_nonzero(s)) == 0 for s in sentinels)
    g3, p3 = _capture(60, kin, x1[:1].expand(60, kin).contiguous())   # fits the live buffer: no growth
    assert p3 == p2 and len(EL._a_had.kept) == 1


def test_eager_only_growth_keeps_nothing(fresh):
    dev, kin = _DEV(), 512
    EL.a_had_scratch(dev, 40, kin)
    EL.a_had_scratch(dev, 160, kin)
    assert EL.a_had_capture_bytes() == (0, 0)


def test_small_rows_keep_their_own_buffers(fresh):
    dev, kin = _DEV(), 256
    a = EL.a_had_scratch(dev, 5, kin)
    EL.a_had_scratch(dev, 64, kin)
    assert EL.a_had_scratch(dev, 5, kin).data_ptr() == a.data_ptr()     # rows <= 16: one persistent buffer per (rows, kin)
