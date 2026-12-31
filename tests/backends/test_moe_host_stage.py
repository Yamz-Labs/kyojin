"""Routed experts partly in pinned host memory. Prefill: a chunk copies the layer's host experts into a device slab once and points the tables
there (foreign_quant_kernels._staged); same bytes, same kernels: the all-on-device output bit for bit, also after a later spill. Decode /
verify rows: the host experts run on the CPU (moe_host_cpu), eagerly and inside a CUDA graph."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

cuda = pytest.mark.skipif(not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)), reason="needs an NVIDIA GPU")

Q4K_BLOCK = 144                                                         # fp16 d, fp16 dmin, 12 scale bytes, 128 nibble bytes per 256 values


class _T:
    """the parts of a weights.Tensor _upload_moe_kq reads: a raw Q4_K expert stack [E, N, K]"""

    def __init__(self, name, raw, shape):
        self.name, self.fmt, self.shape, self._raw, self.loc = name, "q4_k", shape, raw, None
        self.nbytes = int(raw.nbytes)

    def view(self):
        return self._raw


def _q4k(E, N, K, rng):
    b = rng.integers(0, 256, size=(E, N, K // 256, Q4K_BLOCK), dtype=np.uint8)
    b[..., 0:2] = np.frombuffer(np.full(E * N * (K // 256), 2e-4, np.float16).tobytes(), np.uint8).reshape(E, N, K // 256, 2)
    b[..., 2:4] = np.frombuffer(np.full(E * N * (K // 256), 1e-4, np.float16).tobytes(), np.uint8).reshape(E, N, K // 256, 2)
    return b.reshape(-1)


def _force_host(monkeypatch, fq, host):
    """a fixed fraction of the experts (0 = none) in host memory, whatever the free VRAM"""
    f = float(host)
    monkeypatch.setattr(fq, "_host_split", lambda owner, layer_bytes, E, dev: fq._host_split_ids(E, f) if f > 0 else [])


def _run(monkeypatch, host, R, spill=0, seed=0):
    from kyojin_core.backends import foreign_quant_kernels as fq
    _force_host(monkeypatch, fq, host)
    E, I, H, topk = 16, 256, 512, 4
    rng = np.random.default_rng(7)
    gate, up, down = (_T(n, _q4k(E, a, b, rng), (E, a, b)) for n, a, b in (("g", I, H), ("u", I, H), ("d", H, I)))
    owner = type("Owner", (), {})()
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(R, H, generator=g) * 0.2).half().cuda()
    sel = torch.stack([torch.randperm(E, generator=g)[:topk] for _ in range(R)]).cuda()
    w = torch.rand(R, topk, generator=g).cuda()
    m = fq._upload_moe_kq(owner, gate, up, down, x.device)
    if spill:                                                          # a chunk stages first, then a spill moves more experts and rewrites the tables
        fq.moe_experts_kq(owner, x, sel, w, gate=gate, up=up, down=down)
        fq._spill_entry(m, spill)
    out = fq.moe_experts_kq(owner, x, sel, w, gate=gate, up=up, down=down)
    torch.cuda.synchronize()
    return out.float().cpu(), m, fq._state(owner)


@cuda
@pytest.mark.parametrize("R", [64, 200])
def test_host_experts_same_bits(monkeypatch, R):
    ref, m0, _ = _run(monkeypatch, "0", R)
    got, m1, st = _run(monkeypatch, "0.25", R)
    assert not m0["host_ids"] and len(m1["host_ids"]) == 4
    assert "stage_idx" in m1                                           # prefill chunks stage (decode rows: the CPU test below)
    assert torch.isfinite(ref).all() and torch.equal(ref, got)


@cuda
def test_staged_tables_follow_a_spill(monkeypatch):
    ref, _, _ = _run(monkeypatch, "0", 64)
    got, m, _ = _run(monkeypatch, "0.25", 64, spill=3)
    assert len(m["host_ids"]) == 7 and torch.equal(ref, got)


@cuda
@pytest.mark.parametrize("R", [1, 3, 16])
def test_host_experts_on_cpu_match_device(monkeypatch, R):
    """decode / verify rows: the host experts run on the CPU (fp32) beside the device kernel (q8 activations); same experts, so the outputs
    agree to the activation quantisation error"""
    from kyojin_core.backends import moe_host_cpu
    if moe_host_cpu.lib() is None:
        pytest.skip("no C compiler")
    ref, _, _ = _run(monkeypatch, "0", R)
    got, m, _ = _run(monkeypatch, "0.25", R)
    assert m.get("host_cpu") is not None
    rel = float((got - ref).abs().max() / ref.abs().max())
    assert torch.isfinite(got).all() and rel < 2e-2, rel


@cuda
def test_cpu_dequant_matches_device(monkeypatch):
    """the C K-quant decoders give the device dequant's values (q4_k / q5_k / q6_k rows)"""
    from kyojin_core.backends import foreign_quant_kernels as fq, moe_host_cpu
    if moe_host_cpu.lib() is None:
        pytest.skip("no C compiler")
    rng = np.random.default_rng(3)
    for fmt in moe_host_cpu.FMTS:
        bb = fq.KQ_BLOCK_BYTES[fmt]
        raw = rng.integers(0, 256, size=(4, bb), dtype=np.uint8)
        if fmt == "q6_k":
            raw[:, 208:210] = np.frombuffer(np.full(4, 1e-3, np.float16).tobytes(), np.uint8).reshape(4, 2)
        else:
            raw[:, 0:4] = np.frombuffer(np.full(8, 1e-3, np.float16).tobytes(), np.uint8).reshape(4, 4)
        rows = np.ascontiguousarray(raw.reshape(1, -1))                         # one row of K = 1024
        cpu = np.empty(1024, np.float32)
        moe_host_cpu.lib().moe_host_dequant_row(moe_host_cpu.FMTS[fmt], rows.ctypes.data, cpu.ctypes.data, 1024)
        out = torch.empty((1, 1024), dtype=torch.float16, device="cuda")
        rd = torch.from_numpy(rows).cuda()
        fq._ext().fq_dequant_kq_grouped(torch.tensor([rd.data_ptr()], dtype=torch.int64, device="cuda"),
                                        out.view(1, 1, 1024), 0, 1, 1, 1024, fq.KQ_FMT_ID[fmt])
        assert np.allclose(out.float().cpu().numpy()[0], cpu, rtol=1e-3, atol=1e-5), fmt


@cuda
def test_host_cpu_inside_a_cuda_graph(monkeypatch):
    """the host node, the pinned copies and the side stream are recorded by a CUDA graph capture: replays on new rows give the eager result"""
    from kyojin_core.backends import foreign_quant_kernels as fq, moe_host_cpu
    if moe_host_cpu.lib() is None:
        pytest.skip("no C compiler")
    _force_host(monkeypatch, fq, "0.25")
    E, I, H, topk, R = 16, 256, 512, 4, 1
    rng = np.random.default_rng(7)
    gate, up, down = (_T(n, _q4k(E, a, b, rng), (E, a, b)) for n, a, b in (("g", I, H), ("u", I, H), ("d", H, I)))
    owner = type("Owner", (), {})()
    x = torch.zeros(R, H, dtype=torch.float16, device="cuda")
    sel = torch.zeros(R, topk, dtype=torch.int64, device="cuda")
    w = torch.zeros(R, topk, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fq.moe_experts_kq(owner, x, sel, w, gate=gate, up=up, down=down)       # eager warm-up (uploads, the C build)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fq.moe_experts_kq(owner, x, sel, w, gate=gate, up=up, down=down)
    gen = torch.Generator().manual_seed(5)
    for _ in range(3):
        x.copy_((torch.randn(R, H, generator=gen) * 0.2).half())
        sel.copy_(torch.stack([torch.randperm(E, generator=gen)[:topk] for _ in range(R)]))
        w.copy_(torch.rand(R, topk, generator=gen))
        g.replay()
        torch.cuda.synchronize()
        ref = fq.moe_experts_kq(owner, x, sel, w, gate=gate, up=up, down=down)
        torch.cuda.synchronize()
        assert torch.equal(out, ref)
