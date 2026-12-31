"""Prefill MoE over raw GGUF NVFP4 / Q8_0 experts: the per-expert dequant path agrees with the grouped in-tile dequant kernel."""
import pytest
pytest.importorskip("torch")
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)), reason="needs an NVIDIA GPU (triton)")


def _nvfp4(rows, k, g):
    """raw GGUF type 40 bytes [rows, k / 64 * 36]: per 64 values 4 UE4M3 scales (kept near 1) + 32 nibble bytes"""
    nb = k // 64
    b = torch.randint(0, 256, (rows, nb, 36), generator=g, dtype=torch.int32)
    b[:, :, :4] = torch.randint(0x30, 0x40, (rows, nb, 4), generator=g, dtype=torch.int32)
    return b.to(torch.uint8).reshape(rows, nb * 36)


def _q8(rows, k, g):
    """raw Q8_0 bytes [rows, k / 32 * 34]: fp16 scale + 32 int8"""
    nb = k // 32
    d = (torch.rand(rows, nb, generator=g) * 0.02 + 0.001).to(torch.float16).view(torch.uint8).reshape(rows, nb, 2)
    q = torch.randint(-127, 128, (rows, nb, 32), generator=g, dtype=torch.int8).view(torch.uint8)
    return torch.cat([d, q], -1).reshape(rows, nb * 34)


@cuda
@pytest.mark.parametrize("q8", [False, True])
@pytest.mark.parametrize("lb", [0.0, 6.0])
@pytest.mark.parametrize("scaled", [False, True])
def test_per_expert_path_matches_grouped_kernel(q8, lb, scaled):
    from kyojin_core.backends.gguf_nvfp4_moe import moe_prefill_gguf, moe_prefill_gguf_triton
    g = torch.Generator().manual_seed(1 + q8 + 2 * int(lb) + 4 * scaled)
    E, FF, D, T, topk = 6, 128, 192, 40, 3
    raw = _q8 if q8 else _nvfp4
    gu = torch.stack([raw(2 * FF, D, g) for _ in range(E)]).cuda()
    dn = torch.stack([raw(D, FF, g) for _ in range(E)]).cuda()
    x = (torch.randn(T, D, generator=g) * 0.3).cuda()
    sel = torch.stack([torch.randperm(E - 1, generator=g)[:topk] for _ in range(T)]).int().cuda()   # expert E-1 never routed: an empty group
    wt = torch.rand(T, topk, generator=g).cuda()
    s_gu = (torch.rand(E, generator=g) + 0.5).cuda() if scaled else None
    s_dn = (torch.rand(E, generator=g) + 0.5).cuda() if scaled else None
    out = moe_prefill_gguf(x, sel, wt, gu, dn, s_gu, s_dn, 8.0, lb, q8=q8, scratch={})
    ref = moe_prefill_gguf_triton(x, sel, wt, gu, dn, s_gu, s_dn, 8.0, lb, q8=q8)
    assert out.shape == (T, D) and torch.isfinite(out).all()
    assert float((out - ref).norm() / ref.norm()) < 2e-2


@cuda
def test_dequant_experts_matches_per_expert():
    from kyojin_core.backends.gguf_nvfp4_moe import dequant_gguf_nvfp4_experts
    g = torch.Generator().manual_seed(5)
    raw = torch.stack([_nvfp4(96, 256, g) for _ in range(5)]).cuda()
    ids = torch.tensor([4, 1, 3], dtype=torch.int32, device="cuda")
    out = torch.full((4, 96, 256), float("nan"), dtype=torch.bfloat16, device="cuda")
    dequant_gguf_nvfp4_experts(raw, ids, out)
    for k, e in enumerate(ids.tolist()):
        ref = dequant_gguf_nvfp4_experts(raw, torch.tensor([e], dtype=torch.int32, device="cuda"), torch.empty(1, 96, 256, dtype=torch.bfloat16, device="cuda"))[0]
        assert torch.equal(out[k], ref)
    assert torch.isnan(out[3]).all()   # slots past the list untouched


@cuda
def test_group_linear_side_streams_bit_identical():
    """group_linear spreads the groups over two side streams joined back to the caller's stream: same bits as one mm per group in order,
    with uneven groups (1 .. 700 rows), called from a non-default stream, and the result complete for the caller's next op"""
    from kyojin_core.backends.expert_decode import group_linear
    g = torch.Generator().manual_seed(5)
    counts = [700, 1, 513, 37, 512, 260, 2, 640]
    N, K = 384, 256
    w = (torch.randn(len(counts), N, K, generator=g) * 0.05).to(torch.bfloat16).cuda()
    x = torch.randn(sum(counts), K, generator=g).to(torch.bfloat16).cuda()
    ref, a = [], 0
    for k, c in enumerate(counts):
        ref.append(torch.mm(x[a:a + c], w[k].t()))
        a += c
    ref = torch.cat(ref)
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        out = group_linear(x, w, counts, torch.full((sum(counts), N), float("nan"), dtype=torch.bfloat16, device="cuda"))
        s = out.float().sum(1)                                     # the caller's next op, on its own stream
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
    assert torch.isfinite(s).all()
    # join: real-size groups (16 x ~600 rows of 2304 x 2304, ms of work on the side streams) read by the caller's stream right after the call
    gc = torch.Generator(device="cuda").manual_seed(3)
    counts = [600 + 7 * k for k in range(16)]
    w = (torch.randn(16, 2304, 2304, generator=gc, device="cuda") * 0.02).to(torch.bfloat16)
    x = torch.randn(sum(counts), 2304, generator=gc, device="cuda").to(torch.bfloat16)
    ref = group_linear(x.cpu().float(), w.cpu().float(), counts, torch.empty(sum(counts), 2304)).sum(1)    # CPU path: in-order mms
    out = torch.full((sum(counts), 2304), float("nan"), dtype=torch.bfloat16, device="cuda")
    st.wait_stream(torch.cuda.current_stream())                    # out is filled on this stream: group_linear orders its writes behind its caller's stream only
    with torch.cuda.stream(st):
        s = group_linear(x, w, counts, out).float().sum(1)
    torch.cuda.synchronize()
    assert torch.isfinite(s).all()
    assert torch.allclose(s.cpu(), ref, rtol=2e-2, atol=1.0)
    # fork: the caller's stream still busy at the call, out filled behind that work (the order of the engine). Side streams that do not wait for it write
    # first and the fill lands on their rows
    with torch.cuda.stream(st):
        torch.cuda._sleep(500_000_000)
        out = torch.full((sum(counts), 2304), float("nan"), dtype=torch.bfloat16, device="cuda")
        s = group_linear(x, w, counts, out).float().sum(1)
    torch.cuda.synchronize()
    assert torch.isfinite(s).all() and torch.isfinite(out).all()
    assert torch.allclose(s.cpu(), ref, rtol=2e-2, atol=1.0)


@cuda
@pytest.mark.parametrize("q8", [False, True])
@pytest.mark.parametrize("scaled,lb", [(False, 0.0), (True, 6.0)])
@pytest.mark.parametrize("rows", [40, 300, 1500])
def test_prompt_kernel_matches_grouped_kernel(q8, scaled, lb, rows):
    """tiles of 32 and of 128 rows, partial tiles of every count, an empty group: the fp32 sums of the tensor-core kernel against the Triton one"""
    from kyojin_core.backends.gguf_nvfp4_moe import moe_prefill_gguf_triton, moe_prefill_raw
    g = torch.Generator().manual_seed(rows + q8)
    E, FF, D, topk = 9, 384, 512, 3
    raw = _q8 if q8 else _nvfp4
    gu = torch.stack([raw(2 * FF, D, g) for _ in range(E)]).cuda()
    dn = torch.stack([raw(D, FF, g) for _ in range(E)]).cuda()
    x = (torch.randn(rows, D, generator=g) * 0.1).cuda()
    p = torch.tensor([8.0, 4.0, 2.0, 1.0, 1.0, 0.5, 0.3, 0.1, 0.0])
    sel = torch.multinomial(p.expand(rows, E), topk, generator=g).int().cuda()
    wt = torch.rand(rows, topk, generator=g).cuda()
    s = (torch.rand(E, generator=g) + 0.5).cuda() if scaled else None
    out = moe_prefill_raw(x, sel, wt, gu, dn, s, s, 8.0, lb, q8=q8)
    ref = moe_prefill_gguf_triton(x, sel, wt, gu, dn, s, s, 8.0, lb, q8=q8)
    if out is None:
        pytest.skip("no matrix unit")
    assert out.shape == ref.shape and torch.isfinite(out).all()
    assert float((out - ref).norm() / ref.norm()) < 1e-4
    worst = (out - ref).norm(dim=1) / ref.norm(dim=1)
    assert float(worst.max()) < 1e-3                                # row by row: one misplaced tile would hide in the norm of all
