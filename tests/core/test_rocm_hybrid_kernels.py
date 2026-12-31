# SPDX-License-Identifier: MIT
import os
import pytest
pytest.importorskip("torch")

from kyojin_core import identity
from kyojin_core.backends.torch_kernels import KERNEL_MODULES, ROCM as K
from kyojin_core.ext import build as kbuild


def test_native_rocm_hybrid_kernels_registry(monkeypatch):
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    monkeypatch.delenv("KYOJIN_STRIX_KERNELS", raising=False)
    identity.clear_external()
    assert {"attn_relbias_sink_pf", "moe_gguf_experts", "moe_gguf_experts_pf", "router_topk", "fused_proj"} <= set(KERNEL_MODULES)
    # Unknown external module must still be blocked under KYOJIN_NATIVE_ONLY=1
    with pytest.raises(identity.NativeOnlyError):
        K._kern("nonexistent_external_kernel")
    assert identity.identity("rocm")["native"] is True


def test_build_arch_qualification_and_rdna3_guard(monkeypatch, tmp_path):
    monkeypatch.setenv("KYOJIN_ROCM_ARCH", "gfx1151")
    assert kbuild.build_dir("rocm") == os.path.join(kbuild.kernels_dir("rocm"), "_build", "gfx1151")
    # Non-RDNA3 / wave64 arch must refuse to build wave32 ink2 kernels
    monkeypatch.setenv("KYOJIN_ROCM_ARCH", "gfx942")
    with pytest.raises(OSError, match="RDNA3"):
        kbuild.ensure_built("libmoe_gguf_experts.so")


def test_external_so_override_blocked_by_native_only(monkeypatch, tmp_path):
    fake_so = tmp_path / "ext_libmoe_gguf_experts.so"
    fake_so.write_bytes(b"ELF")
    monkeypatch.setenv("KYOJIN_ROCM_ARCH", "gfx1151")
    monkeypatch.setenv("INK2_SO", str(fake_so))
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    identity.clear_external()
    with pytest.raises(identity.NativeOnlyError):
        kbuild.lib_so_path("rocm", "libmoe_gguf_experts.so", "INK2_SO", auto_build=False)


def test_native_rocm_hybrid_kernels_import(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    monkeypatch.delenv("KYOJIN_STRIX_KERNELS", raising=False)
    identity.clear_external()
    for name in sorted(KERNEL_MODULES):
        mod = K._kern(name)
        assert mod is not None
    assert identity.identity("rocm")["native"] is True
    assert identity.identity("rocm")["external_deps"] == []


def _attn_split_case(M, torch, pos0, swa, T, split, gate=None):
    NH, NKV, HD, EXT = 24, 8, 128, 1024
    g = torch.Generator(device="cuda").manual_seed(pos0 * 7 + T)
    cap = pos0 + 64
    kk = torch.randn(NKV, cap, HD, device="cuda", generator=g).half()
    vv = torch.randn(NKV, cap, HD, device="cuda", generator=g).half()
    q = torch.randn(T, NH, HD, device="cuda", generator=g)
    kn = torch.randn(T, NKV, HD, device="cuda", generator=g)
    vn = torch.randn(T, NKV, HD, device="cuda", generator=g)
    tab = torch.randn(T, NH, EXT, device="cuda", generator=g)
    sinks = torch.randn(T, NH, device="cuda", generator=g)
    pos = torch.arange(pos0, pos0 + T, device="cuda")
    M.FORCE_SPLITS = int(split) if split else None          # "" = auto (chosen from the shape)
    try:
        if gate is None:
            return M.attn_static(q, kn, vn, kk, vv, tab, sinks, pos, swa, 1024 if swa else 0, EXT)
        return M.attn_static(q, kn, vn, kk, vv, tab, sinks, pos, swa, 1024 if swa else 0, EXT, gate=gate)
    finally:
        M.FORCE_SPLITS = None


def test_attn_static_gate_is_the_sigmoid_gate_kernel_bitwise():
    """gate in the split-K combine launch (and after the per-head kernel) == attention then the sigmoid_gate kernel, bit for bit"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a HIP/CUDA device")
    from kyojin_core.backends import fuse_triton as FT
    from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as M
    for pos0 in (100, 5000):
        for swa in (True, False):
            for T in (1, 4):
                gate = torch.randn(T, 24 * 128, device="cuda", generator=torch.Generator(device="cuda").manual_seed(T)) * 3
                for ns in ("", "0"):
                    plain = _attn_split_case(M, torch, pos0, swa, T, ns)
                    ref = FT.sigmoid_gate(plain, gate.view(plain.shape))
                    got = _attn_split_case(M, torch, pos0, swa, T, ns, gate=gate)
                    assert torch.equal(got, ref), (pos0, swa, T, ns, (got - ref).abs().max().item())
                    assert not torch.equal(got, plain)


def test_ink2_attn_split_k_matches_per_head_kernel():
    """grouped split-K decode attention == per-head kernel (FORCE_SPLITS = 0) on swa + global layers, decode / verify rows, short + long cache"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a HIP/CUDA device")
    from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as M
    for pos0 in (100, 900, 5000):
        for swa in (True, False):
            for T in (1, 4):
                ref = _attn_split_case(M, torch, pos0, swa, T, "0")
                for ns in ("", "2", "8"):
                    got = _attn_split_case(M, torch, pos0, swa, T, ns)
                    assert (ref - got).abs().max().item() < 1e-3, (pos0, swa, T, ns)
    # sensitivity: a different split count must NOT be required for correctness, but a wrong window must be caught by the tolerance
    a = _attn_split_case(M, torch, 5000, True, 1, "")
    b = _attn_split_case(M, torch, 5000, False, 1, "")
    assert (a - b).abs().max().item() > 1e-2


def _hip_attn_ready():
    try:
        import torch
        import triton  # noqa: F401
    except Exception:
        return False
    return bool(getattr(torch.version, "hip", None)) and torch.cuda.is_available()


@pytest.mark.skipif(not _hip_attn_ready(), reason="HIP GPU + Triton")
def test_rocm_attn_lowrank_bias_matches_table(monkeypatch):
    """rel_bias_table hands prefill rows (> 8) the factors (LowRankBias) and attn_gqa_bias_sink builds the bias per tile in
    the kernel; decode / verify rows (<= 8) get the table. Same outputs as the materialized [T, nh, extent] table, windowed and global layers, chunks
    whose bias bands cross the extent edge"""
    import torch
    from kyojin_core.engine.kv_ring import LowRankBias
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.backends.torch_ref import TorchRef
    be = object.__new__(TorchRocmBackend)
    nh, nkv, hd, win, ext, rk = 8, 2, 64, 48, 40, 16
    g = torch.Generator().manual_seed(11)
    L = 230
    q = torch.randn(L, nh, hd, generator=g).half().cuda()
    k = torch.randn(L, nkv, hd, generator=g).half().cuda()
    v = torch.randn(L, nkv, hd, generator=g).half().cuda()
    R = (torch.randn(L, nh, rk, generator=g) * 0.5).float().cuda()
    tbl = (torch.randn(rk, ext, generator=g) * 0.5).float().cuda()
    sinks = torch.randn(L, nh, generator=g).float().cuda()
    steps = [(0, 70), (70, 90), (160, 37), (197, 1), (198, 4), (202, 28)]
    for glob in (False, True):
        outs = {}
        for arm in ("1", "0"):                                       # 1: the factors, 0: the base backend's materialized table
            st, o = {}, []
            for p0, T in steps:
                if arm == "1":
                    tab = be.rel_bias_table(R[p0:p0 + T], extent=ext, table=tbl)
                else:
                    tab = TorchRef.rel_bias_table(be, R[p0:p0 + T], extent=ext, table=tbl)
                assert isinstance(tab, LowRankBias) == (arm == "1" and T > 8)
                pos = torch.arange(p0, p0 + T, device="cuda")
                o.append(be.attn_gqa_bias_sink(q[p0:p0 + T], k[p0:p0 + T], v[p0:p0 + T], tab, sinks[p0:p0 + T], pos, n_head=nh, n_kv=nkv,
                                               head_dim=hd, glob=glob, window=win, ext=ext, state=st))
            outs[arm] = torch.cat(o)
        assert (outs["1"] - outs["0"]).abs().max().item() < 2e-4


def _modelopt_to_gguf_nvfp4(w, s):
    """ModelOpt NVFP4 rows (nibbles [..., K/2]: byte j = values 2j lo / 2j + 1 hi; e4m3 scales [..., K/16]) -> GGUF type-40 rows (36-byte blocks of 64:
    4 scale bytes, then per 16-group 8 bytes with value i in the low nibble of byte i and value i + 8 in its high nibble). Lossless."""
    import torch
    lead = w.shape[:-1]
    nib = torch.stack([w & 15, w >> 4], -1).reshape(*lead, -1, 16)            # [..., K/16, 16] values in order
    grp = nib[..., :8] | (nib[..., 8:] << 4)                                    # [..., K/16, 8]
    grp = grp.reshape(*lead, -1, 4, 8).reshape(*lead, -1, 32)                   # [..., K/64, 32]
    sc = s.reshape(*lead, -1, 4)
    return torch.cat([sc, grp], -1).reshape(*lead, -1).contiguous()


def _modelopt_case(g, torch, E, rows, k):
    w = torch.randint(0, 256, (E, rows, k // 2), generator=g, dtype=torch.uint8)
    s = torch.randint(0x28, 0x40, (E, rows, k // 16), generator=g, dtype=torch.uint8)    # e4m3 0.03 .. 1.9
    return w, s


@pytest.mark.skipif(not _hip_attn_ready(), reason="HIP GPU + Triton")
def test_ink2_pf_modelopt_nvfp4_bitwise_vs_gguf():
    """moe_gguf_experts_pf fmt 2 (ModelOpt NVFP4: nibble pairs + e4m3 scale planes, gate / up rows concat or interleaved) gives bitwise the outputs of
    fmt 0 on the same weights repacked to GGUF type-40 bytes [gate; up]; both tile widths, fp16 and fp32 pair rows, unrouted experts"""
    import torch
    from kyojin_core.backends.rocm.kernels import moe_gguf_experts_pf as M
    D, FF, E = 2304, 1152, 128
    g = torch.Generator().manual_seed(5)
    m = M.GgufMoeExpertsPF(dict(D=D, FF=FF, K=8))
    T = 150
    x = (torch.randn(T, D, generator=g) * 0.5).cuda()
    logits = torch.randn(T, E, generator=g)
    logits[:, 100:] -= 50.0
    wt, sel = torch.softmax(logits, -1).topk(8, -1)
    wt, sel = wt.cuda(), sel.int().cuda()
    f_gu = (torch.rand(E, generator=g) + 0.5).cuda()
    f_dn = (torch.rand(E, generator=g) + 0.5).cuda()
    gw, gs = _modelopt_case(g, torch, E, 2 * FF, D)
    dw, ds = _modelopt_case(g, torch, E, D, FF)
    gu_gguf = _modelopt_to_gguf_nvfp4(gw, gs).cuda()
    dn_gguf = _modelopt_to_gguf_nvfp4(dw, ds).cuda()
    ilv = torch.stack([gw[:, :FF], gw[:, FF:]], 2).reshape(E, 2 * FF, -1)       # row 2j gate j, 2j + 1 up j
    ils = torch.stack([gs[:, :FF], gs[:, FF:]], 2).reshape(E, 2 * FF, -1)
    gw, gs, ilv, ils, dw, ds = (t.cuda().contiguous() for t in (gw, gs, ilv, ils, dw, ds))
    for yh in (True, False):
        m.yh = yh
        ref = m.moe(x, sel, wt, gu_gguf, dn_gguf, f_gu, f_dn, 8.0, 6.0, False, fmt=0)
        assert torch.isfinite(ref).all() and ref.abs().max().item() > 0
        for gu, gsc, inter in ((gw, gs, False), (ilv, ils, True)):
            out = m.moe(x, sel, wt, gu, dw, f_gu, f_dn, 8.0, 6.0, False, fmt=2, gsc=gsc, dsc=ds, inter=inter)
            assert torch.equal(out, ref), (yh, inter, (out - ref).abs().max().item())


@pytest.mark.skipif(not _hip_attn_ready(), reason="HIP GPU + Triton")
def test_rocm_backend_modelopt_prefill_matches_loop():
    """TorchRocmBackend.moe_experts on ModelOpt NVFP4 experts at prefill rows (T > 8) takes the grouped WMMA kernel and matches the per-expert
    dequant + GEMM loop of TorchPacked (bf16 operands there, fp16 here: loose tolerance), interleaved w13 rows with per-expert outer factors"""
    import torch
    from kyojin_core.backends.modelopt_moe import TorchPacked
    from kyojin_core.graph import packed_experts as PX
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    D, FF, E = 2304, 1152, 128
    g = torch.Generator().manual_seed(7)
    gw, gs = _modelopt_case(g, torch, E, 2 * FF, D)
    dw, ds = _modelopt_case(g, torch, E, D, FF)
    gu = PX.PackedExperts(gw.cuda(), gs.cuda(), "nvfp4", (torch.rand(E, generator=g) * 0.02 + 0.01).cuda(), "interleaved")
    dn = PX.PackedExperts(dw.cuda(), ds.cuda(), "nvfp4", (torch.rand(E, generator=g) * 0.02 + 0.01).cuda(), "concat")
    T = 200
    x = (torch.randn(T, D, generator=g) * 0.5).cuda()
    wt, sel = torch.softmax(torch.randn(T, E, generator=g), -1).topk(8, -1)
    wt, sel = wt.cuda(), sel.cuda()
    be = TorchRocmBackend("cuda")
    out = be.moe_experts(x, sel, wt, act="situ", n_expert=E, down=dn, gate_up=gu, beta=8.0, linear_beta=6.0)
    ref = PX.run(TorchPacked(), x, sel, wt, gate_up=gu, down=dn, act="situ", beta=8.0, linear_beta=6.0)
    assert out.shape == ref.shape and out.dtype == x.dtype
    err = (out.float() - ref.float()).norm() / ref.float().norm()
    assert err < 1e-2, err.item()


@pytest.mark.skipif(not _hip_attn_ready(), reason="HIP GPU + Triton")
def test_ink2_control_prefill_fused(monkeypatch):
    """loop_control prefill (2 launches) vs the fp32 reference `graph.block_math.loop_control`: fp32 and fp16 streams, partial row tiles, bf16 weight copies, D a
    multiple of 64 and of 32 only (the narrower out tile)"""
    import torch
    from kyojin_core.backends.rocm.kernels import glue_loop_control as C
    from kyojin_core.graph import block_math
    from kyojin_core.graph.ops import get_ops
    g = torch.Generator().manual_seed(5)
    for D in (2304, 2336):
        wd = (torch.randn(64, 2 * D, generator=g) * 0.02).cuda()
        wg = (torch.randn(D, 64, generator=g) * 0.1).cuda()
        wf = (torch.randn(D, 64, generator=g) * 0.1).cuda()
        wd16, wg16, wf16 = (w.to(torch.bfloat16) for w in (wd, wg, wf))
        for T in (9, 100, 2048):
            cur = (torch.randn(T, D, generator=g) * torch.rand(T, 1, generator=g) * 3).cuda()
            msg = (torch.randn(T, D, generator=g) * 2).cuda()
            cur[0, :7] = 40.0                                                # outlier channels
            for dt in (torch.float32, torch.float16):
                c, m = cur.to(dt), msg.to(dt)
                ref = block_math.loop_control(get_ops("torch"), lambda x, w: x @ w.float().T, c.float(), m.float(), 1e-6, wd16, wg16, wf16)
                new = C.control_prefill(c, m, wd16, wg16, wf16)
                assert new.dtype == torch.float32 and new.shape == (T, D) and torch.isfinite(new).all()
                e = ((new - ref).norm() / ref.norm()).item()
                assert e < 1.6e-3, (D, T, dt, e)                             # measured 1.24e-3 at D 2304, T 2048


def _attn_lr_ref(q, k, v, R, tbl, sinks, pos0, kstart, swa, win, ext):
    """fp64 reference of attn_prefill_lr: q [T, nh, hd], k / v [nkv, N, hd], bias = R @ tbl at 0 <= dist < ext, causal (+ window), sink logit"""
    import torch
    T, nh, hd = q.shape
    nkv, N, _ = k.shape
    G = nh // nkv
    qd, kd, vd = q.double(), k.double().repeat_interleave(G, 0), v.double().repeat_interleave(G, 0)
    s = torch.einsum("thd,hnd->htn", qd, kd) * hd ** -0.5
    dist = (pos0 + torch.arange(T, device=q.device))[:, None] - (kstart + torch.arange(N, device=q.device))[None, :]
    bias_full = torch.einsum("thr,re->hte", R.double(), tbl.double())                 # [nh, T, ext]
    inb = (dist >= 0) & (dist < ext)
    idx = dist.clamp(0, ext - 1)
    b = torch.gather(bias_full, 2, idx[None].expand(nh, T, N)) * inb[None]
    s = s + b
    ok = dist >= 0
    if swa:
        ok = ok & (dist < win)
    s = s.masked_fill(~ok[None], float("-inf"))
    sk = sinks.double().t()[:, :, None]                                                 # [nh, T, 1]
    full = torch.cat([s, sk], -1)
    p = torch.softmax(full, -1)[..., :-1]
    return torch.einsum("htn,hnd->thd", p, vd)


@pytest.mark.skipif(not _hip_attn_ready(), reason="HIP GPU + Triton")
def test_hip_attn_prefill_lr_matches(monkeypatch):
    """attn_relbias_sink_pf_lr.hip (default for head dim 128 / rank 16) vs the Triton kernel and an fp64 reference: local and global layers,
    T not a multiple of the 128-row block, chunks whose keys start before the rows (pos0 > kstart, incl. offsets = 14 mod 16: a wave tile whose nearest
    pair sits at dist -1), bias bands crossing the extent edge, far keys, GQA 3:1"""
    import torch
    from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as A
    hd, rk = 128, 16
    g = torch.Generator().manual_seed(21)
    probe = torch.zeros(1, 3, hd, device="cuda")
    assert A.hip_lr_ok(probe, torch.zeros(1, 3, rk, device="cuda"), torch.zeros(1, 1, hd, device="cuda")), "HIP kernel did not build / load"
    for (T, N, pos0, kstart, nh, nkv, win, ext, swa, bs) in ((150, 150, 0, 0, 6, 2, 48, 48, True, 0.7), (150, 150, 0, 0, 6, 2, 48, 40, False, 0.7),
                                                             (77, 300, 223, 0, 3, 1, 100, 100, True, 0.7), (77, 300, 223, 0, 3, 1, 0, 64, False, 0.7),
                                                             (130, 260, 1130, 1000, 6, 2, 0, 96, False, 0.7), (64, 64, 0, 0, 3, 3, 16, 16, True, 0.7),
                                                             (9, 9, 0, 0, 3, 1, 1024, 1024, True, 0.7),
                                                             (77, 91, 14, 0, 3, 1, 0, 64, False, 0.7), (77, 123, 46, 0, 3, 1, 40, 40, True, 0.7),
                                                             (150, 150, 0, 0, 6, 2, 48, 48, True, 3.0), (130, 260, 1130, 1000, 6, 2, 0, 96, False, 3.0),
                                                             (200, 1201, 1001, 0, 6, 2, 0, 1024, False, 0.7),       # 38 key tiles: the next-tile K prefetch chain + a tail tile
                                                             (256, 1279, 1023, 0, 3, 1, 1024, 1024, True, 0.7)):    # a full window at a chunk edge (ring rows + new rows)
        q = (torch.randn(T, nh, hd, generator=g) * (0.7 / bs)).half().cuda()     # bs 3: the bias dominates the scores (tests the band precision)
        k = torch.randn(nkv, N, hd, generator=g).half().cuda()
        v = torch.randn(nkv, N, hd, generator=g).half().cuda()
        R = (torch.randn(T, nh, rk, generator=g) * bs).cuda()
        tbl = (torch.randn(rk, ext, generator=g) * bs / 4).cuda()
        sinks = torch.randn(T, nh, generator=g).cuda()
        args = (q, k, v, R, tbl, sinks, pos0, kstart, swa, win, ext)
        ref = _attn_lr_ref(*args)
        tri = A.attn_prefill_lr_triton(*args)
        hip = A.attn_prefill_lr(*args)
        assert hip.shape == (T, nh, hd) and hip.dtype == torch.float32 and torch.isfinite(hip).all()
        e_hip = (hip.double() - ref).abs().max().item()
        e_tri = (tri.double() - ref).abs().max().item()
        assert e_hip <= 1.25 * e_tri + 1e-6, (T, N, pos0, swa, bs, e_hip, e_tri)          # same error as the fp32-band Triton kernel
        assert (hip - tri).abs().max().item() < 4e-3, (T, N, pos0, swa)


@pytest.mark.skipif(not _hip_attn_ready(), reason="HIP GPU + Triton")
@pytest.mark.parametrize("T", [1, 4, 64])
@pytest.mark.parametrize("mode,scale_shape", [("l2clip", None), ("scale_l2clip", "dim"), ("scale_l2clip", "heads_dim")])
def test_rocm_head_norm_clip_kernel_matches_ref(monkeypatch, T, mode, scale_shape):
    """TorchRocmBackend.head_norm_clip (one Triton launch for decode / verify rows) = TorchRef's l2 clip; > 64 rows are TorchRef itself"""
    import torch
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = object.__new__(TorchRocmBackend)                                  # the method needs no device setup: no __init__
    g = torch.Generator(device="cpu").manual_seed(T)
    heads, dim, clip = 6, 128, 3.0
    x = (torch.randn(T, heads * dim, generator=g) * torch.linspace(0.05, 0.6, heads).repeat_interleave(dim)).cuda()
    scale = None
    if scale_shape is not None:
        scale = (torch.rand(dim if scale_shape == "dim" else (heads, dim), generator=g) * 2 + 0.25).cuda()
    kw = dict(heads=heads, dim=dim, mode=mode, clip=clip, scale=scale)
    want = TorchRef.head_norm_clip(be, x, **kw)
    got = be.head_norm_clip(x, **kw)
    assert got.shape == want.shape and got.dtype == want.dtype
    torch.testing.assert_close(got, want, rtol=2e-6, atol=2e-6)
    n = want.reshape(T, heads, dim).norm(dim=-1)
    assert bool((n > clip * 0.999).any()) and bool((n < clip * 0.999).any())   # some heads clipped, some untouched: both branches exercised
    x65 = torch.cat([x, x[:1].expand(65 - T, -1)], 0) if T < 65 else x
    assert torch.equal(be.head_norm_clip(x65, **kw), TorchRef.head_norm_clip(be, x65, **kw))   # prefill rows: TorchRef


@pytest.mark.skipif(not _hip_attn_ready(), reason="HIP GPU + Triton")
def test_decode_experts_reuse_the_router_plan_bitwise(monkeypatch):
    """moe_experts_decode takes the expert union plan the router launch already built (no gmoe_plan launch) when it gets the router's
    untouched sel / wt; outputs bitwise those of the rebuilt plan (copies of sel / wt); a modified or foreign sel rebuilds it"""
    import torch
    from kyojin_core.backends.rocm.kernels import moe_gguf_experts_pf as M
    D, FF, E = 2304, 1152, 128
    g = torch.Generator().manual_seed(5)

    def nvfp4(rows, k):
        b = torch.randint(0, 256, (rows, k // 64, 36), generator=g, dtype=torch.uint8)
        b[:, :, :4] = torch.randint(0x30, 0x40, (rows, k // 64, 4), generator=g, dtype=torch.uint8)
        return b.reshape(rows, -1)

    gu = torch.stack([nvfp4(2 * FF, D) for _ in range(E)]).cuda()
    dn = torch.stack([nvfp4(D, FF) for _ in range(E)]).cuda()
    s_gu = (torch.rand(E, generator=g) + 0.5).cuda()
    s_dn = (torch.rand(E, generator=g) + 0.5).cuda()
    R = (torch.randn(E, D, generator=g) * 0.05).cuda()
    bias = (torch.randn(E, generator=g) * 0.1).cuda()
    route = dict(top_k=8, score="sigmoid", norm=True, scale=8.0, eps=1e-20)
    K.moe_route(torch.zeros(1, D, device="cuda"), R, bias, **route)
    K.moe_experts_decode(torch.zeros(1, D, device="cuda"), *K.moe_route(torch.zeros(1, D, device="cuda"), R, bias, **route),
                         gu, dn, s_gu, s_dn, 8.0, 6.0, False)
    ex = K._experts(D, FF, 8)
    built = []
    orig = type(ex).plan
    monkeypatch.setattr(type(ex), "plan", lambda self, *a: (built.append(1), orig(self, *a)))
    for T in (1, 3, 8):
        x = (torch.randn(T, D, generator=g) * 0.5).cuda()
        built.clear()
        sel, wt = K.moe_route(x, R, bias, **route)
        fast = K.moe_experts_decode(x, sel, wt, gu, dn, s_gu, s_dn, 8.0, 6.0, False).clone()
        assert built == [], T                                            # the router's plan, no gmoe_plan launch
        sel2, wt2 = K.moe_route(x, R, bias, **route)
        ref = K.moe_experts_decode(x, sel2.clone(), wt2.clone(), gu, dn, s_gu, s_dn, 8.0, 6.0, False).clone()   # foreign sel / wt: plan rebuilt
        assert built == [1] and torch.equal(sel, sel2) and torch.equal(wt, wt2), T
        assert torch.isfinite(ref).all() and ref.abs().max().item() > 0, T
        assert torch.equal(fast, ref), (T, (fast - ref).abs().max().item())
        # guards: sel edited in place after routing, or a sel the router did not return -> the plan is rebuilt from that sel
        sel3, wt3 = K.moe_route(x, R, bias, **route)
        sel3[0, 0] = (sel3[0, 0] + 1) % E if (sel3[0] != (sel3[0, 0] + 1) % E).all() else sel3[0, 0]
        built.clear()
        a = K.moe_experts_decode(x, sel3, wt3, gu, dn, s_gu, s_dn, 8.0, 6.0, False).clone()
        assert built == [1], T
        K.moe_route(x, R, bias, **route)
        b = K.moe_experts_decode(x, sel3.clone(), wt3, gu, dn, s_gu, s_dn, 8.0, 6.0, False)
        assert built == [1, 1] and torch.equal(a, b), T
    del gu, dn
