"""Grouped EXL3 MoE prefill (exl3_moe_prefill.cu: mma.sync GEMM on CUDA, WMMA on gfx11.5): the in-register trellis decode against an fp32
reference built from the ext's own `reconstruct` (the fp16 trellis decode the reconstruct path uses), on random trellis words."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
try:
    from kyojin_core.ext import load_ext
    ext = load_ext()
except Exception:                                   # no native ext built here
    pytest.skip("no native ext", allow_module_level=True)
if not hasattr(ext, "exl3_moe_prefill_gemm_test"):
    pytest.skip("ext without the grouped EXL3 prefill", allow_module_level=True)

from kyojin_core.graph.moe_block import expert_glu  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


DEV = "cuda"


def _trellis(n_in, n_out, K, g):
    return torch.randint(-32768, 32767, (n_in // 16, n_out // 16, int(16 * K)), dtype=torch.int16, device=DEV, generator=g)


def _inner(tr, K, cb):
    """fp16 [n_in, n_out] decode of one trellis (no Hadamard, no scales); cb = ExpertStack code (0 mul1, 1 mcg, 2 3inst)"""
    w = torch.empty(tr.shape[0] * 16, tr.shape[1] * 16, dtype=torch.float16, device=DEV)
    ext.reconstruct(w, tr, float(K), cb == 1, cb == 0)
    return w


def _routing(T, E, k, g):
    """skewed routing: expert 0 takes every token (> 128 rows: several m-tiles), the last expert none"""
    sel = torch.stack([torch.cat([torch.zeros(1, dtype=torch.long, device=DEV),
                                  1 + torch.randperm(E - 2, device=DEV, generator=g)[:k - 1]]) for _ in range(T)])
    w = torch.softmax(torch.randn(T, k, device=DEV, generator=g), -1)
    return sel, w


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_grouped_gemm_matches_reconstruct(K, out_fp32):
    g = torch.Generator(device=DEV).manual_seed(K)
    E, n_in, n_out = 6, 512, 384                       # n_out % 256 != 0: tail block with idle warps
    cnt = torch.tensor([150, 0, 17, 64, 129, 1], dtype=torch.long, device=DEV)
    rows = int(cnt.sum())
    tr = [_trellis(n_in, n_out, K, g) for _ in range(E)]
    table = torch.tensor([t.data_ptr() for t in tr], dtype=torch.long, device=DEV)
    a = (torch.randn(rows, n_in, device=DEV, generator=g) * 0.5).half()
    c = torch.full((rows, n_out), float("nan"), dtype=torch.float32 if out_fp32 else torch.float16, device=DEV)
    offs = torch.empty(E + 1, dtype=torch.long, device=DEV)
    tiles = torch.empty(rows // 16 + E + 1, dtype=torch.int32, device=DEV)
    tc = torch.empty(1, dtype=torch.int32, device=DEV)
    ext.exl3_moe_prefill_gemm_test(a, c, torch.cat([cnt, cnt.new_zeros(1)]), table, float(K), n_out, offs, tiles, tc)
    torch.cuda.synchronize()
    ref = torch.empty(rows, n_out, dtype=torch.float32, device=DEV)
    r0 = 0
    for e in range(E):
        n = int(cnt[e])
        ref[r0:r0 + n] = a[r0:r0 + n].float() @ _inner(tr[e], K, 0).float()
        r0 += n
    assert torch.isfinite(c.float()).all()
    err = float((c.float() - ref).norm() / ref.norm())
    assert err < (2e-3 if out_fp32 else 4e-3), err


def had128(dev, dtype):
    """Sylvester Hadamard matrix of order 128, unnormalised (the transform of the ext's had_r_128)"""
    i = torch.arange(128)
    bits = torch.bitwise_and(i[:, None], i[None, :])
    par = sum((bits >> b) & 1 for b in range(7)) % 2
    return (1 - 2 * par).to(dtype).to(dev)


def _pipeline_ref(x, sel, w, mats, ks, cb, act_limit, beta=0.0, linear_beta=0.0):
    """fp32 reference of the routed SwiGLU experts: y = sum_k w_k * down_e(act(gate_e(x), up_e(x))), each projection
    W = had(diag(suh) .) -> inner trellis matrix -> had(.) diag(svh) as LinearEXL3 applies it; ks[p][e] = K of expert e"""
    hm = had128(DEV, torch.float32) * 0.088388347648
    inner = {}

    def had(v):
        return (v.view(v.shape[0], -1, 128) @ hm).view(v.shape)

    def proj(v, p, e):
        tr, su, sv = mats[p][0][e], mats[p][1][e], mats[p][2][e]
        if (p, e) not in inner:
            inner[(p, e)] = _inner(tr, ks[p][e], cb).float()
        return had(had(v * su.float()) @ inner[(p, e)]) * sv.float()

    T, k = sel.shape
    out = torch.zeros(T, x.shape[1], dtype=torch.float32, device=DEV)
    for t in range(T):
        for j in range(k):
            e = int(sel[t, j])
            xi = x[t:t + 1].float()
            gt, up = proj(xi, "g", e), proj(xi, "u", e)
            if beta:
                out[t] += float(w[t, j]) * proj(expert_glu(get_ops("torch"), gt, up, "situ", beta, linear_beta), "d", e)[0]
                continue
            s = torch.nn.functional.silu(gt)
            if act_limit:
                s, up = s.clamp(max=act_limit), up.clamp(-act_limit, act_limit)
            out[t] += float(w[t, j]) * proj(s * up, "d", e)[0]
    return out


def _layer(E, H, I, kgu, kd, g):
    """random EXL3 expert layer: per-expert K lists for gate/up and down"""
    def stack(n_in, n_out, ks):
        tr = [_trellis(n_in, n_out, ks[e], g) for e in range(E)]
        su = [(torch.randn(n_in, device=DEV, generator=g).sign()).half() for _ in range(E)]
        sv = [(torch.randn(n_out, device=DEV, generator=g).sign() * 0.05).half() for _ in range(E)]
        return tr, su, sv

    mats = {"g": stack(H, I, kgu), "u": stack(H, I, kgu), "d": stack(I, H, kd)}
    tabs = {p: tuple(torch.tensor([t.data_ptr() for t in ts], dtype=torch.long, device=DEV) for ts in m) for p, m in mats.items()}
    return mats, tabs


def _stack(E, H, I, kgu, kd, cb, tabs):
    """the ExpertStack fields the grouped prefill reads"""
    from types import SimpleNamespace
    groups = sorted(set(zip(kgu, kd)))
    key = list(zip(kgu, kd))
    gid = torch.tensor([groups.index(k_) for k_ in key], dtype=torch.long, device=DEV)
    return SimpleNamespace(H=H, I=I, n=E, cbk=cb, mcg=cb == 1, groups=groups, gid=gid, gid32=gid.int(),
                           gsz=[key.count(g) for g in groups], tabs=tabs, tier=None)


@pytest.mark.parametrize("cb", [0, 1, 2])                  # ExpertStack codebook code: mul1, mcg, 3inst
@pytest.mark.parametrize("act_limit", [0.0, 7.0])
def test_fused_pipeline_matches_fp32_reference(cb, act_limit):
    from kyojin_core.backends import exl3_kernels as EK
    g = torch.Generator(device=DEV).manual_seed(11 + cb)
    E, k, T, H, I, K = 6, 3, 140, 256, 384, 4
    x = (torch.randn(T, H, device=DEV, generator=g) * 0.5).half()
    sel, w = _routing(T, E, k, g)
    mats, tabs = _layer(E, H, I, [K] * E, [K] * E, g)
    stk = _stack(E, H, I, [K] * E, [K] * E, cb, tabs)
    assert EK.grouped_supported(stk, ext)
    out = EK.grouped_situ(x, sel, w, stk, act_limit=act_limit)
    torch.cuda.synchronize()
    ref = _pipeline_ref(x, sel, w, mats, {p: [K] * E for p in "gud"}, cb, act_limit)
    err = float((out - ref).norm() / ref.norm())
    assert err < 5e-3, err


@pytest.mark.parametrize("cb", [0, 1])
def test_mixed_k_layer_matches_fp32_reference(cb):
    """mixed-K layer (one GEMM launch per K group, half-bit K included) through grouped_situ"""
    from kyojin_core.backends import exl3_kernels as EK
    g = torch.Generator(device=DEV).manual_seed(21 + cb)
    E, k, T, H, I = 6, 3, 140, 256, 384
    kgu = [2, 4, 3, 4, 2.5 if cb == 0 else 6, 4]           # half-bit rates exist for mul1 only
    kd = [3, 5, 3, 5, 3, 5]
    x = (torch.randn(T, H, device=DEV, generator=g) * 0.5).half()
    sel, w = _routing(T, E, k, g)
    mats, tabs = _layer(E, H, I, kgu, kd, g)
    stk = _stack(E, H, I, kgu, kd, cb, tabs)
    assert len(stk.groups) == 4 and EK.grouped_supported(stk, ext)
    out = EK.grouped_situ(x, sel, w, stk)
    torch.cuda.synchronize()
    ref = _pipeline_ref(x, sel, w, mats, {"g": kgu, "u": kgu, "d": kd}, cb, 0.0)
    err = float((out - ref).norm() / ref.norm())
    assert err < 5e-3, err


@pytest.mark.parametrize("beta,linear_beta", [(4.0, 25.0), (4.0, 0.0)])
def test_fused_pipeline_situ_matches_fp32_reference(beta, linear_beta):
    from kyojin_core.backends import exl3_kernels as EK
    g = torch.Generator(device=DEV).manual_seed(5)
    E, k, T, H, I, K = 6, 3, 40, 256, 256, 3
    x = (torch.randn(T, H, device=DEV, generator=g) * 0.5).half()
    sel, w = _routing(T, E, k, g)
    mats, tabs = _layer(E, H, I, [K] * E, [K] * E, g)
    stk = _stack(E, H, I, [K] * E, [K] * E, 0, tabs)
    out = EK.grouped_situ(x, sel, w, stk, beta=beta, linear_beta=linear_beta)
    ref = _pipeline_ref(x, sel, w, mats, {p: [K] * E for p in "gud"}, 0, 0.0, beta, linear_beta)
    assert float((out - ref).norm() / ref.norm()) < 5e-3
