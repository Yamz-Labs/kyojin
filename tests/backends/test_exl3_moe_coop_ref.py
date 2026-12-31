"""Fused decode MoE (exl3_moe_coop, CUDA) against an fp32 reference of the routed SwiGLU experts, on random EXL3 trellis words:
every trellis width (register and shared-staged decode), every codebook, 1..32 rows (the verify / decode row counts), with and
without the shared expert folded into the down epilogue (sh_out, sigmoid gate sh_gate_w)."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
try:
    from kyojin_core.ext import load_ext
    ext = load_ext()
except Exception:                                   # no native ext built here
    pytest.skip("no native ext", allow_module_level=True)
if getattr(ext, "KYOJIN_EXT_BACKEND", "") != "cuda" or not hasattr(ext, "exl3_moe_coop"):
    pytest.skip("CUDA ext without exl3_moe_coop", allow_module_level=True)

from types import SimpleNamespace  # noqa: E402

from kyojin_core.backends import exl3_kernels as EK  # noqa: E402

DEV = "cuda"


def _trellis(n_in, n_out, K, g):
    return torch.randint(-32768, 32767, (n_in // 16, n_out // 16, int(16 * K)), dtype=torch.int16, device=DEV, generator=g)


def _inner(tr, K, cb):
    """fp16 [n_in, n_out] decode of one trellis (no Hadamard, no scales); cb = ExpertStack code (0 mul1, 1 mcg, 2 3inst)"""
    w = torch.empty(tr.shape[0] * 16, tr.shape[1] * 16, dtype=torch.float16, device=DEV)
    ext.reconstruct(w, tr, float(K), cb == 1, cb == 0)
    return w


def _layer(E, H, I, K, g):
    def stack(n_in, n_out):
        tr = [_trellis(n_in, n_out, K, g) for _ in range(E)]
        su = [torch.randn(n_in, device=DEV, generator=g).sign().half() for _ in range(E)]
        sv = [(torch.randn(n_out, device=DEV, generator=g).sign() * 0.05).half() for _ in range(E)]
        return tr, su, sv

    mats = {"g": stack(H, I), "u": stack(H, I), "d": stack(I, H)}
    tabs = {p: tuple(torch.tensor([t.data_ptr() for t in ts], dtype=torch.long, device=DEV) for ts in m) for p, m in mats.items()}
    return mats, tabs


def had128(dev, dtype):
    """Sylvester Hadamard matrix of order 128, unnormalised (the transform of the ext's had_r_128)"""
    i = torch.arange(128)
    bits = torch.bitwise_and(i[:, None], i[None, :])
    par = sum((bits >> b) & 1 for b in range(7)) % 2
    return (1 - 2 * par).to(dtype).to(dev)


def _ref(x, sel, w, mats, K, cb, act_limit):
    """y = sum_k w_k * down_e(act(gate_e(x), up_e(x))), each projection had(diag(suh) .) -> trellis matrix -> had(.) diag(svh)"""
    hm = had128(DEV, torch.float32) * 0.088388347648
    inner = {}

    def had(v):
        return (v.view(v.shape[0], -1, 128) @ hm).view(v.shape)

    def proj(v, p, e):
        tr, su, sv = mats[p][0][e], mats[p][1][e], mats[p][2][e]
        if (p, e) not in inner:
            inner[(p, e)] = _inner(tr, K, cb).float()
        return had(had(v * su.float()) @ inner[(p, e)]) * sv.float()

    T, k = sel.shape
    out = torch.zeros(T, x.shape[1], dtype=torch.float32, device=DEV)
    for t in range(T):
        for j in range(k):
            e = int(sel[t, j])
            xi = x[t:t + 1].float()
            gt, up = proj(xi, "g", e), proj(xi, "u", e)
            s = torch.nn.functional.silu(gt)
            if act_limit:
                s, up = s.clamp(max=act_limit), up.clamp(-act_limit, act_limit)
            out[t] += float(w[t, j]) * proj(s * up, "d", e)[0]
    return out


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("cb", [0, 1, 2])                  # ExpertStack codebook code: mul1, mcg, 3inst
def test_coop_matches_fp32_reference(K, cb):
    g = torch.Generator(device=DEV).manual_seed(100 * K + cb)
    E, k, H, I = 12, 4, 512, 384
    mats, tabs = _layer(E, H, I, K, g)
    stk = SimpleNamespace(H=H, I=I, n=E, cbk=cb, groups=[(float(K), float(K))], tabs=tabs, tier=None)
    for R, act_limit, shared in ((1, 0.0, False), (2, 7.0, True), (5, 0.0, False), (8, 0.0, True), (32, 7.0, True)):
        x = (torch.randn(R, H, device=DEV, generator=g) * 0.5).half()
        sel = torch.stack([torch.randperm(E, device=DEV, generator=g)[:k] for _ in range(R)])
        w = torch.softmax(torch.randn(R, k, device=DEV, generator=g), -1).half()
        sh_out = torch.randn(R, H, device=DEV, generator=g) * 0.05 if shared else None
        sh_gate_w = (torch.randn(H, device=DEV, generator=g) * 0.05).half() if shared else None
        assert EK.coop_eligible(ext, stk, R, k, 0.0, 0.0)
        out = EK.moe_experts_coop(ext, stk, x, sel, w, {}, act_limit, sh_out=sh_out, sh_gate_w=sh_gate_w)
        torch.cuda.synchronize()
        ref = _ref(x, sel, w, mats, K, cb, act_limit)
        if shared:
            ref += torch.sigmoid(x.float() @ sh_gate_w.float())[:, None] * sh_out
        assert torch.isfinite(out).all()
        err = float((out - ref).norm() / ref.norm())
        assert err < 5e-3, (R, shared, err)
