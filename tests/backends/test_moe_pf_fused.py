import types

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
pytest.importorskip("triton")
mp = pytest.importorskip("kyojin_core.backends.exl3_kernels")
from kyojin_core.ext import load_ext  # noqa: E402

ext = load_ext()
if not hasattr(ext, "exl3_moe_prefill_wmma"):
    pytest.skip("ext without exl3_moe_prefill_wmma", allow_module_level=True)


def _stack(E, H, I, K, g):
    keep = []

    def proj(n_in, n_out):
        tr = [torch.randint(-32768, 32767, (n_in // 16, n_out // 16, 16 * K), dtype=torch.int16, device="cuda", generator=g) for _ in range(E)]
        su = [(torch.randn(n_in, device="cuda", generator=g).sign() * 0.05).half() for _ in range(E)]
        sv = [(torch.randn(n_out, device="cuda", generator=g).sign() * 0.05).half() for _ in range(E)]
        keep.extend(tr + su + sv)
        return tuple(torch.tensor([t.data_ptr() for t in ts], dtype=torch.long, device="cuda") for ts in (tr, su, sv))

    tabs = {"g": proj(H, I), "u": proj(H, I), "d": proj(I, H)}
    return types.SimpleNamespace(H=H, I=I, n=E, groups=[(float(K), float(K))], tabs=tabs, _keep=keep, cbk=0, mcg=False)


@pytest.mark.parametrize("beta,linear_beta,act_limit", [(0.0, 0.0, 0.0), (0.0, 0.0, 7.0), (4.0, 25.0, 0.0)])
def test_fused_pipeline_is_deterministic(beta, linear_beta, act_limit):
    g = torch.Generator(device="cuda").manual_seed(1)
    E, H, I, T, k = 8, 256, 256, 40, 3
    stk = _stack(E, H, I, 4, g)
    x = torch.randn(T, H, device="cuda", generator=g).half()
    sel = torch.stack([torch.randperm(E, device="cuda", generator=g)[:k] for _ in range(T)])
    w = torch.softmax(torch.randn(T, k, device="cuda", generator=g), -1)
    got, again = (mp.grouped_situ(x, sel, w, stk, beta=beta, linear_beta=linear_beta, act_limit=act_limit) for _ in range(2))
    assert got.dtype == torch.float32 and got.shape == (T, H) and torch.isfinite(got).all()
    assert torch.equal(got, again)                                   # fixed slot order, no atomics


@pytest.mark.parametrize("I", [512, 384])
def test_mpw2x_k2_decode_opts_bitwise(monkeypatch, I):
    # EXL3_MPW2X OPT values (K 2, 128-row tiles, 2 n-tiles per wave) differ only in instruction selection:
    # every one must give the bytes of the mpw2 kernel (MPW2X 0). I = 384: tail block (clamped n-tiles).
    g = torch.Generator(device="cuda").manual_seed(3)
    E, H, T, k = 8, 512, 300, 4
    stk = _stack(E, H, I, 2, g)
    x = torch.randn(T, H, device="cuda", generator=g).half()
    sel = torch.stack([torch.randperm(E, device="cuda", generator=g)[:k] for _ in range(T)])
    w = torch.softmax(torch.randn(T, k, device="cuda", generator=g), -1)
    outs = {}
    for opt in ("0", "2", "66"):
        monkeypatch.setenv("EXL3_MPW2X", opt)
        outs[opt] = mp.grouped_situ(x, sel, w, stk, act_limit=0.0)
    assert torch.isfinite(outs["0"]).all()
    for opt in ("2", "66"):
        assert torch.equal(outs[opt], outs["0"]), opt
