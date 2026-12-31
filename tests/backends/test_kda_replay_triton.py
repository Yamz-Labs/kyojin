"""kda_triton rewind by replay (spec/kda_rec): a recorded call's outputs and final state are bitwise the plain call's, and kda_replay of its
first `keep` rows from the recorded S0 is bitwise the state a plain call of those rows leaves (per-key and per-head g)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU (Triton)", allow_module_level=True)
kt = pytest.importorskip("kyojin_core.backends.kda_triton")

from kyojin_core.spec import kda_rec, state_iface as si


def _inputs(T, H, DK, DV, g_scalar, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *sh: torch.randn(*sh, generator=gen, device="cuda")
    q = torch.nn.functional.normalize(r(T, H, DK), dim=-1)
    k = torch.nn.functional.normalize(r(T, H, DK), dim=-1)
    v = r(T, H, DV)
    g = -torch.rand(*((T, H) if g_scalar else (T, H, DK)), generator=gen, device="cuda")
    b = torch.sigmoid(r(T, H))
    return q, k, v, g.to(torch.bfloat16), b


@pytest.mark.parametrize("g_scalar", [False, True])
@pytest.mark.parametrize("H,DK,DV", [(4, 64, 64), (8, 128, 128), (3, 32, 48)])
def test_record_and_replay_bitwise(g_scalar, H, DK, DV):
    T = 8
    S0 = torch.randn(H, DK, DV, device="cuda") * 0.1
    q, k, v, g, b = _inputs(T, H, DK, DV, g_scalar, seed=H * DK + DV + int(g_scalar))
    Sp = S0.clone()
    out_p = kt.kda_recurrence(Sp, q, k, v, g, b)
    Sr = S0.clone()
    srec = torch.full((1, H, DK, DV), float("nan"), device="cuda")
    xrec = torch.full((T, kda_rec.xrec_width(H, DK, DV)), float("nan"), device="cuda")
    out_r = kt.kda_recurrence(Sr, q, k, v, g, b, s_rec=srec, x_rec=xrec)
    assert torch.equal(out_r, out_p) and torch.equal(Sr, Sp)            # recording changes nothing the call computes
    assert torch.equal(srec[0], S0)
    for keep in range(1, T + 1):
        Sk = S0.clone()
        kt.kda_recurrence(Sk, q[:keep], k[:keep], v[:keep], g[:keep], b[:keep])
        St = torch.full_like(S0, float("nan"))
        kt.kda_replay(St, srec[0], xrec, keep, g_scalar)
        assert torch.equal(St, Sk), f"keep={keep}: max |d| {(St - Sk).abs().max().item()}"


def test_kind_rewind_replays_the_triton_record():
    H, DK, DV, T, keep = 4, 64, 64, 6, 3
    st = {"hist": torch.zeros(3, 16, device="cuda"), "S": torch.randn(H, DK, DV, device="cuda") * 0.1}
    S0 = st["S"].clone()
    si.arm_states({"x": st}, 8)
    assert st["_srec"].shape[0] == 1                                  # S0 only: not one S per verify row
    q, k, v, g, b = _inputs(T, H, DK, DV, False, seed=7)
    assert kda_rec.armed(st, T)
    kt.kda_recurrence(st["S"], q, k, v, g, b, s_rec=st["_srec"], x_rec=st["_xrec"])
    st["_xg"], st["_xk"] = False, "triton"
    Sk = S0.clone()
    kt.kda_recurrence(Sk, q[:keep], k[:keep], v[:keep], g[:keep], b[:keep])
    assert si.KdaRecurrent().rewind_rows(st, {"_light": True}, keep, T)
    assert torch.equal(st["S"], Sk)
