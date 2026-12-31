"""fastops_triton.route_topk runs its sigmoid scores at route_topk_warps(score) = 1 warp: sel / w must be bitwise the 4-warp kernel's
(exact max / min / where steps, same k-pair norm sum) for every sigmoid kind, E, top_k, bias and norm, exact ties included; softmax stays at 4."""
import itertools
import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU (Triton kernel)", allow_module_level=True)
from kyojin_core.backends import fastops_triton as ft  # noqa: E402


def test_softmax_keeps_four_warps():
    assert ft.route_topk_warps("softmax") == 4
    assert ft.route_topk_warps("sigmoid") == ft.route_topk_warps("sigmoid_stable") == 1


@pytest.mark.parametrize("score,E,K,hb,norm", list(itertools.product(("sigmoid", "sigmoid_stable"), (64, 256, 512), (2, 8, 16),
                                                                      (False, True), (False, True))))
def test_sigmoid_scores_match_four_warps_bitwise(score, E, K, hb, norm):
    g = torch.Generator(device="cpu").manual_seed(E * 131 + K)
    bias = (torch.randn(E, generator=g) * 0.05).cuda() if hb else None
    for T in (1, 7):
        for it in range(20):
            lg = (torch.randn(T, E, generator=g) * 3.0).cuda()
            if it % 3 == 0:
                lg[:, : E // 2] = lg[:, E // 2: 2 * (E // 2)]                # exact ties
            sel, w = ft.route_topk(lg, K, score, norm, 2.5, bias=bias)
            stable = score == "sigmoid_stable"
            lc = torch.sigmoid(lg.float()) if stable else lg.contiguous().float()
            s4 = torch.empty_like(sel); w4 = torch.empty_like(w); w16 = torch.empty_like(w, dtype=torch.float16)
            ft._route_topk_k[(T,)](lc, bias if bias is not None else lc, s4, w4, w16, E, 2.5, 1e-20, HAS_B=bias is not None, SIG=score == "sigmoid",
                                   NORM=bool(norm), SCORED=stable, CLAMP=stable, K=K, BE=triton.next_power_of_2(E), BK=triton.next_power_of_2(K),
                                   num_warps=4)
            assert torch.equal(sel, s4) and torch.equal(w, w4)
