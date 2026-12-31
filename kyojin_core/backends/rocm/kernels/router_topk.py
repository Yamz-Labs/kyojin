"""ctypes wrapper of kyojin_core/ext/csrc/router_topk.cu (hipcc and nvcc), compiled for one router [E, D] and one top-k: scores, biased selection, weights and
(optional) the expert union plan of T = 1..8 rows in one launch, no host sync, graph capturable.

  RouterTopk(dict(D=.., E=.., K=..)).route(x [T, D] f32, R [E, D] f32 | bf16 | f16, bias [E] f32 | None, score, norm, scale, eps, plan=False)
    -> sel int64 [T, K], wt fp32 [T, K], plan (uint8 buffer = Plan of moe_gguf_experts.cu) | None
sel comes in descending selection score, ties to the lowest expert id (compare picks with torch.topk(sorted=False) as sets). Twins written by the same launch:
sel._i32, wt._f16 = (tensor, version of the original). They sit in the scratch of this router: its next launch takes them from the previous outputs
(None), whose readers then cast."""
import weakref

import torch

from . import bind, launch, sized_lib

SCORES = {"softmax": 0, "sigmoid": 1, "sqrtsoftplus": 2, "sigmoid_stable": 3}
WEIGHTS = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
MAX_ROWS = 8                     # one warp per row in the selection
MAX_PICKS = 32                   # one lane per pick
MAX_EXPERTS = 512                # the scores of a row stay in the registers of its warp: 3 words per lane and 32 experts


def takes(score, top_k: int, E: int, D: int) -> bool:
    return score in SCORES and 0 < top_k <= min(MAX_PICKS, E) and E <= MAX_EXPERTS and D % 4 == 0


class RouterTopk:
    def __init__(self, sizes: dict, so=None):
        hip = bool(getattr(torch.version, "hip", None))
        self.sizes = sizes
        self.lib = L = sized_lib("librouter_topk.so" if hip else "librouter_topk_cuda.so", "INK2_RH_SO" if hip else "INK2_ROUTER_SO", "rh_size", sizes, "DEK", so)
        bind(L, rh_router_launch="IPIPIPIIFFPPPPPP")
        self.plan_bytes, self._scr, self._last, self.fires = L.gmoe_plan_bytes(), {}, None, 0

    def weights(self, R, bias):
        assert R.dtype in WEIGHTS and R.is_contiguous() and tuple(R.shape) == (self.sizes["E"], self.sizes["D"])
        assert bias is None or (bias.dtype == torch.float32 and bias.is_contiguous() and bias.numel() == R.shape[0])
        return R, bias

    def route(self, x, R, bias, score="sigmoid", norm=True, scale=1.0, eps=1e-20, plan=False):
        assert x.dtype == torch.float32 and x.is_contiguous()
        return self.launch(x, *self.weights(R, bias), score, norm, scale, eps, plan)

    def launch(self, x, R, bias, score, norm, scale, eps, plan):
        """`route` on arguments already checked; x may also be F16"""
        T, dev = x.shape[0], x.device
        assert x.shape[1] == self.sizes["D"]
        s = self._scr.get((dev, T))
        if s is None:
            k = self.sizes["K"]
            s = self._scr[dev, T] = (torch.empty(T, k, dtype=torch.int32, device=dev), torch.empty(T, k, dtype=torch.float16, device=dev),
                                     torch.zeros(self.plan_bytes, dtype=torch.uint8, device=dev))
        i32, f16, p = s
        p = p if plan else None
        sel, wt = torch.empty_like(i32, dtype=torch.int64), torch.empty_like(i32, dtype=torch.float32)
        if self._last is not None:
            for ref, twin in zip(self._last, ("_i32", "_f16")):
                if (old := ref()) is not None:
                    setattr(old, twin, None)
        launch(self.lib.rh_router_launch, T, x, int(x.dtype == torch.float16), R, WEIGHTS[R.dtype], bias, SCORES[score], int(norm), float(scale), float(eps), i32, sel, wt, f16, p)
        self.fires += 1
        sel._i32, wt._f16 = (i32, sel._version), (f16, wt._version)
        self._last = (weakref.ref(sel), weakref.ref(wt))         # weak: outputs of a captured step must not be held past it (shared graph pool)
        return sel, wt, p
