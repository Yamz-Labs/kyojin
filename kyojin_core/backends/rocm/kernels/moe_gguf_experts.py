"""ctypes wrapper of kyojin_core/ext/csrc/moe_gguf_experts.cu (hipcc and nvcc), compiled for one expert geometry (D, FF, top-k): grouped routed experts
(NVFP4 type 40 / Q8_0 as stored), few rows, device-side expert union, no host sync.

  GgufMoeExperts(dict(D=.., FF=.., K=..)).moe_nvfp4(x, sel, wt, gu, dn, s_gu, s_dn, ...) -> out [T, D] fp32
x [T, D] fp32, sel [T, K] int32, wt [T, K] fp32 (router weights, already renormalised x route_scale), gu [E, 2 FF, row bytes] / dn [E, D, row bytes] uint8
(the GGUF bytes of ffn_gate_up_exps / ffn_down_exps of one layer, untouched), s_gu / s_dn [E] fp32 or None. T <= max_rows(q8), 0 = the block windows of
the kernels do not divide this geometry."""
import torch

from . import bind, launch, sized_lib


class GgufMoeExperts:
    def __init__(self, sizes: dict, so=None):
        hip = bool(getattr(torch.version, "hip", None))
        self.sizes = sizes
        self.lib = sized_lib("libmoe_gguf_experts.so" if hip else "libmoe_gguf_experts_cuda.so", "INK2_SO", "gmoe_size", sizes, ("D", "FF", "K"), so)
        bind(self.lib, gmoe_plan_x_launch="PPIPPIP", gmoe_gu_launch="IPPPPPFFP", gmoe_dn_launch="IPPPPPP",
             gmoe_gu_q8_launch="IPPPPPFFP", gmoe_dn_q8_launch="IPPPPPP")
        self.plan_bytes = self.lib.gmoe_plan_bytes()
        self._plans = {}

    def max_rows(self, q8) -> int:
        return self.lib.gmoe_max_rows(int(q8))

    def alloc(self, T, dev):
        d = torch.device(dev)
        key = (T, d.type, d.index if d.index is not None else torch.cuda.current_device())
        if key not in self._plans:
            self._plans[key] = (torch.zeros(self.plan_bytes, dtype=torch.uint8, device=dev),
                                torch.empty(self.sizes["K"] * T * T * self.sizes["FF"], dtype=torch.float32, device=dev))
        return self._plans[key]

    def plan(self, sel, wt, plan, x, q8):
        launch(self.lib.gmoe_plan_x_launch, sel, wt, x.shape[0], plan, x, 2 if q8 else 1)

    def moe_nvfp4(self, x, sel, wt, gu, dn, s_gu, s_dn, beta, lb, out=None, q8=False, plan=None):
        """returns out (and leaves h in the scratch: alloc(T)[1]).
        plan: a Plan already built for (sel, wt) (the gfx11 router launch writes one): the plan launch is skipped. The nvcc plan launch also converts x
        for its gate_up kernels, so no plan is handed over there."""
        assert all(t.data_ptr() % 16 == 0 for t in (x, gu, dn)), "16-byte aligned weights / x required"
        T, L = x.shape[0], self.lib
        own, hs = self.alloc(T, x.device)
        if out is None:
            out = torch.empty(T, self.sizes["D"], dtype=torch.float32, device=x.device)
        if plan is None:
            plan = own
            self.plan(sel, wt, plan, x, q8)
        launch(L.gmoe_gu_q8_launch if q8 else L.gmoe_gu_launch, T, x, plan, gu, s_gu, hs, beta, lb)
        launch(L.gmoe_dn_q8_launch if q8 else L.gmoe_dn_launch, T, plan, hs, dn, s_dn, out)
        return out
