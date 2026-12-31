"""Synthetic microbench of the glue around the gathered DSA latent attention (graph/mla_forward.select_prefill): the q absorb
(q_nope x k_b -> head-major latent q) and the output decompress (o x v_b -> [T, H * vd]), current einsum form vs bmm forms.
No model load. Real shapes: GLM-5.3 (H 64, nope 256, P 0, bf16 q) and Hy4 (H 32, nope 192, P 64), latent 512, vd 256, T 2048.
Usage: python tools/bench_dsa_glue.py [--model glm|hy4 --reps 5 --dt bf16|fp16]"""
import argparse, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_mla_ck_pf import _time

SHAPES = {"glm": dict(H=64, P=0), "hy4": dict(H=32, P=64)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="glm")
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--dt", default="bf16")
    a = ap.parse_args()
    H, P = SHAPES[a.model]["H"], SHAPES[a.model]["P"]
    nope, D_c, vd, T, dev = 256 - P, 512, 256, a.T, "cuda"
    dt = torch.bfloat16 if a.dt == "bf16" else torch.float16
    g = torch.Generator(device=dev).manual_seed(0)
    q = torch.randn(T, H, nope + P, device=dev, generator=g).to(dt)
    k_b = (torch.randn(H, D_c, nope, device=dev, generator=g) * 0.05).to(dt)
    v_b = (torch.randn(H, vd, D_c, device=dev, generator=g) * 0.05).to(dt)
    o = (torch.randn(H, T, D_c, device=dev, generator=g) * 0.5).half()
    h = torch.float16
    kb16, vb16 = k_b.to(h), v_b.to(h)
    fl_q, fl_o = 2.0 * T * H * D_c * nope, 2.0 * T * H * D_c * vd

    def q_ein():
        return torch.einsum("hrk,thk->htr", k_b.to(h), q[..., :nope].to(h))

    def q_bmm():                                   # head-major fp16 q copy, then one strided-batched GEMM against k_b^T (view)
        qh = q[..., :nope].transpose(0, 1).to(h)
        return torch.bmm(qh, kb16.transpose(1, 2))

    def q_bmm_nc():                                # no head-major copy: q as a strided [H, T, nope] view (batch stride nope)
        qh = q[..., :nope].to(h)
        return torch.bmm(qh.transpose(0, 1), kb16.transpose(1, 2))

    def q_cast():
        return q[..., :nope].transpose(0, 1).to(h).contiguous()

    def o_ein():
        return torch.einsum("hdr,htr->thd", v_b.to(h), o).reshape(T, -1).to(dt)

    def o_bmm():                                   # [H, T, vd] then one transpose copy into [T, H * vd] (+ cast)
        return torch.bmm(o, vb16.transpose(1, 2)).transpose(0, 1).to(dt).reshape(T, -1)

    def o_bmm_out():                               # bmm straight into the [T, H, vd] layout via baddbmm on a transposed out view
        out = torch.empty(T, H, vd, device=dev, dtype=h)
        torch.bmm(o, vb16.transpose(1, 2), out=out.transpose(0, 1))
        return out.reshape(T, -1).to(dt)

    from kyojin_core.backends.rocm.kernels import bmm_nt_wmma as BK

    def q_hip():                                   # strided batched NT WMMA straight from q (bf16 -> fp16 on staging), rope tail copied
        out = torch.empty(H, T, D_c + P, device=dev, dtype=h)
        assert BK.bmm_nt(q.transpose(0, 1), k_b, out, tail=P)
        return out[..., :D_c]

    def o_hip():                                   # straight into [T, H * vd] in dt
        out = torch.empty(T, H, vd, device=dev, dtype=dt)
        assert BK.bmm_nt(o, v_b, out.transpose(0, 1))
        return out.reshape(T, -1)

    ref_q = torch.einsum("hrk,thk->htr", k_b.double(), q[..., :nope].double())
    ref_o = torch.einsum("hdr,htr->thd", v_b.double(), o.double()).reshape(T, -1)
    for name, fn, fl, ref in (("q_ein", q_ein, fl_q, ref_q), ("q_bmm", q_bmm, fl_q, ref_q), ("q_bmm_nc", q_bmm_nc, fl_q, ref_q), ("q_hip", q_hip, fl_q, ref_q),
                              ("q_cast", q_cast, 0, None), ("o_ein", o_ein, fl_o, ref_o), ("o_bmm", o_bmm, fl_o, ref_o),
                              ("o_bmm_out", o_bmm_out, fl_o, ref_o), ("o_hip", o_hip, fl_o, ref_o)):
        try:
            t, r = _time(fn, a.reps)
        except Exception as e:                     # noqa: BLE001 (bench: report and continue)
            print(f"{a.model} {name:9s} FAIL {type(e).__name__}: {str(e)[:120]}")
            continue
        err = (r.double() - ref).abs().max().item() if ref is not None else float("nan")
        print(f"{a.model} {name:9s} {t:6.2f} ms {fl / t / 1e9 if fl else 0:5.1f} TF floor {fl / 50e9:.2f} ms err {err:.1e}", flush=True)


if __name__ == "__main__":
    main()
