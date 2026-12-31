"""Runner for tests/mlx/test_mlx_kpool_glm.py, one implementation per call, run in the venv that has it:
    python _kpool_glm_ref.py <torch|mlx|v1> <in.npz> <out.npz>
in.npz: fp32 GLM-5 k-pool indexer weights (attn_k [d, D], k_norm / k_norm_bias [d], gate [d, D], ape [kp, d], attn_q_b [H*d, Q], proj [H, D]),
cur [T, D], qa [T, Q], the step lengths `steps` (prefill then decode pieces) and n_head / head_dim / top_k / kpool / select_tail.
out.npz: per step i, allow_i [T_i, S_i] bool (a None mask = every causal row: written as the causal mask). All run on the CPU in fp32.
v1 = V1 mlx-vlm 0.7.12 Glm5NextIndexer (== HF transformers glm5_next) on the whole sequence at once (no cache): its top-k + tail token ids
per row -> the same allow rows."""
import os
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, R)
NAMES = ("attn_k", "attn_q_b", "k_norm", "k_norm_bias", "proj", "ape", "gate")


def _causal(off, T):
    return np.arange(off + T)[None] <= (off + np.arange(T))[:, None]


def _kw(d):
    return dict(n_head=int(d["n_head"]), head_dim=int(d["head_dim"]), top_k=int(d["top_k"]), kpool=int(d["kpool"]), select_tail=bool(d["select_tail"]))


def run_torch(d):
    import torch
    from kyojin_core.backends.torch_ref import TorchRef
    be = TorchRef()
    w = {k: torch.from_numpy(d[k]) for k in NAMES}
    st, out, off = {}, {}, 0
    for i, T in enumerate(int(v) for v in d["steps"]):
        a = be.kpool_indexer(torch.from_numpy(d["cur"][off:off + T]), torch.from_numpy(d["qa"][off:off + T]), rope_dim=0, rope_base=1e4, eps=1e-5, state=st, **_kw(d), **w)
        out[f"allow_{i}"] = _causal(off, T) if a is None else a.numpy()
        off += T
    return out


def run_mlx(d, fixed=False, compiled=False, cap=64):
    """fixed: FixedKpoolLn state (eager pieces > 8 rows, fixed-shape steps <= 8 rows); compiled: those steps through mx.compile with the
    state as inputs / outputs, as the Stepper does"""
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_sparse_mla import FixedKpoolLn, KpoolState
    be = MLXBackend()
    w = {k: mx.array(d[k]) for k in NAMES}
    st = FixedKpoolLn(cap, {"kind": "kpool", "form": "ln"}) if fixed else KpoolState({"kind": "kpool"})
    out, off, progs = {}, 0, {}

    def call(cur, qa, pos):
        be._cur_pos = pos
        a = be.kpool_indexer(cur, qa, rope_dim=0, rope_base=1e4, eps=1e-5, state=st, **_kw(d), **w)
        if hasattr(a, "to_dense_mask"):                                                          # the selection as block ids (inside a compiled step too)
            a = a.to_dense_mask()
        return a

    for i, T in enumerate(int(v) for v in d["steps"]):
        cur, qa, pos = mx.array(d["cur"][off:off + T]), mx.array(d["qa"][off:off + T]), mx.arange(off, off + T, dtype=mx.int32)
        if compiled and fixed and T <= 8 and "val" in st:
            if T not in progs:
                progs[T] = mx.compile(call, inputs=st, outputs=st)
            a = progs[T](cur, qa, pos)
        else:
            a = call(cur, qa, pos)
        if hasattr(a, "to_dense_mask"):                                                          # the selection as block ids (inside a compiled step too)
            a = a.to_dense_mask()
        if a is not None:
            mx.eval(a)
        out[f"allow_{i}"] = _causal(off, T) if a is None else np.array(a)[:, :off + T]
        off += T
    return out


def run_v1(d):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from mlx_vlm.models.glm5_next.config import TextConfig
    from mlx_vlm.models.glm5_next.language import Glm5NextIndexer
    H, dd, kp = int(d["n_head"]), int(d["head_dim"]), int(d["kpool"])
    cfg = TextConfig(hidden_size=int(d["cur"].shape[1]), q_lora_rank=int(d["qa"].shape[1]), index_n_heads=H, index_head_dim=dd, index_topk=int(d["top_k"]),
                     index_kpool=kp, index_kpool_always_select_tail=bool(d["select_tail"]))
    m = Glm5NextIndexer(cfg, 0)
    m.wq_b.weight, m.wk.weight, m.weights_proj.weight = mx.array(d["attn_q_b"]), mx.array(d["attn_k"]), mx.array(d["proj"])
    m.k_norm.weight, m.k_norm.bias = mx.array(d["k_norm"]), mx.array(d["k_norm_bias"])
    m.index_kpool_compress_ape, m.index_kpool_compress_gate = mx.array(d["ape"]), mx.array(d["gate"])
    T = int(d["cur"].shape[0])
    idx = np.array(m(mx.array(d["cur"])[None], mx.array(d["qa"])[None]))[0]                     # [T, width] token ids, -1 = none
    allow = np.zeros((T, T), bool)
    for t in range(T):
        allow[t, idx[t][idx[t] >= 0]] = True
    out, off = {}, 0
    for i, n in enumerate(int(v) for v in d["steps"]):
        out[f"allow_{i}"] = allow[off:off + n, :off + n]
        off += n
    return out


if __name__ == "__main__":
    which, src, dst = sys.argv[1:4]
    np.savez(dst, **{"torch": run_torch, "mlx": run_mlx, "v1": run_v1}[which](dict(np.load(src))))
