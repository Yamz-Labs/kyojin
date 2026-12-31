import torch
from .. import load_ext as _load_ext

# The vendored fla chunk kernels (ext/fla) query the devices and Triton at import, so
# they are imported on first use rather than with the library


def _host_slots(params, bsz):
    """the state slot of each sequence as host ints: params["recurrent_slots"] read back once per params dict, else 0..bsz-1"""
    slots = params.get("recurrent_slots")
    if slots is None:
        return range(bsz)
    host = params.get("recurrent_slots_host")
    if host is None:
        host = params["recurrent_slots_host"] = slots.tolist()
    return host


def gated_delta_rule_fn(
    mixed_qkv: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    recurrent_state: torch.Tensor,
    recurrent_slots: torch.Tensor,
    history: bool,
    save_state: bool,
    num_k_heads: int,
    num_v_heads: int,
    k_dim: int,
    v_dim: int,
    k_head_dim: int,
    v_head_dim: int,
    params: dict = None,
    channelwise_g: bool = False,
    g_cumsum: bool = False,
    recurrent_base: torch.Tensor = None,
):
    """mixed_qkv [B, T, q | k | v] -> o [B, T, HV, V]. g [B, T, HV] (GDN) or, channelwise_g, [B, T, HV, K] (KDA: per-key-channel decay).
    Long rows without history: the fla chunk kernels, one sequence at a time; else the CUDA / HIP recurrent kernel.
    g_cumsum: g already holds fla's chunk-local cumsum (EXL3_KDA_G_FUSED), KDA chunk path only."""
    if params is None:
        params = {}
    bsz, seqlen, _ = mixed_qkv.shape
    assert channelwise_g or not g_cumsum, "g_cumsum is only valid on the KDA chunk path"

    if seqlen >= num_v_heads and not history:
        from ..fla import chunk_layer_rows

        ckpt = params.get("kda_ckpt") if bsz == 1 else None
        out = [chunk_layer_rows(mixed_qkv[i:i + 1], g[i:i + 1], beta[i:i + 1], None if recurrent_state is None else recurrent_state[s, 0], n_k = num_k_heads,
                                dk = k_head_dim, dv = v_head_dim, save = save_state, ckpt = ckpt, g_cumsum = g_cumsum)
               for i, s in enumerate(_host_slots(params, bsz))]
        o = out[0] if len(out) == 1 else torch.cat(out, dim = 0)
        return o.to(torch.bfloat16) if channelwise_g else o

    out = torch.empty((bsz, seqlen, num_v_heads, v_head_dim), dtype = torch.bfloat16, device = mixed_qkv.device)
    if recurrent_state is None:
        recurrent_state = torch.zeros((bsz, 1, num_v_heads, k_head_dim, v_head_dim), dtype = torch.float, device = mixed_qkv.device)
    _load_ext().cuda_recurrent_gated_delta_rule(
        mixed_qkv.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        recurrent_state,
        out,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
        recurrent_slots,
        history,
        recurrent_base,
    )
    return out


def delta_rule_sessions(rows, beta, g, state, cuts, n_k, dk, dv):
    """prompt slices of N sessions through the chunk kernels in ONE chain: rows [N, T, q | k | v], beta / g [N, T, HV], T the longest slice; the rows past
    the end of a shorter one have beta = g = 0, which leaves its state as it is. state [N, HV, K, V] fp32 -> (o [N, T, HV, V], the state after the last
    row, {row: the states after it} for the rows of `cuts`, chunk borders where a prefix mark is taken)."""
    from ..fla import CHUNK, chunk_delta_rule
    N, T, C = rows.shape
    ends = sorted({int(r) for r in cuts if r < T}) + [T]
    assert all(r % CHUNK == 0 for r in ends[:-1])
    outs, held, lo = [], {}, 0
    for e in ends:
        part = rows[:, lo:e].contiguous()
        q, k, v = (t.view(N, e - lo, -1, d) for t, d in zip(torch.split(part, [n_k * dk, n_k * dk, C - 2 * n_k * dk], dim = -1), (dk, dk, dv)))
        o, state = chunk_delta_rule(q, k, v, g[:, lo:e], beta[:, lo:e], initial_state = state, output_final_state = True)
        outs.append(o)
        held[e] = state
        lo = e
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim = 1), state, held
