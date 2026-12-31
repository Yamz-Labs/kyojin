"""Eager torch references of catalog blocks (parity oracle for every device kernel). fp32 maths, no kernel tricks."""
import torch


def attention_relbias_window(q, k, v, tab, sinks, pos0, kstart, swa, window, extent):
    """Catalog block attention.gqa.relbias.window (prefill / verify layout).
    q [T, nh, hd]; k, v [nkv, N, hd] (key j has position kstart + j); tab [T, nh, extent] or None (bias added for 0 <= dist < extent, dist = qpos - kpos);
    sinks [T, nh] logit of one extra zero-value key; swa -> only dist < window. Returns [T, nh, hd] fp32."""
    T, nh, hd = q.shape
    nkv, N, _ = k.shape
    g = nh // nkv
    qf, kf, vf = q.float(), k.float().repeat_interleave(g, 0), v.float().repeat_interleave(g, 0)   # kf [nh, N, hd]
    s = torch.einsum("thd,hnd->thn", qf, kf) * hd ** -0.5
    qpos = (pos0 + torch.arange(T, device=q.device))[:, None]
    kpos = (kstart + torch.arange(N, device=q.device))[None, :]
    dist = qpos - kpos                                                      # [T, N]
    ok = dist >= 0
    if swa:
        ok = ok & (dist < window)
    if tab is not None and extent > 0:
        inb = ok & (dist < extent)
        idx = dist.clamp(0, extent - 1)                                     # [T, N]
        b = torch.gather(tab.float(), 2, idx[:, None, :].expand(T, nh, N))  # [T, nh, N]
        s = s + torch.where(inb[:, None, :], b, torch.zeros_like(b))
    s = s.masked_fill(~ok[:, None, :], float("-inf"))
    sk = sinks.float()[:, :, None]
    m = torch.maximum(s.amax(-1, keepdim=True), sk)
    p = torch.exp(s - m)
    den = p.sum(-1, keepdim=True) + torch.exp(sk - m)
    return torch.einsum("thn,hnd->thd", p / den, vf)


def situ(g, u):
    """Inkling expert activation: 4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)."""
    return 4 * torch.tanh(g / 4) * torch.sigmoid(g) * 25 * torch.tanh(u / 25)


def moe_sigmoid_topk(x, router_w, sel_bias, gate_up, down, s_gu, s_dn, top_k=8, scale=8.0, act=situ):
    """Catalog block moe.sigmoid_topk (dense fp32 weights): x [T, D]; router_w [E, D]; gate_up [E, 2F, D] = [gate; up]; down [E, D, F]; s_* per-expert [E].
    sigmoid router, selection by (score + bias), weights = scores of the selected renormalised (eps 1e-20) * scale."""
    sc = torch.sigmoid(x.float() @ router_w.float().T)
    sel = torch.sort(sc + sel_bias.float(), dim=-1, descending=True, stable=True).indices[..., :top_k]          # ties: the lowest expert
    w = torch.gather(sc, 1, sel)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * scale
    out = torch.zeros_like(x, dtype=torch.float32)
    F = down.shape[2]
    for e in sel.unique().tolist():
        rows, slot = (sel == e).nonzero(as_tuple=True)
        h = x[rows].float() @ gate_up[e].float().T * s_gu[e]
        a = act(h[:, :F], h[:, F:])
        y = (a @ down[e].float().T) * s_dn[e]
        out.index_add_(0, rows, y * w[rows, slot][:, None])
    return out, sel, w
