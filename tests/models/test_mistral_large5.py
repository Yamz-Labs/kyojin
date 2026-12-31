"""Mistral 5 hybrid (model_type mistral_large5, NemoChonk): the generic graph (graph/builders/wide_stream_hybrid.py on TorchRef) against an
independent torch port of the reference (vLLM fork mistral/Mistral5-NemoChonk-Preview @16916ca8, vllm/models/mistral/mistral_large5/nvidia:
wide_residual.py WideResidualConnection, gdp.py _expand_householder_updates + the gated delta rule, RMSNormGated(norm_before_gate=False),
moe.py sigmoid_bias_routing / clamped_relu2 / MistralLatentMoE, model.py decoder-layer order). Tiny random config, float64, no checkpoint."""
import math

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph.rec_rows import gdn_proj, gdp_rows
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.builders.wide_stream_hybrid import blocks_of  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402

PATTERN = "M-M*EMEM-*"
CFG = {"model_type": "mistral_large5", "dim": 64, "n_heads": 4, "n_kv_heads": 1, "head_dim": 16, "norm_eps": 1e-5, "vocab_size": 50, "nope": "nope",
       "hidden_dim": 48, "hybrid_layer_pattern": PATTERN, "squared_relu_tanh_clamp_scale": 2.0,
       "gdp": {"n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 8, "v_head_dim": 4, "conv_kernel_size": 4, "output_gate": "mamba2",
               "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
       "moe": {"num_experts": 8, "num_experts_per_tok": 3, "routed_scale": 3.16, "expert_hidden_dim": 16, "expert_latent_dim": 12,
               "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
       "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}}}
DT = torch.float64
REF = {"lower_bound": None, "bias_space": "score"}      # the two config options the reference below reads


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    D, V, nh, hd = 64, 50, 4, 16
    nk, nv, dk, dv, n = 4, 4, 8, 4, 3
    E, FF, LAT, HID = 8, 16, 12, 48

    def r(*s, sc=None):
        return torch.randn(*s, generator=g, dtype=DT) * (sc if sc is not None else 1.0 / math.sqrt(s[-1]))

    def norm(d):
        return 1.0 + 0.1 * torch.randn(d, generator=g, dtype=DT)

    def conn(p, write=True):
        w = {f"{p}.reader.read_logit": r(3, sc=1.0)}
        if write:
            w.update({f"{p}.writer.write_logit": r(3, sc=1.0), f"{p}.writer.discount.retention_logit": r(3, sc=1.0)})
        return w

    W = {"tok_embeddings.weight": r(V, D, sc=1.0), "norm.weight": norm(D), "output.weight": r(V, D), "wide_residual_readout.read_logit": r(3, sc=1.0)}
    for mk, i, fk, j in blocks_of(PATTERN):
        L = f"layers.{i}"
        W.update(conn(f"{L}.attention_connection"))
        W[f"{L}.attention_norm.weight"] = norm(D)
        if mk == "M":
            W.update({f"{L}.attention.wq.weight": r(nk * dk, D), f"{L}.attention.wk.weight": r(nk * n * dk, D), f"{L}.attention.wv.weight": r(nv * n * dv, D),
                      f"{L}.attention.q_conv1d.weight": r(nk * dk, 4, sc=0.5), f"{L}.attention.k_conv1d.weight": r(nk * n * dk, 4, sc=0.5),
                      f"{L}.attention.v_conv1d.weight": r(nv * n * dv, 4, sc=0.5), f"{L}.attention.w_beta.weight": r(nv * n, D),
                      f"{L}.attention.w_decay.weight": r(nv, D), f"{L}.attention.wo_gate.weight": r(nv * dv, D), f"{L}.attention.wo.weight": r(D, nv * dv),
                      f"{L}.attention.o_norm.weight": norm(nv * dv), f"{L}.attention.decay.A_log": r(nv, sc=0.5), f"{L}.attention.decay.dt_bias": r(nv, sc=0.5)})
        else:
            W.update({f"{L}.attention.wq.weight": r(nh * hd, D), f"{L}.attention.wk.weight": r(hd, D), f"{L}.attention.wv.weight": r(hd, D),
                      f"{L}.attention.wo.weight": r(D, nh * hd)})
        if fk == "-":
            F = f"layers.{j}"
            W.update(conn(f"{F}.ffn_connection"))
            W.update({f"{F}.ffn_norm.weight": norm(D), f"{F}.ffn.ffn.w1.weight": r(HID, D), f"{F}.ffn.ffn.w2.weight": r(D, HID)})
        elif fk == "E":
            W.update(conn(f"{L}.ffn_connection"))
            W[f"{L}.shortcut_moe_reader.read_logit"] = r(3, sc=1.0)
            W.update({f"{L}.ffn_norm.weight": norm(D), f"{L}.shortcut_moe_pre_norm.weight": norm(D), f"{L}.gate.weight": r(E, D),
                      f"{L}.router_biases": r(E, sc=0.05), f"{L}.routed_expert_down_proj.weight": r(LAT, D), f"{L}.routed_expert_up_proj.weight": r(D, LAT),
                      f"{L}.routed_expert_norm.weight": norm(LAT), f"{L}.shared_experts.w1.weight": r(FF, D), f"{L}.shared_experts.w2.weight": r(D, FF)})
            for e in range(E):
                W[f"{L}.experts.{e}.w1.weight"] = r(FF, LAT)
                W[f"{L}.experts.{e}.w2.weight"] = r(LAT, FF)
    return W


def _canonical(W):
    """what weights/tables/mistral_large5.json makes of the native names: q | k | v concat for the gdn, expert stacks"""
    C = dict(W)
    for mk, i, fk, j in blocks_of(PATTERN):
        L = f"layers.{i}"
        if mk == "M":
            C[f"{L}.gdn.qkv.weight"] = torch.cat([W[f"{L}.attention.w{p}.weight"] for p in "qkv"])
            C[f"{L}.gdn.conv.weight"] = torch.cat([W[f"{L}.attention.{p}_conv1d.weight"] for p in "qkv"])
        if fk == "E":
            C[f"{L}.experts.up.weight"] = torch.stack([W[f"{L}.experts.{e}.w1.weight"] for e in range(8)])
            C[f"{L}.experts.down.weight"] = torch.stack([W[f"{L}.experts.{e}.w2.weight"] for e in range(8)])
    return C


# ---------------- the reference, ported independently (no kyojin code) ----------------
def _rms(x, w, eps=1e-5):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def _read(S, logit, w):                                       # WideResidualReadout.read_normed
    return _rms(torch.matmul(torch.sigmoid(logit), S), w)


def _write(S, u, wl, rl, max_forget=0.1):                     # WideResidualConnection.write
    return S * (1 - max_forget * torch.sigmoid(-rl))[:, None] + u[:, None, :] * (2 * torch.sigmoid(wl))[:, None]


def _relu2c(x, c=2.0):
    return torch.relu(c * torch.tanh(x / c)).square()


def _gdp(x, W, L):
    T, nk, nv, dk, dv, n = x.shape[0], 4, 4, 8, 4, 3
    pre = f"{L}.attention."
    mixed = torch.cat([x @ W[pre + f"w{p}.weight"].T for p in "qkv"], -1)
    conv = torch.cat([W[pre + f"{p}_conv1d.weight"] for p in "qkv"])
    pad = torch.cat([torch.zeros(3, mixed.shape[1], dtype=DT), mixed])
    mixed = torch.nn.functional.silu(torch.stack([(pad[t:t + 4] * conv.T).sum(0) for t in range(T)]))
    q, k, v = mixed.split([nk * dk, nk * n * dk, nv * n * dv], -1)
    q, k, v = q.reshape(T, nk, dk), k.reshape(T, nk, n, dk), v.reshape(T, nv, n, dv)          # gdp.py _split_qkv
    beta = torch.sigmoid(x @ W[pre + "w_beta.weight"].T).reshape(T, nv, n)
    g = -W[pre + "decay.A_log"].exp() * torch.nn.functional.softplus(x @ W[pre + "w_decay.weight"].T + W[pre + "decay.dt_bias"])
    if REF["lower_bound"] is not None:                        # gdp_log_decay.py bounded_log_decay
        g = g.clamp_min(REF["lower_bound"])
    # _expand_householder_updates: steps = T * n, decay on step 0 of a token, q on its last step
    eq = torch.zeros(T, n, nk, dk, dtype=DT)
    eq[:, -1] = q
    eg = torch.zeros(T, n, nv, dtype=DT)
    eg[:, 0] = g
    Q, K, V = eq.flatten(0, 1), k.transpose(1, 2).flatten(0, 1), v.transpose(1, 2).flatten(0, 1)
    G, B = eg.flatten(0, 1), beta.transpose(1, 2).flatten(0, 1)
    Q = Q * torch.rsqrt(Q.square().sum(-1, keepdim=True) + 1e-6)
    K = K * torch.rsqrt(K.square().sum(-1, keepdim=True) + 1e-6)
    S = torch.zeros(nv, dk, dv, dtype=DT)
    outs = []
    for s in range(T * n):                                    # chunk_gated_delta_rule recurrence, scale dk^-0.5
        S = S * G[s].exp()[:, None, None]
        kv = torch.einsum("hk,hkv->hv", K[s], S)
        S = S + torch.einsum("hk,hv->hkv", K[s], (V[s] - kv) * B[s][:, None])
        outs.append(torch.einsum("hk,hkv->hv", Q[s] * dk ** -0.5, S))
    o = torch.stack(outs).reshape(T, n, nv, dv)[:, -1]
    z = (x @ W[pre + "wo_gate.weight"].T).reshape(T, nv, dv)
    y = _rms(o * torch.nn.functional.silu(z), W[pre + "o_norm.weight"].reshape(nv, dv))         # RMSNormGated(n_v dv, group dv), norm_before_gate=False
    return y.reshape(T, nv * dv) @ W[pre + "wo.weight"].T


def _mqa(x, W, L):
    T, nh, hd = x.shape[0], 4, 16
    q = (x @ W[f"{L}.attention.wq.weight"].T).reshape(T, nh, hd)
    k, v = x @ W[f"{L}.attention.wk.weight"].T, x @ W[f"{L}.attention.wv.weight"].T
    s = torch.einsum("thd,sd->hts", q, k) / math.sqrt(hd)
    s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    return torch.einsum("hts,sd->thd", s.softmax(-1), v).reshape(T, nh * hd) @ W[f"{L}.attention.wo.weight"].T


def _moe(sc, f_in, W, L):
    logits = sc @ W[f"{L}.gate.weight"].T
    scores = torch.sigmoid(logits)
    ids = torch.topk((logits if REF["bias_space"] == "logit" else scores) + W[f"{L}.router_biases"], k=3, dim=-1).indices
    wts = scores.gather(1, ids)
    wts = wts / wts.sum(-1, keepdim=True) * 3.16
    lat = sc @ W[f"{L}.routed_expert_down_proj.weight"].T
    out = torch.zeros_like(lat)
    for t in range(sc.shape[0]):
        for s in range(3):
            e = int(ids[t, s])
            out[t] += wts[t, s] * (_relu2c(lat[t] @ W[f"{L}.experts.{e}.w1.weight"].T) @ W[f"{L}.experts.{e}.w2.weight"].T)
    routed = _rms(out, W[f"{L}.routed_expert_norm.weight"]) @ W[f"{L}.routed_expert_up_proj.weight"].T
    shared = _relu2c(f_in @ W[f"{L}.shared_experts.w1.weight"].T) @ W[f"{L}.shared_experts.w2.weight"].T
    return routed + shared


def reference(tokens, W):
    S = W["tok_embeddings.weight"][tokens][:, None, :].repeat(1, 3, 1)
    for mk, i, fk, j in blocks_of(PATTERN):
        L = f"layers.{i}"
        x = _read(S, W[f"{L}.attention_connection.reader.read_logit"], W[f"{L}.attention_norm.weight"])
        sc = _read(S, W[f"{L}.shortcut_moe_reader.read_logit"], W[f"{L}.shortcut_moe_pre_norm.weight"]) if fk == "E" else None
        o = _gdp(x, W, L) if mk == "M" else _mqa(x, W, L)
        S = _write(S, o, W[f"{L}.attention_connection.writer.write_logit"], W[f"{L}.attention_connection.writer.discount.retention_logit"])
        if fk is None:
            continue
        F = L if fk == "E" else f"layers.{j}"
        f_in = _read(S, W[f"{F}.ffn_connection.reader.read_logit"], W[f"{F}.ffn_norm.weight"])
        u = _moe(sc, f_in, W, L) if fk == "E" else _relu2c(f_in @ W[f"{F}.ffn.ffn.w1.weight"].T) @ W[f"{F}.ffn.ffn.w2.weight"].T
        S = _write(S, u, W[f"{F}.ffn_connection.writer.write_logit"], W[f"{F}.ffn_connection.writer.discount.retention_logit"])
    return _read(S, W["wide_residual_readout.read_logit"], W["norm.weight"]) @ W["output.weight"].T


def _run(ex, toks, p0):
    return ex.run(tokens=toks, pos=torch.arange(p0, p0 + len(toks)))["logits"]


def test_blocks_of_pattern():
    pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    bl = blocks_of(pat)
    assert len(pat) == 72 and len(bl) == 40
    assert sum(1 for b in bl if b[0] == "M") == 32 and sum(1 for b in bl if b[0] == "*") == 8
    assert sum(1 for b in bl if b[2] == "E") == 28 and sum(1 for b in bl if b[2] == "-") == 4
    assert [b[1] for b in bl if b[0] == "*"] == [5, 12, 21, 30, 39, 48, 57, 64]      # = params.json dsa.sharing "full" positions


def test_graph_matches_reference_prefill_and_decode():
    W = _weights()
    g = build(dict(CFG))
    toks = torch.tensor([3, 17, 42, 8, 8, 1, 29, 33, 5, 11, 47, 0])
    ref = reference(toks, W)
    C = _canonical(W)
    ex = Executor(g, TorchRef(), C.get, new_state=lambda s, spec: {})
    full = _run(ex, toks, 0)
    assert full.shape == ref.shape
    err = (full.to(DT) - ref).abs().max().item()
    assert err < 1e-4, err                                    # the fp32 recurrent state / fp32 rows of TorchRef vs the float64 reference
    ex2 = Executor(g, TorchRef(), C.get, new_state=lambda s, spec: {})      # chunked prefill + decode: the recurrent / kv states carry over
    parts = [_run(ex2, toks[:5], 0)] + [_run(ex2, toks[t:t + 1], t) for t in range(5, len(toks))]
    assert (torch.cat(parts).to(DT) - ref).abs().max().item() < 1e-4
    for n in g.nodes:                                         # negative control: the Qwen3.5 norm order (norm, then gate) is far off
        if n.block == "gdn":
            n.params["gate_first"] = False
    bad = _run(Executor(g, TorchRef(), C.get, new_state=lambda s, spec: {}), toks, 0)
    assert (bad.to(DT) - ref).abs().max().item() > 1e3 * max(err, 1e-7)


def test_bounded_decay_and_logit_space_bias_match_reference(monkeypatch):
    W = _weights()
    for k in [k for k in W if k.endswith("router_biases")]:
        W[k] = W[k] * 20                                      # large enough for the two bias spaces to pick different experts
    toks = torch.tensor([3, 17, 42, 8, 8, 1, 29, 33, 5, 11, 47, 0])
    cfg = dict(CFG, gdp=dict(CFG["gdp"], decay={"activation": "softplus", "lower_bound": -0.4}), moe=dict(CFG["moe"], router_bias_space="logit"))
    plain = reference(toks, W)
    refs = []
    for lb, space in ((-0.4, "score"), (None, "logit"), (-0.4, "logit")):
        monkeypatch.setitem(REF, "lower_bound", lb), monkeypatch.setitem(REF, "bias_space", space)
        refs.append(reference(toks, W))
        assert (refs[-1] - plain).abs().max().item() > 1e-2   # each option changes the answer on its own
    ex = Executor(build(cfg), TorchRef(), _canonical(W).get, new_state=lambda s, spec: {})
    out = torch.cat([_run(ex, toks[:5], 0)] + [_run(ex, toks[t:t + 1], t) for t in range(5, len(toks))])
    assert (out.to(DT) - refs[-1]).abs().max().item() < 1e-4


def test_gdp_single_householder_is_plain_gdn():
    """n_hh = 1 + gate_first False on the DeltaProduct path = the existing gdn path (same recurrence, same norm order)"""
    torch.manual_seed(1)
    be = TorchRef()
    T, D, nk, nv, dk, dv = 7, 32, 2, 4, 8, 8
    C = 2 * nk * dk + nv * dv
    w = dict(qkv=torch.randn(C, D, dtype=DT) / 6, z=torch.randn(nv * dv, D, dtype=DT) / 6, a=torch.randn(nv, D, dtype=DT) / 6, b=torch.randn(nv, D, dtype=DT) / 6,
             conv=torch.randn(C, 1, 4, dtype=DT) / 2, A_log=torch.randn(nv, dtype=DT) / 2, dt_bias=torch.randn(nv, dtype=DT) / 2, norm=torch.rand(dv, dtype=DT) + .5,
             o=torch.randn(D, nv * dv, dtype=DT) / 6)
    x = torch.randn(T, D, dtype=DT)
    kw = dict(n_k=nk, n_v=nv, dk=dk, dv=dv, conv_k=4, eps=1e-6, **w)
    a = be.gdn(x, state={}, **kw)
    mixed, zz, g, beta = gdn_proj(be, x, nv, w["qkv"], w["z"], w["a"], w["b"], w["A_log"], w["dt_bias"])
    b = be.linear(gdp_rows(be, mixed, zz, g, beta, {}, n_k=nk, n_v=nv, dk=dk, dv=dv, conv_k=4, eps=1e-6, conv=w["conv"], norm=w["norm"], gate_act="silu",
                              n_hh=1, gate_first=False, dtype=DT), weight=w["o"])
    assert torch.allclose(a, b, atol=1e-12)


# ---------------- DeepSeek sparse attention (lightning indexer), T > top_k ----------------
DSA = {"topk": 4, "n_heads": 2, "head_dim": 8, "rope_head_dim": 0, "norm_eps": 1e-6, "sharing": "off,off,off,full,off,off,off,off,off,shared"}


def _dsa_weights(W, seed=6):                                     # seed 6: 4th-5th score margin >= 0.04 on every row (no relu-0 ties)
    g = torch.Generator().manual_seed(seed)
    D, H, d = 64, DSA["n_heads"], DSA["head_dim"]
    X = "layers.3.attention.indexer"
    W.update({f"{X}.q_input_norm.weight": 1 + 0.1 * torch.randn(D, generator=g, dtype=DT), f"{X}.q_input_norm.bias": 0.1 * torch.randn(D, generator=g, dtype=DT),
              f"{X}.wq_b.weight": torch.randn(H * d, D, generator=g, dtype=DT) / 8, f"{X}.wk.weight": torch.randn(d, D, generator=g, dtype=DT) / 8,
              f"{X}.k_norm.weight": 1 + 0.1 * torch.randn(d, generator=g, dtype=DT), f"{X}.k_norm.bias": 0.1 * torch.randn(d, generator=g, dtype=DT),
              f"{X}.weights_proj.weight": torch.randn(H, D, generator=g, dtype=DT) / 8})
    return W


def _indexer_allow(x, W, X):                                     # MistralLarge5Indexer (bf16 path) + DeepGEMM mqa logits + top-k, float64
    T, H, d = x.shape[0], DSA["n_heads"], DSA["head_dim"]
    ln = torch.nn.functional.layer_norm
    q = (ln(x, (x.shape[1],), W[f"{X}.q_input_norm.weight"], W[f"{X}.q_input_norm.bias"], 1e-6) @ W[f"{X}.wq_b.weight"].T).reshape(T, H, d)
    k = ln(x @ W[f"{X}.wk.weight"].T, (d,), W[f"{X}.k_norm.weight"], W[f"{X}.k_norm.bias"], 1e-6)
    w = (x @ W[f"{X}.weights_proj.weight"].T) * d ** -0.5 * H ** -0.5
    sc = (torch.relu(torch.einsum("thd,sd->ths", q, k)) * w[..., None]).sum(1)
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    sc = sc.masked_fill(~causal, float("-inf"))
    allow = torch.zeros(T, T, dtype=torch.bool).scatter_(1, torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :DSA["topk"]], True)
    return allow & causal


def _sparse_reference(tokens, W):
    S = W["tok_embeddings.weight"][tokens][:, None, :].repeat(1, 3, 1)
    allow = None
    T = len(tokens)
    for mk, i, fk, j in blocks_of(PATTERN):
        L = f"layers.{i}"
        x = _read(S, W[f"{L}.attention_connection.reader.read_logit"], W[f"{L}.attention_norm.weight"])
        sc = _read(S, W[f"{L}.shortcut_moe_reader.read_logit"], W[f"{L}.shortcut_moe_pre_norm.weight"]) if fk == "E" else None
        if mk == "M":
            o = _gdp(x, W, L)
        else:
            if i == 3:
                allow = _indexer_allow(x, W, f"{L}.attention.indexer")
            q = (x @ W[f"{L}.attention.wq.weight"].T).reshape(T, 4, 16)
            k, v = x @ W[f"{L}.attention.wk.weight"].T, x @ W[f"{L}.attention.wv.weight"].T
            s = torch.einsum("thd,sd->hts", q, k) / 4.0
            s = s.masked_fill(~allow[None], float("-inf"))                    # sparse MQA: only the selected keys
            o = torch.einsum("hts,sd->thd", s.softmax(-1), v).reshape(T, 64) @ W[f"{L}.attention.wo.weight"].T
        S = _write(S, o, W[f"{L}.attention_connection.writer.write_logit"], W[f"{L}.attention_connection.writer.discount.retention_logit"])
        if fk is None:
            continue
        F = L if fk == "E" else f"layers.{j}"
        f_in = _read(S, W[f"{F}.ffn_connection.reader.read_logit"], W[f"{F}.ffn_norm.weight"])
        u = _moe(sc, f_in, W, L) if fk == "E" else _relu2c(f_in @ W[f"{F}.ffn.ffn.w1.weight"].T) @ W[f"{F}.ffn.ffn.w2.weight"].T
        S = _write(S, u, W[f"{F}.ffn_connection.writer.write_logit"], W[f"{F}.ffn_connection.writer.discount.retention_logit"])
    return _read(S, W["wide_residual_readout.read_logit"], W["norm.weight"]) @ W["output.weight"].T


def test_dsa_indexer_matches_reference():
    """T 12 > top_k 4: layer 3 runs its own indexer, layer 9 shares its selection; prefill and chunked decode == the float64 sparse reference,
    and the dense graph (no dsa) is far off past top_k (the selection is live)"""
    W = _dsa_weights(_weights())
    g = build(dict(CFG, dsa=DSA))
    assert sum(1 for n in g.nodes if n.block == "token_indexer") == 1
    toks = torch.tensor([3, 17, 42, 8, 8, 1, 29, 33, 5, 11, 47, 0])
    ref = _sparse_reference(toks, W)
    C = _canonical(W)
    full = _run(Executor(g, TorchRef(), C.get, new_state=lambda s, spec: {}), toks, 0)
    err = (full.to(DT) - ref).abs().max().item()
    assert err < 1e-4, err
    ex2 = Executor(g, TorchRef(), C.get, new_state=lambda s, spec: {})
    parts = [_run(ex2, toks[:6], 0)] + [_run(ex2, toks[t:t + 1], t) for t in range(6, len(toks))]
    assert (torch.cat(parts).to(DT) - ref).abs().max().item() < 1e-4
    assert (full[:4].to(DT) - reference(toks, W)[:4]).abs().max().item() < 1e-4                # rows with <= top_k keys = dense attention
    assert (full.to(DT) - reference(toks, W)).abs().max().item() > 1e-2


# ---------------- MTP layer (fork mtp.py), through the generic MTP layer head ----------------
MTP = {"n_layers": 1, "depth": 3, "is_moe": True, "shortcut_moe": True, "nope": "nope", "norm_strategy": "megatron", "dspark": None,
       "ragged_attention": None, "dsa": {"topk": 4, "n_heads": 2, "head_dim": 8, "rope_head_dim": 0, "norm_eps": 1e-6, "sharing": None}}


def _mtp_weights(seed=11):
    g = torch.Generator().manual_seed(seed)
    D, nh, hd, E, FF, LAT, H, d = 64, 4, 16, 8, 16, 12, 2, 8
    r = lambda *s: torch.randn(*s, generator=g, dtype=DT) / math.sqrt(s[-1])
    nrm = lambda n: 1 + 0.1 * torch.randn(n, generator=g, dtype=DT)
    P, X = "mtp_layers.0", "mtp_layers.0.attention.indexer"
    W = {"mtp_linear.weight": r(D, 2 * D), "mtp_norm_e.weight": nrm(D), "mtp_norm_h.weight": nrm(D), "mtp_norm.weight": nrm(D),
         f"{P}.attention_norm.weight": nrm(D), f"{P}.ffn_norm.weight": nrm(D), f"{P}.shortcut_moe_pre_norm.weight": nrm(D),
         f"{P}.attention.wq.weight": r(nh * hd, D), f"{P}.attention.wk.weight": r(hd, D), f"{P}.attention.wv.weight": r(hd, D), f"{P}.attention.wo.weight": r(D, nh * hd),
         f"{X}.q_input_norm.weight": nrm(D), f"{X}.q_input_norm.bias": 0.1 * r(D), f"{X}.wq_b.weight": r(H * d, D), f"{X}.wk.weight": r(d, D),
         f"{X}.k_norm.weight": nrm(d), f"{X}.k_norm.bias": 0.1 * r(d), f"{X}.weights_proj.weight": r(H, D),
         f"{P}.gate.weight": r(E, D), f"{P}.router_biases": 0.05 * r(E), f"{P}.routed_expert_down_proj.weight": r(LAT, D),
         f"{P}.routed_expert_up_proj.weight": r(D, LAT), f"{P}.routed_expert_norm.weight": nrm(LAT), f"{P}.shared_experts.w1.weight": r(FF, D),
         f"{P}.shared_experts.w2.weight": r(D, FF)}
    for e in range(E):
        W[f"{P}.experts.{e}.w1.weight"], W[f"{P}.experts.{e}.w2.weight"] = r(FF, LAT), r(LAT, FF)
    W[f"{P}.experts.up.weight"] = torch.stack([W[f"{P}.experts.{e}.w1.weight"] for e in range(E)])
    W[f"{P}.experts.down.weight"] = torch.stack([W[f"{P}.experts.{e}.w2.weight"] for e in range(E)])
    return W


def _mtp_reference(toks, h, W):                                   # MistralLarge5MTPModel.forward, float64
    P, T = "mtp_layers.0", len(toks)
    x = torch.cat([_rms(W["tok_embeddings.weight"][toks], W["mtp_norm_e.weight"]), _rms(h, W["mtp_norm_h.weight"])], -1) @ W["mtp_linear.weight"].T
    xn = _rms(x, W[f"{P}.attention_norm.weight"])
    allow = _indexer_allow(xn, W, f"{P}.attention.indexer")
    q = (xn @ W[f"{P}.attention.wq.weight"].T).reshape(T, 4, 16)
    k, v = xn @ W[f"{P}.attention.wk.weight"].T, xn @ W[f"{P}.attention.wv.weight"].T
    s = (torch.einsum("thd,sd->hts", q, k) / 4.0).masked_fill(~allow[None], float("-inf"))
    r = x + torch.einsum("hts,sd->thd", s.softmax(-1), v).reshape(T, 64) @ W[f"{P}.attention.wo.weight"].T
    f_in, sc = _rms(r, W[f"{P}.ffn_norm.weight"]), W.get(f"{P}.shortcut_moe_pre_norm.weight")
    u = _moe(f_in if sc is None else _rms(x, sc), f_in, W, P)     # no shortcut: the routed experts read the ffn input
    return _rms(r + u, W["mtp_norm.weight"])


@pytest.mark.parametrize("shortcut", [True, False])
def test_mtp_layer_matches_reference(shortcut):
    from kyojin_core.spec.heads.mtp_head import mtp_graph
    from kyojin_core.spec.heads.mtp_gqa import auto_drafter
    W = _canonical(_weights())
    W.update(_mtp_weights())
    if not shortcut:
        del W["mtp_layers.0.shortcut_moe_pre_norm.weight"]
    cfg = dict(CFG, mtp=MTP if shortcut else {k: v for k, v in MTP.items() if k != "shortcut_moe"})
    g = build(cfg)
    assert "hidden" in {o for n in g.nodes for o in n.outs}
    assert mtp_graph(cfg, W.get) and not mtp_graph(cfg, {k: v for k, v in W.items() if k != "mtp_norm.weight"}.get)
    ex = Executor(g, TorchRef(), W.get, new_state=lambda s, spec: {})
    d = auto_drafter(ex, depth=3)
    assert d.name == "mtp" and d.depth == 3 and d.TOKEN_SHIFT == 1 and "hidden" in ex.g.outputs
    toks = torch.tensor([3, 17, 42, 8, 8, 1, 29, 33, 5, 11])
    h = torch.randn(len(toks), 64, generator=torch.Generator().manual_seed(2), dtype=DT)
    y = d.head.rows(d.ex, toks, h, 0)
    ref = _mtp_reference(toks, h, W)
    assert (y.to(DT) - ref).abs().max().item() < 1e-4


def test_mtp_lanes_draft_what_each_lane_drafts_alone():
    """N drafters over one shared head: batch_propose = each one's own propose_conf, tokens and confidences, over two rounds of uneven queues"""
    from kyojin_core.spec.heads.mtp_head import mtp_layer_head
    from kyojin_core.spec.heads.paired_mtp import ConfMtpDrafter
    W = _canonical(_weights())
    W.update(_mtp_weights())
    head = mtp_layer_head("torch", dict(CFG, mtp=MTP), TorchRef(), W.get, lambda s, spec: {})
    gen = torch.Generator().manual_seed(4)
    prompts = [torch.randint(0, 50, (n,), generator=gen).tolist() for n in (5, 9, 7)]
    taps = [torch.randn(len(p) + 3, 64, generator=gen) for p in prompts]

    def arms():
        out = []
        for p, h in zip(prompts, taps):
            d = ConfMtpDrafter(head)
            d.reset(p)
            d.feed(h[:len(p)], 0)
            d.push([p[0]])
            out.append(d)
        return out
    solo, batch = arms(), arms()
    for r in range(2):
        want = [d.propose_conf(3) for d in solo]
        toks, ps = ConfMtpDrafter.batch_propose(batch, 3)
        assert toks == [w[0] for w in want] and all(len(t) == 3 for t in toks)
        assert all(abs(a - b) < 1e-5 for p, w in zip(ps, want) for a, b in zip(p, w[1]))
        for arm in (solo, batch):
            for i, (d, p, h) in enumerate(zip(arm, prompts, taps)):
                n = 1 + i % 2
                d.feed(h[len(p):len(p) + n])
                d.push([(3 + r + j) % 50 for j in range(n)])


def test_dsa_ties_select_the_same_keys_in_prefill_decode_and_rewind():
    """seed 5 has relu-0 score ties at the top-k boundary: the selection breaks them toward the earliest keys, so one prefill, a chunked
    decode and a decode after a spec-style rewind of the indexer keys select the same keys (logits equal to rounding, a flip moves them O(0.1))"""
    from kyojin_core.spec.state_iface import rewind_states, snapshot_states
    W = _dsa_weights(_weights(), seed=5)
    g = build(dict(CFG, dsa=DSA))
    C = _canonical(W)
    toks = torch.tensor([3, 17, 42, 8, 8, 1, 29, 33, 5, 11, 47, 0])
    full = _run(Executor(g, TorchRef(), C.get, new_state=lambda s, spec: {}), toks, 0)
    ex = Executor(g, TorchRef(), C.get, new_state=lambda s, spec: {})
    parts = [_run(ex, toks[:5], 0)]
    for t in range(5, len(toks)):
        snap = snapshot_states({k: v for k, v in ex.state.items() if k.startswith("idx")})
        _run(ex, torch.tensor([7, 9, 2]), t)                               # a rejected 3-row draft: the indexer keys rewind in place
        idx = {k: v for k, v in ex.state.items() if k.startswith("idx")}
        assert rewind_states(idx, snap, 0) and idx["idx3"]["ik"].shape[0] == t
        for k, v in ex.state.items():                                     # the other slots of this test: replay from the clean prefix
            if not k.startswith("idx"):
                v.clear()
        ex2 = Executor(g, TorchRef(), C.get, new_state=lambda s, spec: {})
        _run(ex2, toks[:t], 0)
        for k, v in ex2.state.items():
            if not k.startswith("idx"):
                ex.state[k] = v
        parts.append(_run(ex, toks[t:t + 1], t))
    assert (torch.cat(parts) - full).abs().max().item() < 1e-5
