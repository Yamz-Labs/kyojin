"""capture_plan.py == the two original plan_graph bodies (copied verbatim below as references), on synthetic graphs."""
import itertools
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("torch")

from kyojin_core.graph import capture_plan as cp
from kyojin_core.graph.device_policy import CUDA_PLAN, ROCM_PLAN
from kyojin_core.backends import torch_rocm

ROCM = ROCM_PLAN.capture
CUDA = CUDA_PLAN.capture


class G:
    def __init__(self, nodes):
        self.nodes = nodes

    def required_blocks(self):
        return {n.block for n in self.nodes}


def node(block, state=True, weights=(), **params):
    return NS(block=block, state=state, weights={k: k for k in weights}, params=params)


class _Ctx:
    prefill_chunk = None
    PLAN = ROCM_PLAN


# ---- reference: the ORIGINAL TorchRocmBackend.plan_graph (without the _mark_head_major tail) and CudaBackend.plan_graph (up to the add/norm plan)
class RefRocm:
    def plan_graph(self, graph):
        # Explicit allowlist of capture-safe stateful blocks on TorchRocmBackend (prevents silent
        # capture corruption on host-syncing / reallocating blocks such as attn_swa_pool,
        # engram, qsa_indexer, ple_ngram, attn_mla_dsa, or windowed/sinks TorchRef.attn_gqa).
        unsafe_stateless = {"engram_qk", "engram_lookup", "kpool_index", "vision_encode"}
        req = graph.required_blocks()
        if "attn_gqa_bias_sink" in req and getattr(self, "prefill_chunk", None) is None:
            self.prefill_chunk = 2048
        if req & unsafe_stateless:
            self._graph_ok = False
            self._graph_why = "block " + ",".join(sorted(req & unsafe_stateless))
            return False
        ok = True
        multi_ok = True
        why = None
        uses_kpool = False
        uses_qsa = False
        uses_kda = False
        for n in getattr(graph, "nodes", ()):
            if not n.state:
                continue
            why = n.block                                    # the last stateful node looked at: the blocker when the loop breaks with ok False
            if n.block == "attn_gqa_bias_sink":
                if n.params.get("head_dim") not in (64, 128):
                    ok = False
                    break
            elif n.block == "short_conv":
                if n.params.get("k") != 4 or int(n.params.get("channels", 0)) % 128 != 0:
                    ok = False
                    break
            elif n.block == "attn_gqa":
                if "sinks" in n.weights or n.params.get("head_dim") not in (16, 32, 64, 128, 256, 512):
                    ok = False
                    break
            elif n.block in ("kda", "gdn"):
                uses_kda = True
                dk = int(n.params.get("dk", 0))
                dv = int(n.params.get("dv", 0))
                if int(n.params.get("conv_k", 0)) != 4 or dk <= 0 or (dk & (dk - 1)) != 0 or dk > 256 or dv <= 0 or dv > 256:
                    ok = False
                    break
            elif n.block == "kpool_indexer":
                uses_kpool = True
                kp = int(n.params.get("kpool", 0))
                hd = int(n.params.get("head_dim", 0))
                rd = int(n.params.get("rope_dim", 0))
                if kp <= 0 or (kp & (kp - 1)) != 0 or kp > 16 or hd <= 0 or (hd & (hd - 1)) != 0 or hd > 256:
                    ok = False
                    break
                if "value" in n.weights and (rd <= 0 or rd > hd or ((rd // 2) & ((rd // 2) - 1)) != 0):
                    ok = False
                    break
            elif n.block == "qsa_indexer":
                uses_kpool = True
                uses_qsa = True
                r = int(n.params.get("compress_ratio", 0))
                hd = int(n.params.get("head_dim", 0))
                rd = int(n.params.get("rope_dim", 0))
                if (r <= 0 or (r & (r - 1)) != 0 or r > 16 or hd <= 0 or (hd & (hd - 1)) != 0 or hd > 256
                        or rd <= 0 or rd > hd or ((rd // 2) & ((rd // 2) - 1)) != 0):
                    ok = False
                    break
            elif n.block == "token_indexer":
                # DSA indexer: capture-safe on the static keys (tokidx_static, KYOJIN_HIP_GRAPH_IDX), decode and verify rows
                from kyojin_core.backends import tokidx_static as _ts
                if not _ts.enabled():
                    ok = False
                    break
            elif n.block == "ple_ngram":
                pass
            elif n.block == "engram":
                pass
            elif n.block == "attn_swa_pool":
                nh = int(n.params.get("n_head", 0))
                hd = int(n.params.get("head_dim", 0))
                rd = int(n.params.get("rope_dim", 0))
                win = int(n.params.get("window", 0) or 0)
                rat = int(n.params.get("ratio", 0) or 0)
                if not (rat == 0 or rat >= 16):
                    multi_ok = False
                if (nh <= 0 or nh % 16 != 0 or hd not in (64, 128, 256, 512) or win <= 0
                        or (rat != 0 and (rat > 256 or (rat & (rat - 1)) != 0))
                        or rd < 2 or rd >= hd or ((rd // 2) & ((rd // 2) - 1)) != 0):
                    ok = False
                    break
            elif n.block == "attn_mla":
                rp = int(n.params.get("rope_dim", 0))
                rm = n.params.get("rope_mode")
                win = int(n.params.get("window", 0) or 0)
                is_masked = bool(n.params.get("masked", False))
                full_unmasked = (not is_masked and win <= 0)
                if (int(n.params.get("n_head", 0)) % 16 != 0
                        or int(n.params.get("kv_lora", 0)) % 128 != 0
                        or (is_masked and win > 0)
                        or rp not in (0, 16, 32, 64, 128) or (rp > 0 and rm not in (None, "norm"))):
                    ok = False
                    break
            else:
                ok = False
                break
        self._graph_ok = ok
        self._graph_multi_ok = ok and multi_ok
        self._graph_why = None if ok else "node " + str(why)     # why whole-step hipGraph capture is refused (tools/hipgraph_gaps.py, /health diagnostics)
        self._hip_uses_kpool = uses_kpool
        self._hip_uses_qsa = uses_qsa
        self._hip_uses_kda = uses_kda
        return True                 # node-aware: the executor exposes the node being run as self._cur (read by attn_kernels._hm_node)



class RefCuda:
    def plan_graph(self, graph, tok=False):
        unsafe_stateless = {"engram", "engram_qk", "engram_lookup", "kpool_indexer", "kpool_index", "vision_encode"}
        if graph.required_blocks() & unsafe_stateless:
            self._graph_ok = False
            return False
        ok = True
        for n in getattr(graph, "nodes", ()):
            if n.block == "moe_experts":
                kq_swiglu = (str(n.params.get("act", "")).split("@")[0] in ("swiglu", "silu") and not float(n.params.get("beta", 0.0) or 0.0)
                             and all(k in n.weights for k in ("gate", "up", "down")))     # separate-stack SwiGLU (K-quant moe_experts_kq); plan_weights vets the stored formats
                if not kq_swiglu and (n.params.get("act") != "situ" or float(n.params.get("beta", 0.0) or 0.0) <= 0.0):
                    ok = False
                    break
            if not n.state:
                continue
            if n.block == "attn_gqa_bias_sink":
                if n.params.get("head_dim") != 128:
                    ok = False
                    break
            elif n.block == "short_conv":
                ch = int(n.params.get("channels", 0))
                if n.params.get("k") != 4 or ch <= 0 or ch % 128 != 0:
                    ok = False
                    break
            elif n.block == "token_indexer":               # static keys only (tokidx_static)
                if not tok:
                    ok = False
                    break
            elif n.block in ("kda", "gdn"):                # the same capture-safe state blocks the ROCm plan allows (TorchRef bodies, device positions)
                dk, dv = int(n.params.get("dk", 0)), int(n.params.get("dv", 0))
                if int(n.params.get("conv_k", 0)) != 4 or dk <= 0 or (dk & (dk - 1)) != 0 or dk > 256 or dv <= 0 or dv > 256:
                    ok = False
                    break
            elif n.block == "qsa_indexer":
                r, hd, rd = int(n.params.get("compress_ratio", 0)), int(n.params.get("head_dim", 0)), int(n.params.get("rope_dim", 0))
                if (r <= 0 or (r & (r - 1)) != 0 or r > 16 or hd <= 0 or (hd & (hd - 1)) != 0 or hd > 256
                        or rd <= 0 or rd > hd or ((rd // 2) & ((rd // 2) - 1)) != 0):
                    ok = False
                    break
            elif n.block == "ple_ngram":                   # rows are fed on the host before the replay (graph_decode _ple_nodes)
                pass
            elif n.block == "attn_gqa":
                if "sinks" in n.weights or n.params.get("head_dim") not in (16, 32, 64, 128, 256, 512):
                    ok = False
                    break
            else:
                ok = False
                break
        self._graph_ok = ok
        return None


# ---- synthetic graphs: every block, each limit just inside / just outside
def _cases():
    n = node
    c = {}
    c["empty"] = []
    c["stateless_only"] = [n("linear", state=False), n("rmsnorm", state=False)]
    for b in ("engram", "engram_qk", "engram_lookup", "kpool_indexer", "kpool_index", "vision_encode"):
        c["unsafe_" + b] = [n("linear", state=False), n(b, state=False)]
        c["unsafe_stateful_" + b] = [n(b)]
    c["unsafe_two"] = [n("engram_qk", state=False), n("vision_encode", state=False), n("kpool_index", state=False)]
    c["bias_sink_set"] = [n("attn_gqa_bias_sink", head_dim=128), n("attn_gqa_bias_sink", head_dim=64)]
    for hd in (32, 63, 64, 65, 127, 128, 129, 256):
        c[f"bias_sink_hd{hd}"] = [n("attn_gqa_bias_sink", head_dim=hd)]
    c["bias_sink_nohd"] = [n("attn_gqa_bias_sink")]
    for k, ch in ((4, 128), (4, 256), (4, 0), (4, 127), (4, 129), (3, 128), (5, 128), (None, 128)):
        c[f"short_conv_{k}_{ch}"] = [n("short_conv", **({"k": k} if k is not None else {}), channels=ch)]
    c["short_conv_nochannels"] = [n("short_conv", k=4)]
    for hd in (64, 128, 256, 32, 512):
        for win in (0, 128):
            for sinks in (False, True):
                c[f"gqa_{hd}_{win}_{sinks}"] = [n("attn_gqa", weights=("sinks",) if sinks else (), head_dim=hd, window=win)]
    for conv_k, dk, dv in ((4, 128, 128), (4, 256, 256), (4, 512, 128), (4, 100, 128), (4, 0, 128), (4, 128, 0), (4, 128, 257),
                           (3, 128, 128), (4, 1, 1), (4, 64, 256)):
        for b in ("kda", "gdn"):
            c[f"{b}_{conv_k}_{dk}_{dv}"] = [n(b, conv_k=conv_k, dk=dk, dv=dv)]
    for kp, hd, rd, val in ((16, 128, 64, False), (16, 128, 64, True), (32, 128, 64, True), (0, 128, 64, False), (12, 128, 64, False),
                            (16, 512, 64, False), (16, 128, 0, True), (16, 128, 0, False), (16, 128, 129, True), (16, 128, 48, True),
                            (16, 128, 128, True), (1, 1, 0, False)):
        c[f"kpool_{kp}_{hd}_{rd}_{val}"] = [n("kpool_indexer", weights=("value",) if val else (), kpool=kp, head_dim=hd, rope_dim=rd)]
    for r, hd, rd in ((4, 128, 64), (16, 256, 128), (32, 128, 64), (0, 128, 64), (6, 128, 64), (4, 512, 64), (4, 128, 0),
                      (4, 128, 129), (4, 128, 96), (4, 128, 2), (1, 64, 32)):
        c[f"qsa_{r}_{hd}_{rd}"] = [n("qsa_indexer", compress_ratio=r, head_dim=hd, rope_dim=rd)]
    c["token_indexer_state"] = [n("token_indexer")]
    c["token_indexer_stateless"] = [n("token_indexer", state=False)]
    c["moe_latent"] = [n("moe_latent", state=False)]
    c["moe_latent_stateful"] = [n("moe_latent")]
    c["ple"] = [n("ple_ngram"), n("engram")]
    c["ple_only"] = [n("ple_ngram")]
    c["engram_stateful_only"] = [n("engram")]
    for nh, hd, rd, win, rat in ((16, 128, 64, 128, 0), (32, 256, 64, 128, 16), (32, 512, 64, 128, 256), (32, 512, 64, 128, 512),
                                 (32, 512, 64, 128, 128), (32, 512, 64, 128, 8), (32, 512, 64, 128, 4), (32, 512, 64, 128, 24),
                                 (0, 128, 64, 128, 0), (24, 128, 64, 128, 0), (16, 64, 32, 128, 0), (16, 128, 64, 0, 0),
                                 (16, 128, 1, 128, 0), (16, 128, 128, 128, 0), (16, 128, 96, 128, 0), (16, 128, 2, 128, 16)):
        c[f"swa_{nh}_{hd}_{rd}_{win}_{rat}"] = [n("attn_swa_pool", n_head=nh, head_dim=hd, rope_dim=rd, window=win, ratio=rat)]
    for nh, kvl, rd, rm, masked, win in ((16, 128, 64, None, False, 0), (32, 512, 0, "x", False, 0), (32, 512, 16, "norm", False, 0),
                                         (32, 512, 8, None, False, 0), (32, 512, 128, "norm", False, 0), (32, 512, 256, None, False, 0),
                                         (32, 512, 64, "yarn", False, 0), (17, 128, 64, None, False, 0), (16, 130, 64, None, False, 0),
                                         (16, 128, 64, None, True, 0), (16, 128, 64, None, True, 64), (16, 128, 64, None, False, 64),
                                         (16, 128, 0, "weird", False, 0)):
        c[f"mla_{nh}_{kvl}_{rd}_{rm}_{masked}_{win}"] = [n("attn_mla", n_head=nh, kv_lora=kvl, rope_dim=rd, rope_mode=rm, masked=masked, window=win)]
    for act, beta, ws in (("situ", 1.0, ("gate_up", "down")), ("situ", 0.0, ("gate_up", "down")), ("situ", None, ()),
                          ("swiglu", 0.0, ("gate", "up", "down")), ("swiglu", 0.0, ("gate_up", "down")), ("silu", 0.0, ("gate", "up", "down")),
                          ("swiglu_clamp@7.0", 0.0, ("gate", "up", "down")), ("swiglu", 1.0, ("gate", "up", "down")),
                          ("swiglu", 0.0, ("gate", "down")), ("gelu", 0.0, ("gate", "up", "down")), (None, 0.0, ("gate", "up", "down"))):
        p = {"beta": beta} if beta is not None else {}
        if act is not None:
            p["act"] = act
        for st in (False, True):
            c[f"moe_{act}_{beta}_{len(ws)}_{st}"] = [n("moe_experts", state=st, weights=ws, **p)]
    c["unknown_stateful"] = [n("mystery")]
    c["unknown_stateless"] = [n("mystery", state=False)]
    c["mixed_ok"] = [n("linear", state=False), n("attn_gqa", head_dim=128), n("gdn", conv_k=4, dk=128, dv=128), n("short_conv", k=4, channels=256)]
    c["mixed_late_fail"] = [n("attn_gqa", head_dim=128), n("gdn", conv_k=4, dk=128, dv=128), n("attn_gqa", head_dim=96), n("mystery")]
    c["kda_then_swa_multi"] = [n("kda", conv_k=4, dk=128, dv=128), n("attn_swa_pool", n_head=16, head_dim=128, rope_dim=64, window=64, ratio=8)]
    c["qsa_then_fail"] = [n("qsa_indexer", compress_ratio=4, head_dim=128, rope_dim=64), n("mystery")]
    c["kpool_qsa_kda_ok"] = [n("kpool_indexer", kpool=4, head_dim=128, rope_dim=64), n("qsa_indexer", compress_ratio=4, head_dim=128, rope_dim=64),
                             n("gdn", conv_k=4, dk=64, dv=64)]
    return c


CASES = _cases()


def test_case_count():
    assert len(CASES) >= 30


def _new_rocm(g):
    # the real TorchRocmBackend.plan_graph, minus the torch-side _mark_head_major
    s = _Ctx()
    s._mark_head_major = lambda graph: None
    ret = torch_rocm.TorchRocmBackend.plan_graph(s, g)
    return ret, {k: v for k, v in vars(s).items() if k != "_mark_head_major"}


@pytest.mark.parametrize("tok", [False, True])
@pytest.mark.parametrize("name", sorted(CASES))
def test_rocm_equals_reference(name, tok, monkeypatch):
    from kyojin_core.backends import tokidx_static
    monkeypatch.setattr(tokidx_static, "enabled", lambda: tok)
    g = G(CASES[name])
    ref = RefRocm()
    ref._mark_head_major = lambda graph: None
    ref_ret = RefRocm.plan_graph(ref, g)
    ref_attrs = {k: v for k, v in vars(ref).items() if k != "_mark_head_major"}
    ret, attrs = _new_rocm(g)
    assert ret == ref_ret
    assert attrs == ref_attrs
    ok, why = cp.capture_ok(g, ROCM, lambda: tok)
    assert ok == ref._graph_ok and why == ref._graph_why


@pytest.mark.parametrize("tok", [False, True])
@pytest.mark.parametrize("name", sorted(CASES))
def test_cuda_equals_reference(name, tok):
    g = G(CASES[name])
    ref = RefCuda()
    RefCuda.plan_graph(ref, g, tok)
    res = cp.capture_plan(g, CUDA, lambda: tok)
    assert res.ok == ref._graph_ok
    assert res.unsafe == bool(g.required_blocks() & CUDA.unsafe_stateless)
    assert cp.capture_ok(g, CUDA, lambda: tok)[0] == ref._graph_ok


def test_rules_are_frozen():
    with pytest.raises(Exception):
        ROCM.bias_sink_head_dims = (1,)
    assert ROCM != CUDA
