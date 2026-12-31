"""Qwen MTP drafter bookkeeping on CPU (torch_ref blocks, random tiny weights): over several rounds of feed / push / propose with random accept counts and a
cooled-down catch-up, every draft chain equals a from-scratch recompute of the head over ALL committed pairs (fresh KV), so commits land once at the right
positions and chain rows never leak into the committed KV. Also: a GraphSpec run with the MTP drafter on a toy trunk returns the plain greedy ids."""
import random

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter
from kyojin_core.spec.heads.mtp_head import PackMTPHead# noqa: E402

D, V, NH, NKV, HD = 32, 50, 4, 2, 8
CFG = {"hidden_size": D, "vocab_size": V, "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "rms_norm_eps": 1e-6,
       "partial_rotary_factor": 0.5, "rope_theta": 1e4, "attn_output_gate": False}


def weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3
    P = "mtp.layers.0."
    w = {"mtp.fc.weight": r(D, 2 * D), "mtp.pre_fc_norm_embed.weight": 1 + r(D), "mtp.pre_fc_norm_hidden.weight": 1 + r(D), "mtp.norm.weight": 1 + r(D),
         "embed.weight": r(V, D) * 3, "head.weight": r(V, D) * 3, P + "attn_norm.weight": 1 + r(D), P + "ffn_norm.weight": 1 + r(D),
         P + "attn.q.weight": r(NH * HD, D), P + "attn.k.weight": r(NKV * HD, D), P + "attn.v.weight": r(NKV * HD, D), P + "attn.o.weight": r(D, NH * HD),
         P + "attn.q_norm.weight": 1 + r(HD), P + "attn.k_norm.weight": 1 + r(HD), P + "mlp.gate.weight": r(2 * D, D), P + "mlp.up.weight": r(2 * D, D),
         P + "mlp.down.weight": r(D, 2 * D)}
    return w.get


def hid(tok, pos):
    """toy trunk final hidden of position pos (token tok there)"""
    g = torch.Generator().manual_seed(1000 * int(tok) + int(pos))
    return torch.randn(1, D, generator=g)


def brute(W, seq, P, depth):
    """fresh head: all pairs 0 .. P (tok_{j+1}, h_j) in one pass, then the chain"""
    m = PackMTPHead(TorchRef(), W, CFG)
    toks = torch.tensor(seq[1:P + 2])
    H = torch.cat([hid(seq[j], j) for j in range(P + 1)])
    lg, y = m.forward(toks, H, torch.arange(P + 1))
    out, t, yl = [], lg.argmax(-1), y[-1:]
    out.append(int(t))
    for s in range(depth - 1):
        lg, yl = m.forward(t, yl, torch.tensor([P + 1 + s]))
        t = lg.argmax(-1); out.append(int(t))
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mtp_drafts_equal_a_from_scratch_recompute(seed):
    W, rnd, depth = weights(seed), random.Random(seed), 3
    dr = PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=depth, graph=False)
    seq = [rnd.randrange(V) for _ in range(9)]
    dr.reset(seq); dr.state.n_ctx = 0
    dr.feed(torch.cat([hid(seq[j], j) for j in range(len(seq))]))
    seq.append(rnd.randrange(V)); dr.push(seq[-1:])
    pend = []
    for rnd_i in range(8):
        cooling = rnd_i in (3, 4)                                     # rows absorbed without drafting, fed in one catch-up
        if not cooling:
            if pend:
                dr.feed(torch.cat(pend)); pend = []
            d = dr.propose(depth)
            assert len(d) == depth and d == brute(W, seq, len(seq) - 2, depth), rnd_i
        n = 0 if cooling else rnd.randint(0, depth)
        p0 = len(seq) - 1
        em = [rnd.randrange(V) for _ in range(n + 1)]
        rows = torch.cat([hid(seq[p0 + i] if i == 0 else em[i - 1], p0 + i) for i in range(n + 1)])
        (pend.append(rows) if cooling else dr.feed(rows))
        seq += em; dr.push(em)


def _ex_cls():
    """a toy trunk: next token = (previous + current) % 7, hidden rows from hid()"""
    class Ex:
        class be:
            dev = "cpu"

        def __init__(self):
            self.state = {"s": {"spec": {"kind": "kv"}}}

        def run(self, tokens, pos, head_rows="last"):
            st = self.state["s"]
            if "k" not in st:
                st["k"], st["n"] = torch.zeros(4096, dtype=torch.long), 0
            st["k"][pos] = tokens; st["n"] = int(pos[-1]) + 1
            prev = torch.where(pos > 0, st["k"][(pos - 1).clamp(min=0)], torch.zeros_like(pos))
            nxt = (prev + tokens) % 7
            return {"logits": torch.nn.functional.one_hot(nxt, V).float(), "hn": torch.cat([hid(t, p) for t, p in zip(tokens.tolist(), pos.tolist())])}

    return Ex


def test_graph_spec_with_mtp_drafter_equals_plain():
    from kyojin_core.spec import graph_spec as gsm
    W = weights(3)

    Ex = _ex_cls()

    ids = [1, 2, 3, 4, 5]
    ref = gsm.PlainDecode(Ex(), graph=False).generate(ids, 30)
    dr = PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=3, graph=False)
    gs = gsm.GraphSpec(Ex(), dr, dr.tap_names, depth=3, graph=False)
    assert gs.generate(ids, 30) == ref
    assert gs.generate([3, 1], 30) == gsm.PlainDecode(Ex(), graph=False).generate([3, 1], 30)       # reuse across prompts


def test_greedy_decoder_attaches_the_mtp_head_by_default(monkeypatch):
    from types import SimpleNamespace
    from kyojin_core.spec import graph_spec as gsm
    ex = SimpleNamespace(g=SimpleNamespace(outputs=("logits", "hn"), model_type="qwen3_5", config=CFG), be=TorchRef(), w=weights(0), state={})
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    d = gsm.greedy_decoder(ex)
    assert isinstance(d, gsm.GraphSpec) and isinstance(d.dr, PackMTPDrafter) and d.taps == ["hn"] and d.depth == 3
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    assert isinstance(gsm.greedy_decoder(ex), gsm.PlainDecode)                  # kill flag
    monkeypatch.delenv("KYOJIN_SPEC")
    ex.w = lambda n: None if n.startswith("mtp.") else weights(0)(n)            # pack without the head -> the plain decoder with the copy-only drafter
    d = gsm.greedy_decoder(ex)
    assert isinstance(d, gsm.PlainDecode) and getattr(d.copy, "copy_only", False)
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "0")                               # no controller, so no copy source -> plain
    d = gsm.greedy_decoder(ex)
    assert isinstance(d, gsm.PlainDecode) and d.copy is None


def test_auto_drafter_adds_the_tap_output():
    from kyojin_core.graph.spec import Graph
    from kyojin_core.spec.heads.mtp_gqa import auto_drafter
    from types import SimpleNamespace
    ex = SimpleNamespace(g=Graph("qwen3_5", CFG, ("tokens", "pos"), ("logits",), [], {}), be=TorchRef(), w=weights(0), state={})
    assert auto_drafter(ex) is not None and ex.g.outputs == ("logits", "hn")


def test_graph_spec_head_oom_goes_on_in_plain_rounds():
    """a device OOM in the head's draft / catch-up (a long backlog absorbed at once) must not fail the request: the trunk's state is
    untouched, the session drops to plain rounds (vram_off) and the output equals the plain decode"""
    from kyojin_core.spec import graph_spec as gsm
    W = weights(3)
    Ex = _ex_cls()
    ids = [1, 2, 3, 4, 5]
    ref = gsm.PlainDecode(Ex(), graph=False).generate(ids, 30)
    dr = PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=3, graph=False)
    n = [0]

    def failing(real):                                                 # the 3rd draft (either entry point) runs out of device memory
        def f(*a, **k):
            n[0] += 1
            if n[0] == 3:
                raise RuntimeError("CUDA out of memory. Tried to allocate 496.00 MiB")
            return real(*a, **k)
        return f
    dr.propose, dr.propose_conf = failing(dr.propose), failing(dr.propose_conf)
    gs = gsm.GraphSpec(Ex(), dr, dr.tap_names, depth=3, graph=False)
    assert gs.generate(ids, 30) == ref
    assert gs.vram_off and n[0] == 3                                   # no draft asked after the OOM
    assert gs.generate([3, 1], 30) == gsm.PlainDecode(Ex(), graph=False).generate([3, 1], 30)


def test_graph_spec_other_head_errors_still_raise():
    from kyojin_core.spec import graph_spec as gsm
    dr = PackMTPDrafter(PackMTPHead(TorchRef(), weights(3), CFG), depth=3, graph=False)
    def bad(*a, **k):
        raise ValueError("bad head")
    dr.propose = dr.propose_conf = bad
    gs = gsm.GraphSpec(_ex_cls()(), dr, dr.tap_names, depth=3, graph=False)
    with pytest.raises(ValueError):
        gs.generate([1, 2, 3, 4, 5], 30)
