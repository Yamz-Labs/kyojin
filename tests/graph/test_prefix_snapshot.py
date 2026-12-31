"""Prefix cache phase 2 on CPU: prompt-end snapshot / restore of recurrent (GDN) and ring / pool (ERNIE-5.5) state slots, SessionPool.reuse_prefix on them
(output == full prefill, greedy, tiny models), and the --slots 1 BatchGraphEngine reusing a kept session (cached_tokens, KYOJIN_PC_KEEP=0 kill)."""
import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ernie55"))
from kyojin_core.backends.torch_ref import TorchRef, new_state  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.builders import hc_hybrid as B55  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402

V, D, F = 64, 32, 48
QCFG = dict(model_type="qwen3_5", num_hidden_layers=4, hidden_size=D, rms_norm_eps=1e-6, head_dim=8, num_attention_heads=4, num_key_value_heads=2,
            linear_conv_kernel_dim=4, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8, vocab_size=V,
            full_attention_interval=4, rope_theta=1e4)
NK, NV, DK, DV, CK = 2, 4, 8, 8, 4


def _qweights(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3
    C = 2 * NK * DK + NV * DV
    shapes = {"embed.weight": (V, D), "head.weight": (V, D), "final_norm.weight": (D,)}
    for i in range(4):
        L = f"layers.{i}"
        shapes.update({f"{L}.attn_norm.weight": (D,), f"{L}.ffn_norm.weight": (D,), f"{L}.mlp.gate.weight": (F, D), f"{L}.mlp.up.weight": (F, D), f"{L}.mlp.down.weight": (D, F)})
        if i < 3:
            shapes.update({f"{L}.gdn.qkv.weight": (C, D), f"{L}.gdn.z.weight": (NV * DV, D), f"{L}.gdn.a.weight": (NV, D), f"{L}.gdn.b.weight": (NV, D),
                           f"{L}.gdn.conv.weight": (C, CK), f"{L}.gdn.A_log": (NV,), f"{L}.gdn.dt_bias": (NV,), f"{L}.gdn.norm.weight": (DV,), f"{L}.gdn.o.weight": (D, NV * DV)})
        else:
            shapes.update({f"{L}.attn.q.weight": (4 * 8, D), f"{L}.attn.k.weight": (2 * 8, D), f"{L}.attn.v.weight": (2 * 8, D), f"{L}.attn.o.weight": (D, 4 * 8),
                           f"{L}.attn.q_norm.weight": (8,), f"{L}.attn.k_norm.weight": (8,)})
    cache = {n: (torch.ones(*s) + r(*s) * 0.1 if n.endswith("norm.weight") else r(*s)) for n, s in shapes.items()}
    return cache.get


def _qpool(max_sessions=1, max_ctx=256, chunk=16):
    g = build(QCFG, None)
    return SessionPool(g, TorchRef(), _qweights(), new_state, max_ctx=max_ctx, max_sessions=max_sessions, chunk=chunk)


def _run(pool, sid, ids, n=8):
    """greedy: prefill ids then n decode steps; returns the n + 1 argmax tokens"""
    lg = pool.prefill(sid, ids)
    out = [int(lg.argmax())]
    for _ in range(n):
        out.append(int(pool.decode_round({sid: out[-1]})[sid].argmax()))
    return out


def _toks(n, seed):
    return torch.randint(1, V, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def test_gdn_state_is_snapshotted_in_place_and_costs_bytes():
    p = _qpool()
    s = p.open()
    ids = _toks(40, 1)
    p.prefill(s, ids)
    got = SI.mark_prefix(p.sess[s], ids)
    # 3 GDN layers: fp32 recurrent S [n_v, dk, dv] + conv history [conv_k - 1, C] (hist dtype = activations)
    C = 2 * NK * DK + NV * DV
    assert got == 3 * (4 * NV * DK * DV + 4 * (CK - 1) * C)
    kinds = {k: v[0] for k, v in p.sess[s]["psnap"][1].items()}
    assert sorted(kinds.values()).count("inplace") == 3 and set(kinds.values()) <= {"inplace", "refs", "n"}


def test_recurrent_rewinds_to_the_marked_prompt_end_equal_to_full_prefill():
    """common prefix == the whole marked prompt, the next request diverges after it: restore the snapshot, read only the rest; same tokens as a fresh full prefill"""
    p = _qpool(chunk=16)
    s = p.open()
    a = _toks(40, 1)
    _run(p, s, a, 6)
    p2 = _qpool()
    # mark at the prompt end of `a`, then keep generating (state moves on)
    s2 = p2.open()
    p2.prefill(s2, a)
    assert SI.mark_prefix(p2.sess[s2], a) > 0
    tail = [int(p2.sess[s2]["logits"].argmax())]
    for _ in range(6):
        tail.append(int(p2.decode_round({s2: tail[-1]})[s2].argmax()))
    fed = (a + tail)[:p2.sess[s2]["pos"]]
    b = a + _toks(9, 2)                                                    # shares the whole prompt `a`, then diverges from the generated tokens
    assert b[len(a)] != fed[len(a)]
    n = p2.reuse_prefix(s2, b, fed)
    assert n == len(a) and p2.sess[s2]["pos"] == len(a)
    got = _run(p2, s2, b[n:], 8)
    ref = _qpool()
    rs = ref.open()
    assert got == _run(ref, rs, b, 8)


def test_without_a_snapshot_a_recurrent_slot_resets():
    p = _qpool()
    s = p.open()
    a = _toks(40, 3)
    p.prefill(s, a)
    p.decode_round({s: 5})
    fed = a + [5]
    b = a[:30] + _toks(5, 4)
    assert p.reuse_prefix(s, b, fed) == 0 and p.sess[s]["pos"] == 0         # the divergence is inside the prompt: no snapshot at 30
    ref = _qpool()
    assert _run(p, s, b, 6) == _run(ref, ref.open(), b, 6)


def test_continuation_and_snapshot_at_len_equal_full_prefill():
    p = _qpool()
    s = p.open()
    a = _toks(40, 5)
    out = _run(p, s, a, 6)
    fed = (a + out)[:p.sess[s]["pos"]]
    b = (a + out) + _toks(7, 6)
    n = p.reuse_prefix(s, b, fed)
    assert n == len(fed)
    ref = _qpool()
    assert _run(p, s, b[n:], 6) == _run(ref, ref.open(), b, 6)


# ---- ERNIE-5.5: which kinds rewind in place?
def _epool(monkeypatch, max_ctx=1024):
    import synth
    monkeypatch.setattr(B55, "map_config", lambda c: None)
    c = synth.config()
    g = build(c)

    def run(ex, ids, p0):
        out = ex.run(tokens=torch.tensor(ids), pos=torch.arange(p0, p0 + len(ids)))["logits"]
        return out.reshape(-1, out.shape[-1])[-1]
    return SessionPool(g, TorchRef(), synth.weights(c), new_state, max_ctx=max_ctx, max_sessions=1, run=run, chunk=96)


def test_ernie_swa_ring_pool_and_mla_restore_equal_full_prefill(monkeypatch):
    """ERNIE-5.5 slots: SWA ring + compressor pool (ring / px replaced, pool append-only) and MLA K: none truncates in place by a row count (the ring dropped older rows), all
    restore from the prompt-end snapshot with no copy; 300 prompt tokens pass pool blocks (ratio 128)"""
    p = _epool(monkeypatch)
    s = p.open()
    a = _toks(300, 7)
    p.prefill(s, a)
    assert SI.mark_prefix(p.sess[s], a) == 0                               # refs / counters only: no device copy
    assert {v[0] for v in p.sess[s]["psnap"][1].values()} <= {"refs", "n"}
    tail = [int(p.sess[s]["logits"].argmax())]
    for _ in range(10):
        tail.append(int(p.decode_round({s: tail[-1]})[s].argmax()))
    fed = (a + tail)[:p.sess[s]["pos"]]
    b = a + _toks(20, 8)
    assert b[300] != fed[300]
    ar = SI.rewind_states(p.sess[s]["ex"].state, {k: {"n": 0} for k in p.sess[s]["ex"].state}, 250)
    assert ar is False                                                      # the plain row-count rewind cannot do it (ring / pool slots)
    p.sess[s]["pos"] = len(fed)
    n = p.reuse_prefix(s, b, fed)
    assert n == 300
    got = _run(p, s, b[n:], 8)
    ref = _epool(monkeypatch)
    assert got == _run(ref, ref.open(), b, 8)


# ---- --slots 1 BatchGraphEngine
from tests.server.test_graph_engine import ToyEx, call, ref_text, serve  # noqa: E402,F401


def _body(c, n=10):
    return {"messages": [{"role": "user", "content": c}], "max_tokens": n}


def _text(raw):
    return json.loads(raw)["choices"][0]["message"]["content"]


def _cached(raw):
    return json.loads(raw)["usage"]["prompt_tokens_details"]["cached_tokens"]


def test_graph_engine_reuses_the_kept_session(serve):
    eng, url = serve()
    base = "c" * 400
    c1, r1 = call(url + "/v1/chat/completions", _body(base, 10))
    assert c1 == 200 and _cached(r1) == 0
    c2, r2 = call(url + "/v1/chat/completions", _body(base + "zz", 12))
    assert c2 == 200 and _text(r2) == ref_text(base + "zz\nA:", 12)
    assert eng.stats["pc_hit"] == 1 and _cached(r2) >= 395
    c3, r3 = call(url + "/v1/chat/completions", _body("d" * 400, 6))                # unrelated: full prefill
    assert c3 == 200 and _text(r3) == ref_text("d" * 400 + "\nA:", 6) and _cached(r3) == 0 and eng.stats["pc_hit"] == 1


def test_graph_engine_exact_repeat_and_sampled(serve):
    eng, url = serve()
    p = "x" * 300
    _, r1 = call(url + "/v1/chat/completions", _body(p, 8))
    _, r2 = call(url + "/v1/chat/completions", _body(p, 8))                            # same prompt again: all but the last token reused
    assert _text(r1) == _text(r2) == ref_text(p + "\nA:", 8) and _cached(r2) >= 299
    _, r3 = call(url + "/v1/chat/completions", dict(_body(p + "!", 8), temperature=0.8, seed=3))
    assert json.loads(r3)["choices"][0]["message"]["content"] and eng.stats["pc_hit"] == 2


def test_graph_engine_kill_flag(serve, monkeypatch):
    monkeypatch.setenv("KYOJIN_PC_KEEP", "0")
    eng, url = serve()
    call(url + "/v1/chat/completions", _body("e" * 400, 6))
    c, r = call(url + "/v1/chat/completions", _body("e" * 400 + "q", 6))
    assert c == 200 and _text(r) == ref_text("e" * 400 + "q\nA:", 6) and eng.stats["pc_hit"] == 0 and _cached(r) == 0 and eng.slot_tokens() == 0


def test_graph_engine_error_drops_the_kept_state(serve):
    eng, url = serve()
    call(url + "/v1/chat/completions", _body("f" * 300, 6))
    assert eng.slot_tokens()
    eng._reset_session()
    assert eng.slot_tokens() == 0


class _MarkOnlyHead:
    """a draft head that continues only from a marked prompt end (like PackMTPDrafter: saved hidden state at the mark)"""

    def __init__(self, marks):
        self.marks = set(marks)

    def can_reuse_prefix(self, ids, cached):
        return int(cached) in self.marks


def _past_the_mark(p, s, a, extra=6):
    """prefill a, mark its end, decode `extra` tokens: the state holds a + generated (fed)"""
    p.prefill(s, a)
    assert SI.mark_prefix(p.sess[s], a) > 0
    tail = [int(p.sess[s]["logits"].argmax())]
    for _ in range(extra):
        tail.append(int(p.decode_round({s: tail[-1]})[s].argmax()))
    return (a + tail)[:p.sess[s]["pos"]]


def test_spec_head_past_the_mark_falls_back_to_the_marked_prompt_end():
    """next prompt = everything the state holds + more (the generated tokens matched it): a mark-only draft head cannot continue at n, so the
    session goes back to the prompt-end snapshot (the request keeps the speculative path); tokens equal a fresh full prefill"""
    p = _qpool(chunk=16)
    s = p.open()
    a = _toks(40, 1)
    fed = _past_the_mark(p, s, a)
    p.sess[s]["gspec"] = SimpleNamespace(dr=_MarkOnlyHead({len(a)}), drafts=True)
    b = fed + _toks(9, 3)
    n = p.reuse_prefix(s, b, fed)
    assert n == len(a) and p.sess[s]["pos"] == len(a)
    p.sess[s].pop("gspec")
    got = _run(p, s, b[n:], 8)
    ref = _qpool()
    rs = ref.open()
    assert got == _run(ref, rs, b, 8)


def test_no_spec_head_keeps_the_longest_reuse():
    p = _qpool(chunk=16)
    s = p.open()
    a = _toks(40, 1)
    fed = _past_the_mark(p, s, a)
    b = fed + _toks(9, 3)
    assert p.reuse_prefix(s, b, fed) == len(fed)


def test_session_floor_max_flag(monkeypatch):
    from kyojin_core.graph.sessions import session_floor_max
    monkeypatch.delenv("KYOJIN_SESSION_FLOOR", raising=False)
    assert not session_floor_max()
    monkeypatch.setenv("KYOJIN_SESSION_FLOOR", "max")
    assert session_floor_max()
    monkeypatch.setenv("KYOJIN_SESSION_FLOOR", "0")
    assert not session_floor_max()


def test_a_closed_session_frees_its_state_without_the_garbage_collector():
    """the KV of a finished request goes back with the last reference to its session: a cycle through its executor kept it on the device until a full
    collection, minutes later on a busy server"""
    import gc
    import weakref
    p = _qpool(max_sessions=3)
    a, b = p.open(), p.open()
    ta, tb = _run(p, a, _toks(40, 1), 2), _run(p, b, _toks(20, 2), 2)
    p.decode_batch({a: ta[-1], b: tb[-1]})
    refs = [weakref.ref(p.sess[s]["ex"]) for s in (a, b)]
    gc.collect()
    gc.disable()
    try:
        p.close(a)
        p.close(b)
        assert [r() for r in refs] == [None, None]
    finally:
        gc.enable()
