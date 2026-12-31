"""MlxEngine on a tiny random 2-layer ERNIE-5.5 graph (one swa_pool layer, one MLA layer; the toy of tests/ernie55/test_mac_spec_suspects.py), mx.cpu, no checkpoint,
no torch. The engine's greedy tokens == a fresh Stepper's; a request restored from a chunk-aligned snapshot gives the SAME logits as a full fresh prefill
(bit for bit), also when the window ring and the compressed pool have rolled past the reused prefix."""
import json
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

from tests.ernie55.test_mac_spec_suspects import _weights  # noqa: E402
from kyojin_core.server.mlx_engine import MlxEngine  # noqa: E402

CHUNK, CAP = 8, 160


def _cfg():
    base = json.load(open(os.path.join(os.path.dirname(__file__), "..", "ernie55", "data", "config.json")))
    base.update(num_hidden_layers=2, hidden_size=64, head_dim=32, qk_rope_head_dim=8, num_attention_heads=4, o_groups=2, o_lora_rank=16, q_lora_rank=16,
                sliding_window=16, hybrid_mla_num_attention_heads=4, hybrid_mla_kv_lora_rank=16, hybrid_mla_qk_rope_head_dim=8, hybrid_mla_qk_nope_head_dim=8,
                hybrid_mla_v_head_dim=8, hybrid_mla_q_lora_rank=16, n_routed_experts=8, num_experts_per_tok=2, moe_latent_size=16, moe_intermediate_size=16,
                intermediate_size=32, vocab_size=96, compress_ratios=[8, -2], first_k_dense_replace=1)
    base.pop("quantization_config", None)
    return base


def _stepper():
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.builders import hc_hybrid as B55
    from kyojin_core.graph.exec import Executor
    mx.set_default_device(mx.cpu)
    c = _cfg()
    keep = B55.map_config
    B55.map_config = lambda c: None                                      # the strict checks pin the 43-layer model (as the other toys)
    try:
        g = build(c)
    finally:
        B55.map_config = keep
    return Stepper(Executor(g, MLXBackend(), _weights(c, mx.float32), new_state_fixed(CAP)), chunk=CHUNK)


def _fresh(ids, n):
    st = _stepper()
    lg = st.prefill(ids)
    first = np.array(lg[-1].astype(mx.float32))
    out = [int(mx.argmax(lg[-1]).item())]
    while len(out) < n:
        out.append(int(mx.argmax(st.step([out[-1]])[-1]).item()))
    return out, first


def test_engine_matches_fresh_stepper_and_reuse_is_exact():
    rows = []

    def pick(lg):                                                        # the prompt-end logits of each request are kept for the bit-exactness check
        rows.append(np.array(lg[-1].astype(mx.float32)))
        return int(mx.argmax(lg[-1]).item())
    eng = MlxEngine(_stepper, ctx=CAP - CHUNK, log=lambda *a: None, pick=pick, warm_ids=[1, 2, 3, 4, 5])
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    rng = np.random.default_rng(3)
    a = [int(t) for t in rng.integers(0, 96, size=45)]                 # past the window (16) and several pool blocks (8)
    b = a + [int(t) for t in rng.integers(0, 96, size=30)]              # extends a's prompt: restored from a's prompt-end snapshot (45)
    try:
        got = {}
        for name, ids in (("a", a), ("b", b), ("b2", b)):
            rows.clear()
            h = eng.submit(ids, max_new=6)
            toks = []
            while True:
                ev = h.events.get(timeout=120)
                if ev[0] == "tok":
                    toks.append(ev[1])
                else:
                    break
            assert ev[1] == "length", ev
            got[name] = (toks, rows[0], ev[2]["cached_tokens"])
    finally:
        eng.stop()
    for name, ids in (("a", a), ("b", b), ("b2", b)):
        want, first = _fresh(ids, 6)
        toks, row, cached = got[name]
        assert toks == want, name
        assert np.array_equal(row, first), f"{name}: prompt-end logits differ from a fresh prefill (max {np.abs(row - first).max()})"
    assert got["a"][2] == 0 and got["b"][2] == 45 and got["b2"][2] == 75     # b2 = b again: its prompt-end entry whole (kept logits)


def test_low_memory_probe_reads_inside_the_vocabulary(monkeypatch):
    """a machine with no free memory left: the start-up measures one prefill piece on a throwaway state. An engine without a pack config drew the ids
    from a made-up vocabulary of 32000: reads past this 96-row table, a segfault of the CPU device under memory pressure"""
    seen, log = [], []

    def make():
        st = _stepper()
        st.rebuild, prefill = make, st.prefill

        def spy(ids, *a, **k):
            seen.append(list(ids))
            return prefill([min(int(t), 95) for t in ids], *a, **k)            # a wrong id fails the assert below, not the interpreter
        st.prefill = spy
        return st
    monkeypatch.setattr(MlxEngine, "_read_memory", lambda self, active_fail=None: (0, 1 << 30, 0))
    eng = MlxEngine(make, ctx=CAP - CHUNK, log=log.append)
    eng.start()
    try:
        assert eng.ready.wait(120) and eng.load_error is None
        h = eng.submit([1, 2, 3], max_new=1)
        while h.events.get(timeout=120)[0] == "tok":
            pass
    finally:
        eng.stop()
    assert any("measured prefill transient" in x for x in log), log
    assert len(seen) > 1 and max(max(x) for x in seen) < 96
