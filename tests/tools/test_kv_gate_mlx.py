"""tools/kv_gate_mlx: the verdict (PPL / top-1 / pass key) on synthetic log-probs, the pass-key prompt, and the kv_gate data in
weights/ids/traits SERVING (only formats the planner knows, smallest first is what it serves). CPU only, numpy."""
import importlib.util
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("kv_gate_mlx", os.path.join(ROOT, "tools", "kv_gate_mlx.py"))
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

KV_GATE_FORMATS = ("tq4", "tq5", "tq6", "q8")          # engine/ctx_plan.FORMATS without fp16 (fp16 = no kv_gate entry)


def _lp(logits):
    x = logits - logits.max(-1, keepdims=True)
    return (x - np.log(np.exp(x).sum(-1, keepdims=True))).astype(np.float16)


def _arms(noise, n=256, V=64, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 3, (n, V))
    ids = base.argmax(-1)                                 # the true token is the reference top-1 (low PPL)
    return {8192: (_lp(base), ids)}, {8192: (_lp(base + rng.normal(0, noise, (n, V))), ids)}


def test_identical_arm_passes_with_zero_kl():
    ref, _ = _arms(0.0)
    v = G.verdict(ref, ref)
    d = v["depths"][8192]
    assert v["pass"] and d["top1"] == 1.0 and abs(d["dppl"]) < 1e-6 and d["kl_mean"] < 1e-6


def test_small_noise_passes_large_noise_fails():
    ok = G.verdict(*_arms(0.05))
    bad = G.verdict(*_arms(4.0))
    assert ok["pass"], ok
    assert not bad["pass"] and (bad["depths"][8192]["top1"] < 0.95 or bad["depths"][8192]["dppl"] > 0.05)


def test_thresholds_are_the_gate():
    ref, arm = _arms(0.6, seed=1)
    d = G.verdict(ref, arm)["depths"][8192]
    assert G.verdict(ref, arm, ppl_tol=d["dppl"] + 1e-3, top1_min=d["top1"] - 1e-3)["pass"]
    assert not G.verdict(ref, arm, ppl_tol=d["dppl"] - 1e-3, top1_min=0.0)["pass"]
    assert not G.verdict(ref, arm, ppl_tol=1.0, top1_min=d["top1"] + 1e-3)["pass"]


def test_every_depth_and_the_passkey_must_pass():
    ref, arm = _arms(0.0)
    r2, a2 = _arms(4.0, seed=3)
    ref[32768], arm[32768] = r2[8192], a2[8192]
    assert not G.verdict(ref, arm)["pass"]                 # one bad depth fails the arm
    ref, arm = _arms(0.0)
    assert G.verdict(ref, dict(arm, passkey=True))["pass"]
    assert not G.verdict(ref, dict(arm, passkey=False))["pass"]
    assert not G.verdict(ref, {})["pass"]                  # nothing scored = no pass


def test_mismatched_ids_refused():
    ref, arm = _arms(0.0)
    lp, ids = arm[8192]
    with pytest.raises(AssertionError):
        G.verdict(ref, {8192: (lp, ids[::-1].copy())})


def test_passkey_prompt_size_and_key():
    tok_len = lambda s: len(s) // 4                        # ~4 chars per token
    p, key = G.passkey_prompt(tok_len, 8000, 0.25)
    assert f"The pass key is {key}." in p and len(key) == 6
    assert 0.9 * 8000 <= tok_len(p) <= 1.05 * 8000
    at = p.index(f"The pass key is {key}.") / len(p)
    assert 0.2 < at < 0.3


def test_serving_kv_gate_rows_are_known_formats():
    from kyojin_core.weights.ids.traits import SERVING
    for pats, keys in SERVING:
        if "kv_gate" in keys:
            g = keys["kv_gate"]
            assert isinstance(g, tuple) and g, (pats, g)
            assert set(g) <= set(KV_GATE_FORMATS), (pats, g)
            assert list(g) == sorted(g, key=KV_GATE_FORMATS.index), (pats, g)    # smallest first, as the planner reads it


def test_passkey_prompt_stays_under_the_asked_tokens():
    """the per-line estimate comes from short-numbered lines: a long prompt must still fit the asked count (the state is sized from it)"""
    from tools.kv_gate_mlx import passkey_prompt
    tok = lambda s: len(s) // 3 + s.count(" ")                          # later lines (longer numbers) cost more, like a real tokenizer
    for n in (2000, 32768, 260000):
        prompt, key = passkey_prompt(tok, n, 0.25)
        got = tok(prompt)
        assert 0.97 * n <= got <= n, (n, got)
        assert f"The pass key is {key}." in prompt
