"""KYOJIN_MLX_BP_MAX bound of the cross-lane batched prefill (server/mlx_batch.Wave._batch_prefill): long prompts alone read one at a time, short ones share a pass (one long piece may ride along). Exact token parity. Fake stepper, no GPU."""
import pytest

from tests.server.fakes import Gate
from tests.server.test_mlx_batch_4u import C, drain, eng4, model, ref  # noqa: F401

from kyojin_core.server import mlx_batch as MB  # noqa: E402

PROMPTS = [[5 + (i * (37 + 2 * k)) % 80 for i in range(130 + k)] for k in range(4)]   # distinct cold prompts, tails of 2..5 rows past the 64-row grid


def run(eng, st, n_new=5):
    gate = Gate()
    st.gate = gate
    hs = [eng.submit(PROMPTS[0], max_new=n_new)]
    gate.reached()
    hs += [eng.submit(p, max_new=n_new) for p in PROMPTS[1:]]
    gate.set()
    return [drain(h) for h in hs]


def test_cold_prompts_keep_exact_tokens_with_short_tails_riding_a_long_piece(eng4, monkeypatch):
    monkeypatch.setattr(MB, "BP_MAX", 16)
    eng, st = eng4(budget=None)
    res = run(eng, st)
    for k, (toks, reason, _) in enumerate(res):
        assert toks == ref(PROMPTS[k], 5) and reason == "length", k


def test_big_piece_is_read_alone(eng4, monkeypatch):
    """the picked lane's next piece is a full 64-row chunk (> BP_MAX): no batched pass, the one-lane path reads it alone"""
    monkeypatch.setattr(MB, "BP_MAX", 16)
    eng, st = eng4(budget=None)
    gate = Gate()
    st.gate = gate
    ps = [[5 + (i * (41 + k)) % 80 for i in range(128)] for k in range(2)]    # exactly two 64-row chunks, no stub
    hs = [eng.submit(ps[0], max_new=3)]
    gate.reached()
    hs.append(eng.submit(ps[1], max_new=3))
    gate.set()
    res = [drain(h) for h in hs]
    assert [r[0] for r in res] == [ref(p, 3) for p in ps]
