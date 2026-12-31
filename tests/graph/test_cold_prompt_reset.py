"""SessionPool.stream with cached == 0 starts from empty states even when the session's decoder is new (GraphSpec resets only from its second
prompt on): an executor that already ran rows (batch prefill / decode before the first solo prompt) must not keep its row counters, else the
append KV stores write the new prompt after the stale rows (glm 32K served: MLA latent n 63617 = 31715 prompt + 31902 stale). CPU only."""
import types

from kyojin_core.graph.sessions import SessionPool


class _Dec:
    def __init__(self, used):
        self._used = used
        self.seen = {}
        self.ex = types.SimpleNamespace(state={})

    def generate(self, ids, n_new, stop, emit=None, pick=None, reserve_ahead=None, **kw):
        self.seen = {k: dict(v) for k, v in self.ex.state.items()}
        return [1]


def _pool(used):
    p = object.__new__(SessionPool)
    ex = types.SimpleNamespace(state={"attn0": {"spec": {}, "k": [0] * 8, "n": 31902}})
    dec = _Dec(used)
    dec.ex = ex
    p.sess = {1: {"ex": ex, "pos": 31901, "logits": None}}
    p.max_ctx = 40960
    p.decoder = lambda sid: dec
    return p, dec


def test_cold_prompt_on_new_decoder_starts_empty():
    p, dec = _pool(used=False)
    p.stream(1, list(range(10)), 4)
    assert dec.seen["attn0"]["n"] == 0


def test_used_decoder_resets_itself_untouched():
    p, dec = _pool(used=True)                                          # GraphSpec resets in generate(): the pool does not do it twice
    p.stream(1, list(range(10)), 4)
    assert dec.seen["attn0"]["n"] == 31902


def test_prefix_hit_keeps_rows():
    p, dec = _pool(used=False)
    p.sess[1]["ex"].state["attn0"]["n"] = 6
    p.stream(1, list(range(10)), 4, cached=6)
    assert dec.seen["attn0"]["n"] == 6
