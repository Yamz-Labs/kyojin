"""Stepper.prefill caps the MLX buffer cache for long prompts and restores the limit after; short prompts untouched."""
import types

import kyojin_core.backends.mlx_batch_decode as BD
import kyojin_core.backends.mlx_stepper as MS


class FakeMx:
    int32 = "int32"
    class array(list):                                  # a type, as mlx.core.array
        def __init__(self, x, dtype=None):
            super().__init__(x)

    def __init__(self, lim=16 << 30):
        self.lim, self.log = lim, []

    def set_cache_limit(self, v):
        old, self.lim = self.lim, v
        self.log.append(("limit", v))
        return old

    def clear_cache(self):
        self.log.append(("clear", self.lim))

    def arange(self, a, b, dtype=None):
        return list(range(a, b))


def _stepper(mx, monkeypatch, n0=0, chunk=4096):
    monkeypatch.setattr(BD, "_mx", lambda: mx)
    st = MS.Stepper.__new__(MS.Stepper)
    st.chunk, st.n, st.aux, st.ex = chunk, n0, (), types.SimpleNamespace(state={})
    st.drop_caps = lambda: None
    st._set_live = lambda n: None
    st._run = lambda toks, pos, tail_keep=None: "out"
    st._eval_state = lambda out: None
    return st


def test_long_prompt_caps_the_cache_and_keeps_its_buffers_between_the_pieces(monkeypatch):
    mx = FakeMx(lim=32 << 30)
    st = _stepper(mx, monkeypatch)
    st.prefill(list(range(20000)))
    assert mx.log == [("limit", MS.Stepper.cache_policy[1]), ("limit", 32 << 30)] and st.n == 20000


def test_cached_prefix_counts(monkeypatch):
    mx = FakeMx()
    st = _stepper(mx, monkeypatch, n0=16000)
    st.prefill(list(range(500)))
    assert mx.log[0] == ("limit", MS.Stepper.cache_policy[1]) and mx.lim == 16 << 30


def test_short_prompt_untouched(monkeypatch):
    mx = FakeMx()
    st = _stepper(mx, monkeypatch)
    st.prefill(list(range(8000)))
    assert mx.log == [] and mx.lim == 16 << 30


def test_smaller_existing_limit_is_kept(monkeypatch):
    mx = FakeMx(lim=1 << 30)
    st = _stepper(mx, monkeypatch)
    st.prefill(list(range(20000)))
    assert mx.lim == 1 << 30
