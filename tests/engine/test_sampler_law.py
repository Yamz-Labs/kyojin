"""the sampling law of a request (engine/sampler_params.law): its values, and that asking again costs no conversion"""
import itertools
import types

from kyojin_core.engine import sampler_params as SP


def test_law_resolves_the_defaults():
    def plain(t, p, k, m):
        return (max(1.0 if t is None else float(t), 1e-5), 1.0 if p is None else float(p), 0 if k is None else int(k), max(0.0 if m is None else float(m), 0.0))
    for t, p, k, m in itertools.product((None, 0, 0.0, 1e-9, 0.7, 1, 2.5), (None, 0.0, 0.9, 1), (None, 0, 40, 40.0), (None, -1, 0, 0.05)):
        got = SP.law(types.SimpleNamespace(temperature=t, top_p=p, top_k=k, min_p=m))
        assert got == plain(t, p, k, m) and [type(v) for v in got] == [float, float, int, float], (t, p, k, m)
    assert SP.law(object()) == (1.0, 1.0, 0, 0.0)


def test_law_is_worked_out_once_per_setting():
    SP._law.cache_clear()
    for _ in range(50):
        SP.law(types.SimpleNamespace(temperature=0.7, top_p=0.9, top_k=0, min_p=None))
    assert SP._law.cache_info().misses == 1
