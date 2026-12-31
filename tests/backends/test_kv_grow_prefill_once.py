"""A long prefill grows its MLA latent stores once, at the first chunk, to the capacity the doubling would reach at the prompt's end.
Before: the stores doubled chunk after chunk, the last doubling (hy4 256K served: 196608 -> 262145 rows x 41 layers, old + new alive) landed on
chunk 48 with the host already near full: +6.5 GiB in 5 s and a box-memguard SIGKILL. Same final capacity, growths moved to the first chunk. CPU-only."""
import pytest

torch = pytest.importorskip("torch")

CH, CAP, D = 4096, 262145, 4


def _prefill(start_rows, prompt, ctx):
    from kyojin_core.backends.torch_ref import _O
    from kyojin_core.graph.mla_state import grow_rows
    st = {"k": torch.zeros(start_rows, D), "n": 0}
    sizes = []
    with ctx(prompt):
        while st["n"] < prompt:
            T = min(CH, prompt - st["n"])
            st["k"] = grow_rows(_O, st["k"], st["n"], T, CAP, prefill=True)
            st["k"][st["n"]:st["n"] + T] = 1.0
            st["n"] += T
            sizes.append(st["k"].shape[0])
    return sizes


def test_long_prefill_grows_once_at_first_chunk():
    from kyojin_core.spec.state_iface import prefill_reach
    sizes = _prefill(8192, 200704, prefill_reach)
    assert len(set(sizes)) == 1                                        # one size from the first chunk on: no late growth
    assert sizes[0] == 262144                                          # the doubling's end: 8192 * 2^5 >= 200704 (cap 262145 not reached)


def test_short_prefill_keeps_doubling_size():
    from kyojin_core.spec.state_iface import prefill_reach
    sizes = _prefill(8192, 20000, prefill_reach)
    assert set(sizes) == {32768}                                       # the doubling's own end size (8192 -> 16384 -> 32768), not the cap


def test_outside_prefill_unchanged():
    import contextlib
    sizes = _prefill(8192, 20000, lambda _n: contextlib.nullcontext())
    assert sizes == [8192, 8192, 16384, 16384, 32768]                 # plain doubling, as before


def test_grow_k_fp16_and_q8_reserve():
    from kyojin_core.backends.torch_ref import _O
    from kyojin_core.graph.mla_state import grow_latent
    from kyojin_core.spec.state_iface import prefill_end, prefill_reach
    st = {"k": torch.zeros(1024, D), "n": 1000}
    with prefill_reach(100000):
        assert prefill_end() == 100000
        grow_latent(_O, st, CH, CAP)
    assert prefill_end() == 0 and st["k"].shape[0] == 131072
    q8 = {"k": torch.zeros(1024, D, dtype=torch.int8), "ks": torch.ones(1024, 1, dtype=torch.float16), "n": 1000}
    with prefill_reach(100000):
        grow_latent(_O, q8, CH, CAP)
    assert q8["k"].shape[0] == q8["ks"].shape[0] == 131072


def test_first_growth_of_a_prefill_releases_the_cache_once(monkeypatch):
    """hy4 256K served (box): 11 GiB of freed slot-KV blocks stayed reserved next to the new 0.29 GiB latents (resv 98.8 -> 113 in the first chunk)"""
    from kyojin_core.backends.torch_ref import _O
    from kyojin_core.graph.mla_state import grow_rows
    from kyojin_core.graph import sessions
    from kyojin_core.spec.state_iface import prefill_reach
    calls = []
    monkeypatch.setattr(sessions, "trim_alloc_cache", lambda force=False: calls.append(force) or True)
    a, b = torch.zeros(1024, D), torch.zeros(1024, D)
    with prefill_reach(50000):
        a = grow_rows(_O, a, 1000, CH, CAP, prefill=True)
        b = grow_rows(_O, b, 1000, CH, CAP, prefill=True)                     # a second store (next layer) of the same prefill: no second release
    assert calls == [True] and a.shape[0] == b.shape[0] == 65536
    with prefill_reach(50000):
        grow_rows(_O, a, 1000, CH, CAP, prefill=True)                          # fits: no growth, no release
    grow_rows(_O, torch.zeros(1024, D), 1000, CH, CAP, prefill=True)           # outside a prefill: plain doubling, no release
    assert calls == [True]
