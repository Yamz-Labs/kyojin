"""T5: one resident copy per MLA layer of each absorb weight (backends/mla_absorb.py, shared by AttnKernels and TorchRef; views when no dtype change). On CPU through the torch stand-ins of
tests/tools/fixtures/tiny_mla.py: outputs of every non-CUDA attn_mla path against the TorchRef reference, the resident bytes through tools/census_model.Walk (the tools/mem_census.py engine), and the views handed to the other ops."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from tests.tools.fixtures import tiny_mla as M  # noqa: E402

TOL_F16 = 3e-3                                                 # fp16 weights / bmm (the tolerance of test_mla_allow_flash)


@pytest.fixture
def ak(monkeypatch):
    import kyojin_core.backends.attn_kernels as AK
    calls = []
    monkeypatch.setattr(AK, "triton_attn", M.fake_triton(calls))
    monkeypatch.setattr(AK, "glue", None)
    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "triton")
    return SimpleNamespace(mod=AK, calls=calls)


def _sinks():
    return torch.randn(M.H, generator=torch.Generator().manual_seed(3))


def _resident(be, w) -> dict:
    """unique storages of the source weights + the cache entry: bytes, count, dtypes (after a release the source IS the copy)"""
    st = {}
    for t in list(w.values()) + [t for e in be._kvb_cache.values() for t in e[:2]]:
        st[t.untyped_storage().data_ptr()] = (t.untyped_storage().nbytes(), str(t.dtype).replace("torch.", ""))
    return {"bytes": sum(n for n, _ in st.values()), "storages": len(st), "dtypes": sorted({d for _, d in st.values()})}


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("seq", sorted(M.SEQS))
def test_outputs_match_reference(ak, combined, seq):
    w, sinks = M.weights(combined), _sinks()
    got = M.run(M.backend(), seq, w, sinks)
    want = M.run(M.reference(), seq, M.weights(combined), sinks, ref=True)          # fresh fp32 weights: w may be released to fp16
    lens = M.SEQS[seq][0]
    for i, (g, r) in enumerate(zip(got, want)):
        assert g.shape == r.shape and g.dtype == torch.float32
        assert M.rel_err(g, r) < TOL_F16, (seq, i, lens[i], M.rel_err(g, r))
    names = {c[0] for c in ak.calls}
    assert names <= {"attn_rows", "mla_rows_attention", "mla_mha_rows"} and names


def _one_entry(wdt, ddt, combined):
    """after MHA / rows / einsum prefill, verify, decode, window and dense-allow calls: ONE cache entry; derived storages only for a dtype
    change, exactly one copy's bytes then, and mla_absorb.source_and_derived reports exactly those entries. Before T5 (HEAD
    3f96df6e) the same calls left 786432 (split) / 1310720 (kv_b) B at =1"""
    from kyojin_core.backends import mla_absorb as MA
    be, w = M.backend(), M.weights(combined, dtype=wdt)
    for s_ in M.SEQS:
        outs = M.run(be, s_, w, _sinks())
        want = M.run(M.reference(), s_, M.weights(combined, dtype=wdt), _sinks(), ref=True)
        assert all(M.rel_err(g, r) < TOL_F16 for g, r in zip(outs, want))
    c = M.absorb_census(be, list(w.values()))
    (entry,) = be._kvb_cache.values()
    kb_t, vb_t = entry[:2]
    assert kb_t.shape == (M.H, M.NOPE, M.R) and vb_t.shape == (M.H, M.R, M.VD) and c["entries"] == 1
    sd = MA.source_and_derived(be._kvb_cache)
    if ddt is None:
        assert c["bytes"] == 0 and c["storages"] == 0 and sd == []
        src = {t.untyped_storage().data_ptr() for t in w.values()}
        assert {kb_t.untyped_storage().data_ptr(), vb_t.untyped_storage().data_ptr()} <= src
    else:
        assert c == {"bytes": M.expected_single_copy(ddt), "storages": 2, "entries": 1, "dtypes": [str(ddt).replace("torch.", "")]}
        assert kb_t.is_contiguous() and vb_t.is_contiguous()
        assert len(sd) == 1 and sd[0]["derived_bytes"] == M.expected_single_copy(ddt) and sd[0]["why"] == ("dtype" if ddt != wdt else "layout")
        assert sd[0]["source_bytes"] == M.expected_single_copy(wdt)


def test_mixed_kernels_and_torchref_fallback_share_the_entry(ak, monkeypatch):
    """a layer served by AttnKernels and by its TorchRef super() fallback (KYOJIN_ATTN_IMPL=torch here; window + allow, fp64 ... in
    production): one entry, both outputs on the reference"""
    be, w, sinks = M.backend(), M.weights(True), _sinks()
    w0 = M.weights(True)
    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "torch")
    a = M.run(be, "window", w, sinks)
    assert not ak.calls and len(be._kvb_cache) == 1                          # the fallback ran and created the entry
    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "triton")
    b = M.run(be, "mha_einsum_rows_decode", w, sinks)
    assert ak.calls and len(be._kvb_cache) == 1
    for got, seq in ((a, "window"), (b, "mha_einsum_rows_decode")):
        want = M.run(M.reference(), seq, w0, sinks, ref=True)
        assert all(M.rel_err(g, r) < TOL_F16 for g, r in zip(got, want))
    assert _resident(be, w) == {"bytes": M.expected_single_copy(torch.float16), "storages": 1, "dtypes": ["float16"]}   # released


def test_torchref_alone_keeps_exact_weights_and_no_copy():
    """TorchRef on its own (the reference): exact fp32, through views of an fp32 source (no derived copy)"""
    be, w = M.reference(), M.weights(True)
    M.run(be, "window", w, None)
    (entry,) = be._kvb_cache.values()
    assert entry[0].dtype == torch.float32 and M.absorb_census(be, list(w.values()))["bytes"] == 0


def test_activation_dtype_copy_and_no_second_entry(ak):
    """bf16 activations: the copy is bf16 (the fp16 policy only concerns fp32); repeated calls reuse the same tensors"""
    be, w = M.backend(), M.weights(False)
    M.run(be, "mha_einsum_rows_decode", w, None, dtype=torch.bfloat16)
    (entry,) = be._kvb_cache.values()
    ids = [id(t) for t in entry[:2]]
    M.run(be, "window", w, None, dtype=torch.bfloat16)
    assert len(be._kvb_cache) == 1 and [id(t) for t in next(iter(be._kvb_cache.values()))[:2]] == ids and entry[0].dtype == torch.bfloat16
    assert _resident(be, w) == {"bytes": M.expected_single_copy(torch.bfloat16), "storages": 2, "dtypes": ["bfloat16"]}  # fp32 source released


def test_mha_prefill_gets_views_of_the_single_copy(ak, monkeypatch):
    from kyojin_core.graph import mla_forward as F
    be, w = M.backend(), M.weights(True)
    mha, real = [], F.heads_prefill
    monkeypatch.setattr(F, "heads_prefill", lambda o, s, sinks: mha.append((s.k_b, s.v_b)) or real(o, s, sinks))
    M.run(be, "mha_einsum_rows_decode", w, _sinks())
    (entry,) = be._kvb_cache.values()
    ptrs = {t.untyped_storage().data_ptr() for t in entry[:2]}
    assert mha
    for k_b, v_b in mha:
        assert k_b.shape == (M.H, M.R, M.NOPE) and v_b.shape == (M.H, M.VD, M.R) and not k_b.is_contiguous()
        assert {k_b.untyped_storage().data_ptr(), v_b.untyped_storage().data_ptr()} == ptrs


def test_bmm_abs_dtype_rules(ak):
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(4, 3, 8, generator=g), torch.randn(4, 8, 5, generator=g)
    w16 = w.half()
    assert torch.equal(ak.mod.MA.bmm_abs(x, w), torch.bmm(x, w))
    y = ak.mod.MA.bmm_abs(x, w16)
    assert y.dtype == torch.float32 and torch.equal(y, torch.bmm(x.half(), w16).float())
    xb = x.bfloat16()
    assert ak.mod.MA.bmm_abs(xb, w16).dtype == torch.bfloat16


# ---- release of the source: one resident copy, same outputs



@pytest.mark.parametrize("combined", [False, True])
def test_release_one_copy_same_outputs(ak, combined):
    """fp32 source + the fp16 policy: the source object becomes a view of the fp16 copy (same id, same shape), so the fp32 bytes go and the
    resident total is ONE fp16 copy; every call sequence gives the outputs of the reference; later calls reuse the entry"""
    from kyojin_core.backends import mla_absorb as MA
    be, w = M.backend(), M.weights(combined)
    ids = {k: id(t) for k, t in w.items()}
    refs = [t.untyped_storage()._weak_ref() for t in w.values()]
    for s_ in sorted(M.SEQS) + ["mha_einsum_rows_decode"]:                              # the last one: a second pass on the same entry
        got = M.run(be, s_, w, _sinks())
        want = M.run(M.reference(), s_, M.weights(combined), _sinks(), ref=True)
        assert all(M.rel_err(g, r) < TOL_F16 for g, r in zip(got, want)), s_
    assert len(be._kvb_cache) == 1 and {k: id(t) for k, t in w.items()} == ids
    r = _resident(be, w)
    assert r == {"bytes": M.expected_single_copy(torch.float16), "storages": 1 if combined else 2, "dtypes": ["float16"]}
    assert MA.source_and_derived(be._kvb_cache) == []
    assert all(torch.UntypedStorage._expired(h) for h in refs)                 # the fp32 bytes are really freed, not only unlinked
    assert all(t.dtype == torch.float16 and MA.released_from(t) == torch.float32 for t in w.values())
    assert {k: tuple(t.shape) for k, t in w.items()} == {k: tuple(t.shape) for k, t in M.weights(combined).items()}
    kb_t, vb_t = next(iter(be._kvb_cache.values()))[:2]
    assert kb_t.is_contiguous() == vb_t.is_contiguous() == (not combined)


def test_release_only_on_a_dtype_copy(ak):
    """a source already fp16 keeps the source as it is: nothing to release"""
    from kyojin_core.backends import mla_absorb as MA
    wdt = torch.float16
    _one_entry(wdt, None, False)
    w = M.weights(False, dtype=wdt)
    be = M.backend()
    M.run(be, "window", w, None)
    assert all(t.dtype == wdt and MA.released_from(t) is None for t in w.values())


def test_release_guard_and_census_walk(ak):
    """_release refuses a view of another shape; after a release tools/census_model sees ONE storage per weight, no copy flag"""
    import os
    import sys
    from kyojin_core.backends import mla_absorb as MA
    t = torch.zeros(2, 3)
    assert not MA._release(t, torch.zeros(3, 2, dtype=torch.float16)) and t.dtype == torch.float32
    be, w = M.backend(), M.weights(False)
    M.run(be, "mha_einsum_rows_decode", w, _sinks())
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
    import census_model as CM
    cw = CM.Walk()
    cw.walk("weights", {"layers.0.attn_k_b.weight": w["k_b"], "layers.0.attn_v_b.weight": w["v_b"]})
    cw.walk("backend", vars(be), seen={id(be)})
    assert sum(e["bytes"] for e in cw.storages.values()) == M.expected_single_copy(torch.float16)
    assert not [f for f in CM.find_flags(cw, {}, False, [], set()) if f["flag"] in ("duplicate", "dtype_copy", "host_shadow")]



def _storage_ref(t):
    return t.untyped_storage()._weak_ref()


def _absorb_twice(k_b, v_b):
    """the real absorb_weights, two calls (two chunks), on CPU: q fp32, sources fp32 -> fp16 derived + release"""
    from kyojin_core.backends import mla_absorb as MA
    h, r, nope = k_b.shape[0], k_b.shape[1], k_b.shape[2]
    cache, q = {}, torch.randn(3, h, nope + 8)
    for _ in range(2):
        MA.absorb_weights(cache, q, h, r, nope, k_b, v_b, None, f16=True)
    return cache


def test_release_really_frees_the_source_storage(monkeypatch):
    """the release must free the fp32 source bytes, not only unlink them from the walked objects: a weakref on the storage expires"""
    from kyojin_core.backends import mla_absorb as MA
    k_b, v_b = torch.randn(4, 16, 8), torch.randn(4, 8, 16)
    refs = [_storage_ref(k_b), _storage_ref(v_b)]
    cache = _absorb_twice(k_b, v_b)
    assert len(cache) == 1 and MA.released_from(k_b) == torch.float32 and k_b.dtype == torch.float16
    assert all(torch.UntypedStorage._expired(h) for h in refs)


def test_a_view_source_is_refused_not_falsely_released(monkeypatch):
    """a source that is a reshape view (GGUF dequant): `.data =` keeps its _base, so the storage would stay pinned: _release refuses it and
    the pair stays reported (mla_source_and_derived) instead of a release that frees nothing"""
    from kyojin_core.backends import mla_absorb as MA
    k_b, v_b = torch.randn(64, 8).reshape(4, 16, 8), torch.randn(32, 16).reshape(4, 8, 16)
    assert k_b._base is not None
    refs = [_storage_ref(k_b), _storage_ref(v_b)]
    cache = _absorb_twice(k_b, v_b)
    assert MA.released_from(k_b) is None and k_b.dtype == torch.float32
    assert not any(torch.UntypedStorage._expired(h) for h in refs) and len(MA.source_and_derived(cache)) == 1


def test_gguf_dense_dequant_is_not_a_view_and_its_storage_is_freed(monkeypatch):
    """the Hy4 path: gguf_common.weights dequantises Q8_0 k_b / v_b (small: they stay fp32) and caches them. The cached tensor must not be a
    view, so the release really frees the fp32 bytes (before the fix: walked -2.1 GB, torch_allocated unchanged)"""
    import numpy as np
    from kyojin_core.backends import torch_weights_backend as GT

    def q8_0(a):                                                  # [n] fp32 -> GGUF Q8_0 blocks (2-byte fp16 scale + 32 int8)
        b = a.reshape(-1, 32)
        d = b.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
        q = (b / d).round().clamp(-127, 127).to(torch.int8)
        return np.concatenate([d.half().numpy().view(np.uint8), q.numpy().view(np.uint8)], 1).reshape(-1)

    class _T:
        fmt = "q8_0"

        def __init__(self, shape):
            self.shape, self._b = shape, q8_0(torch.randn(int(np.prod(shape))))

        def view(self):
            return self._b

    ws = {"blk.0.attn_k_b.weight": _T((4, 16, 32)), "blk.0.attn_v_b.weight": _T((4, 32, 16)),
          "blk.0.ffn_gate_exps.weight": _T((2, 32, 32))}
    src = type("WS", (dict,), {"get": dict.__getitem__})(ws)
    w = GT.weights(src, "cpu", expert_names=["blk.0.ffn_gate_exps.weight"])
    k_b, v_b = w("blk.0.attn_k_b.weight"), w("blk.0.attn_v_b.weight")
    assert k_b.dtype == torch.float32 and k_b._base is None and v_b._base is None and w("blk.0.attn_k_b.weight") is k_b
    refs = [_storage_ref(k_b), _storage_ref(v_b)]
    _absorb_twice(k_b, v_b)
    assert k_b.dtype == torch.float16 and all(torch.UntypedStorage._expired(h) for h in refs)
