"""M18 cold-review edge cases (P-clean):
a. PackMTPHead / PackMTPDrafter on the CUDA cat store (a backend without static_kv_ok for that layout: {kk, vv} [n_kv, N, hd] grown by torch.cat,
   rewound by spec/state_iface CatKV): set_n / reset must not stamp an "n" on it (it then looks static: reuse_prefix only moved n, reset kept
   the rows, CatKV no longer matched), reset drops the rows, reuse_prefix / clone_from keep exactly the first cached - 1 rows;
b. LookupMixDrafter.reuse_prefix rebases the lookup index on the shared prefix (CopyIndex.truncate + push) instead of rebuilding it over
   the whole prompt, with the index reset(ids) would build;
c. lane_ops.ram_start over BatchGraphEngine: on an equal LCP the spec session (self.sid) is taken first."""
import random
import types

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads import mtp_gqa as QM  # noqa: E402
from kyojin_core.spec.lookup_mix import LookupMixDrafter  # noqa: E402
from kyojin_core.spec.copy_index import CopyIndex  # noqa: E402

pytest.importorskip("kyojin_core.backends.cuda.blocks_exl3_gdn_kda")             # registers the CatKV state kind (CPU import is fine)
from tests.spec.test_mtp_head_packed_kv import CFG, D, weights  # noqa: E402


class CatRef(TorchRef):
    """blocks_exl3_gdn_kda's cat-store attn_gqa on CPU: kk / vv [n_kv, N, hd] appended by torch.cat, causal over the new rows"""
    def attn_gqa(self, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, state):
        T = q.shape[0]
        qh = q.reshape(T, n_head, head_dim).transpose(0, 1)
        kn, vn = k_new.reshape(T, n_kv, head_dim).transpose(0, 1), v_new.reshape(T, n_kv, head_dim).transpose(0, 1)
        n0 = 0 if "kk" not in state else state["kk"].shape[1]
        state["kk"] = kn.contiguous() if n0 == 0 else torch.cat([state["kk"], kn], 1)
        state["vv"] = vn.contiguous() if n0 == 0 else torch.cat([state["vv"], vn], 1)
        g = n_head // n_kv
        K, V = state["kk"].repeat_interleave(g, 0), state["vv"].repeat_interleave(g, 0)
        mask = torch.arange(n0 + T)[None, :] <= (n0 + torch.arange(T))[:, None]
        return F.scaled_dot_product_attention(qh, K, V, attn_mask=mask[None]).transpose(0, 1).reshape(T, -1)


def run_request(dr, ids, h, mark=None):
    """one prompt through the drafter: reset, mark, feed the taps, push a token, commit every pair (eager + the last one)"""
    dr.reset(ids)
    if mark is not None:
        dr.mark_prefix(mark, h[mark - 1:mark])
    dr.state.n_ctx = 0
    dr.feed(h)
    dr.push([5])
    toks, H, P0 = dr.pending()
    dr.m.forward(torch.tensor(toks), H, torch.arange(P0, P0 + len(toks)), head="last")


def test_cat_store_reset_and_reuse_prefix_keep_exactly_the_prefix():
    W = weights()
    dr = QM.PackMTPDrafter(QM.PackMTPHead(CatRef("cpu"), W, CFG), depth=3, graph=False)
    g = torch.Generator().manual_seed(1)
    ids0, h0 = torch.randint(0, 40, (9,), generator=g).tolist(), torch.randn(9, D, generator=g)
    run_request(dr, ids0, h0)
    st = dr.m.state["kv"]
    assert st["kk"].shape[1] == 9 and "n" not in st               # _commit_eager's set_n left the cat store alone
    ids1, h1 = torch.randint(0, 40, (12,), generator=g).tolist(), torch.randn(12, D, generator=g)
    run_request(dr, ids1, h1, mark=6)                              # reset: the 9 rows of the previous request are gone
    st = dr.m.state["kv"]
    assert st["kk"].shape[1] == 12 and "n" not in st
    fresh = QM.PackMTPDrafter(QM.PackMTPHead(CatRef("cpu"), W, CFG), depth=3, graph=False)
    run_request(fresh, ids1, h1)
    assert torch.equal(st["kk"], fresh.m.state["kv"]["kk"])        # same rows as a drafter that never saw the first request
    rows = st["kk"][:, :5].clone()
    ids2 = ids1[:6] + [1, 2, 3, 1, 2, 3]
    assert dr.can_reuse_prefix(ids2, 6) and dr.reuse_prefix(ids2, 6)
    st = dr.m.state["kv"]
    assert st["kk"].shape[1] == 5 and torch.equal(st["kk"], rows) and "n" not in st and dr.mv == 5
    h2 = torch.randn(6, D, generator=g)                            # the suffix (7 pairs > depth + 1): the eager commit calls set_n on a filled cat store
    dr.state.n_ctx = 6
    dr.feed(h2)
    dr.push([4])
    toks, H, P0 = dr.pending()
    st = dr.m.state["kv"]
    assert P0 == 11 and "n" not in st and st["kk"].shape[1] == 5 + 6 and torch.equal(st["kk"][:, :5], rows)


def test_cat_store_clone_from_copies_the_prefix_rows():
    W = weights()
    src = QM.PackMTPDrafter(QM.PackMTPHead(CatRef("cpu"), W, CFG), depth=3, graph=False)
    g = torch.Generator().manual_seed(2)
    ids1, h1 = torch.randint(0, 40, (12,), generator=g).tolist(), torch.randn(12, D, generator=g)
    run_request(src, ids1, h1, mark=6)
    before = src.m.state["kv"]["kk"].clone()
    dst = QM.PackMTPDrafter(QM.PackMTPHead(CatRef("cpu"), W, CFG), depth=3, graph=False)
    ids2 = ids1[:6] + [1, 2]
    assert dst.clone_from(src, ids2, 6)
    d = dst.m.state["kv"]
    assert d["kk"].shape[1] == 5 and torch.equal(d["kk"], before[:, :5]) and "n" not in d
    assert torch.equal(src.m.state["kv"]["kk"], before)            # src untouched
    d["kk"][:] = 0
    assert torch.equal(src.m.state["kv"]["kk"], before)            # a copy, not a view


def test_static_store_still_moves_n():
    st = {"kk": torch.zeros(1, 64, 4), "vv": torch.zeros(1, 64, 4), "n": 7}
    assert QM.is_static_kv(st) and not QM.is_static_kv({"kk": torch.zeros(1, 3, 4), "vv": torch.zeros(1, 3, 4)})
    m = QM.PackMTPHead(CatRef("cpu"), weights(), CFG)
    m.state["kv"].update(st)
    m.set_n(3)
    assert m.state["kv"]["n"] == 3
    m.reset()
    assert m.state["kv"]["n"] == 0 and m.state["kv"]["kk"].shape[1] == 64   # buffers kept


def _same(a: CopyIndex, b: CopyIndex):
    return a.same_state(b)


@pytest.mark.parametrize("seed", range(6))
def test_lookup_rebase_equals_a_fresh_index(seed):
    rnd = random.Random(seed)
    V = 6 if seed % 2 else 40                                       # small vocab: many repeated n-grams (entries replaced and restored)
    old = [rnd.randrange(V) for _ in range(rnd.randrange(30, 300))]
    ix = CopyIndex((4, 3))
    ix.reset(old[:len(old) // 2])
    ix.push(old[len(old) // 2:])                                    # prompt + generated tokens, as a finished request leaves it
    for cached, extra in ((0, 9), (1, 9), (3, 9), (4, 0), (4, 9), (len(old) // 3, 0), (len(old) // 3, 30), (len(old) - 1, 5), (len(old), 0)):
        new = old[:cached] + [rnd.randrange(V) for _ in range(extra)]
        a = CopyIndex((4, 3))
        a.reset(old[:len(old) // 2])
        a.push(old[len(old) // 2:])
        a.rebase(new, cached)
        ref = CopyIndex((4, 3))
        ref.reset(new)
        assert _same(a, ref), cached
        assert a.match(7) == ref.match(7)
    other = [rnd.randrange(V) for _ in range(40)]
    ix.rebase(other, 20)                                            # the prefix does not match: a plain reset
    ref = CopyIndex((4, 3))
    ref.reset(other)
    assert _same(ix, ref)
    ix.truncate(0)
    assert len(ix.ids) == 0 and all(not d for d in ix._latest.values()) and all(len(p) == 0 for p in ix._prev.values())


def test_lookup_mix_reuse_prefix_rebases_and_respects_the_head(monkeypatch):
    calls = []
    monkeypatch.setattr(CopyIndex, "reset", lambda self, ids, _f=CopyIndex.reset: (calls.append(len(ids)), _f(self, ids))[1])
    dr = LookupMixDrafter(None)
    prompt = list(range(50)) * 4
    dr.reset(prompt)
    dr.push([1, 2, 3])
    calls.clear()
    new = prompt[:150] + [7, 7, 7]
    assert dr.reuse_prefix(new, 150) is True
    assert calls == []                                              # rebased, not rebuilt
    ref = CopyIndex((4, 3))
    ref.reset(new)
    assert _same(dr.ix, ref)

    class Head:
        depth, state = 2, types.SimpleNamespace(n_ctx=0)

        def __init__(self, ok):
            self.ok = ok

        def reset(self, ids):
            pass

        def push(self, toks):
            pass

        def reuse_prefix(self, ids, cached):
            return self.ok
    bad = LookupMixDrafter(Head(False))
    bad.reset(prompt)
    snap = (bad.ix.ids.copy(), {n: dict(d) for n, d in bad.ix._latest.items()})
    assert bad.reuse_prefix(new, 150) is False and (bad.ix.ids.tolist(), bad.ix._latest) == (snap[0].tolist(), snap[1])
    good = LookupMixDrafter(Head(True))
    good.reset(prompt)
    ref_h = CopyIndex(good.ix.ngrams)
    ref_h.reset(new)
    assert good.reuse_prefix(new, 150) is True and _same(good.ix, ref_h)


def test_best_kept_prefers_the_spec_session_on_equal_lcp(monkeypatch):
    from kyojin_core.server.batch_engine import BatchGraphEngine
    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")
    monkeypatch.setenv("KYOJIN_PC_MIN", "4")
    ids = list(range(20))
    reused = []

    class Pool:
        max_sessions = 8
        spec_head = None                                                # as SessionPool.__init__ (no draft head bound)
        sess = {1: {"pos": 12}, 2: {"pos": 12}}

        def reuse_prefix(self, sid, ids_, fed):
            reused.append(sid)
            return 10
    from kyojin_core.engine.lane_ops import ram_start
    from kyojin_core.engine.prefix_cache import PrefixCache
    e = object.__new__(BatchGraphEngine)
    e.pool, e.sid, e.prefix = Pool(), 2, PrefixCache(None, 0, 0)
    e.kept = [[1, ids[:10] + [99]], [2, ids[:10] + [98]]]           # same LCP (10); sid 1 is older (first in the list)
    assert ram_start(e, None, ids) == (2, 10) and reused == [2]
    e.kept = [[1, ids[:11] + [99]], [2, ids[:10] + [98]]]           # a longer LCP still wins
    reused.clear()
    assert ram_start(e, None, ids) == (1, 10) and reused == [1]


def _cpu_zeros(monkeypatch):
    """the heads' real ensure() on a "cuda:0" device string (hip-like: ROCm torch says cuda) allocates on the CPU here"""
    real = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, device=None, **k: real(*a, **k))
    from kyojin_core.graph.ops import get_ops
    monkeypatch.setattr(get_ops("torch"), "same_device", lambda have, want: True)   # the head's cached (hnorm + 1) counts as on that device (no CUDA here)


def _glm_head():
    from kyojin_core.spec.heads.mtp_head import PackMTPHead
    h = object.__new__(PackMTPHead)                                         # the latent store's ensure(): {k, n}, whatever the backend says
    h.store, h.kpool, h.idx_hd = "latent", 0, 0
    h.kv_lora, h.rope_dim, h.state = 16, 8, {"kv": {"spec": {"kind": "kv"}}}
    return h


def _qwen4_head():
    from kyojin_core.spec.heads.mtp_head import PackMTPHead
    h = object.__new__(PackMTPHead)                                      # the stream store's ensure(): {kk, vv, n}
    h.store, h.idx_ratio, h.idx_hd, h.hc, h.H, h.w = "streams", 4, 8, 1, 8, {"hnorm": torch.zeros(8)}
    h.nkv, h.hd, h.state = 1, 8, {"kv": {"spec": {"kind": "kv"}}}
    h._hw = torch.ones(1, 1, 8)                                      # PackMTPHead.__init__ sets _hw; ensure() (re)fills it per device
    return h


def _static_be():
    be = CatRef("cpu")
    be.static_kv_ok = lambda n_head, n_kv, head_dim, window=0, sinks=None: True     # CudaGlmQwen / AttnKernels.static_kv_ok
    return be


def test_head_store_refusal_probes_the_real_store(monkeypatch):
    """BatchMTPDraft writes pad / chain rows by position: only a preallocated head KV can take them. Probed after the head's own ensure()"""
    _cpu_zeros(monkeypatch)
    W = weights()
    assert QM.head_store_refusal(_glm_head(), "cuda:0") is None      # GLM / qwen4_exp: their own static store, whatever the backend
    assert QM.head_store_refusal(_qwen4_head(), "cuda:0") is None
    q = QM.PackMTPHead(CatRef("cpu"), W, CFG)
    assert QM.head_store_refusal(q, "cuda:0") == QM.REFUSE_CAT and "static_kv" in QM.REFUSE_CAT     # empty: the backend grows it
    q.state["kv"].update(kk=torch.zeros(1, 3, 4), vv=torch.zeros(1, 3, 4))
    assert QM.head_store_refusal(q, "cpu") == QM.REFUSE_CAT          # a cat store already there
    q2 = QM.PackMTPHead(_static_be(), W, CFG)                            # a backend with a static KV store: the head preallocates its own
    assert QM.head_store_refusal(q2, "cuda:0") is None and QM.is_static_kv(q2.state["kv"])
    m = QM.PackMTPHead(CatRef("cpu"), W, CFG)                            # BatchMTPDraft backstop: graph mode refuses, eager passes
    m.state["kv"].update(kk=torch.zeros(1, 3, 4), vv=torch.zeros(1, 3, 4))
    with pytest.raises(ValueError, match="static_kv"):
        QM.BatchMTPDraft([QM.PackMTPDrafter(m, depth=2, graph=False)], graph=True)
    QM.BatchMTPDraft([QM.PackMTPDrafter(m, depth=2, graph=False)], graph=False)


@pytest.mark.parametrize("family,static,batch_ok,raises", [
    ("glm5_next", None, True, False),          # GLM + its MTP head, hip-like device, its own static head store: loads
    ("qwen3_5", True, True, False),            # PackMTPHead head on a backend with a static KV store (static_kv_ok)
    ("qwen4_exp", None, True, False),
    ("qwen3_5", None, True, True),             # PackMTPHead head on a capture-safe backend without static_kv_ok: refused at load
    ("qwen3_5", None, False, False),           # the engine will not batch-spec (not capture-safe / KYOJIN_BATCH_SPEC=0): nothing to refuse
])
def test_batch_engine_loads_at_slots_4(monkeypatch, family, static, batch_ok, raises):
    import types
    from kyojin_core.graph import sessions
    from kyojin_core.server.batch_engine import BatchGraphEngine
    _cpu_zeros(monkeypatch)
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_KIND", "KYOJIN_LOOKUP", "KYOJIN_SPEC_LOOKUP", "KYOJIN_GLM_MTP_TAP"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("kyojin_core.spec.graph_spec.spec_enabled", lambda: True)
    monkeypatch.setattr("kyojin_core.spec.binder.forced_kind", lambda: None)
    monkeypatch.setattr("kyojin_core.spec.lookup_mix.mix_asked", lambda: False)
    W = weights()
    mk = {"glm5_next": _glm_head, "qwen4_exp": _qwen4_head, "qwen3_5": lambda: QM.PackMTPHead(_static_be() if static else CatRef("cpu"), W, CFG)}[family]
    pool = types.SimpleNamespace(dev="cuda:0", _batch_spec_ok=lambda: batch_ok, spec_head=None)
    monkeypatch.setattr(sessions, "SessionPool", lambda *a, **k: pool)

    def bind(p, depth=None, fp16_kv=True):
        p.spec_head = (lambda: types.SimpleNamespace(m=mk()), ["hn"])
        return True
    monkeypatch.setattr(QM, "bind_spec_head", bind)

    class Built(Exception):
        pass
    monkeypatch.setattr(BatchGraphEngine, "__init__", lambda self, *a, **k: (_ for _ in ()).throw(Built()))
    mt = {"glm5_next": "glm5_next_moe", "qwen4_exp": "qwen4_exp", "qwen3_5": "qwen3_5_moe"}[family]
    g = types.SimpleNamespace(model_type=mt, outputs=(QM.TAP, "xr", "hn"), config={"num_hidden_layers": 2})
    pk = types.SimpleNamespace(spec_head=None, graph=g, backend=types.SimpleNamespace(dev="cuda:0"), weights=lambda n: None if ".layers.1." in n else torch.zeros(1), new_state=None)
    with pytest.raises(ValueError if raises else Built, match="static_kv" if raises else None):
        BatchGraphEngine.from_pack(pk, ctx=1024, slots=4)
