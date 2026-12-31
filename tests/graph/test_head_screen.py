# SPDX-License-Identifier: MIT
"""graph/head_screen: the two-stage output head (4-bit screen, exact logits of the rows left) against the full head, on the device backend of this host."""
import gc

import numpy as np
import pytest

from kyojin_core.graph import head_screen as HS
from kyojin_core.spec.state_iface import head_pick, in_head_pick

V, D = 32768 + 40, 512


def _mlx():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal")
    from kyojin_core.backends.mlx import MLXBackend
    return MLXBackend(), lambda a: mx.array(a), lambda a: mx.array(a).astype(mx.bfloat16), lambda t: np.array(t.astype(mx.float32))


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("GPU")
    from kyojin_core.backend import get_backend
    from kyojin_core.backends import foreign_quant_kernels as FQ
    if not hasattr(FQ._get_ext(), "portable_head_rescore"):
        pytest.skip("kyojin_ext")
    return (get_backend("rocm" if torch.version.hip else "cuda"), lambda a: torch.from_numpy(a).cuda(),
            lambda a: torch.from_numpy(a).cuda().to(torch.bfloat16), lambda t: t.float().cpu().numpy())


@pytest.fixture(params=[_mlx, _torch], ids=["mlx", "torch"])
def dev(request, monkeypatch):
    monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "1")
    return request.param()


def _head(seed=0):
    return (np.random.default_rng(seed).standard_normal((V, D)) * 0.02).astype(np.float32)


def _call(be, x, w, pick, softcap=0.0):
    with head_pick(pick):
        return be.lm_head(x, vocab=V, softcap=softcap, weight=w)


@pytest.mark.parametrize("rows", [1, 3, 8])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_same_token_as_the_full_head(dev, rows, softcap):
    be, arr, half, host = dev
    r, w = np.random.default_rng(rows), _head()
    x = arr((w[r.integers(0, V, rows)] * 60 + r.standard_normal((rows, D)) * 0.5).astype(np.float32))
    hw = half(w)
    full, got = host(_call(be, x, hw, False, softcap)), host(_call(be, x, hw, True, softcap))
    assert got.shape == full.shape == (rows, V) and (got != full).any()                  # the screened path ran
    assert (got.argmax(-1) == full.argmax(-1)).all()
    assert np.abs(got.max(-1) - full.max(-1)).max() <= 2e-2 * np.abs(full).max()


@pytest.mark.parametrize("temp, min_p", [(1.0, 0.005), (1.5, 0.005), (0.7, 0.05)])
def test_a_min_p_window_keeps_the_law(dev, temp, min_p):
    """the law after min-p of the window-screened head is the full head's, the best token too (greedy rows may share the pass)"""
    from types import SimpleNamespace

    from kyojin_core.spec.sampler import pick_window, target_probs
    be, arr, half, host = dev
    r, w = np.random.default_rng(7), _head()
    x = arr((w[r.integers(0, V, 8)] * np.linspace(5, 60, 8)[:, None] + r.standard_normal((8, D)) * 0.5).astype(np.float32))
    hw = half(w)
    sp = SimpleNamespace(temperature=temp, top_p=1.0, top_k=0, min_p=min_p, constraint=None, penalized=False)
    window = pick_window([None, SimpleNamespace(sp=sp)])
    assert window >= temp * np.log(1 / min_p)
    full, got = host(_call(be, x, hw, False)), host(_call(be, x, hw, window))
    assert (got != full).any() and (got.argmax(-1) == full.argmax(-1)).all()              # the screened path ran
    # a card's full head and the rescore add the same fp32 products in another order (a few ulps): a token that close to the cut may fall on either
    # side, so it is left out. A row the screen wrongly left at its 4-bit value moves the law by far more than the tolerance
    edge = np.abs(full - (full.max(-1, keepdims=True) - temp * np.log(1 / min_p))) <= 2e-5
    assert edge.sum() <= 8
    a, b = (np.where(edge, 0.0, target_probs(y, sp)) for y in (full, got))
    a, b = a / a.sum(-1, keepdims=True), b / b.sum(-1, keepdims=True)
    assert ((a > 0) == (b > 0)).all() and np.abs(a - b).max() <= 1e-5


def test_which_pickers_have_a_window():
    from types import SimpleNamespace

    from kyojin_core.spec.sampler import pick_window

    def pk(**kw):
        sp = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, constraint=None, penalized=False)
        return SimpleNamespace(sp=SimpleNamespace(**{**sp, **kw}))
    assert pick_window([None, None]) is True and pick_window([None, pk()]) == 6.0 and pick_window([pk(), pk(temperature=1.5)]) == 8.0
    for other in (pk(top_p=0.95), pk(min_p=0.0), pk(penalized=True), pk(constraint=object()), pk(temperature=2.0),
                  SimpleNamespace(sp=pk().sp, verify=None), SimpleNamespace()):
        assert pick_window([None, other]) is False


def test_a_window_is_part_of_the_capture_key_and_the_widest_nesting_wins(monkeypatch):
    from kyojin_core.spec.state_iface import head_window
    monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "1")
    with head_pick():
        greedy = HS.key()
    with head_pick(6.0):
        with head_pick():
            assert head_window() == 6.0 and HS.key() != greedy
        with head_pick(False):
            assert head_window() == 6.0
    assert not in_head_pick() and HS.key() == ()


@pytest.mark.parametrize("greedy, pick, window, want", [(True, None, False, 0.0), (False, None, 6.0, 6.0), (False, None, False, None),
                                                          (True, "min_p", False, 6.0), (True, "top_p", False, None)])
def test_a_sampled_stepper_verify_reads_the_window_or_the_full_head(greedy, pick, window, want):
    """want: the window the pass runs under, None = the full head. A sampled pass must never run under the best-token-only screen"""
    from types import SimpleNamespace

    from kyojin_core.spec.batch_runner import lone_verifier
    from kyojin_core.spec.state_iface import head_window
    from kyojin_core.spec.stepper_spec import EngineSpecMixin
    seen = []

    def step(toks, **kw):
        seen.append(head_window() if in_head_pick() else None)
        return np.zeros((1, 4))

    class Pick:
        def __init__(self, top_p):
            self.sp = SimpleNamespace(temperature=1.0, top_p=top_p, top_k=0, min_p=0.005, constraint=None, penalized=False)

        def __call__(self, lg):
            return 0
    if pick is None:
        eng = EngineSpecMixin.__new__(EngineSpecMixin)
        eng.st, eng.stats = SimpleNamespace(step=step), {}
        ver = eng._verifier(greedy=greedy, window=window)
    else:
        ver = lone_verifier(SimpleNamespace(st=None, fed=[]), lambda toks, g: (step(toks), None), None,
                            pick=Pick(1.0 if pick == "min_p" else 0.95), step=True)
    ver.run([None], [[1]], greedy)
    assert seen == [want] and not in_head_pick()


@pytest.mark.parametrize("rows", [1, 8])
def test_the_rescore_reads_the_rows_the_full_head_reads(rows):
    """a decode head that stages its rows in fp16 decides close tokens on the rounded rows: the exact products of the screen take the same ones"""
    be, arr, half, host = _torch()
    if "decode" not in be.DEVICE.head_steps:
        pytest.skip("the full head of this device reads the rows as they are")
    import os
    from unittest import mock
    r, w = np.random.default_rng(rows), _head()
    x = (w[r.integers(0, V, rows)] * 60 + r.standard_normal((rows, D)) * 0.5).astype(np.float32)
    rounded, hw = x.astype(np.float16).astype(np.float32), half(w)
    assert (x != rounded).any()
    with mock.patch.dict(os.environ, KYOJIN_HEAD_SCREEN="1"):
        for pick in (False, True):
            assert np.array_equal(host(_call(be, arr(x), hw, pick)), host(_call(be, arr(rounded), hw, pick))), pick


def test_a_card_without_room_for_the_copy_keeps_the_full_head(monkeypatch):
    be, arr, half, host = _torch()
    from kyojin_core.backends import caps
    monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "1")
    monkeypatch.setattr(caps, "alloc_free_bytes", lambda *a: V * D * 9 // 16)
    x, w = arr(np.random.default_rng(3).standard_normal((2, D)).astype(np.float32)), half(_head(3))
    assert np.array_equal(host(_call(be, x, w, True)), host(_call(be, x, w, False)))
    monkeypatch.setattr(caps, "alloc_free_bytes", lambda *a: 1 << 40)                      # the verdict of a weight does not move between two calls
    assert np.array_equal(host(_call(be, x, w, True)), host(_call(be, x, w, False)))


def test_a_flat_distribution_is_recomputed_whole(dev):
    """every vocab row the same up to 1e-3: nothing can be ruled out, so the row is the full head's"""
    be, arr, half, host = dev
    r = np.random.default_rng(5)
    w = (np.repeat(r.standard_normal((1, D)), V, 0) * 0.02).astype(np.float32)
    hw = half(w + _head(6) * 1e-3)
    x = arr(r.standard_normal((2, D)).astype(np.float32))
    full, got = host(_call(be, x, hw, False)), host(_call(be, x, hw, True))
    assert np.abs(got - full).max() <= 2.0 ** -7 * np.abs(full).max() + 1e-4


def test_only_a_pick_call_with_the_setting_is_screened(dev, monkeypatch):
    be, arr, half, host = dev
    w, x = half(_head()), arr(np.random.default_rng(1).standard_normal((1, D)).astype(np.float32))
    full = host(_call(be, x, w, False))
    monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "0")
    assert np.array_equal(host(_call(be, x, w, True)), full) and not be.__dict__.get("_head_screen")


def test_a_packed_head_is_served_by_its_own_product(dev):
    """a head that is not a plain 16-bit array (a quantised pack object, a dict of parts) under head_pick: no screen, no error"""
    from types import SimpleNamespace

    be, arr, half, host = dev
    x = arr(np.random.default_rng(2).standard_normal((1, D)).astype(np.float32))
    floats = (half(np.zeros((1, 1), np.float32)).dtype,)
    for w in (SimpleNamespace(shape=(V, D)), SimpleNamespace(dtype=None, shape=(V, D)), {"w": 1}, SimpleNamespace(dtype="exl3", shape=(V, D))):
        assert not HS.eligible(SimpleNamespace(weight=w, x=x, vocab=V), floats)


def test_unset_the_op_table_of_the_device_decides(monkeypatch):
    from types import SimpleNamespace

    import sys

    from kyojin_core import device
    for ops, on in ((SimpleNamespace(HEAD_SCREEN=True), True), (SimpleNamespace(), False)):
        monkeypatch.setattr(device, "_dev", SimpleNamespace(ops=ops))
        for v, want in ((None, on), ("1", True), ("0", False)):
            monkeypatch.delenv("KYOJIN_HEAD_SCREEN", raising=False)
            if v is not None:
                monkeypatch.setenv("KYOJIN_HEAD_SCREEN", v)
            assert not HS.wanted()
            with head_pick():
                assert HS.wanted() is want
    monkeypatch.delenv("KYOJIN_HEAD_SCREEN")
    monkeypatch.setattr(device, "_dev", None)                                            # the torch servers: on with ROCm
    torch = sys.modules.get("torch")
    with head_pick():
        assert HS.wanted() is bool(torch and getattr(torch.version, "hip", None))


def test_pick_flag_nests_and_can_be_off():
    with head_pick(False):
        assert not in_head_pick()
        with head_pick():
            assert in_head_pick()
    assert not in_head_pick()


def test_a_screened_capture_has_its_own_key(monkeypatch):
    from types import SimpleNamespace

    from kyojin_core.engine.graph_decode_ops import Round, window_free
    r = Round.__new__(Round)
    r.kind, r.execs, r.seg = "solo", [SimpleNamespace(state={})], [1]
    monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "1")
    full = r._caps()
    with head_pick():
        assert r._caps() != full and window_free(r._caps()) == window_free(full)
        monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "0")
        assert r._caps() == full


def test_a_batched_round_of_a_greedy_wave_has_its_own_key(monkeypatch):
    """N lanes: the round captured under head_pick is not the one a sampled wave reads its logits from"""
    from types import SimpleNamespace

    from kyojin_core.engine import graph_decode_ops as R
    monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "1")
    r = R.Round.__new__(R.Round)
    r.kind, r.execs, r.seg = "batch", [SimpleNamespace(state={}), SimpleNamespace(state={})], [1, 1]
    ex = SimpleNamespace(w=object(), state={})
    lanes = [SimpleNamespace(ex=ex), SimpleNamespace(ex=ex)]
    monkeypatch.setattr(R, "lane_ok", lambda ln: True)
    monkeypatch.setattr(R, "_program_inputs", lambda lanes: ((), ()))
    monkeypatch.setattr(R, "cap_sig", lambda lanes: ())
    rounds = R.CompiledRounds(SimpleNamespace())
    rounds.COMPILE = True
    plan = lambda: rounds._plan(lanes, (64, 64))[0]  # noqa: E731
    full = r._caps(), plan()
    with head_pick():
        assert r._caps() != full[0] and plan() != full[1]
        monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "0")
        assert (r._caps(), plan()) == full


def test_q4k_encoder_matches_the_host_decoder():
    torch = pytest.importorskip("torch")
    from kyojin_core.weights.ggml_dequant import dequant
    from kyojin_core.weights.q4k_encode import encode_rows
    w = torch.from_numpy(_head()[:300]).to(torch.bfloat16)
    w[3], w[4] = 0, w[4].abs()
    p, en, wn = encode_rows(torch, w, 128)
    got = np.asarray(dequant("Q4_K", p.numpy(), D)).reshape(300, D)
    assert np.allclose(np.linalg.norm(got - w.float().numpy(), axis=1), en.numpy(), atol=1e-6)
    assert en[3] == 0 and float((en / wn.clamp_min(1e-9)).max()) < 0.12


def test_heads_that_do_not_qualify():
    torch = pytest.importorskip("torch")
    from kyojin_core.graph.logits_op import HeadCall
    ok = lambda x, w, v=V: HS.eligible(HeadCall(x, v, 0.0, w), (torch.bfloat16, torch.float16))  # noqa: E731
    w = torch.empty(V, D, dtype=torch.bfloat16, device="meta")
    x = torch.empty(8, D, device="meta")
    assert ok(x, w) and not ok(x, w.float()) and not ok(x, w[:1000], 1000) and not ok(torch.empty(HS.max_rows() + 1, D, device="meta"), w)
    assert not ok(x[:, :500], w[:, :500]) and not ok(x, {"fmt": "affine4"})


def test_every_kind_of_round_keys_its_screened_capture(monkeypatch):
    from types import SimpleNamespace

    from kyojin_core.engine import graph_decode_ops as G
    monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "1")
    monkeypatch.setattr(G, "pos_tables", lambda: ())
    batch, arena = G.Round.__new__(G.Round), G.Round.__new__(G.Round)
    batch.kind, batch.execs, batch.seg = "batch", [SimpleNamespace(state={})] * 2, [1, 1]
    arena.kind, arena.arena, arena.N, arena.rows, arena.ctx_b = "arena", SimpleNamespace(version=1), 2, 1, 4096
    for r in (batch, arena):
        full = r._caps()
        with head_pick():
            assert r._caps() != full


@pytest.mark.parametrize("picks, screened", [((None, None), True), ((None, object()), False), ((None, "min_p"), True)])
def test_the_plain_round_asks_for_the_best_token_only_when_every_lane_is_greedy(monkeypatch, picks, screened):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from kyojin_core.backends.lane_store_torch import TorchLaneStore
    from kyojin_core.engine import pick
    seen = []
    law = SimpleNamespace(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, constraint=None, penalized=False)
    picks = [SimpleNamespace(sp=law) if p == "min_p" else p for p in picks]

    def forward(nxt):
        seen.append(in_head_pick())
        return {s: torch.zeros(4) for s in nxt}
    store = TorchLaneStore.__new__(TorchLaneStore)
    store.host = SimpleNamespace(pool=SimpleNamespace(decode_batch=forward), stats={}, _plain_rt={})
    monkeypatch.setattr(pick, "launch_rows", lambda picks, rows, probs, rs: (None, [0] * len(picks)))
    store.decode([SimpleNamespace(sid=i, nxt=1, pick=p) for i, p in enumerate(picks)])
    assert seen == [screened] and not in_head_pick()


def test_a_head_held_as_a_pack_handle_is_screened(monkeypatch):
    """an embedding table used as the head reaches the EXL3 block set as a pack handle: it is screened too, with the full head's token"""
    be, dev, w16, host = _torch()
    from types import SimpleNamespace
    from kyojin_core.backends.cuda.blocks_exl3_gdn_kda import StoredHead
    from kyojin_core.graph.logits_op import HeadCall
    monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "1")
    w = _head()
    own, table = SimpleNamespace(), w16(w)
    own.Wraw = lambda t: table
    x = dev(w[[5, 900, 32000]] * 3 + np.random.default_rng(1).standard_normal((3, D)).astype(np.float32) * 0.02)
    port = StoredHead(own)
    call = HeadCall(x, V, 0.0, SimpleNamespace(fmt="bf16", name="embed.weight", shape=(V, D)))
    with head_pick():
        got = HS.screened(port, call)
    assert got is not None and own._head_screen
    assert (host(got).argmax(-1) == host(x.float() @ table.float().T).argmax(-1)).all()


@pytest.mark.parametrize("rows", [1, 3])
def test_a_4_bit_draft_head_is_the_copy_of_the_screen(rows):
    """one 4-bit copy for the drafts and the screened trunk head; without room for it the drafts keep int8 rows"""
    be, arr, half, host = _torch()
    from kyojin_core.graph.device_dense import DeviceHead
    from kyojin_core.graph.logits_op import HeadCall
    r, w = np.random.default_rng(rows), _head(5)
    x, hw = arr((w[r.integers(0, V, rows)] * 60 + r.standard_normal((rows, D)) * 0.5).astype(np.float32)), half(w)
    qh = be.draft_head_q8(hw, V, bits=4)
    assert not isinstance(qh, tuple) and qh is DeviceHead(be).screen_copy(HeadCall(x, V, 0.0, hw))[0]
    full = host(_call(be, x, hw, False))
    got = host(be.draft_head_logits(x, qh))
    assert got.shape == (rows, V) and (got.argmax(-1) == full.argmax(-1)).all()
    assert np.linalg.norm(got - full) <= 0.12 * np.linalg.norm(full)
    assert isinstance(be.draft_head_q8(hw, V, bits=8), tuple)


@pytest.mark.parametrize("bits", [4, 8])
def test_a_draft_head_cut_to_its_first_rows_reads_them_in_place(bits):
    be, arr, half, host = _torch()
    r, w, n = np.random.default_rng(bits), _head(5), V // 2 // 256 * 256
    x = arr((w[r.integers(0, n, 1)] * 60 + r.standard_normal((1, D)) * 0.5).astype(np.float32))
    qh = be.draft_head_q8(half(w), V, bits=bits)
    torch = pytest.importorskip("torch")
    gc.collect()                                                 # an earlier test's garbage freed between the two reads moves the count
    used = torch.cuda.memory_allocated()
    cut = be.draft_head_rows(qh, n)
    assert torch.cuda.memory_allocated() == used
    got = host(be.draft_head_logits(x, cut))
    assert got.shape == (1, n) and (got == host(be.draft_head_logits(x, qh))[:, :n]).all()


def test_a_draft_head_without_room_for_the_copy_keeps_int8_rows(monkeypatch):
    be, arr, half, host = _torch()
    from kyojin_core.backends import caps
    monkeypatch.setattr(caps, "alloc_free_bytes", lambda *a: V * D * 9 // 16)
    assert isinstance(be.draft_head_q8(half(_head(6)), V, bits=4), tuple)


def test_a_top_k_law_needs_the_k_best_rows():
    from types import SimpleNamespace

    from kyojin_core.spec.sampler import HEAD_TOPK, pick_window
    from kyojin_core.spec.state_iface import HeadNeed, head_topk, head_window

    def pk(**kw):
        sp = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.005, constraint=None, penalized=False)
        return SimpleNamespace(sp=SimpleNamespace(**{**sp, **kw}))
    assert pick_window([None, pk()]) == HeadNeed(0.0, HEAD_TOPK)                                  # top_p < 1 under top_k
    assert pick_window([pk(), pk(top_p=1.0, top_k=0)]) == HeadNeed(6.0, HEAD_TOPK)                # beside a min-p draw
    assert pick_window([pk(min_p=0.0, top_p=1.0)]) == HeadNeed(0.0, HEAD_TOPK)
    assert pick_window([pk(top_p=1.0)]) == 6.0                                                    # the min-p window already holds it
    for other in (pk(top_k=0), pk(top_k=HEAD_TOPK + 1), pk(penalized=True)):
        assert pick_window([pk(), other]) is False
    with head_pick(HeadNeed(0.0, 64)):
        with head_pick(6.0):
            assert (head_window(), head_topk()) == (6.0, 64)
        assert (head_window(), head_topk()) == (0.0, 64)
    assert head_topk() == 0 and not in_head_pick()


@pytest.mark.parametrize("top_k, top_p, min_p", [(20, 0.95, 0.0), (64, 0.8, 0.005), (40, 1.0, 0.0)])
def test_a_top_k_screen_keeps_the_law(monkeypatch, top_k, top_p, min_p):
    """the law of a top-k draw over the screened head is the full head's: its k best logits are exact"""
    from types import SimpleNamespace

    from kyojin_core.spec.sampler import pick_window, target_probs
    monkeypatch.setenv("KYOJIN_HEAD_SCREEN", "1")
    be, arr, half, host = _torch()
    r, w = np.random.default_rng(11), _head()
    x = arr((w[r.integers(0, V, 4)] * np.linspace(5, 60, 4)[:, None] + r.standard_normal((4, D)) * 0.5).astype(np.float32))
    hw = half(w)
    sp = SimpleNamespace(temperature=1.0, top_p=top_p, top_k=top_k, min_p=min_p, constraint=None, penalized=False)
    full, got = host(_call(be, x, hw, False)), host(_call(be, x, hw, pick_window([SimpleNamespace(sp=sp)])))
    assert (got != full).any()                                                                    # the screened path ran
    kth = np.partition(full, V - top_k, axis=-1)[:, V - top_k][:, None]
    assert np.abs(got - full)[full >= kth].max() <= 1e-4
    a, b = (target_probs(y, sp) for y in (full, got))
    assert ((a > 0) == (b > 0)).all() and np.abs(a - b).max() <= 1e-4
