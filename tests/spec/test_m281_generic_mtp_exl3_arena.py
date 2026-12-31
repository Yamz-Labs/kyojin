# SPDX-License-Identifier: MIT
"""Regression tests for m281 generic fixes (all CPU, zero GPU / .so rebuild):
1. AdaptGate never gets poisoned by warm-eager / capture plain rounds (Round.last_replayed -> SessionPool._plain_replayed -> plain_ran steady=).
2. BatchGraphEngine._drop_bs restores pool.arena_plain_off even when _abad is set (per-set spec no longer owns the pool).
3. PackMTPHead / mtp_gqa honor mtp_input['depth'] when no explicit depth or KYOJIN_SPEC_DEPTH override is set.
4. gdn_batch(..., ArenaStates, rows>1) uses zero-copy address-table verify when delta_kernels advertises SESS_VERIFY and records fit/align.
5. qsa_block.arena_fold updates tail_k in place (no A.take/A.put) when T == 1 or '_trec' is absent.
6. coop_shared routes groups_fit blocks (e.g. 8x8=64 pairs) through exl3_rows.groups + event wait + fp32 combine while keeping coop below GROUPS_FROM.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import exl3_kernels as EK  # noqa: E402
from kyojin_core.backends import exl3_rows  # noqa: E402
from kyojin_core.backends.lane_store_torch import TorchLaneStore  # noqa: E402
from kyojin_core.engine.graph_decode_ops import Round  # noqa: E402
from kyojin_core.graph import exl3_experts as XE  # noqa: E402
from kyojin_core.graph import qsa_block as QB  # noqa: E402
from kyojin_core.graph import rec_rows  # noqa: E402
from kyojin_core.graph.arena import ArenaStates  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec.heads import mtp_gqa as MG  # noqa: E402
from kyojin_core.spec.heads import mtp_head as MH  # noqa: E402
from kyojin_core.spec.policy import AdaptGate  # noqa: E402
from kyojin_core.weights.exl3_stack import CB_MUL1  # noqa: E402


# ---- 1. P0: AdaptGate / Round.last_replayed / SessionPool._plain_replayed ---------------------------------------------------------------------------
def test_round_last_replayed_tracks_step_graph_result():
    class FakeOps:
        @staticmethod
        def feed(r, toks, poss, **kw):
            return list(poss)

    r = Round.__new__(Round)
    r.kind, r.o, r.execs, r.seg, r.rows = "batch", FakeOps(), [], [1], 1
    r._stage, r._estage, r.graphs, r.pool = [], None, True, None
    r._stage_rest = lambda rest: "k"
    steps = iter([((torch.zeros(1, 4), {}), False), ((torch.zeros(1, 4), {}), False), ((torch.zeros(1, 4), {}), True)])
    r._step_graph = lambda key, **kw: next(steps)

    r.run([1], [0])
    assert r.last_replayed is False
    r.run([2], [1])
    assert r.last_replayed is False
    r.run([3], [2])
    assert r.last_replayed is True

    def boom(key, **kw):
        raise RuntimeError("capture failed")

    r._step_graph = boom
    with pytest.raises(RuntimeError, match="capture failed"):
        r.run([4], [3])
    assert r.last_replayed is False


def test_round_last_replayed_false_on_capture_and_recapture_true_on_replay_and_swap(monkeypatch):
    from kyojin_core.engine import graph_decode_ops as gdo

    class FakeGraph:
        def replay(self):
            pass

    class FakeOps:
        @staticmethod
        def feed(r, toks, poss, **kw):
            return list(poss)

    monkeypatch.setattr(gdo, "capture_into", lambda o, g, fn, p, owner, states=None: (torch.zeros(1, 4), {}))
    r = Round.__new__(Round)
    r.kind, r.o, r.execs, r.seg, r.rows = "batch", FakeOps(), [], [1], 1
    r._stage, r._estage, r.graphs, r.pool, r._owner = [], None, True, object(), "test"
    r.warm, r.seen = 1, 0
    r.g = r.key = r.out = r.outs = None
    r.n_eager = r.n_replay = r.n_capture = r.n_swap = 0
    r._eager_keys, r._warm_keys, r._parked, r._oom_keys = set(), {}, {}, {}
    r._new_graph = lambda: FakeGraph()
    r._fence = lambda sync: None
    r._warm = lambda fn: fn()
    r._states = lambda: None
    r._eager = lambda: (torch.zeros(1, 4), {})
    cur_key = [("blk_k", 0, 1024)]
    r._caps = lambda: cur_key[0]
    r._stage_rest = lambda rest: cur_key[0]

    # 1. warm-eager (seen < warm, also warms key): last_replayed False
    r.run([1], [0])
    assert r.n_eager == 1 and r.n_capture == 0 and r.last_replayed is False
    # 2. capture round (n_capture 0 -> 1, _step_graph still returns replayed=True): last_replayed MUST be False
    r.run([1], [0])
    assert r.n_capture == 1 and r.n_replay == 1 and r.last_replayed is False
    # 3. pure replay: last_replayed True
    r.run([1], [1])
    assert r.n_capture == 1 and r.n_replay == 2 and r.last_replayed is True
    # 4. window bucket change -> _may_warm eager -> recapture (n_capture 1 -> 2): both last_replayed False
    cur_key[0] = ("blk_k", 0, 2048)
    r.run([1], [2])
    assert r.n_capture == 1 and r.last_replayed is False
    r.run([1], [2])
    assert r.n_capture == 2 and r.n_replay == 3 and r.last_replayed is False
    # 5. pure replay on new window: last_replayed True
    r.run([1], [3])
    assert r.n_capture == 2 and r.n_replay == 4 and r.last_replayed is True
    # 6. swap back to parked graph ("blk_k", 0, 1024): no new capture, last_replayed True
    cur_key[0] = ("blk_k", 0, 1024)
    r.run([1], [4])
    assert r.n_capture == 2 and r.n_swap == 1 and r.n_replay == 5 and r.last_replayed is True


def test_session_pool_plain_replayed_gates_adapt_gate_steady(monkeypatch):
    class FakeBG:
        def __init__(self, execs):
            self.execs = execs
            self.g = object()
            self.seq = iter([False, False, False, False, True, True, True])
            self.last_replayed = False

        def run(self, toks, poss):
            self.last_replayed = next(self.seq)
            return torch.zeros(len(toks), 4)

        def outputs(self):
            return {}

        def inputs_stay(self):
            return True

    import kyojin_core.backends.cuda.graph_decode as gd
    monkeypatch.setattr(gd, "BatchGraphDecode", FakeBG)
    monkeypatch.setattr(SessionPool, "_graph_ok", lambda self, n=None: True)
    monkeypatch.setattr(SessionPool, "_extract_taps", lambda self, ex, out: None)

    pool = SessionPool.__new__(SessionPool)
    pool.__dict__.update(
        be=None,
        sess={1: {"ex": SimpleNamespace(state={}), "pos": 0, "logits": None},
              2: {"ex": SimpleNamespace(state={}), "pos": 0, "logits": None}},
        max_ctx=64, max_sessions=4, dev="cpu", _bg=None, _bg_seen={},
    )
    pool._arena_decode = lambda sids, nxt, toks=None: None

    gate = AdaptGate(clock=lambda: 0.0)
    host = SimpleNamespace(pool=pool, _bs_gates={"adapt": gate}, _bs_wait=(None, 0))
    store = TorchLaneStore(host)
    dec = [SimpleNamespace(sid=1, dr=object(), pick=None), SimpleNamespace(sid=2, dr=object(), pick=None)]

    # 3 warm-eager + 1 capture rounds at 75 ms must NOT poison AdaptGate.t_plain
    for _ in range(4):
        pool.decode_batch({1: 5, 2: 6})
        assert pool._plain is None and pool._plain_replayed is False
        store.plain_ran(dec, 75.0)
    assert gate.ad[2]["t_plain"] is None

    # 3 true graph replay rounds at 14.4 ms price t_plain accurately
    for _ in range(3):
        pool.decode_batch({1: 5, 2: 6})
        assert pool._plain is not None and pool._plain_replayed is True
        store.plain_ran(dec, 14.4)
    assert gate.ad[2]["t_plain"] == pytest.approx(0.0144)


def test_arena_decode_sets_plain_only_on_replay(monkeypatch):
    class FakeAG:
        def __init__(self, ex, ar, B):
            self.g = object()
            self.seq = iter([False, True])
            self.last_replayed = False

        def run(self, toks, poss):
            self.last_replayed = next(self.seq)
            return torch.zeros(len(toks), 4)

        def outputs(self):
            return {}

        def inputs_stay(self):
            return True

    import kyojin_core.backends.cuda.graph_decode as gd
    monkeypatch.setattr(gd, "ArenaGraphDecode", FakeAG)
    ar = SimpleNamespace(slot={1: 0, 2: 1})
    pool = SessionPool.__new__(SessionPool)
    pool.__dict__.update(
        sess={1: {"ex": SimpleNamespace(state={}, rope_delta=0), "pos": 0, "logits": None},
              2: {"ex": SimpleNamespace(state={}, rope_delta=0), "pos": 0, "logits": None}},
        max_ctx=64, max_sessions=4, dev="cpu", _ag={},
    )
    pool.arena_get = lambda sids: ar
    pool.arena_arm = lambda sids: None
    pool.arena_adopt = lambda a, s, ex: True
    pool._extract_taps = lambda ex, out: None

    pool._arena_decode([1, 2], {1: 1, 2: 2})
    assert pool._plain is None and pool._plain_replayed is False
    pool._arena_decode([1, 2], {1: 1, 2: 2})
    assert pool._plain is not None and pool._plain_replayed is True


def test_drop_bs_restores_arena_plain_off_even_with_abad():
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    eng.pool = SimpleNamespace(arena_plain_off=True)
    eng._abad = "head KV arena needs 0.39 GiB, free 1.78 GiB (margin 1.5)"
    eng._bs = {"arena": False}
    eng._mark_dead = lambda: None
    eng._empty_cache = lambda: None
    eng._drop_bs()
    assert eng._bs is None
    assert eng.pool.arena_plain_off is False
    assert eng._abad.startswith("head KV arena")


# ---- 2. Item 1: mtp_input["depth"] honored in PackMTPHead / mtp_gqa --------------------------------------------------------------------------------
def _fake_mtp_head_cls(default_depth):
    class FakePackMTPHead:
        def __init__(self, be, W, cfg, kind="gqa", fp16_kv=None):
            self.be, self.W, self.cfg, self.kind, self.fp16_kv = be, W, cfg, kind, fp16_kv
            self.default_depth = default_depth
            self.D = 16
            self.state = {}
            self.max_ctx = None
    return FakePackMTPHead


def test_mtp_gqa_honors_mtp_input_depth_and_precedence(monkeypatch):
    from kyojin_core.graph.builders import hf_hybrid

    # Verify real build_qwen4_exp_mtp sets mtp_input['depth'] == 1
    q4_cfg = {
        "num_hidden_layers": 1, "hidden_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 8, "num_experts": 2, "num_experts_per_tok": 1, "vocab_size": 32, "intermediate_size": 16,
        "layer_types": ["full_attention"],
    }
    q4_mtp = hf_hybrid.build_qwen4_exp_mtp(q4_cfg)
    assert q4_mtp.config["mtp_input"]["depth"] == 1
    # Verify real PackMTPHead reads io["depth"] from MTP_LAYERS
    fake_graph = SimpleNamespace(
        config={"mtp_input": {"embed": "e", "enorm": "en", "hnorm": "hn", "fc": "fc", "head": "h", "eps": 1e-6, "vocab": 16, "depth": 1}},
        states={"kv": {"kind": "kv", "n_kv": 1, "head_dim": 8}},
        nodes=[SimpleNamespace(block="attn_gqa", params={"n_head": 1}, weights={})],
        outputs=("y",),
        weight_names=lambda optional=False: set(),
    )
    monkeypatch.setitem(hf_hybrid.MTP_LAYERS, "fake_d1", lambda c, has: fake_graph)
    monkeypatch.setattr(MH, "missing_weights", lambda g, io, has: [])
    monkeypatch.setattr(MH, "packed_copy", lambda be, w, v: None)
    monkeypatch.setattr(MH, "draft_head", lambda w, v: (w, v))
    monkeypatch.setattr(MH, "mtp_weight_offset", lambda cfg, W: 0.0)
    monkeypatch.setattr(MH, "_layer_config", lambda kind, cfg: {"hidden_size": 16})
    head_real = MH.PackMTPHead(SimpleNamespace(), lambda n: torch.zeros(1), {}, "fake_d1")
    assert head_real.default_depth == 1

    # bind_spec_head, pack_mtp_drafter, auto_drafter precedence: explicit > KYOJIN_SPEC_DEPTH > io["depth"] > mtp_default_depth
    monkeypatch.setattr(MG, "pack_mtp_kind", lambda g, w: ("hc_qsa_moe", None))
    monkeypatch.setattr(MG, "PackMTPHead", _fake_mtp_head_cls(1))
    monkeypatch.delenv("KYOJIN_SPEC_DEPTH", raising=False)
    pool = SimpleNamespace(g=SimpleNamespace(outputs=("xr",), config={}), w={}, be=SimpleNamespace(dev="cpu"), max_ctx=128, plan_ctx=128)
    assert MG.bind_spec_head(pool) is True
    assert pool.spec_head[0]().depth == 1

    monkeypatch.setenv("KYOJIN_SPEC_DEPTH", "2")
    assert MG.bind_spec_head(pool) is True
    assert pool.spec_head[0]().depth == 2
    assert MG.pack_mtp_drafter(pool.g, pool.be, pool.w).depth == 2

    assert MG.bind_spec_head(pool, depth=4) is True
    assert pool.spec_head[0]().depth == 4
    assert MG.pack_mtp_drafter(pool.g, pool.be, pool.w, depth=4).depth == 4

    monkeypatch.delenv("KYOJIN_SPEC_DEPTH", raising=False)
    assert MG.pack_mtp_drafter(pool.g, pool.be, pool.w).depth == 1
    ex = SimpleNamespace(g=pool.g, be=pool.be, w=pool.w)
    assert MG.auto_drafter(ex).depth == 1

    # Fallback to mtp_default_depth when io has no depth
    monkeypatch.setattr(MG, "PackMTPHead", _fake_mtp_head_cls(None))
    assert MG.bind_spec_head(pool) is True
    assert pool.spec_head[0]().depth == 3


# ---- 3. Item 2: zero-copy ArenaStates verify in gdn_batch and qsa_block.arena_fold ------------------------------------------------------------------
def test_kda_triton_source_exposes_sess_verify_tables():
    src = Path(__file__).resolve().parents[2] / "kyojin_core" / "backends" / "kda_triton.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    assigns = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "SESS_VERIFY"}
    assert assigns == {"SESS_VERIFY": True}
    defs = {n.name: [a.arg for a in n.args.args] for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "h_rec_table" in defs["kda_conv_norm_step"]
    assert "rec_tables" in defs["kda_recurrence"]


def test_gdn_batch_arena_verify_zero_copy_address_tables(monkeypatch):
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.spec.kda_rec import xrec_width

    B, R, S1, nk, nv, dk, dv = 2, 4, 4, 2, 4, 8, 8
    C = 2 * nk * dk + nv * dv
    seen = {}

    class FakeKT:
        SESS_VERIFY = True

        @staticmethod
        def kda_conv_norm_step(mixed, h0, taps, n_k, n_v, dk_, dv_, h_rec=None, table=None, h_rec_table=None):
            seen["conv"] = (tuple(mixed.shape), tuple(h0.shape), tuple(h_rec.shape), table.tolist(), h_rec_table.tolist())
            return torch.zeros(B * R, n_v, dk_), torch.zeros(B * R, n_v, dk_), torch.zeros(B * R, n_v, dv_)

        @staticmethod
        def kda_recurrence(S0, q, k, v, g, beta, s_rec=None, x_rec=None, table=None, keep=None, rec_tables=None):
            seen["rec"] = (tuple(S0.shape), tuple(s_rec.shape), tuple(x_rec.shape), table.tolist(),
                           rec_tables[0].tolist(), rec_tables[1].tolist())
            return torch.zeros(B * R, nv, dv)

        @staticmethod
        def kda_gated_rmsnorm(out, z, norm, eps, dtype, gate_sigmoid=True, rows_of=None):
            seen["norm"] = rows_of
            return torch.zeros(B * R, nv * dv, dtype=dtype)

    class FakeBe:
        OPS = get_ops("torch")
        gdn_inplace = False

        @staticmethod
        def delta_kernels(x, dk_, dv_):
            return FakeKT

        @staticmethod
        def linear(x, weight):
            return x

    monkeypatch.setattr(rec_rows, "gdn_proj", lambda be, x, *a: (
        torch.zeros(B * R, C), torch.zeros(B * R, nv * dv), torch.zeros(B * R, nv), torch.zeros(B * R, nv)
    ))
    monkeypatch.setattr(rec_rows, "arena_delta_rows", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not copy via arena_delta_rows")))

    tensors = {
        "hist": torch.zeros(S1, 3, C),
        "S": torch.zeros(S1, nv, dk, dv),
        "_hrec": torch.zeros(S1, R, 3, C),
        "_srec": torch.zeros(S1, 1, nv, dk, dv),
        "_xrec": torch.zeros(S1, R, xrec_width(nv, dk, dv)),
    }
    class NoCopyArena(ArenaStates):
        def take(self, k):
            raise AssertionError(f"unexpected A.take({k})")

        def put(self, k, v):
            raise AssertionError(f"unexpected A.put({k})")

    slots = torch.tensor([2, 0], dtype=torch.int32)
    A = NoCopyArena("gdn", tensors, slots)

    x = torch.zeros(B * R, 16)
    y = rec_rows.gdn_batch(FakeBe(), x, states=A, rows=R, n_k=nk, n_v=nv, dk=dk, dv=dv, conv_k=4, eps=1e-6,
                           qkv=None, z=None, a=None, b=None, conv=torch.zeros(C, 4), A_log=None, dt_bias=None,
                           norm=torch.zeros(dv), o=None, gate_act="sigmoid")
    assert y.shape == (B * R, nv * dv)
    assert seen["conv"] == ((B * R, C), (3, C), (R, 3, C), A.addresses("hist").tolist(), A.addresses("_hrec").tolist())
    assert seen["rec"] == ((nv, dk, dv), (1, nv, dk, dv), (R, xrec_width(nv, dk, dv)), A.addresses("S").tolist(),
                           A.addresses("_srec").tolist(), A.addresses("_xrec").tolist())
    assert seen["norm"] == R
    assert A.t["_marks"] == {"_xg": True, "_xk": "triton"}


def test_gdn_batch_arena_verify_falls_back_when_records_short_or_unaligned(monkeypatch):
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.spec.kda_rec import xrec_width

    B, R, S1, nk, nv, dk, dv = 2, 4, 3, 2, 4, 8, 8
    C = 2 * nk * dk + nv * dv
    W = xrec_width(nv, dk, dv)
    fell_back = []

    class FakeKT:
        SESS_VERIFY = True

    class FakeBe:
        OPS = get_ops("torch")
        gdn_inplace = False
        delta_kernels = staticmethod(lambda x, dk_, dv_: FakeKT)
        linear = staticmethod(lambda x, weight: x)

    monkeypatch.setattr(rec_rows, "gdn_proj", lambda be, x, *a: (
        torch.zeros(B * R, C), torch.zeros(B * R, nv * dv), torch.zeros(B * R, nv), torch.zeros(B * R, nv)
    ))
    monkeypatch.setattr(rec_rows, "arena_delta_rows", lambda *a, **k: fell_back.append(1) or torch.zeros(B * R, nv * dv))

    def run_case(tensors):
        fell_back.clear()
        A = ArenaStates("gdn", tensors, torch.tensor([0, 1], dtype=torch.int32))
        rec_rows.gdn_batch(FakeBe(), torch.zeros(B * R, 16), states=A, rows=R, n_k=nk, n_v=nv, dk=dk, dv=dv, conv_k=4,
                           eps=1e-6, qkv=None, z=None, a=None, b=None, conv=torch.zeros(C, 4), A_log=None, dt_bias=None,
                           norm=torch.zeros(dv), o=None, gate_act="sigmoid")
        assert fell_back == [1]

    base = lambda: {
        "hist": torch.zeros(S1, 3, C), "S": torch.zeros(S1, nv, dk, dv),
        "_hrec": torch.zeros(S1, R, 3, C), "_srec": torch.zeros(S1, 1, nv, dk, dv), "_xrec": torch.zeros(S1, R, W),
    }
    # short _hrec
    t1 = base()
    t1["_hrec"] = torch.zeros(S1, 2, 3, C)
    run_case(t1)
    # wrong _xrec width
    t2 = base()
    t2["_xrec"] = torch.zeros(S1, R, W + 16)
    run_case(t2)
    # wrong _hrec shape
    t3 = base()
    t3["_hrec"] = torch.zeros(S1, R, 3, C + 16)
    run_case(t3)
    # wrong _srec shape
    t4 = base()
    t4["_srec"] = torch.zeros(S1, 1, nv, dk, dv + 16)
    run_case(t4)
    # 16-byte aligned but NOT 64-byte (16-element fp32) aligned _xrec base pointer
    raw = torch.zeros(S1 * R * W + 4)
    assert raw.data_ptr() % 64 == 0
    t5 = base()
    t5["_xrec"] = raw[4:4 + S1 * R * W].view(S1, R, W)
    assert t5["_xrec"].data_ptr() % 16 == 0 and t5["_xrec"].data_ptr() % 64 != 0
    run_case(t5)


@pytest.mark.parametrize("T,with_trec,expect_inplace", [(1, False, True), (1, True, True), (2, False, True), (2, True, False)])
def test_qsa_arena_fold_zero_copy_when_no_trec_needed(T, with_trec, expect_inplace):
    from kyojin_core.backends.torch_ref import TorchRef

    torch.manual_seed(0)
    S1, N, R, hd = 4, 2, 4, 8
    tail0 = torch.randn(S1, R, hd)
    blk0 = torch.zeros(S1, 8, hd)
    slots = torch.tensor([2, 0], dtype=torch.int32)
    k_raw = torch.randn(N * T, hd)
    k_norm = torch.randn(hd)
    pos = torch.tensor([[4 + t for t in range(T)], [8 + t for t in range(T)]], dtype=torch.long)
    ops = TorchRef().qsa_ops(k_raw)

    calls = []

    class SpyArena(ArenaStates):
        def take(self, k):
            calls.append(("take", k))
            return super().take(k)

        def put(self, k, v):
            calls.append(("put", k))
            return super().put(k, v)

    ref_t = {"tail_k": tail0.clone(), "blk_k": blk0.clone()}
    if with_trec:
        ref_t["_trec"] = torch.zeros(S1, T, R, hd)
    ref_A = ArenaStates("qsa", ref_t, slots)
    t_got = {"tail_k": tail0.clone(), "blk_k": blk0.clone()}
    if with_trec:
        t_got["_trec"] = torch.zeros(S1, T, R, hd)
    A = SpyArena("qsa", t_got, slots)
    # Run reference via explicit take/put
    tails = ref_A.take("tail_k")
    flat = tails.reshape(N * R, hd)
    base = ops.arange(0, N, ops.device_of(k_raw)) * R
    kf = k_raw.float().reshape(N, T, hd)
    kw = 1.0 + k_norm.float()
    for t in range(T):
        p = pos[:, t]
        flat = ops.put_rows(flat, kf[:, t], base + p % R, 0)
        at = base[:, None] + (p[:, None] - (R - 1) + ops.arange(0, R, ops.device_of(k_raw))[None, :]) % R
        rows = ops.gather(flat, at.reshape(-1), 0).reshape(N, R, hd)
        ref_A.put_at("blk_k", p // R, ops.rope_at(ops.rms(ops.mean_axis(rows, 1), 1e-6) * kw, p - (R - 1), 4, 1e4))
        if t < T - 1 and with_trec:
            ref_A.record("_trec", t, flat.reshape(N, R, hd))
    ref_A.put("tail_k", flat.reshape(N, R, hd))

    QB.arena_fold(ops, A, k_raw, k_norm, pos, r=R, hd=hd, rope_dim=4, rope_base=1e4, eps=1e-6)
    torch.testing.assert_close(t_got["tail_k"], ref_t["tail_k"])
    torch.testing.assert_close(t_got["blk_k"], ref_t["blk_k"])
    if with_trec and T > 1:
        torch.testing.assert_close(t_got["_trec"], ref_t["_trec"])
    if expect_inplace:
        assert calls == []
    else:
        assert calls == [("take", "tail_k"), ("put", "tail_k")]


# ---- 4. Item 3: coop_shared routes groups_fit blocks through exl3_rows.groups ------------------------------------------------------------------------
@pytest.mark.parametrize("R,topk,gated,expect_groups", [(8, 8, True, True), (8, 8, False, True), (2, 8, True, False)])
def test_coop_shared_routes_groups_fit_through_exl3_groups(monkeypatch, R, topk, gated, expect_groups):
    H, I = 128, 128
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(XE, "is_hip", lambda: False)
    monkeypatch.setattr(XE, "is_exl3_stack", lambda t: True)
    monkeypatch.setattr(exl3_rows, "groups_lib", lambda: object())
    monkeypatch.setattr(exl3_rows, "experts_lib", lambda: object())

    t = tuple(torch.arange(8, dtype=torch.long) for _ in range(3))
    stk = SimpleNamespace(groups=[(4.0, 4.0)], H=H, I=I, cbk=CB_MUL1, dec_ok=True, dev="cpu", tabs={"g": t, "u": t, "d": t})
    x = torch.ones(R, H, dtype=torch.float16)
    sel = torch.zeros(R, topk, dtype=torch.long)
    w = torch.ones(R, topk, dtype=torch.float16)
    sh_val = torch.full((R, H), 2.0, dtype=torch.float32)
    routed_val = torch.full((R, H), 3.0, dtype=torch.float32)
    gw_src = torch.full((H,), 0.0, dtype=torch.float16) if gated else None
    calls = []

    class FakeOp:
        def __init__(self, kin, nout):
            self.kin, self.nout, self.inner = kin, nout, SimpleNamespace()

    fake_ek = SimpleNamespace(
        dec_moe_supported=lambda device=None: True,
        _all_exl3=lambda *a: True,
        get_expert_stack=lambda *a, **k: stk,
        coop_eligible=lambda *a: True,
        _state=lambda owner: {"kernel": 0},
        _op=lambda owner, weight: FakeOp(H, I) if weight in ("sg", "su") else FakeOp(I, H),
        _forked=lambda st, key, dev, fn: (sh_val, SimpleNamespace(id="ev")),
        _wait=lambda done, dev: calls.append(("wait", done.id)),
        _ws=lambda dev: (None, None, {}),
        half_w=lambda t_: t_.to(torch.float16),
        moe_experts_coop=lambda *a, **k: calls.append(("coop", k["sh_event"].id)) or (routed_val + sh_val).to(k["out_dtype"]),
    )
    monkeypatch.setattr(XE.kext, "load_ext", lambda: SimpleNamespace(exl3_moe_coop=object()))
    monkeypatch.setattr(exl3_rows, "groups", lambda *a, **k: calls.append("groups") or routed_val.clone())

    y = XE.coop_shared(fake_ek, SimpleNamespace(dev="cpu"), x, sel, w, gate="eg", up="eu", down="ed",
                       sh_gate="sg", sh_up="su", sh_down="sd", sh_scalar=gw_src)
    assert y.shape == (R, H) and y.dtype == torch.float16
    if expect_groups:
        assert calls == ["groups", ("wait", "ev")]
        # gw_src == 0 -> sigmoid(0) == 0.5 -> 3.0 + 2.0 * 0.5 == 4.0; ungated -> 3.0 + 2.0 == 5.0
        want = 4.0 if gated else 5.0
        assert torch.allclose(y, torch.full((R, H), want, dtype=torch.float16))
    else:
        assert calls == [("coop", "ev")]
        assert exl3_rows.GROUPS_FROM == 64


def test_expert_rows_groups_only_skips_small_experts_kernel(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(exl3_rows, "groups_lib", lambda: object())
    monkeypatch.setattr(exl3_rows, "experts_lib", lambda: object())
    monkeypatch.setattr(exl3_rows, "experts", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should be skipped")))
    t = tuple(torch.arange(8, dtype=torch.long) for _ in range(3))
    stk = SimpleNamespace(groups=[(4.0, 4.0)], H=128, I=128, cbk=CB_MUL1, tabs={"g": t, "u": t, "d": t})
    assert XE.expert_rows(stk, torch.zeros(2, 128, dtype=torch.float16), torch.zeros(2, 8, dtype=torch.long),
                          torch.zeros(2, 8, dtype=torch.float16), {}, 0.0, groups_only=True) is None
