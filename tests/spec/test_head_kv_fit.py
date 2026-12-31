"""The spec head's own KV is counted per slot like the trunk KV: in the start-up ctx fit (GraphSpec._reserve holds it at warm-up, so a warm-up
OOM -> server/fit.py fit search covers it) and in the batch admission (spec_fits_delta). Before, the head grew per request after the warm-up."""
import types

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.server import fit as F
from kyojin_core.spec import batch_spec as BS
from kyojin_core.spec.graph_spec import GraphSpec
from kyojin_core.spec.heads import mtp_gqa as QM

TRUNK_BPT, HEAD_BPT = 1000, 250                     # bytes per position


class Budget:
    def __init__(self, total):
        self.total, self.held = total, {}

    def take(self, who, nbytes):
        self.held[who] = max(self.held.get(who, 0), nbytes)        # static buffers: sized once to the largest request
        if sum(self.held.values()) > self.total:
            self.held.pop(who)
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (test budget)")


def engine(monkeypatch, budget):
    """GraphSpec._reserve on a fake device: the trunk and the head take their bytes from one budget; a fresh warm-up frees both"""
    import kyojin_core.backends.cuda.graph_decode as GD
    monkeypatch.setattr(GD, "reserve", lambda ex, rows, lazy=None: budget.take("trunk", rows * TRUNK_BPT))
    gs = object.__new__(GraphSpec)
    gs.ex, gs.vdepth = object(), 3
    gs.dr = types.SimpleNamespace(reserve=lambda rows: budget.take("head", rows * HEAD_BPT), kv_bytes_per_token=lambda: HEAD_BPT)

    def attempt(n):                                  # graph_engine._warm: fresh session, single-session pool floor = max_ctx, warm-up
        budget.held.clear()
        gs.reserve_floor = n
        gs._reserve(64)
    return gs, attempt


def test_fit_refuses_a_ctx_that_only_fits_without_the_head_kv(monkeypatch):
    ctx = 64 * 1024
    budget = Budget(TRUNK_BPT * (ctx + 4) + 1000)    # the trunk KV alone fits at ctx, trunk + head does not
    gs, attempt = engine(monkeypatch, budget)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        attempt(ctx)                                 # the warm-up at the requested ctx fails ...
    fit = F.fit_ctx(attempt, ctx)                    # ... and the fit search lands where trunk + head fit
    assert fit is not None and fit < ctx
    assert (fit + 4) * TRUNK_BPT + (fit + 5) * HEAD_BPT <= budget.total
    assert (fit + 1024 + 4) * TRUNK_BPT + (fit + 1024 + 5) * HEAD_BPT > budget.total
    serve, msg = F.startup_decision({"ctx": ctx, "error": "OOM", "oom": True, "fit": fit}, explicit=True)
    assert not serve and f"use -c <= {fit}" in msg


def test_reserve_sizes_the_head_with_the_trunk_floor(monkeypatch):
    budget = Budget(10 ** 12)
    gs, attempt = engine(monkeypatch, budget)
    attempt(32768)
    assert budget.held == {"trunk": (32768 + 4) * TRUNK_BPT, "head": (32768 + 5) * HEAD_BPT}


def q27_like(n_kv_cap):
    cfg = {"layer_types": ["linear_attention"] * 3 + ["full_attention"], "linear_num_value_heads": 4, "linear_key_head_dim": 8,
           "linear_value_head_dim": 8, "num_key_value_heads": 2, "head_dim": 16, "num_hidden_layers": 4}
    return types.SimpleNamespace(config=cfg), types.SimpleNamespace(state={"gdn": {"rec": torch.zeros(1, 4, 4, 8, 8)},
                                                                          "attn": {"kk": torch.zeros(2, n_kv_cap, 16)}})


def test_batch_admission_counts_the_head_kv(monkeypatch):
    g, ex = q27_like(1 << 20)                        # the trunk KV already holds every row: only the head grows
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    free = int(0.75 * 2 ** 30) + 100 * 1024 * HEAD_BPT     # margin + the head KV of 100K rows
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free, free))
    head = types.SimpleNamespace(kv_bytes_per_token=lambda: HEAD_BPT, kv_rows=lambda: 0)
    assert BS.spec_fits_delta(g, [(ex, 90_000, head)], 3)
    assert not BS.spec_fits_delta(g, [(ex, 110_000, head)], 3)
    assert BS.spec_fits_delta(g, [(ex, 110_000)], 3)       # without the head term it would be admitted
    held = types.SimpleNamespace(kv_bytes_per_token=lambda: HEAD_BPT, kv_rows=lambda: 120_000)
    assert BS.spec_fits_delta(g, [(ex, 110_000, held)], 3)  # a head that already holds the rows needs nothing more


def test_head_kv_bytes_per_token(monkeypatch):
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    m = object.__new__(QM.PackMTPHead)
    m.store, m.ctx = "keys", None
    m.be, m.nkv, m.hd, m.fp16_kv = types.SimpleNamespace(dev="cuda"), 4, 256, None
    m.state = {"kv": {}}
    assert m.kv_bytes_per_token() == 4096 and m.kv_rows() == 0            # Q27 head, default fp16: the 4096 B/token measured on the RTX
    m.fp16_kv = False                                                     # an explicit packed head KV
    assert m.kv_bytes_per_token() == 1152                                 # k4v4 packed store: the 1152 B/token measured
    dr = QM.PackMTPDrafter.__new__(QM.PackMTPDrafter)
    dr.m = m
    assert dr.kv_bytes_per_token() == 1152 and QM.head_kv_growth(dr, 10) == 11520
    assert QM.head_kv_growth(object(), 10) == 0                           # a head without its own KV


@pytest.mark.parametrize("bound_head", [True, False], ids=["spec_head", "pack_head"])
@pytest.mark.parametrize("sessions,floor_env,want_max", [(1, "", True), (2, "", False), (2, "max", True)])
def test_single_session_pool_floors_every_graphspec_at_max_ctx(monkeypatch, bound_head, sessions, floor_env, want_max):
    """the Q27 pack head comes through greedy_decoder (pool.spec_head is None): it used to keep reserve_floor 0, so the 1-slot warm-up sized the
    KV for the warm prompt only and every longer request regrew it (245K: +5.7 GiB at request 3, OOM). Both branches get the floor now."""
    import kyojin_core.backends.cuda.graph_decode as GD
    import kyojin_core.spec.graph_spec as GSM
    from kyojin_core.graph.sessions import SessionPool
    monkeypatch.setenv("KYOJIN_SESSION_FLOOR", floor_env)
    monkeypatch.setattr(GSM, "spec_enabled", lambda: True)
    budget = Budget(10 ** 12)
    monkeypatch.setattr(GD, "reserve", lambda ex, rows, lazy=None: budget.take("trunk", rows * TRUNK_BPT))
    head = types.SimpleNamespace(reserve=lambda rows: budget.take("head", rows * HEAD_BPT), depth=3)

    def make(ex, dr):
        gs = object.__new__(GraphSpec)
        gs.ex, gs.dr, gs.vdepth, gs.reserve_floor = ex, dr, 3, 0
        return gs
    monkeypatch.setattr(GSM, "GraphSpec", lambda ex, dr, taps, depth=None: make(ex, dr))
    monkeypatch.setattr(GSM, "greedy_decoder", lambda ex: make(ex, head))
    pool = object.__new__(SessionPool)
    pool.sess, pool.max_ctx, pool.max_sessions = {0: {"ex": object()}}, 65536, sessions
    pool.spec_head = (lambda: head, []) if bound_head else None
    gs = pool.decoder(0)
    assert gs.reserve_floor == (65536 if want_max else 0)
    gs._reserve(64)                                  # what the warm-up reserves
    rows = 65536 if want_max else 64
    assert budget.held == {"trunk": (rows + 4) * TRUNK_BPT, "head": (rows + 5) * HEAD_BPT}


def test_max_ctx_reserve_has_no_slack_past_the_context():
    """GPU (Q27, -c 33280): the warm-up reserve of max_ctx + 4 rows got live_cap's ~12 % slack -> 36864 rows. Now bounded by max_ctx + 16, page-rounded."""
    from kyojin_core.backends.torch_graph_decode_ops import TorchDecodeOps
    grow_kk = TorchDecodeOps.grow_kk
    st = {"kk": torch.zeros(1, 8, 2), "vv": torch.zeros(1, 8, 2), "n": 3, "max_ctx": 33280}
    st["kk"][0, :3] = 7
    grow_kk(st, 33284)
    assert st["kk"].shape[1] == st["vv"].shape[1] == 33536
    assert bool((st["kk"][0, :3] == 7).all())          # live rows copied
    grow_kk(st, 40000)                        # a need past the bound still gets its rows
    assert st["kk"].shape[1] >= 40000
    small = {"kk": torch.zeros(1, 8, 2), "vv": torch.zeros(1, 8, 2), "n": 0, "max_ctx": 33280}   # a short live growth (multi-session pool) stays live-sized
    grow_kk(small, 1000)
    assert small["kk"].shape[1] == 1024
    free = {"kk": torch.zeros(1, 8, 2), "vv": torch.zeros(1, 8, 2), "n": 0}   # no max_ctx: the live policy as before
    grow_kk(free, 33284)
    assert free["kk"].shape[1] == 36864


@pytest.mark.parametrize("nest", ["dr", "dr.m", "dr.head"])
def test_decoder_gives_the_head_the_served_ctx(monkeypatch, nest):
    """PackMTPHead picks its KV format by the served ctx (head_kv_packed: packed above 131072 on CUDA when the trunk KV is packed), but on the
    pack-head path nothing set head.ctx, so a 1-slot 245K kept the fp16 head KV (988 MiB, the 245K census). decoder() now passes max_ctx;
    an explicit ctx is kept."""
    import kyojin_core.spec.graph_spec as GSM
    from kyojin_core.graph.sessions import SessionPool
    monkeypatch.setattr(GSM, "spec_enabled", lambda: True)
    head = QM.PackMTPHead.__new__(QM.PackMTPHead)
    head.ctx, head.fp16_kv = None, None
    dr = head if nest == "dr" else types.SimpleNamespace(**{nest.split(".")[1]: head})

    def make(ex):
        gs = object.__new__(GraphSpec)
        gs.ex, gs.dr, gs.vdepth, gs.reserve_floor = ex, dr, 3, 0
        return gs
    monkeypatch.setattr(GSM, "greedy_decoder", make)
    pool = object.__new__(SessionPool)
    pool.sess, pool.max_ctx, pool.max_sessions, pool.spec_head = {0: {"ex": object()}, 1: {"ex": object()}}, 251904, 1, None
    pool.decoder(0)
    assert head.ctx == 251904
    monkeypatch.setattr(QM, "head_kv_packed", lambda dev, ctx: ctx is not None and ctx > 131072)
    assert head.kv_packed("cuda")                    # the 245K head now takes the packed format
    head.ctx = 8192
    pool.decoder(1)                                  # a ctx already set is not overwritten
    assert head.ctx == 8192
