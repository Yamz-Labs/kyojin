"""engine/ctx_plan: the context / KV format / users planner (pure python, no MLX)."""
from __future__ import annotations

import pytest

from kyojin_core.server.mlx_meta import Meta as _MetaBase
from kyojin_core.engine import ctx_plan as CP
from kyojin_core.engine import kv_budget
from kyojin_core.backends import mlx_memory
from kyojin_core.server import mlx_meta

GiB = 2 ** 30
GQA = {"kind": "kv", "n_kv": 4, "head_dim": 256}
REC = {"kind": "recurrent", "conv_k": 4}
MLA = {"kind": "kv", "kv_lora": 512, "rope_dim": 64}


def _hybrid(full=16, lin=48):
    st = {f"rec{i}": dict(REC) for i in range(lin)}
    st.update({f"kv{i}": dict(GQA) for i in range(full)})
    return st


def test_declared_max_ctx_keys():
    assert CP.declared_max_ctx({"max_position_embeddings": 262144}) == 262144
    assert CP.declared_max_ctx({"text_config": {"max_position_embeddings": 131072}, "max_position_embeddings": 4096}) == 131072
    assert CP.declared_max_ctx({"context_length": 1048576}) == 1048576                # GGUF metadata
    assert CP.declared_max_ctx({"model_max_length": 1048576}) == 1048576              # a config that only says it there
    assert CP.declared_max_ctx({"model_max_length": 10 ** 30}) is None                # tokenizer 'infinite' sentinel
    assert CP.declared_max_ctx({}) is None


def test_slot_cost_by_kind():
    cfg = {}
    assert CP.slot_cost(GQA, cfg) == (2 * 4 * 256 * 2, 0, True)
    assert CP.slot_cost({"kind": "kv", "kv_lora": 512, "rope_dim": 64, "window": 512}, cfg) == (576 * 2, 0, True)   # fixed latent buffer: every row
    win = {"kind": "kv", "n_kv": 8, "head_dim": 128, "window": 1024, "glob": False, "bias_sink": True}
    assert CP.slot_cost(win, cfg) == (0.0, (2 * 8 * 128 * 2 + 4) * 1024, True)      # sliding window: bounded
    glob = dict(win, window=0, glob=True)
    assert CP.slot_cost(glob, cfg) == (2 * 8 * 128 * 2 + 4, 0, True)
    assert CP.slot_cost(REC, cfg) == (0.0, 0, True)
    assert CP.slot_cost({"kind": "kpool", "kpool": 4, "form": "ln"}, {"index_head_dim": 128}) == (2 * 128 * 4 + 128 * 2 / 4, 0, True)
    for grow in ({"kind": "kv", "heads": 1, "mla_dsa": {}}, {"kind": "swa_pool"}, {"kind": "kpool", "kpool": 4}, {"kind": "qsa"}):
        assert CP.slot_cost(grow, cfg)[2] is False


def test_indexer_keys_have_a_rule_so_a_lane_is_not_charged_by_the_ram_guess():
    idx = {"kind": "idx", "head_dim": 128}
    assert CP.slot_cost(idx, {}) == (128 * 6, 0, False)                                 # the context planner still measures it
    st = dict(_hybrid(8, 32), **{f"idx{i}": dict(idx) for i in range(8)})
    cost = CP.state_cost(st, {})
    assert len(cost.growing) == 8
    lane = lambda s: CP.lane_bytes(s, {}, 8192, 0, fmt=lambda: "fp16", overhead=7)
    assert lane(st) == int((cost.per_token + 8 * 128 * 6) * 8192) + 7 < GiB
    assert lane(dict(st, idx0={"kind": "idx"})) is None                                 # unknown width: no rule
    assert lane(dict(st, pool={"kind": "swa_pool"})) is None                             # no geometry stated


def _lane(states, cap):
    return CP.lane_bytes(states, {}, cap, 0, fmt=lambda: "fp16", overhead=0)


def test_swa_pool_lane_is_the_window_and_the_pool_not_the_context():
    st = lambda ratio: {"kv0": {"kind": "swa_pool", "swa_pool": {"window": 512, "head_dim": 128, "ratio": ratio}}}
    assert _lane(st(0), 8192) == _lane(st(0), 1 << 20) == (512 + 24) * 128 * 4     # window only: no context term
    assert _lane(st(128), 8192) == (512 + 24 + 4 * 128 + 16 + 129) * 128 * 4       # pool: the positions it covers, not the rows of the context
    assert _lane(st(128), 1 << 20) - _lane(st(128), 8192) == (8193 - 129) * 128 * 4
    assert _lane(st(4), 8192) == (512 + 24 + 16 + 16 + 4096) * 128 * 4             # pow2 allocation of cap // ratio


def test_qsa_lane_is_one_key_row_per_block():
    st = {"qsa0": {"kind": "qsa", "block": 64, "head_dim": 128}}
    assert _lane(st, 8192) == 256 * 516 + 72 * 128 * 4 * 9
    assert _lane(st, 1 << 20) == (16384 + 72) * 516 + 72 * 128 * 4 * 9
    assert _lane({"qsa0": {"kind": "qsa", "block": 64}}, 8192) is None


def test_mla_dsa_lane_is_the_compressed_pool_and_keys():
    d = {"kv_source_layer_ids": [0], "compress_ratios": [4, 4], "head_dim": 512, "index_head_dim": 128, "sliding_window": 128}
    st = {f"kv{i}": {"kind": "kv", "heads": 1, "layer": i, "mla_dsa": d} for i in range(2)}
    ring = 128 * 512 * 2 + (4 + 8) * 512 * 8
    assert _lane(st, 8192) == 2 * ring + int(2049 * 640 * 9 / 16 * 1.25) + 256 * 640 * 2   # layer 1 publishes no pool
    assert _lane({"kv0": {"kind": "kv", "heads": 1, "layer": 0, "mla_dsa": {}}}, 8192) is None
    assert _lane(dict(st, x={"kind": "new_cache"}), 8192) is None                    # one unknown kind: no rule


@pytest.mark.parametrize("cap", [8192, 131072])
def test_measured_kinds_charge_far_less_than_the_ram_guess(cap):
    d = {"kv_source_layer_ids": list(range(0, 48, 2)), "compress_ratios": [4] * 48, "head_dim": 512, "index_head_dim": 128}
    graphs = [{f"kv{i}": {"kind": "kv", "heads": 1, "layer": i, "mla_dsa": d} for i in range(48)},
              {f"kv{i}": {"kind": "swa_pool", "swa_pool": {"window": 512, "head_dim": 128, "ratio": 16}} for i in range(48)},
              dict({f"qsa{i}": {"kind": "qsa", "block": 64, "head_dim": 128} for i in range(48)}, kv0=GQA),
              dict({f"idx{i}": {"kind": "idx", "head_dim": 128} for i in range(8)}, kv0=GQA)]
    for st in graphs:
        assert 0 < _lane(st, cap) < 2 * GiB


def test_tq_formats_shrink_only_eligible_caches():
    per16, _, _ = CP.slot_cost(GQA, {}, "fp16")
    per4, fixed4, _ = CP.slot_cost(GQA, {}, "tq4")
    assert per4 == 4 * ((4 + 4) * 256 // 8 + 4) and per4 < per16 / 3
    assert fixed4 == 4 * 2 * 256 * 2 * (CP.TQ_SINK + CP.TQ_WINDOW + CP.TQ_MARGIN)
    mla = {"kind": "kv", "kv_lora": 512, "rope_dim": 64}
    assert CP.slot_cost(mla, {}, "tq4") == CP.slot_cost(mla, {}, "fp16")              # MLA latent: no packed store
    odd = {"kind": "kv", "n_kv": 4, "head_dim": 96}
    assert CP.slot_cost(odd, {}, "tq4") == CP.slot_cost(odd, {}, "fp16")              # no codebook for 96


def test_pick_format_smallest_passing_the_backend_has():
    assert CP.pick_format(()) == "fp16"
    assert CP.pick_format(("tq6", "tq4")) == "tq4"
    assert CP.pick_format(("tq6", "q8")) == "tq6"
    assert CP.pick_format(("q8",), "mlx") == "fp16"                                    # no 8-bit store on MLX
    assert CP.pick_format(("q8", "tq4"), "cuda") == "tq4"                           # the torch stores have a 4-bit GQA store (KYOJIN_KV_BITS 4,4)
    assert CP.pick_format(("q8",), "cuda") == "q8"
    assert CP.format_env("tq5") == {"KYOJIN_TQ": f"5:5:{CP.TQ_SINK}:{CP.TQ_WINDOW}"}
    assert CP.format_env("q8", "cuda") == {"KYOJIN_KV_BITS": "8,8"}
    assert CP.format_env("fp16") == {}


def test_apply_gate_format_is_fit_driven(monkeypatch):
    from kyojin_core.weights.ids import traits
    monkeypatch.setattr(traits, "SERVING", ((("arch_x*",), {"kv_gate": ("tq6", "tq4")}),))
    tq4 = {"KYOJIN_TQ": f"4:4:{CP.TQ_SINK}:{CP.TQ_WINDOW}"}
    env, lines = {}, []
    assert CP.apply_gate_format("arch_x2", "mlx", env=env, log=lines.append, fits_fn=lambda f: f != "fp16") == "tq4"     # fp16 does not fit
    assert env == tq4 and len(lines) == 1 and "does not fit" in lines[0]
    assert CP.KV_PICK == {"kv_format": "tq4", "kv_reason": "tq4: fp16 does not fit the asked context x users"}
    env, lines = {}, []
    assert CP.apply_gate_format("arch_x2", "mlx", env=env, log=lines.append, fits_fn=lambda f: True) == "fp16"           # fp16 fits: fp16
    assert env == {} and len(lines) == 1
    assert CP.KV_PICK == {"kv_format": "fp16", "kv_reason": "fp16 fits the asked context x users"}
    for unknown in (None, lambda f: None):                                                                             # fit unknown: fp16
        env = {}
        assert CP.apply_gate_format("arch_x2", "mlx", env=env, fits_fn=unknown) == "fp16" and env == {}
    env = {"KYOJIN_TQ": "6:6:4:256"}                                                                                   # explicit env wins
    assert CP.apply_gate_format("arch_x2", "mlx", env=env, fits_fn=lambda f: False) == "explicit" and env == {"KYOJIN_TQ": "6:6:4:256"}
    env = {}
    assert CP.apply_gate_format("other", "mlx", env=env, fits_fn=lambda f: False) == "fp16" and env == {}            # no gate row: unchanged


def test_apply_gate_format_leaves_engine_defaults(monkeypatch):
    """a runtime that set its own default packed store (torch_serve.Runtime.kv_default, applied by load_pack) is never given an env by the plan, fit
    or not; a torch runtime without one takes the fit-driven gate format"""
    import types
    from kyojin_core.backends import registry
    from kyojin_core.weights.ids import traits
    monkeypatch.setattr(traits, "SERVING", ((("arch_x*",), {"kv_gate": ("q8",)}),))
    with_default = types.SimpleNamespace(kv_default={"KYOJIN_KV_BITS": "4,4"})
    monkeypatch.setattr(registry, "graph_backend", lambda d: with_default)
    for dev in ("cuda", "cuda:1", "rocm"):
        env = {"KYOJIN_KV_BITS": "4,4"}                                                   # applied by graph_engine.load_pack, before the plan
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: False) == "engine-default" and env == {"KYOJIN_KV_BITS": "4,4"}
    monkeypatch.setattr(registry, "graph_backend", lambda d: types.SimpleNamespace(kv_default={}))   # a runtime with no served-default KV store
    mla = {"kv0": dict(MLA)}
    for dev in ("cuda", "rocm"):
        env = {}
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: False, states=mla) == "q8" and env == {"KYOJIN_MLA_KV": "q8"}
        env = {}
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: True, states=mla) == "fp16" and env == {}
        env = {"KYOJIN_MLA_KV": "fp16"}
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: False, states=mla) == "explicit" and env == {"KYOJIN_MLA_KV": "fp16"}
    env = {}
    assert CP.apply_gate_format("arch_y", "rocm", env=env, fits_fn=lambda f: False, states=mla) == "fp16" and env == {}   # no gate row


def test_engine_default_is_per_store(monkeypatch):
    """a runtime whose engine defaults the GQA packed store only (e.g. kv_default {KYOJIN_KV_BITS: 4,4}) keeps the fit-driven MLA
    latent store: glm-like MLA graph -> q8 when fp16 does not fit, fp16 when it fits; a GQA graph -> engine-default; the engine's own
    KYOJIN_KV_BITS (graph_engine.load_pack sets it before the plan) is not an explicit choice; a caller's value is"""
    import types
    from kyojin_core.backends import registry
    from kyojin_core.weights.ids import traits
    monkeypatch.setattr(traits, "SERVING", ((("arch_x*",), {"kv_gate": ("q8",)}),))
    monkeypatch.setattr(registry, "graph_backend", lambda d: types.SimpleNamespace(kv_default={"KYOJIN_KV_BITS": "4,4"}))
    mla, gqa = {"kv0": dict(MLA)}, {"kv0": dict(GQA)}
    for dev in ("cuda", "rocm"):
        env = {"KYOJIN_KV_BITS": "4,4"}                                                   # set by the engine default (load_pack)
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: False, states=mla) == "q8"
        assert env == {"KYOJIN_KV_BITS": "4,4", "KYOJIN_MLA_KV": "q8"}
        env = {"KYOJIN_KV_BITS": "4,4"}
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: True, states=mla) == "fp16" and env == {"KYOJIN_KV_BITS": "4,4"}
        env = {"KYOJIN_KV_BITS": "4,4"}
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: False, states=gqa) == "engine-default"
        assert env == {"KYOJIN_KV_BITS": "4,4"}
        both = {"kv0": dict(MLA), "kv1": dict(GQA)}                                     # the packed GQA store stays the engine's
        env = {"KYOJIN_KV_BITS": "4,4"}
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: False, states=both) == "q8"
        assert env == {"KYOJIN_KV_BITS": "4,4", "KYOJIN_MLA_KV": "q8"}
        env = {}                                                                          # the engine dropped its default for this graph
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: False, states=gqa) == "q8"    # (_check_kv): fit-driven again
        assert env == CP.format_env("q8", dev, states=gqa) and "KYOJIN_KV_BITS" in env
        env = {}
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: True, states=gqa) == "fp16" and env == {}
        env = {"KYOJIN_KV_BITS": "8,8"}                                                   # not the engine's value: the caller's
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: False, states=mla) == "explicit" and env == {"KYOJIN_KV_BITS": "8,8"}
        env = {"KYOJIN_MLA_KV": "fp16", "KYOJIN_KV_BITS": "4,4"}
        assert CP.apply_gate_format("arch_x2", dev, env=env, fits_fn=lambda f: False, states=mla) == "explicit"


def test_fits_and_fit_format():
    st = _hybrid()                                                                 # 16 GQA caches: 64 KiB / token fp16, ~16.6 KiB tq4
    per16 = CP.state_cost(st, {}, "fp16").per_token
    room = int(per16 * 262144 * 2)                                                 # two fp16 sequences of 256K
    assert CP.fits(st, {}, room, "fp16", 262144, 2) is True
    assert CP.fits(st, {}, room, "fp16", 262144, 3) is False
    assert CP.fits(st, {}, room, "tq4", 262144, 6) is True                         # the packed store buys the users
    assert CP.fits(st, {}, None, "fp16", 1024) is None and CP.fits({}, {}, room, "fp16", 1024) is None
    f = lambda users: (lambda fmt: CP.fits(st, {}, room, fmt, 262144, users))      # noqa: E731
    assert CP.fit_format(("tq4",), "mlx", f(2)) == ("fp16", "fits")
    assert CP.fit_format(("tq4",), "mlx", f(6)) == ("tq4", "no-fit")
    assert CP.fit_format((), "mlx", f(6)) == ("fp16", "no-gate")
    assert CP.fit_format(("q8",), "mlx", f(6)) == ("fp16", "no-gate")               # no 8-bit store on MLX


def test_plan_declared_when_it_fits_and_users():
    st = _hybrid()
    per = 16 * 2 * 4 * 256 * 2
    p = CP.plan(st, {"max_position_embeddings": 262144}, 100 * GiB)
    assert (p.ctx, p.limit, p.per_token) == (262144, "declared", per)
    assert p.users == int(100 * GiB // (per * 262144)) == 6
    p4 = CP.plan(st, {"max_position_embeddings": 262144}, 100 * GiB, fmt="tq4")
    assert p4.users == CP.USERS_MAX and p4.users > p.users


def test_plan_memory_bound_and_floor():
    st = _hybrid()
    per = 16 * 2 * 4 * 256 * 2
    p = CP.plan(st, {"max_position_embeddings": 262144}, 100000 * per)
    assert (p.ctx, p.limit, p.users) == (99328, "memory", 1)
    assert CP.plan(st, {"max_position_embeddings": 262144}, 100 * 2 ** 20).limit == "floor"
    assert CP.plan(st, {"max_position_embeddings": 262144}, None).ctx == 262144        # memory unknown: declared


def test_plan_growing_slots_and_measured_slope():
    st = {f"kv{i}": {"kind": "kv", "heads": 1, "mla_dsa": {}} for i in range(4)}
    p = CP.plan(st, {"max_position_embeddings": 1048576}, 50 * GiB)
    assert p.ctx == 1048576 and p.fit is None and len(p.growing) == 4                 # nothing modeled: the engine measures
    p = CP.plan(st, {"max_position_embeddings": 1048576}, 50 * GiB, measured_per_token=100 * 1024)
    assert p.limit == "memory" and p.ctx == (50 * GiB // (100 * 1024)) // 1024 * 1024


def test_windowed_only_model_is_bounded_by_its_declared_max():
    st = {f"kv{i}": {"kind": "kv", "n_kv": 8, "head_dim": 128, "window": 1024, "glob": False} for i in range(8)}
    p = CP.plan(st, {"model_max_length": 1048576}, 10 * GiB)
    assert p.ctx == 1048576 and p.fit is None and p.users == CP.USERS_MAX


@pytest.mark.parametrize("explicit", [False, True])
def test_after_load(explicit):
    # fits: ctx kept, users from the free memory
    assert CP.after_load(262144, 100 * GiB, 0.0, 16 * GiB, explicit=explicit) == (262144, 1 + 6, "fits")
    # growth does not fit: a planned ctx is lowered, an explicit one is kept and flagged
    ctx, users, limit = CP.after_load(1048576, 10 * GiB, 20 * 1024, GiB, explicit=explicit)
    if explicit:
        assert (ctx, users, limit) == (1048576, 1, "explicit-over")
    else:
        assert limit == "memory" and ctx == (10 * GiB // (20 * 1024)) // 1024 * 1024 and users == 1
    assert CP.after_load(4096, None, 0.0, 0) == (4096, 1, "unknown")
    assert CP.after_load(4096, 1000 * GiB, 0.0, GiB)[1] == CP.USERS_MAX
    assert CP.after_load(4096, 1000 * GiB, None, 0) == (4096, None, "unmeasured")   # growing states, slope unknown: no users count


# ------------------------------------------------------------------ MLX engine wiring (fake engine, no MLX)
def _fake_engine(monkeypatch, ctx, auto, growth, t_fixed=None, t_key=0.0):
    import sys
    import types
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    monkeypatch.setitem(sys.modules, "mlx.core", types.ModuleType("mlx.core"))
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: 100 * GiB)
    monkeypatch.setattr(kv_budget, "wired_bytes", lambda: None)                    # not this machine's wired reading
    monkeypatch.setattr(mlx_memory, "cache_limit_bytes", lambda: 0)
    monkeypatch.setitem(mlx_meta.CACHE_INFO, "cache_limit_gb", None)
    calls = []
    t0 = 8192 * ME.CHUNK_ROW_BYTES if t_fixed is None else t_fixed
    monkeypatch.setattr(ME.MlxEngine, "_probe_memory", lambda self, piece, slots: calls.append((piece, len(slots))) or (growth, t0, t_key))
    eng = ME.MlxEngine.__new__(ME.MlxEngine)
    lines = []
    eng.ctx, eng.ctx_auto, eng.log, eng._cfg, eng.ctx_plan = ctx, auto, lines.append, {}, None
    eng._graph_states = {f"kv{i}": {"kind": "kv", "heads": 1, "mla_dsa": {}} for i in range(4)}
    eng.st = types.SimpleNamespace(rebuild=lambda: None)
    eng.chunk_override, eng._measured_state_bytes = 8192, GiB
    return ME, eng, lines, calls


def test_plan_after_load_lowers_a_planned_context(monkeypatch):
    ME, eng, lines, calls = _fake_engine(monkeypatch, 1048576, True, 200 * 1024)
    monkeypatch.setattr(CP, "KV_PICK", {"kv_format": "fp16", "kv_reason": "fp16 fits the asked context x users"})
    eng._plan_after_load()
    assert eng.ctx_plan["kv_format"] == "fp16" and eng.ctx_plan["kv_reason"] == "fp16 fits the asked context x users"     # /health ctx_plan
    room = 100 * GiB - 8192 * ME.CHUNK_ROW_BYTES - mlx_meta.CTX_MARGIN_BYTES
    room -= CP.snap_pool(room)                                                  # the prefix snapshots keep their share
    assert calls == [(8192, 4)]
    assert eng.ctx == (room // (200 * 1024)) // 1024 * 1024 < 1048576
    assert eng.ctx_plan["limit"] == "memory" and eng.ctx_plan["users"] == 1 and "context lowered" in lines[0]


def test_plan_after_load_keeps_an_explicit_context(monkeypatch):
    ME, eng, lines, calls = _fake_engine(monkeypatch, 1048576, False, 200 * 1024)
    eng._plan_after_load()
    assert calls == [] and eng.ctx == 1048576                              # no probe, never lowered
    assert eng.ctx_plan["growth"].startswith("not measured")
    assert eng.ctx_plan["users"] is None and eng.ctx_plan["limit"] == "unmeasured" and eng.ctx_plan["growth_kib_per_token"] is None


def test_plan_after_load_explicit_measures_prefill_peak_for_room(monkeypatch):
    """An explicit -c with growing states measures the real prefill piece once: the static 16 GiB per-row guess no
    longer understates room_gb (the startup RAM-accounting bug), and the measured piece drives the slot/snapshot budgets."""
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    ME_, eng, lines, calls = _fake_engine(monkeypatch, 139264, False, 0.0)
    eng.st.prefill = lambda ids: None
    eng.st.engine_chunk = 8192
    seen = []
    monkeypatch.setattr(ME.MlxEngine, "_measure_prefill_transient", lambda self, rows: seen.append(int(rows)) or int(4.7 * GiB))
    eng._plan_after_load()
    assert seen == [8192] and calls == []                                  # prefill probe, never _probe_memory
    assert eng._pf_transient == int(4.7 * GiB) and eng._pf_static is False and eng._pf_explicit_piece == 8192
    assert eng.ctx_plan["transient"].startswith("measured prefill peak")
    assert eng.ctx_plan["room_gb"] == round((100 * GiB - int(4.7 * GiB) - mlx_meta.CTX_MARGIN_BYTES) / GiB, 2)


def test_plan_after_load_frees_the_probe_row_cache_before_reading_memory(monkeypatch):
    from kyojin_core.weights import rowtable as RT
    ME, eng, lines, calls = _fake_engine(monkeypatch, 4096, False, 0.0)
    order = []
    monkeypatch.setattr(RT, "release_probe_row_caches", lambda: order.append("release"))
    monkeypatch.setattr(RT, "row_cache_budget_bytes", lambda: order.append("budget") or int(3.69 * GiB))
    read = ME.MlxEngine._read_memory
    monkeypatch.setattr(ME.MlxEngine, "_read_memory", lambda self, *a: order.append("memory") or read(self, *a))
    eng._plan_after_load()
    assert order == ["release", "memory", "budget"] and eng.ctx_plan["row_cache_gb"] == 3.69


def test_default_ctx_from_graph_states():
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta

    class Meta(_MetaBase):
        path, cfg = "/nonexistent", {"max_position_embeddings": 262144}
    st = {f"kv{i}": dict(GQA) for i in range(16)}
    lines = []
    assert mlx_memory.default_ctx(Meta, log=lines.append, budget=None, free_bytes=200 * GiB, weight_bytes=23 * GiB, states=st) == 262144
    assert lines[0].startswith("ctx default: 262144") and lines[1].startswith("ctx plan: ctx 262144")
    # weights above the free memory are not all resident (disk-backed row tables): only growing states (measured and capped after load):
    # the declared max here; states allocated at the context size: the weights count as resident (no room left: the floor)
    dsa = {f"kv{i}": {"kind": "kv", "heads": 1, "mla_dsa": {}} for i in range(4)}
    assert mlx_memory.default_ctx(Meta, log=lines.append, budget=None, free_bytes=100 * GiB, weight_bytes=300 * GiB, states=dsa) == 262144
    assert mlx_memory.default_ctx(Meta, log=lines.append, budget=None, free_bytes=100 * GiB, weight_bytes=300 * GiB, states=st) == CP.FLOOR
    assert mlx_memory.default_ctx(Meta, log=lines.append, budget=243 * GiB, free_bytes=240 * GiB, weight_bytes=361 * GiB, states=st) == CP.FLOOR
    # windowed-only states: nothing grows, the declared max whatever the room
    win = {f"kv{i}": {"kind": "kv", "n_kv": 8, "head_dim": 128, "window": 1024} for i in range(8)}
    Meta.cfg = {"model_max_length": 1048576}
    assert mlx_memory.default_ctx(Meta, log=lines.append, budget=None, free_bytes=40 * GiB, weight_bytes=20 * GiB, states=win) == 1048576


def test_lane_kv_bytes_from_graph_states(monkeypatch):
    """a lane costs what its graph states cost: sliding-window GQA layers are bounded, only the global layers grow (the config rule counts every
    attention layer as full); a graph with an unmodeled (growing) state keeps the config rule"""
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    cfg = {"num_hidden_layers": 48, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}
    win = {"kind": "kv", "n_kv": 8, "head_dim": 128, "window": 1024, "bias_sink": True}
    st = {f"w{i}": dict(win) for i in range(40)}
    st.update({f"g{i}": dict(win, glob=True) for i in range(8)})
    st.update({f"c{i}": {"kind": "conv"} for i in range(48)})
    cap = 1 << 20
    row = 2 * 8 * 128 * 2 + 4
    got = mlx_memory.lane_kv_bytes(cfg, cap, 0, states=st)
    assert got == 8 * row * cap + 40 * row * 1024 + mlx_meta.SLOT_FIXED_OVERHEAD
    assert mlx_memory.lane_kv_bytes(cfg, cap) == 48 * 2 * 8 * 128 * 2 * cap + mlx_meta.SLOT_FIXED_OVERHEAD      # config rule: all 48 layers full
    assert mlx_memory.lane_kv_bytes(cfg, cap, 10 * got, states=st) == 10 * got                         # a larger measured state wins
    grow = dict(st, p0={"kind": "swa_pool"})
    assert mlx_memory.lane_kv_bytes(cfg, cap, 0, states=grow) == mlx_memory.lane_kv_bytes(cfg, cap)


# ------------------------------------------------------------------ machine budget: min(GPU wired limit, RAM)
def test_safe_budget():
    assert CP.safe_budget(256 * GiB, 243 * GiB) == 243 * GiB                    # 256 GiB Mac Studio, iogpu.wired_limit_mb 248832
    assert CP.safe_budget(256 * GiB, 0) == 256 * GiB                            # no wired limit known: RAM
    assert CP.safe_budget(None, None) is None and CP.safe_budget(16 * GiB, None) == 16 * GiB
    assert CP.cap_room(None, None, 5) is None and CP.cap_room(10, None, 5) == 10
    assert CP.cap_room(None, 100, 30) == 70 and CP.cap_room(50, 100, 30) == 50 and CP.cap_room(90, 100, 30) == 70


def test_system_memory_budget_reads_sysctl(monkeypatch):
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    from kyojin_core.engine import kv_budget
    monkeypatch.setattr(kv_budget, "physical_ram_bytes", lambda: 256 * GiB)
    vals = {"iogpu.wired_limit_mb": "248832"}
    assert mlx_memory.system_memory_budget(run=lambda k: vals[k]) == 248832 * 2 ** 20
    vals["iogpu.wired_limit_mb"] = "0"                                          # default limit: MLX's recommended working set

    class Mx:
        @staticmethod
        def device_info():
            return {"max_recommended_working_set_size": 192 * GiB}
    from kyojin_core.engine import runtime_iface as RI
    monkeypatch.setitem(RI._REGISTRY, "mlx", Mx)
    assert mlx_memory.system_memory_budget(Mx, run=lambda k: vals[k]) == 192 * GiB
    monkeypatch.setattr(kv_budget, "physical_ram_bytes", lambda: None)
    assert mlx_memory.system_memory_budget(run=lambda k: "") is None                    # nothing readable: no cap


def test_system_memory_budget_starts_sysctl_once(monkeypatch):
    import subprocess
    from kyojin_core.backends import mlx_memory
    from kyojin_core.engine import kv_budget
    monkeypatch.setattr(kv_budget, "physical_ram_bytes", lambda: 256 * GiB)
    asked = []

    def spawn(cmd, **_kw):
        asked.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="248832\n")
    monkeypatch.setattr(subprocess, "run", spawn)
    mlx_memory._sysctl.cache_clear()
    try:
        assert [mlx_memory.system_memory_budget() for _ in range(3)] == [248832 * 2 ** 20] * 3
        assert asked == [["sysctl", "-n", "iogpu.wired_limit_mb"]]
    finally:
        mlx_memory._sysctl.cache_clear()                                        # the fake answer must not reach another test


def test_default_ctx_capped_by_the_wired_budget(monkeypatch):
    """ds41-sized resident weights (186 GiB) on a 256 GiB box with a 243 GiB wired limit: with no -c the planned context is capped so that
    weights + states + cache + transient + margin stay under min(wired limit, RAM), although the free memory reads 250 GiB"""
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    monkeypatch.setattr(mlx_memory, "cache_limit_bytes", lambda: 4 * GiB)

    class Meta(_MetaBase):
        path, cfg = "/nonexistent", {"max_position_embeddings": 1048576}
    st = {f"kv{i}": dict(GQA) for i in range(16)}                               # 16 x 4 x 256 x 2 x 2 B = 64 KiB per token
    budget = CP.safe_budget(256 * GiB, 243 * GiB)
    held = 186 * GiB + 4 * GiB + mlx_meta.BIG_CHUNK * ME.CHUNK_ROW_BYTES + mlx_meta.CTX_MARGIN_BYTES
    free_only = mlx_memory.default_ctx(Meta, log=[].append, budget=None, free_bytes=250 * GiB, weight_bytes=186 * GiB, states=st)
    capped = mlx_memory.default_ctx(Meta, log=[].append, budget=budget, free_bytes=250 * GiB, weight_bytes=186 * GiB, states=st)
    per = CP.state_cost(st, Meta.cfg).per_token
    assert free_only == ((250 * GiB - held) // per) // 1024 * 1024
    assert capped == ((budget - held) // per) // 1024 * 1024 < free_only < 1048576
    assert held + capped * per <= budget                                       # the whole server stays under the budget
    # a budget smaller than the weights: the floor context, never the declared max
    assert mlx_memory.default_ctx(Meta, log=[].append, budget=150 * GiB, free_bytes=240 * GiB, weight_bytes=186 * GiB, states=st) == CP.FLOOR


def test_plan_after_load_capped_by_the_wired_budget(monkeypatch):
    from kyojin_core.engine.runtime_iface import get_runtime
    """after load the active memory (weights + allocated states) counts against the budget: a planned context is lowered to what the
    budget leaves, below what the free memory alone would allow; /health says the budget"""
    ME, eng, lines, calls = _fake_engine(monkeypatch, 1048576, True, 40 * 1024)
    import sys
    monkeypatch.setattr(get_runtime("mlx"), "active_bytes", lambda: 186 * GiB)
    monkeypatch.setattr(mlx_memory, "system_memory_budget", lambda mx=None, run=None: 243 * GiB)
    eng._plan_after_load()
    transient = 8192 * ME.CHUNK_ROW_BYTES + mlx_meta.CTX_MARGIN_BYTES
    room = 243 * GiB - 186 * GiB - transient
    assert room < 100 * GiB - transient                                        # the budget binds, not the free memory
    free_only = 100 * GiB - transient
    room, free_only = room - CP.snap_pool(room), free_only - CP.snap_pool(free_only)
    assert eng.ctx == (room // (40 * 1024)) // 1024 * 1024 < 1048576 <= (free_only // (40 * 1024))
    assert eng.ctx_plan["limit"] == "memory" and eng.ctx_plan["budget_gb"] == 243.0 and "context lowered" in lines[0]
    # weights alone above the budget: floor context, limit 'over-budget'
    ME2, eng2, lines2, _ = _fake_engine(monkeypatch, 1048576, True, 20 * 1024)
    monkeypatch.setattr(get_runtime("mlx"), "active_bytes", lambda: 235 * GiB)
    eng2._plan_after_load()
    assert eng2.ctx == CP.FLOOR and eng2.ctx_plan["limit"] == "over-budget"


# ------------------------------------------------------------------ measured prefill transient, snapshot pool, slots under the budget
def test_after_load_counts_the_transient_per_key():
    # 21 GiB room, no growing state, the prefill peak grows 96 KiB per key read : a planned 262144 is lowered
    ctx, users, limit = CP.after_load(262144, 21 * GiB, 0.0, 8 * GiB, transient_per_token=96 * 1024)
    assert limit == "memory" and ctx == (21 * GiB // (96 * 1024)) // 1024 * 1024 < 262144 and users == 1
    # the transient is needed once, not per user: a second user only needs its lane
    ctx, users, _ = CP.after_load(65536, 64 * GiB, 0.0, 8 * GiB, transient_per_token=96 * 1024)
    assert ctx == 65536 and users == 1 + int((64 * GiB - 96 * 1024 * 65536) // (8 * GiB))
    assert CP.after_load(65536, 64 * GiB, 0.0, 8 * GiB, explicit=True, transient_per_token=2 * 2 ** 20)[2] == "explicit-over"


def test_snap_pool():
    assert CP.snap_pool(None) == 0 and CP.snap_pool(-GiB) == 0
    assert CP.snap_pool(40 * GiB) == 10 * GiB and CP.snap_pool(1000 * GiB) == CP.SNAP_CAP == 64 * GiB


def test_plan_after_load_lowers_by_the_measured_transient(monkeypatch):
    """no state grows (fixed buffers at capacity), but the prefill peak grows with the keys read: a planned context is lowered so that the
    last piece of a full prompt fits; /health carries the transient; the engine keeps the planned transient and lane for its slots"""
    ME, eng, lines, calls = _fake_engine(monkeypatch, 262144, True, 0.0, t_fixed=2 * GiB, t_key=512 * 1024)
    eng._graph_states = {f"kv{i}": dict(GQA) for i in range(16)}
    eng._plan_after_load()
    room = 100 * GiB - 2 * GiB - mlx_meta.CTX_MARGIN_BYTES
    room -= CP.snap_pool(room)
    assert calls == [(8192, 0)]                                                 # the probe runs for a planned context, growing or not
    assert eng.ctx == (room // (512 * 1024)) // 1024 * 1024 < 262144           # 512 KiB x 262144 = 128 GiB > room
    assert eng.ctx_plan["transient_kib_per_token"] == 512.0 and eng.ctx_plan["limit"] == "memory"
    assert eng._pf_transient == 2 * GiB + 512 * 1024 * eng.ctx and eng._lane_need == GiB
    assert eng.ctx_plan["snap_pool_gb"] > 0 and "prefill transient" in lines[0]
    # explicit -c: no probe, static transient, nothing lowered
    ME, eng, lines, calls = _fake_engine(monkeypatch, 262144, False, 0.0, t_key=96 * 1024)
    eng._graph_states = {f"kv{i}": dict(GQA) for i in range(16)}
    eng._plan_after_load()
    assert calls == [] and eng.ctx == 262144 and eng.ctx_plan["transient"].startswith("static")


def _slots_engine(monkeypatch, budget, lane_need, pf_transient, *, free=100 * GiB, cache=1.0, req=None, measure=None, static=False, engine_chunk=None,
                  lane=GiB, active=200 * GiB, wired=None):
    import sys
    import types
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    from kyojin_core.server import mlx_batch as MB
    mx = types.ModuleType("mlx.core")
    mx.get_active_memory = lambda: active
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    from kyojin_core.engine.runtime_iface import get_runtime
    monkeypatch.setattr(get_runtime("mlx"), "active_bytes", lambda: active)
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: free)
    monkeypatch.setitem(mlx_meta.CACHE_INFO, "cache_limit_gb", cache)
    monkeypatch.setattr(kv_budget, "wired_bytes", lambda: wired)                    # None: not this machine's wired reading
    if wired is not None:
        monkeypatch.setattr(get_runtime("mlx"), "cache_bytes", lambda: int(cache * GiB))
    monkeypatch.setattr(mlx_memory, "BESIDE", [])
    monkeypatch.setattr(mlx_memory, "lane_kv_bytes", lambda *a, **k: lane)
    monkeypatch.setattr(MB, "mode", lambda: "auto")
    monkeypatch.delenv("KYOJIN_MLX_BATCH_PF_FULL", raising=False)
    eng = ME.MlxEngine.__new__(ME.MlxEngine)
    eng.log, eng._cfg, eng._state_cap, eng._graph_states, eng.empty = (lambda *_: None), {}, 262144, {}, None
    eng.st = types.SimpleNamespace(rebuild=lambda: None, ex=object(), chunk=8192, engine_chunk=engine_chunk)
    eng._measured_state_bytes, eng._req_slots, eng.chunk_override = GiB, req, 8192
    eng.prefix = types.SimpleNamespace(max_entries=8, budget=0)
    eng._budget, eng._lane_need, eng._pf_transient, eng._pf_static = budget, lane_need, pf_transient, static
    if measure is not None:
        eng._measure_prefill_transient = measure
    eng._configure_batch_and_pc()
    return eng


def test_slots_and_snapshots_under_the_budget(monkeypatch):
    """batch slots and the snapshot pool use min(free, budget - active), lanes at the planned context and the planned prefill transient"""
    free_only = _slots_engine(monkeypatch, None, 0, None)
    assert free_only.batch_slots == 4                                           # 100 GiB free, 1 GiB lanes: the cap
    capped = _slots_engine(monkeypatch, 243 * GiB, 0, None)                     # 243 - 200 = 43 GiB left under the budget
    assert 0 < free_only.prefix.budget and capped.prefix.budget <= (43 * GiB) // 2
    big = _slots_engine(monkeypatch, 243 * GiB, 12 * GiB, 4 * GiB)              # a lane at the planned context needs 12 GiB
    usable = 43 * GiB - GiB - 4 * GiB - ME_margin()
    assert big.batch_slots == max(1, min(4, usable // (12 * GiB) - 1))
    assert big.batch_slots < capped.batch_slots


def test_measured_prefill_transient_replaces_static_guess_for_slots_and_snapshots(monkeypatch):
    """Explicit -c keeps the 16 GiB static prefill guess; once the probe measures 5 GiB for the same piece, slots and
    the snapshot budget must use that measured value instead of max(static, measured) (8 slots fit, snapshot room remains)."""
    calls = []
    eng = _slots_engine(monkeypatch, None, 0, 16 * GiB, free=int(27.7 * GiB), cache=2.0, req=8, active=int(197.4 * GiB), lane=int(0.3 * GiB),
                        measure=lambda rows: calls.append(int(rows)) or int(4.7 * GiB), static=True, engine_chunk=8192)
    assert calls == [8192]
    assert eng.batch_slots == 8                                # measured 4.7 GiB: usable 13 GiB, K+1 lanes fit -> requested 8
    assert eng._snap_budget_bytes > 5 * GiB                    # 27.7 - 2 cache - 4.7 transient - 8 margin - 8 x 0.3 lanes = 10.6 GiB -> 5.3 GiB
    # A probed per-key plan (static=False) stays a floor: the static/planned value still wins when larger.
    calls2 = []
    eng2 = _slots_engine(monkeypatch, None, 0, 16 * GiB, free=int(27.7 * GiB), cache=2.0, req=8, active=int(197.4 * GiB), lane=int(0.3 * GiB),
                         measure=lambda rows: calls2.append(int(rows)) or int(4.7 * GiB), static=False, engine_chunk=8192)
    assert eng2.batch_slots == 8 and eng2._snap_budget_bytes < eng._snap_budget_bytes   # 16 GiB planned transient still wins: less snapshot room


def test_slots_of_weights_that_fill_the_machine_count_the_shortest_piece(monkeypatch):
    """wired memory readable and the weights heavy: the free reading of the instant is not used, the piece counted is the shortest a pass is cut
    to, and the lanes keep the room left under the wired peak"""
    monkeypatch.setattr(mlx_memory, "_ram_bytes", lambda: 256 * GiB)
    monkeypatch.setattr(mlx_memory, "system_memory_budget", lambda mx=None: 243 * GiB)
    monkeypatch.setattr(mlx_memory, "PROBE", [1024, int(2.4 * GiB), int(2.9 * GiB)])
    seen = []
    for free in (7 * GiB, 60 * GiB):                                            # two starts, two free readings: one plan
        calls = []
        eng = _slots_engine(monkeypatch, 243 * GiB, 0, 16 * GiB, free=free, cache=2.0, req=8, active=198 * GiB, lane=int(0.3 * GiB),
                            wired=231 * GiB, measure=lambda rows: calls.append(int(rows)) or int(2.4 * GiB), static=True, engine_chunk=4096)
        seen.append((eng.batch_slots, eng._snap_budget_bytes, calls))
    assert seen[0] == seen[1] and seen[0][0] == 8 and seen[0][2] in ([], [1024])


def ME_margin():
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    return ME.SLOT_MARGIN_MIN



def test_mla_latent_q8_cost():
    """q8 on an MLA latent state = int8 codes + one fp16 scale per 64 values (the roped tail one group): 512 + 64 rope -> 576 + 2 x 9 = 594 B
    per token (fp16 1152); R 512 without rope -> 528 vs 1024; a windowed or odd-shaped latent store stays fp16 under q8"""
    assert CP.slot_cost(MLA, {}, "fp16") == (1152.0, 0, True)
    assert CP.slot_cost(MLA, {}, "q8") == (594.0, 0, True)
    assert CP.slot_cost({"kind": "kv", "kv_lora": 512}, {}, "q8") == (528.0, 0, True)
    assert CP.slot_cost({"kind": "kv", "kv_lora": 512}, {}, "fp16") == (1024.0, 0, True)
    assert CP.slot_cost(dict(MLA, window=128), {}, "q8") == (1152.0, 0, True)
    assert CP.slot_cost({"kind": "kv", "kv_lora": 500, "rope_dim": 64}, {}, "q8") == (1128.0, 0, True)
    st = {f"kv{i}": dict(MLA) for i in range(4)}
    assert CP.plan(st, {}, 4 * 594 * 300_000, fmt="q8", declared=1_000_000).ctx > CP.plan(st, {}, 4 * 594 * 300_000, fmt="fp16", declared=1_000_000).ctx


def test_torch_q8_env_by_state_kind():
    """the torch stores: q8 on MLA latent states = KYOJIN_MLA_KV=q8, on GQA caches = KYOJIN_KV_BITS 8,8; a graph with both sets both; no states =
    the GQA knob (old callers); 4-bit has no MLA latent store"""
    from kyojin_core.backends import torch_kv_caps as TK
    mla, gqa = {"kv0": dict(MLA)}, {"kv0": dict(GQA)}
    assert TK.kv_format_env((8, 8), states=mla) == {"KYOJIN_MLA_KV": "q8"}
    assert TK.kv_format_env((8, 8), states=gqa) == {"KYOJIN_KV_BITS": "8,8"}
    assert TK.kv_format_env((8, 8), states={**mla, "kv1": dict(GQA)}) == {"KYOJIN_MLA_KV": "q8", "KYOJIN_KV_BITS": "8,8"}
    assert TK.kv_format_env((8, 8)) == {"KYOJIN_KV_BITS": "8,8"}
    assert TK.kv_format_env((4, 4), states=mla) == {}
    assert CP.format_env("q8", "cuda", states=mla) == {"KYOJIN_MLA_KV": "q8"}
    assert CP.format_env("q8", "cuda") == {"KYOJIN_KV_BITS": "8,8"}
    assert CP.format_env("fp16", "cuda", states=mla) == {}


def test_explicit_format_counts_the_mla_latent_knob():
    assert CP.explicit_format({"KYOJIN_MLA_KV": "fp16"}) and CP.explicit_format({"KYOJIN_MLA_KV": "q8"})
    assert not CP.explicit_format({"KYOJIN_MLA_KV": " "}) and not CP.explicit_format({})


def test_gate_formats_qwen4_exp_gguf_id():
    """the Qwen4-35B-A3B GGUF reports meta model_type qwen4exp (graph qwen4_exp_text): its tq4 gate (Mac approx_eval n=200) must reach the fit-driven pick (was 'no gate-passing packed format')"""
    from kyojin_core.engine.ctx_plan import gate_formats
    assert gate_formats("qwen4_exp_text") == gate_formats("qwen4exp") == ("tq4",)


DS41_GEOM = {"kv_source_layer_ids": [2, 8, 14, 20], "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0] * 3, "head_dim": 512, "index_head_dim": 128}


def test_dsa_growth_from_the_pack_geometry():
    """DS-V4.1: 3 ratio-2 + 1 ratio-1 kv-source layers = 2.5 pool + 2.5 key rows per token at 9/16 B per element = 900 B, x1.25 slab capacity
    (tools/bench_kv_buffers_mlx.py measured 0.97 KiB/token live at 50k-100k tokens, below this 1.10 KiB bound)"""
    st = {f"kv{i}": {"kind": "kv", "heads": 1, "layer": i, "mla_dsa": DS41_GEOM} for i in range(40)}
    assert CP.dsa_growth(st, {}) == 900 * CP.DSA_SLAB == 1125.0
    assert 0.97 * 1024 <= CP.dsa_growth(st, {}) <= 1.25 * 0.97 * 1024
    assert CP.dsa_growth({"kv0": {"kind": "kv", "heads": 1, "layer": 0, "mla_dsa": {}}}, {}) is None            # no geometry: stays unmeasured
    assert CP.dsa_growth({**st, "sp": {"kind": "swa_pool"}}, {}) is None                                          # another growing kind: not modeled
    assert CP.dsa_growth({"r": REC}, {}) == 0.0


def test_plan_after_load_explicit_context_uses_the_dsa_model(monkeypatch):
    ME, eng, lines, calls = _fake_engine(monkeypatch, 1048576, False, 200 * 1024)
    eng._graph_states = {f"kv{i}": {"kind": "kv", "heads": 1, "layer": i, "mla_dsa": DS41_GEOM} for i in range(40)}
    eng._plan_after_load()
    assert eng.ctx_plan["growth_kib_per_token"] == round(1125 / 1024, 2) and eng.ctx_plan["growth"].startswith("modeled")
    assert eng.ctx_plan["users"] is not None and eng.ctx == 1048576
