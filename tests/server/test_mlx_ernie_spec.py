"""Graph-stage block head on the stepper engine (server/mlx_meta._bind_drafter over spec/binder.find_head), CPU, no mlx, no torch:
- the bind: auto / kill switch / no head / depth clamp / visible fallback, and KYOJIN_MAC_SPEC=1 set only when the head binds (swa_pool rows recorded);
- the real build_block_draft graphs bind on a stub backend (tiny config);
- no spec path of the engine enters mlx_exact_rows.scope() (fast verify kernels);
- greedy spec == plain greedy, token for token."""
from kyojin_core.engine.stepper import StepperDefaults
import contextlib
import json
import os
import sys
import types

import numpy as np
import pytest

from kyojin_core.backends import mlx_exact_rows as X
from kyojin_core.server import mlx_meta

BASE = json.load(open(os.path.join(os.path.dirname(__file__), "..", "ernie55", "data", "config.json")))
SMALL = dict(num_hidden_layers=6, hidden_size=64, head_dim=32, qk_rope_head_dim=8, num_attention_heads=4, o_groups=2, o_lora_rank=16, q_lora_rank=16,
             hybrid_mla_num_attention_heads=4, hybrid_mla_kv_lora_rank=16, hybrid_mla_qk_rope_head_dim=8, hybrid_mla_qk_nope_head_dim=8,
             hybrid_mla_v_head_dim=8, hybrid_mla_q_lora_rank=16, n_routed_experts=8, num_experts_per_tok=2, moe_latent_size=16, moe_intermediate_size=16,
             intermediate_size=32, vocab_size=96, compress_ratios=[128, 128, -2, 128, 128, -2])


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("KYOJIN_MAC_SPEC", "KYOJIN_SPEC_DEPTH", "KYOJIN_SPEC", "KYOJIN_SPEC_HEAD"):
        monkeypatch.delenv(k, raising=False)
    from kyojin_core.graph import config_strict
    monkeypatch.setattr(config_strict, "RANGE_CHECKS", False)                 # tiny dims (the builder checks the real ERNIE ones)


def head_cfg(block=7):
    c = dict(BASE)
    c.update(SMALL)
    c.update(dspark_block_size=block, dspark_markov_rank=8, dspark_noise_token_id=5, dspark_target_layer_ids=[3, 4, 5], sliding_window=16)
    return c


class StubBackend:
    """has every block (Executor init only checks the names); never runs"""
    name = "stub"

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return lambda *a, **kw: None


class StubW:
    def __init__(self, keys=("model.mtp.0.input_layernorm.weight",), missing=()):
        self.keys = keys
        self.loaded, self.missing = [], set(missing)

    def has_draft_head(self):
        return any(k.startswith("model.mtp.") for k in self.keys)

    def __call__(self, name):
        self.loaded.append(name)
        return None if name in self.missing else ("w", name)


@pytest.fixture(autouse=True)
def no_mlx_states(monkeypatch):
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.mlx_mla", types.SimpleNamespace(new_state_fixed=lambda cap: lambda slot, spec: {}))


def bind(c, W, **kw):
    logs = []
    b, copy_only = mlx_meta._bind_drafter("/absent", c, None, StubBackend(), W, 64, log=logs.append, kinds=("dspark",), **kw)
    assert not copy_only
    return b, logs


def test_bind_auto_binds_the_real_dspark_graphs_and_arms_the_rewind_rows():
    W = StubW()
    sp, logs = bind(head_cfg(), W)
    assert sp is not None and os.environ["KYOJIN_MAC_SPEC"] == "1"
    assert sp.taps == ("l3.out", "l4.out", "l5.out") and sp.depth == 4 and sp.window == 16 and sp.head.block == 7
    assert "dspark.markov_w1" in W.loaded and any(n.startswith("mtp.0.") for n in W.loaded)   # stage weights = mtp.{i} (the table's names)
    assert "bound block-draft head" in logs[-1]
    st = types.SimpleNamespace()
    assert sp.arm(st) is st and st.spec_depth == 4 and st.tap_window == 16 and st.drafter.head is sp.head


@pytest.mark.parametrize("env,depth", [({"KYOJIN_SPEC_DEPTH": "7"}, 4), ({"KYOJIN_SPEC_DEPTH": "2"}, 2), ({"KYOJIN_SPEC_DEPTH": "9"}, 4)])
def test_depth_is_clamped_to_the_head_block(env, depth, monkeypatch):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sp, _ = bind(head_cfg(block=4), StubW())
    assert sp.depth == depth


def test_kill_switch_no_head_and_failed_bind_are_plain_and_logged(monkeypatch):
    monkeypatch.setenv("KYOJIN_MAC_SPEC", "0")
    W = StubW()
    sp, logs = bind(head_cfg(), W)
    assert sp is None and W.loaded == [] and "KYOJIN_MAC_SPEC=0" in logs[0] and os.environ["KYOJIN_MAC_SPEC"] == "0"
    monkeypatch.delenv("KYOJIN_MAC_SPEC")
    c = head_cfg()
    del c["dspark_block_size"]
    sp, logs = bind(c, StubW())
    assert sp is None and "no drafter" in logs[-1] and "KYOJIN_MAC_SPEC" not in os.environ
    sp, logs = bind(head_cfg(), StubW(keys=("model.layers.0.x",)))      # config keys but no model.mtp.* tensors
    assert sp is None and "no drafter" in logs[-1]
    sp, logs = bind(head_cfg(), StubW(missing=("dspark.markov_w1",)))
    assert sp is None and "no drafter" in logs[-1] and "KYOJIN_MAC_SPEC" not in os.environ
    monkeypatch.setenv("KYOJIN_SPEC_DEPTH", "0")
    sp, logs = bind(head_cfg(), StubW())
    assert sp is None and "KYOJIN_SPEC_DEPTH < 1" in logs[-1]


@pytest.fixture
def scope_rec(monkeypatch):
    """mlx_exact_rows.scope replaced by a depth counter (the real one patches MLX kernel constants)"""
    depth = [0]

    @contextlib.contextmanager
    def fake():
        depth[0] += 1
        try:
            yield
        finally:
            depth[0] -= 1
    monkeypatch.setattr(X, "scope", fake)
    return depth


# ---------------------------------------------------------------- MlxEngine end to end (numpy stepper, stub mlx.core)
V = 5
BIGRAM = np.random.default_rng(7).standard_normal((V, V)).astype(np.float32) * 2.0


class RecStepper(StepperDefaults):
    """logits of row t = BIGRAM[tok[t]]; records (kind, T, rows, return_argmax, inside the exact scope)"""

    def __init__(self, scope_depth, drafter=None, depth=0):
        self.chunk, self.n, self.calls, self.sd = 64, 0, [], scope_depth
        self.drafter, self.spec_depth = drafter, depth
        self.ex = types.SimpleNamespace(state={})

    def snapshot(self):
        return self.n

    def restore(self, snap):
        self.n = snap

    def prefill(self, ids):
        self.calls.append(("prefill", len(ids), "last", False, self.sd[0]))
        self.n += len(ids)
        return BIGRAM[np.asarray(ids)]

    aux = ()
    pipeline_ok = pipeline_rows_ok = lambda self: False

    def step_argmax(self, ids, taps=True):
        return int(self.step(ids)[-1].argmax())

    def step(self, ids, rows="last", return_argmax=False):
        self.calls.append(("step", len(ids), rows, bool(return_argmax), self.sd[0]))
        self.n += len(ids)
        lg = BIGRAM[np.asarray(ids)]
        return [int(i) for i in lg.argmax(-1)] if return_argmax else lg


class AlternatingDrafter:
    """right on even rounds (the bigram argmax chain), wrong on odd rounds: accepts, rejects and rewinds"""
    needs_taps, head, name = False, None, "alt"

    def __init__(self):
        self.last, self.k = 0, 0

    def reset(self, ids):
        self.last = ids[-1]

    def push(self, toks):
        self.last = toks[-1]

    def feed(self, *a):
        pass

    def propose(self, k):
        self.k += 1
        out, t = [], self.last
        for _ in range(k):
            t = int(BIGRAM[t].argmax()) if self.k % 2 == 0 else (int(BIGRAM[t].argmax()) + 1) % V
            out.append(t)
        return out


@pytest.fixture
def fake_mlx(monkeypatch):
    """a numpy stand-in for mlx / mlx.core, for this test only. Every module imported WHILE it is installed (kyojin_core.server.mlx_engine,
    backends that bind `mx` at import) is dropped from sys.modules afterwards, so later tests import them again against the real mlx."""
    before = set(sys.modules)
    dev_mod = sys.modules.get("kyojin_core.device")
    prev_dev = getattr(dev_mod, "_dev", None) if dev_mod is not None else None
    core = types.ModuleType("mlx.core")
    core.concatenate = lambda xs, axis=0: np.concatenate(xs, axis)
    core.argmax = lambda x: np.argmax(np.asarray(x))
    pkg = types.ModuleType("mlx")
    pkg.core = core
    monkeypatch.setitem(sys.modules, "mlx", pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    try:
        yield core
    finally:
        cur_dev_mod = sys.modules.get("kyojin_core.device")
        if cur_dev_mod is not None:
            setattr(cur_dev_mod, "_dev", prev_dev)                           # drop any MLXDevice installed with the stub mx
        for name in set(sys.modules) - before:                               # runs before monkeypatch puts mlx / mlx.core back
            if name not in ("mlx", "mlx.core"):
                mod = sys.modules.pop(name, None)
                parent, _, leaf = name.rpartition(".")
                if parent and getattr(sys.modules.get(parent), leaf, None) is mod:
                    delattr(sys.modules[parent], leaf)                       # `from pkg import leaf` would hand back the dropped copy


def serve(st, n=24, prompts=((1, 2, 3), (4, 0, 2, 2)), sampling=None):
    from kyojin_core.server.mlx_engine import MlxEngine
    eng = MlxEngine(lambda: st, ctx=128, log=lambda *a: None)
    eng.start()
    try:
        assert eng.ready.wait(5) and eng.load_error is None
        outs = []
        for p in prompts:
            h = eng.submit(list(p), max_new=n, **({"sampling": sampling} if sampling is not None else {}))
            toks = []
            while True:
                ev = h.events.get(timeout=10)
                if ev[0] == "tok":
                    toks.append(ev[1])
                else:
                    break
            outs.append(toks)
        return outs, dict(eng.stats)
    finally:
        eng.stop()


def test_engine_multi_row_calls_run_outside_the_exact_scope_and_greedy_equals_plain(fake_mlx, scope_rec, monkeypatch):
    plain, _ = serve(RecStepper(scope_rec))
    st = RecStepper(scope_rec, AlternatingDrafter(), depth=3)
    spec, stats = serve(st)
    assert spec == plain                                               # greedy spec == plain greedy
    assert stats["spec_rounds"] > 0 and stats["spec_accepted"] > 0 and stats["spec_rewinds"] > 0
    multi = [c for c in st.calls if c[2] == "all" and c[1] > 1]
    other = [c for c in st.calls if not (c[2] == "all" and c[1] > 1)]
    assert len(multi) >= 3 and {c[3] for c in multi} >= {True}         # warm-up + verify rows
    assert all(c[4] == 0 for c in multi), multi                        # no multi-row call inside the scope
    assert all(c[4] == 0 for c in other)                               # T == 1 decode and prefill never
    ms = {k: stats[k] for k in ("spec_draft_ms", "spec_verify_ms", "spec_feed_ms")}
    assert all(v >= 0 for v in ms.values()) and ms["spec_verify_ms"] > 0, ms   # per-round split (GET /v1/stats)


def test_spec_rows_go_through_the_common_round():
    import inspect
    from kyojin_core.engine import lone as L
    from kyojin_core.server import mlx_batch as MB
    from kyojin_core.server import mlx_engine as ME
    lone = inspect.getsource(L.LoneRun) + inspect.getsource(MB.Wave.lone_round) + inspect.getsource(MB.Wave.lone_arm)
    assert 'rows="all"' not in lone and 'rows="all"' not in inspect.getsource(ME.MlxEngine._warmup_body)


def test_sampled_requests_pick_through_the_device_sampler_hook(fake_mlx, scope_rec, monkeypatch):
    """T > 0 requests get their picker from spec.sampler.make_pick (device sampler; KYOJIN_MLX_SAMPLER=0 = np_pick), plain and spec"""
    from kyojin_core.server.api import Sampling
    from kyojin_core.spec import sampler as RM
    from kyojin_core.spec.sampler import make_pick as np_pick
    made = []
    monkeypatch.setattr(RM, "make_pick", lambda sp: made.append(sp) or np_pick(sp))
    sp = Sampling(0.7, 1.0, 0, 0.0, seed=3)
    serve(RecStepper(scope_rec), n=6, prompts=((1, 2),), sampling=sp)
    serve(RecStepper(scope_rec, AlternatingDrafter(), depth=3), n=6, prompts=((1, 2),), sampling=sp)
    assert made == [sp, sp]


def test_engine_spec_off_per_request(fake_mlx, scope_rec, monkeypatch):
    """KYOJIN_SPEC=0 read per request (the matrix_bench --spec-arm plain arm flips it through /admin/flags): no spec round, same greedy tokens"""
    plain, _ = serve(RecStepper(scope_rec))
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    off, stats = serve(RecStepper(scope_rec, AlternatingDrafter(), depth=3))
    assert off == plain and stats.get("spec_rounds", 0) == 0
    monkeypatch.setenv("KYOJIN_SPEC", "1")
    on, stats = serve(RecStepper(scope_rec, AlternatingDrafter(), depth=3))
    assert on == plain and stats["spec_rounds"] > 0


def test_zz_no_module_keeps_the_fake_mlx():
    """runs last in this file (definition order): after the fake_mlx tests no loaded module holds the stand-in mlx.core (it poisoned
    tests/mlx after this file: `mx has no async_eval`)"""
    real, real_pkg = sys.modules.get("mlx.core"), sys.modules.get("mlx")
    held = []
    for name, mod in list(sys.modules.items()):
        for attr in ("mx", "mlx", "core"):
            v = getattr(mod, attr, None) if mod is not None else None
            if isinstance(v, types.ModuleType) and v.__name__ in ("mlx", "mlx.core") and getattr(v, "__file__", None) is None and v is not real and v is not real_pkg:
                held.append(f"{name}.{attr}")
    assert held == []
