"""MLX prefill chunk default (server/mlx_engine.default_chunk): 8192 rows on a >= 128 GB Mac (V1 kyojin-mac's long-context chunk), 64 below;
KYOJIN_MLX_CHUNK wins; the load guard (budget_chunk) halves the default chunk until it fits the free memory; ERNIE-5.5: 8192 from 256 GB, 512 on 128-255 GB.
MLX default context (mlx_engine.default_ctx, server/__main__ main_mlx hook): max_position capped by the KV fit; -c wins; torch unchanged."""
import pytest
from kyojin_core.server.mlx_meta import Meta as _MetaBase
from kyojin_core.engine import ctx_plan as CP
from kyojin_core.engine.ctx_plan import config_per_token

from kyojin_core.server import mlx_engine as ME
from kyojin_core.backends import mlx_memory
from kyojin_core.server import mlx_meta


@pytest.fixture(autouse=True)
def _core_device():
    """MlxEngine installs the MLX core device when none is set; these tests drive a fake Stepper (no mlx), so give it an inert one and restore after."""
    from kyojin_core import device as D
    prev = D._dev
    if prev is None:
        D.set_device(D.Device())
    yield
    D._dev = prev

GIB = 2 ** 30


@pytest.fixture
def ram(monkeypatch):
    def set_ram(gib):
        monkeypatch.setattr(mlx_memory, "_ram_bytes", lambda: gib * GIB)
    monkeypatch.delenv("KYOJIN_MLX_CHUNK", raising=False)
    return set_ram


@pytest.mark.parametrize("gib,ctx,want", [(256, 262144, 8192), (256, 16384, 8192), (256, None, 8192), (128, 4096, 8192), (96, 262144, 64), (64, None, 64)])
def test_default_chunk_rule(ram, gib, ctx, want):
    ram(gib)
    assert mlx_memory.default_chunk(ctx) == want
    assert mlx_memory._env_chunk(ctx) == want


def test_env_overrides_the_rule(ram, monkeypatch):
    ram(256)
    monkeypatch.setenv("KYOJIN_MLX_CHUNK", "2048")
    assert mlx_memory._env_chunk(262144) == 2048
    assert ME.stepper_builder("ernie5_5_moe")[1](4096) == 2048


def test_stepper_builders(ram):
    ram(256)
    assert ME.stepper_builder("qwen3_5")[1](32768) == 8192
    assert ME.stepper_builder("ernie5_5_moe")[1](32768) == 8192       # served A/B on 512 GB: pf 8K +26 %, 32K +50 %
    ram(255)
    assert ME.stepper_builder("ernie5_5_moe")[1](32768) == 512        # 8192 not measured below 256 GB on ERNIE: unchanged
    ram(128)
    assert ME.stepper_builder("ernie5_5_moe")[1](32768) == 512
    ram(127)
    assert ME.stepper_builder("ernie5_5_moe")[1](32768) == 64
    ram(64)
    assert ME.stepper_builder("ernie5_5_moe")[1](32768) == 64


@pytest.mark.parametrize("free_gib,want", [(None, 8192), (64, 8192), (16, 8192), (15.9, 4096), (8, 4096), (4, 2048), (1, 512), (0, 512)])
def test_budget_chunk_guard(free_gib, want):
    free = None if free_gib is None else int(free_gib * GIB)
    assert mlx_meta.budget_chunk(8192, free) == want
    assert mlx_meta.budget_chunk(512, free) == 512                           # never below the floor, never above the asked chunk


def test_from_pack_uses_the_rule(ram, monkeypatch):
    """MlxEngine.from_pack: the factory gets the default chunk and the state is sized ctx + chunk"""
    ram(256)
    seen = {}

    def factory(path, cfg, cap, chunk, log=print):
        seen.update(cap=cap, chunk=chunk)
        return lambda: None
    monkeypatch.setattr(ME, "stepper_builder", lambda mt: (factory, mlx_memory._env_chunk))
    monkeypatch.setattr(ME.MlxEngine, "open_disk", lambda self, *a, **k: None)

    class Meta(_MetaBase):
        path, cfg, model_type = "/nonexistent", {}, "qwen3_5"
    eng = ME.MlxEngine.from_pack(Meta, 32768, log=lambda *a: None)
    assert seen == {"cap": 32768 + 8192, "chunk": 8192} and eng.chunk_override == 8192


# ------------------------------------------------------------------ MLX default context (V1 Mac autoconfig: max_position, capped by the KV fit)
class _Meta(_MetaBase):
    path, family, tokenizer, tok_dir, model_type = "/nonexistent", None, None, None, "qwen3_5"

    def __init__(self, cfg):
        self.cfg = cfg


Q27 = {"text_config": {"num_hidden_layers": 64, "full_attention_interval": 4, "layer_types": ["linear_attention"] * 3 * 16 + ["full_attention"] * 16,
                       "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256, "max_position_embeddings": 262144}}


def test_kv_bytes_per_token():
    assert config_per_token(Q27) == 16 * 2 * 4 * 256 * 2              # 16 full-attention layers, GQA fp16
    assert config_per_token({"num_hidden_layers": 8, "full_attention_interval": 4, "num_attention_heads": 8, "num_key_value_heads": 2,
                                  "hidden_size": 1024}) == 2 * 2 * 2 * 128 * 2
    assert config_per_token({"num_hidden_layers": 4, "kv_lora_rank": 512, "qk_rope_head_dim": 64}) == 4 * 576 * 2
    assert config_per_token({"num_hidden_layers": 43, "compress_ratios": [0, 1, 2]}) == 0   # compressed KV (DS4.1): no fit


def test_default_ctx_max_position_when_it_fits(ram, monkeypatch):
    ram(256)
    lines = []
    n = mlx_memory.default_ctx(_Meta(Q27), log=lines.append, free_bytes=200 * GIB, weight_bytes=23 * GIB)
    assert n == 262144
    assert lines == [f"ctx default: 262144 (max_position 262144, fit {lines[0].split('fit ')[1][:-1]})"] and int(lines[0].split("fit ")[1][:-1]) > 262144


def test_default_ctx_capped_by_the_fit(ram):
    ram(256)
    per = config_per_token(Q27)
    free = 23 * GIB + mlx_memory.cache_limit_bytes() + mlx_meta.BIG_CHUNK * ME.CHUNK_ROW_BYTES + mlx_meta.CTX_MARGIN_BYTES + 100000 * per
    lines = []
    n = mlx_memory.default_ctx(_Meta(Q27), log=lines.append, free_bytes=free, weight_bytes=23 * GIB)
    assert n == 99328 and lines == ["ctx default: 99328 (max_position 262144, fit 99328)"]   # 100000 rounded down to 1024
    assert mlx_memory.default_ctx(_Meta(Q27), log=lines.append, free_bytes=GIB, weight_bytes=23 * GIB) == 4096   # floor


def test_default_ctx_without_a_fit_is_max_position(ram):
    ram(256)
    lines = []
    ds = {"num_hidden_layers": 43, "compress_ratios": [0, 1, 2], "max_position_embeddings": 1048576}
    assert mlx_memory.default_ctx(_Meta(ds), log=lines.append, free_bytes=GIB, weight_bytes=0) == 1048576
    assert lines == ["ctx default: 1048576 (max_position 1048576, fit n/a)"]


def _main_mlx_ctx(monkeypatch, argv):
    """runs server.__main__.main on --device mlx up to the engine build; returns (ctx given to MlxEngine.from_pack, default_ctx calls)"""
    from kyojin_core.server import __main__ as SM
    calls, got = [], {}

    class Stop(Exception):
        pass
    monkeypatch.setattr(mlx_meta, "load_meta", lambda *a, **k: _Meta(Q27))
    monkeypatch.setattr(mlx_memory, "default_ctx", lambda meta, log=print: calls.append(meta) or 131072)

    def from_pack(meta, ctx, **kw):
        got["ctx"] = ctx
        raise Stop
    monkeypatch.setattr(ME.MlxEngine, "from_pack", staticmethod(from_pack))
    monkeypatch.setattr(SM, "template_check", lambda *a, **k: None)
    from kyojin_core.chat import registry
    monkeypatch.setattr(registry, "get_family", lambda *a, **k: None)
    from kyojin_core.server import chat_defaults
    monkeypatch.setattr(chat_defaults, "check", lambda *a, **k: None)
    monkeypatch.setattr(chat_defaults, "apply_auto", lambda a, fam, d, mk: (fam, {"reasoning_effort": None, "source": "test"}))
    with pytest.raises(Stop):
        SM.main(["--model", "/nonexistent", "--device", "mlx", "--no-warmup", "--port", "8399"] + argv)
    return got["ctx"], calls


def test_main_mlx_default_ctx_hook(monkeypatch):
    """without -c the engine is built at the planning context: the KV fit, at most ctx_plan.PLAN_CTX"""
    ctx, calls = _main_mlx_ctx(monkeypatch, [])
    assert ctx == 65536 and len(calls) == 1


def test_main_mlx_explicit_ctx_wins(monkeypatch):
    ctx, calls = _main_mlx_ctx(monkeypatch, ["-c", "20000"])
    assert ctx == 20000 and calls == []


def test_torch_ctx_default_unchanged():
    """the torch branch plans its own default (max_position capped at ctx_plan.PLAN_CTX = 65536) and never calls the MLX fit"""
    import inspect
    from kyojin_core.server import __main__ as SM
    src = inspect.getsource(getattr(SM, "_main", SM.main))
    assert 'declared = int(raw.get("max_position_embeddings") or 32768)' in src
    assert "ctx = a.ctx or min(declared, ctx_plan.PLAN_CTX)" in src
    assert "default_ctx(" not in src


@pytest.mark.parametrize("free_gib,want", [(None, 8192), (100, 8192), (79, 4096), (39, 2048), (0, 512)])
def test_budget_chunk_heavy_weights(free_gib, want):
    """weights filling most of the RAM (GLM-5.3 FP4, 7.5 MiB measured per chunk row): 10 MiB per row"""
    free = None if free_gib is None else int(free_gib * GIB)
    assert mlx_meta.budget_chunk(8192, free, row_bytes=ME.HEAVY_ROW_BYTES) == want


def test_stepper_is_picked_by_mechanism_not_by_model_id(monkeypatch):
    """the id table names the stepper mechanism (traits.SERVING mlx_stepper); STEPPERS is keyed by mechanism, never by a model id"""
    from kyojin_core.weights.ids import traits
    assert traits.serving("ernie5_5_moe")["mlx_stepper"] == "hc_hybrid_exl3"
    assert ME.stepper_builder("ernie5_5_moe") is ME.STEPPERS["hc_hybrid_exl3"]
    assert all(not traits.serving(k) for k in ME.STEPPERS)
    assert ME.stepper_builder("qwen3_5")[0] is ME.generic_stepper_factory


def _q27_states():
    st = {f"rec{i}": {"kind": "recurrent", "conv_k": 4} for i in range(48)}
    st.update({f"kv{i}": {"kind": "kv", "n_kv": 4, "head_dim": 256} for i in range(16)})
    return st


def test_kv_fits_costs_each_format_in_one_room(ram, monkeypatch):
    """kv_fits: the room of default_ctx (free - weights - cache - chunk - margin), the asked ctx (None: declared max) x users, per format"""
    ram(256)
    per16 = 16 * 2 * 4 * 256 * 2
    extra = mlx_memory.cache_limit_bytes() + mlx_meta.BIG_CHUNK * ME.CHUNK_ROW_BYTES + mlx_meta.CTX_MARGIN_BYTES
    free = 23 * GIB + extra + 2 * 262144 * per16                                  # exactly two fp16 sequences of the declared 256K
    kw = dict(log=lambda m: None, free_bytes=free, weight_bytes=23 * GIB, states=_q27_states(), budget=None)
    assert mlx_memory.kv_fits(_Meta(Q27), None, 2, **kw)("fp16") is True
    assert mlx_memory.kv_fits(_Meta(Q27), None, 3, **kw)("fp16") is False
    assert mlx_memory.kv_fits(_Meta(Q27), None, 3, **kw)("tq4") is True                  # 16 GQA caches at ~16 KiB / token: the users fit
    assert mlx_memory.kv_fits(_Meta(Q27), 131072, 4, **kw)("fp16") is True               # an asked -c below the declared max
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: None)
    assert mlx_memory.kv_fits(_Meta(Q27), None, 1, **dict(kw, free_bytes=None))("fp16") is None      # unreadable memory: no pick


def _main_mlx_fmt(monkeypatch, argv, fits):
    """main_mlx up to the engine build with a gate row for the model id and a fake fit test; returns the kv_fits calls (ctx, users)"""
    from kyojin_core.server import __main__ as SM
    from kyojin_core.weights.ids import traits
    calls = []

    class Stop(Exception):
        pass

    class M(_Meta):
        model_type = "arch_x2"
    monkeypatch.setattr(traits, "SERVING", ((("arch_x*",), {"kv_gate": ("tq4",)}),))
    monkeypatch.setattr(mlx_meta, "load_meta", lambda *a, **k: M(Q27))
    monkeypatch.setattr(mlx_memory, "default_ctx", lambda meta, log=print: 131072)
    monkeypatch.setattr(mlx_memory, "kv_fits", lambda meta, ctx, users, log=print: calls.append((ctx, users)) or fits)
    monkeypatch.setattr(ME.MlxEngine, "from_pack", staticmethod(lambda *a, **k: (_ for _ in ()).throw(Stop())))
    monkeypatch.setattr(SM, "template_check", lambda *a, **k: None)
    from kyojin_core.chat import registry
    monkeypatch.setattr(registry, "get_family", lambda *a, **k: None)
    from kyojin_core.server import chat_defaults
    monkeypatch.setattr(chat_defaults, "check", lambda *a, **k: None)
    monkeypatch.setattr(chat_defaults, "apply_auto", lambda a, fam, d, mk: (fam, {"reasoning_effort": None, "source": "test"}))
    with pytest.raises(Stop):
        SM.main(["--model", "/nonexistent", "--device", "mlx", "--no-warmup", "--port", "8399"] + argv)
    return calls


@pytest.fixture
def kv_env(monkeypatch):
    for k in ("KYOJIN_TQ", "KYOJIN_KV_BITS", "KYOJIN_KVWIN"):
        monkeypatch.setenv(k, "")                                                 # restored after the test (main_mlx writes the env)
    import os
    return os.environ


def test_main_mlx_kv_format_is_fit_driven(monkeypatch, kv_env):
    calls = _main_mlx_fmt(monkeypatch, ["-c", "200000", "--slots", "10"], lambda f: f != "fp16")     # fp16 does not fit 200K x 10
    assert calls == [(200000, 10)] and kv_env["KYOJIN_TQ"] == "4:4:4:256"
    monkeypatch.setenv("KYOJIN_TQ", "")
    calls = _main_mlx_fmt(monkeypatch, [], lambda f: True)                                              # fits: fp16, env untouched
    assert calls == [(65536, None)] and kv_env["KYOJIN_TQ"] == ""                                     # the planning context, not the declared 256K


def test_main_mlx_explicit_kv_format_wins(monkeypatch, kv_env):
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:256")
    assert _main_mlx_fmt(monkeypatch, ["--slots", "10"], lambda f: False) == [] and kv_env["KYOJIN_TQ"] == "6:6:4:256"
@pytest.mark.parametrize("ctx,users,fmt", [(8192, 1, "fp16"), (32768, 1, "fp16"), (131072, 1, "fp16"), (262144, 1, "fp16"), (32768, 10, "fp16"),
                                           (262144, 10, "fp16"), (262144, 16, "tq4")])
def test_fit_driven_pick_q27_on_a_256gb_mac(ram, ctx, users, fmt):
    """the real numbers of Qwen 3.8 27B (16 GQA caches, 64 KiB / token fp16, ~23 GiB of weights) on a 256 GB Mac (budget 243 GiB): fp16 is kept
    whenever ctx x users fits it (256K x 10 users included); 256K x 16 users does not fit fp16 -> tq4 (the traits kv_gate row of qwen3_5)"""
    ram(256)
    assert CP.state_cost(_q27_states(), Q27, "fp16").per_token == 64 * 1024
    fits_fn = mlx_memory.kv_fits(_Meta(Q27), ctx, users, log=lambda m: None, free_bytes=243 * GIB, weight_bytes=23 * GIB, states=_q27_states(), budget=243 * GIB)
    env = {}
    assert CP.apply_gate_format("qwen3_5", "mlx", env=env, log=lambda m: None, fits_fn=fits_fn) == fmt
    assert env == ({} if fmt == "fp16" else {"KYOJIN_TQ": "4:4:4:256"})
    assert CP.KV_PICK["kv_reason"] == ("fp16 fits the asked context x users" if fmt == "fp16" else "tq4: fp16 does not fit the asked context x users")
