import os

import pytest

from kyojin_core.backends import gemm_tune


def _reset(monkeypatch, **env):
    monkeypatch.setitem(gemm_tune._state, "on", None)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_kill_switch(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    seen = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)          # look like a HIP box so only the switch can stop it
    monkeypatch.setattr(torch.version, "hip", "6.4", raising=False)
    monkeypatch.setattr(gemm_tune, "cache_path", lambda: seen.append(1) or str(tmp_path / "none.csv"))
    _reset(monkeypatch, KYOJIN_TUNABLEOP="0")
    assert gemm_tune.active() is False
    assert not seen                          # the results file is never even looked up
    _reset(monkeypatch, KYOJIN_TUNABLEOP="1")
    assert gemm_tune.active() is False and seen   # switch on: the lookup happens (missing file -> off)


def test_missing_file_is_noop(monkeypatch, tmp_path):
    _reset(monkeypatch, KYOJIN_TUNABLE_FILE=str(tmp_path / "none.csv"))
    assert gemm_tune.active() is False
    with gemm_tune.prefill_scope(2048):      # must not raise
        pass


def test_decode_chunk_never_enables(monkeypatch):
    monkeypatch.setitem(gemm_tune._state, "on", True)            # even with a loaded file, a 1-token step must not touch TunableOp
    entered = []
    monkeypatch.setattr(gemm_tune, "active", lambda: entered.append(1) or True)
    with gemm_tune.prefill_scope(1):
        pass
    assert not entered


def test_kill_switch_is_live_after_load(monkeypatch):
    gemm_tune._state["on"] = True            # file already loaded in this process
    monkeypatch.setenv("KYOJIN_TUNABLEOP", "0")
    assert gemm_tune.active() is False
    monkeypatch.setenv("KYOJIN_TUNABLEOP", "1")
    assert gemm_tune.active() is True
    gemm_tune._state["on"] = None


def test_shipped_file_is_the_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))                       # no user tune
    p = gemm_tune.resolve("gfx1151")
    assert p.endswith(os.path.join("backends", "tunable", "tunableop_gfx1151.csv")) and os.path.isfile(p)
    lines = open(p).read().splitlines()
    assert any(l.startswith("Validator,GCN_ARCH_NAME,gfx1151") for l in lines)    # torch rejects it on any other arch / stack
    assert gemm_tune.resolve("gfx9999").startswith(str(tmp_path))                 # no shipped file -> the user path (missing -> off)
    user = tmp_path / ".cache" / "kyojin" / "tunableop_gfx1151.csv"
    user.parent.mkdir(parents=True)
    user.write_text("x")
    assert gemm_tune.resolve("gfx1151") == str(user)                              # the user's own tune wins


def test_resolve_with_runtime_validators_skips_a_stale_user_tune(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    shipped = gemm_tune.resolve("gfx1151")
    from kyojin_core.tune import tunableop
    runtime = tunableop.file_validators(shipped)
    user = tmp_path / ".cache" / "kyojin" / "tunableop_gfx1151.csv"
    user.parent.mkdir(parents=True)
    stale = {**runtime, "HIPBLASLT_VERSION": "0-old"}
    user.write_text("".join(f"Validator,{k},{v}\n" for k, v in stale.items()) + "GemmTunableOp_Half_TN,tn_8_8_8_ld_8_8_8,Gemm_Hipblaslt_1,0.1\n")
    assert gemm_tune.resolve("gfx1151", runtime) == shipped                       # stale user tune passed over
    assert gemm_tune.resolve("gfx1151") == str(user)                              # no runtime validators: unchanged rule
    user.write_text("".join(f"Validator,{k},{v}\n" for k, v in runtime.items()) + "GemmTunableOp_Half_TN,tn_8_8_8_ld_8_8_8,Gemm_Hipblaslt_1,0.1\n")
    assert gemm_tune.resolve("gfx1151", runtime) == str(user)


def test_cpu_read_never_asks_tunableop(monkeypatch):
    """the TunableOp lookup opens the card (HIP queues): a CPU server must not hold one of the 3 places of a Strix"""
    pytest.importorskip("torch")
    import types

    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.sessions import SessionRead

    def asked():
        raise AssertionError("TunableOp asked by a CPU read")

    monkeypatch.setattr(gemm_tune, "active", asked)
    rd = SessionRead(types.SimpleNamespace(be=TorchRef("cpu")), list(range(8)))
    with rd.scope(8):
        pass
