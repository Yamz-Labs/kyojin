"""spec/binder.py: a pack whose MTP tensors no draft head takes says so in the log, once; a pack without them stays quiet."""
import pytest

pytest.importorskip("torch")

from kyojin_core.spec import binder, drafter_error


class Weights:
    def __init__(self, *names):
        self._names = names

    def names(self):
        return list(self._names)


@pytest.fixture(autouse=True)
def no_earlier_error():
    drafter_error.clear()
    yield
    drafter_error.clear()


def bind(monkeypatch, W, logs, engine):
    """the two ways to the MTP head: a server's Target, or the executor of a session"""
    from types import SimpleNamespace as NS
    from kyojin_core.spec.heads import mtp_gqa, pack_heads
    monkeypatch.setattr(pack_heads, "mtp_layer_head", lambda *a: None)
    monkeypatch.setattr(mtp_gqa, "auto_drafter", lambda *a: None)
    at = dict(target=NS(weights=W)) if engine == "target" else dict(ex=NS(w=W))
    return binder.find_head({}, kinds=("mtp",), log=logs.append, **at)


@pytest.mark.parametrize("engine", ["target", "executor"])
@pytest.mark.parametrize("name", ["mtp.block.0.q.weight", "mtp_block.0.q.weight", "layers.40.nextn.proj.weight"])
def test_unknown_mtp_names_are_logged_once(monkeypatch, engine, name):
    W, logs = Weights("layers.0.attn.q.weight", name), []
    assert bind(monkeypatch, W, logs, engine) is None and bind(monkeypatch, W, logs, engine) is None
    assert len(logs) == 1 and "draft head not recognized" in logs[0] and name in logs[0]


@pytest.mark.parametrize("engine", ["target", "executor"])
def test_a_pack_without_mtp_tensors_is_quiet(monkeypatch, engine):
    logs = []
    assert bind(monkeypatch, Weights("layers.0.attn.q.weight", "layers.0.smtp.weight"), logs, engine) is None and not logs


def test_a_head_that_failed_to_bind_has_its_own_message(monkeypatch):
    drafter_error.record("test", KeyError("e_norm"))
    logs = []
    assert bind(monkeypatch, Weights("mtp.fc.weight"), logs, "target") is None and not logs
