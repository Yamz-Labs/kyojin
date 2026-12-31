"""kyojin_core/settings.py: the declared user settings."""
import pathlib

import pytest

from kyojin_core import settings

ROOT = pathlib.Path(settings.__file__).parent


def test_every_row_is_read_somewhere():
    src = "".join(p.read_text(errors="ignore") for p in ROOT.rglob("*.py") if p.name != "settings.py")
    assert not [n for n in settings.SETTINGS if n not in src]


@pytest.mark.parametrize("name", sorted(settings.SETTINGS))
def test_row_is_well_formed_and_unset_is_the_default(name, monkeypatch):
    s = settings.SETTINGS[name]
    assert name.startswith("KYOJIN_") and s.type in ("flag", "int", "str") and s.help
    monkeypatch.delenv(name, raising=False)
    assert settings.get(name) == s.default


def test_values(monkeypatch):
    for name, raw, want in (("KYOJIN_HIP_GRAPH", "0", False), ("KYOJIN_HIP_GRAPH", "yes", True), ("KYOJIN_ADMIN_FLAGS", "1", True),
                            ("KYOJIN_ADMIN_FLAGS", "yes", False), ("KYOJIN_LOAD_THREADS", "3", 3), ("KYOJIN_LOAD_THREADS", "x", 8),
                            ("KYOJIN_KV_DISK", " /d ", "/d")):
        monkeypatch.setenv(name, raw)
        assert settings.get(name) == want, (name, raw)
    with pytest.raises(KeyError):
        settings.get("KYOJIN_NOT_A_SETTING")


def test_internal_switches_keep_their_own_parsing(monkeypatch):
    """the three internal switches read in settings.py: names, defaults and what each value means; none of them is a row of the table"""
    names = ("KYOJIN_KV_DISK_IDLE_S", "KYOJIN_SHARED_KV_GRAPH", "KYOJIN_MLA_ABSORB_Q8")
    assert not set(names) & set(settings.SETTINGS)
    for n in names:
        monkeypatch.delenv(n, raising=False)
    assert settings.kv_disk_idle_s(30.0) == 30.0 and settings.shared_kv_graph() is True and settings.mla_absorb_q8() is None
    for raw, want in (("", 30.0), ("x", 30.0), ("0", 0.0), ("-5", 0.0), ("0.1", 0.1)):
        monkeypatch.setenv(names[0], raw)
        assert settings.kv_disk_idle_s(30.0) == want, raw
    for raw, want in (("0", False), ("", True), ("off", True), ("false", True), (" 0", True), ("1", True)):
        monkeypatch.setenv(names[1], raw)
        assert settings.shared_kv_graph() is want, raw
    for raw in ("", "0", "1", " 1 "):
        monkeypatch.setenv(names[2], raw)
        assert settings.mla_absorb_q8() == raw
