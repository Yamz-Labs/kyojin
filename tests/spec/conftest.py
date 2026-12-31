import pytest


@pytest.fixture(autouse=True)
def _lookup_flag_default_off(monkeypatch):
    """the Mac test modules export their serve defaults (KYOJIN_SPEC_LOOKUP=1) into os.environ at import; the shared spec path must be tested from the real default (unset)"""
    monkeypatch.delenv("KYOJIN_SPEC_LOOKUP", raising=False)
