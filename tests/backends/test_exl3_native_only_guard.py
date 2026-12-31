import pytest

pytest.importorskip("torch")

from kyojin_core.backends import exl3_kernels  # noqa: E402
from kyojin_core.identity import NativeOnlyError


def test_served_linear_fails_closed_without_ext(monkeypatch):
    import kyojin_core.ext as ext
    monkeypatch.setattr(ext, "has_native_ext", lambda: False)
    monkeypatch.setattr(ext, "_SERVED_LINEAR", {})
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    with pytest.raises(NativeOnlyError):
        exl3_kernels.served_linear()
