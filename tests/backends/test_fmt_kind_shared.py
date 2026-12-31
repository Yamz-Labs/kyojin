import pytest

from kyojin_core.backends.fmt_kind import is_exl3, is_fmt, raw_pair


class _W:
    def __init__(self, fmt):
        self.fmt = fmt


def test_predicates():
    assert is_exl3(_W("exl3")) and not is_exl3(_W("gguf")) and not is_exl3(None)
    assert is_fmt(_W("q8_0"), "nvfp4", "q8_0") and not is_fmt(None, "x")
    assert raw_pair(_W("nvfp4"), _W("nvfp4")) and raw_pair(_W("q8_0"), _W("q8_0"))
    assert not raw_pair(_W("nvfp4"), _W("q8_0")) and not raw_pair(_W("exl3"), _W("exl3"))
