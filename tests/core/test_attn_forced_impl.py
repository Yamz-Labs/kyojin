from kyojin_core.attn_dispatch import attn_impl, forced_impl


def test_forced_impl(monkeypatch):
    monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)
    assert forced_impl() == "auto"
    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "torch")
    assert forced_impl() == "torch" and attn_impl("attn_gqa") == "torch"
    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "0")
    assert forced_impl() == "auto"
