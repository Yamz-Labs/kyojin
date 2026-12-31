import pytest


def test_draft_sources_single_binder():
    from kyojin_core.spec.binder import draft_sources
    assert draft_sources(env={}, pack_dir=None, cfg=None) == []
    pytest.importorskip("mlx")
    from kyojin_core.spec.heads import block_drafter as m
    assert not hasattr(m, "draft_sources")


def test_a_named_drafter_dir_comes_before_a_discovered_sibling(tmp_path):
    import json
    from kyojin_core.spec.binder import draft_sources
    for name, extra in (("target", {}), ("a_sibling", {"dflash_config": {"block_size": 4}}), ("named", {"dflash_config": {"block_size": 4}})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps({"hidden_size": 64, "vocab_size": 100, **extra}))
    sib, named, pack = str(tmp_path / "a_sibling"), str(tmp_path / "named"), str(tmp_path / "target")
    assert draft_sources(env={}, pack_dir=pack, cfg={}) == [sib, named]
    assert draft_sources(env={"KYOJIN_DRAFT_DIR": named}, pack_dir=pack, cfg={}) == [named, sib]
