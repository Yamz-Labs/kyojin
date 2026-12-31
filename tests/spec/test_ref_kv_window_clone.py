import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

from kyojin_core.spec import state_iface as SI


def _state(N, keep, win):
    pos = torch.arange(N)[-keep:]
    return {"k": pos.float().reshape(-1, 1, 1).clone(), "v": pos.float().reshape(-1, 1, 1).clone(), "pos": pos.clone(), "_win": win}


def test_whole_cache_clone_unchanged():
    src = {"k": torch.arange(10.).reshape(10, 1, 1), "v": torch.arange(10.).reshape(10, 1, 1), "pos": torch.arange(10)}
    dst = {"a": {}}
    assert SI.clone_prefix({"a": src}, {"a": dst["a"]}, 6)
    assert dst["a"]["pos"].tolist() == list(range(6))
    assert not SI.clone_prefix({"a": src}, {"a": {}}, 11)


def test_windowed_cache_clone_at_its_end_and_below():
    win = 8
    src = _state(100, win + 4, win)                      # positions 88 .. 99
    d = {}
    assert SI.clone_prefix({"a": src}, {"a": d}, 100)    # at the end: all live rows
    assert d["pos"].tolist() == list(range(88, 100)) and d["_win"] == win
    d = {}
    assert SI.clone_prefix({"a": src}, {"a": d}, 96)     # 4 rows back: window 88 .. 95 still there
    assert d["pos"].tolist() == list(range(88, 96))
    assert not SI.clone_prefix({"a": src}, {"a": {}}, 90)  # needs keys 82 .. 89: dropped


def test_windowed_cache_without_window_tag_refuses():
    src = _state(100, 12, 8)
    del src["_win"]
    assert not SI.clone_prefix({"a": src}, {"a": {}}, 100)
