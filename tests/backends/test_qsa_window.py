"""QSA score window of a captured decode step: first `_qcap` blocks (live length bucket), never fewer than the live blocks or the top-n width."""
import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.backends.cuda.graph_decode import QSA_WINDOW_BLOCKS, set_index_window, _state_caps
from kyojin_core.graph.kpool_plan import window
from kyojin_core.graph.qsa_block import BLOCKS


def _qsa_window(st, need_p=None, min_rows=0):
    return window(st, need_p, min_rows, *BLOCKS)


def _st(cap, r=4):
    return {"blk_k": torch.zeros(cap, 8), "tail_k": torch.zeros(r, 8), "_blk_ids": torch.arange(cap), "n": 0}


def test_window_follows_live_length_not_capacity():
    st = _st(9216)                                   # a 32K-ctx reserve (r=4): past the portable top-n's 8192 blocks
    set_index_window(st, 740)
    assert st["_qcap"] == QSA_WINDOW_BLOCKS
    bk, ids = _qsa_window(st, need_p=740 // 4 + 2, min_rows=512)
    assert bk.shape[0] == ids.shape[0] == QSA_WINDOW_BLOCKS


def test_window_never_exceeds_capacity_and_grows_with_length():
    st = _st(1280)
    set_index_window(st, 4000)
    assert st["_qcap"] == 1280                      # 1002 live blocks -> the first bucket, capped at the capacity
    set_index_window(st, 30000)
    assert st["_qcap"] == 1280
    st = _st(20000)
    set_index_window(st, 32400)                       # a 32.2K prompt + 128 tokens: still the first bucket (no recapture after a warm-up)
    assert st["_qcap"] == QSA_WINDOW_BLOCKS == 8192   # the widest row the one-launch top-n takes (ext/portable_glue.try_portable_topn)
    set_index_window(st, 33000)                       # 8252 blocks: next power of two
    assert st["_qcap"] == 2 * QSA_WINDOW_BLOCKS


def test_window_ignored_when_it_would_drop_live_blocks_or_the_topn_width():
    st = _st(9216)
    set_index_window(st, 740)
    bk, _ = _qsa_window(st, need_p=9000)           # host-side length outgrew the window: full buffer
    assert bk.shape[0] == 9216
    bk, _ = _qsa_window(st, need_p=None, min_rows=9000)   # top-n wider than the window: full buffer
    assert bk.shape[0] == 9216


def test_no_window_set_means_full_buffer_and_capture_key_follows_it():
    st = _st(9216)
    assert _qsa_window(st)[0].shape[0] == 9216
    k0 = _state_caps({"a": st})
    set_index_window(st, 740)
    assert _state_caps({"a": st}) != k0             # a window change recaptures


def _kst(cap, k=4, d=8):
    return {"pk": torch.zeros(cap, d), "gt_buf": torch.zeros(k, d), "ik_buf": torch.zeros(k, d), "_gend": torch.arange(cap) * k + (k - 1), "n": 0}


def test_kpool_window_follows_live_length_and_is_set_by_grow_state():
    from kyojin_core.backends.cuda.graph_decode import _grow_state
    from kyojin_core.graph.kpool_plan import window as _kpool_window
    st = _kst(68096)                                  # GLM c272384 pool (k=4): 68K blocks for a 32K live length
    _grow_state(st, 32768, 32769)
    assert st["_qcap"] == 16384                       # 8194 live blocks -> bucket 16384, 4x fewer score rows than the buffer
    pk, gend = _kpool_window(st, None, min_rows=512)
    assert pk.shape[0] == gend.shape[0] == 16384 and pk.data_ptr() == st["pk"].data_ptr()
    pk, _ = _kpool_window(st, need_p=20000)           # host-side length outgrew the window: full buffer
    assert pk.shape[0] == 68096


def test_kpool_window_capture_key_follows_it_and_unset_means_full_buffer():
    from kyojin_core.backends.cuda.graph_decode import _grow_state
    from kyojin_core.graph.kpool_plan import window as _kpool_window
    st = _kst(20000)
    assert _kpool_window(st)[0].shape[0] == 20000
    k0 = _state_caps({"a": st})
    _grow_state(st, 740, 741)
    assert st["_qcap"] == QSA_WINDOW_BLOCKS and _state_caps({"a": st}) != k0
    _grow_state(st, 33000, 33001)                      # reserve-style call with a long need: window widens, never narrows below the live blocks
    assert st["_qcap"] == 2 * QSA_WINDOW_BLOCKS
