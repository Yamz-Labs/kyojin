# SPDX-License-Identifier: MIT
"""KYOJIN_KVWIN (kv/kvwin): the exact window ring next to a packed store has its own key, one buffer per state, and is off when it cannot be right"""
import types

import pytest
torch = pytest.importorskip("torch")

from kyojin_core.engine import kv_disk
from kyojin_core.kv import kvwin, qc_static
from kyojin_core.spec import state_iface as SI


@pytest.fixture(autouse=True)
def _ring_on(monkeypatch):
    monkeypatch.setenv("KYOJIN_KVWIN", "4:128")


def _packed(rows=0):
    st = {}
    qc_static.alloc(st, 512, 2, 64, 4, 4, "cpu")
    st["n"] = rows
    st["kk"][:, :rows] = 7
    st["_kvwin"].ov_k[:] = 1.0
    return st


def _sess(st, n):
    return {"ex": types.SimpleNamespace(state={"kv": st}, rope_delta=0), "pos": n, "psnap": (list(range(n)), {"kv": ("n", n)})}


def test_the_ring_is_not_the_swa_capacity_key():
    st = _packed(300)
    assert "_ring" not in st and (st["_kvwin"].cfg.S, st["_kvwin"].cfg.W) == (4, 128)
    sess = {"ex": types.SimpleNamespace(state={"kv": st}, rope_delta=0), "pos": 300}
    SI.mark_prefix(sess, list(range(100)), lead=True)           # these raised TypeError: int() of the ring object
    SI.mark_prefix(sess, list(range(300)))
    tree = kv_disk.torch_dump(sess, 300)
    assert sess["psnap"] and tree["kv"][0] == "n" and "_kvwin" not in tree["kv"][1]


def test_two_clones_have_their_own_window_buffers():
    src = {"kv": _packed(300)}
    a, b = {"kv": {}}, {"kv": {}}
    assert SI.clone_prefix(src, a, 300) and SI.clone_prefix(src, b, 200)
    rings = [x["kv"]["_kvwin"] for x in (src, a, b)]
    assert len({id(r) for r in rings}) == 3 and len({r.ov_k.data_ptr() for r in rings}) == 3 and len({r.ov_v.data_ptr() for r in rings}) == 3
    a["kv"]["_kvwin"].ov_k[:] = 5.0
    assert torch.all(rings[0].ov_k == 1.0) and torch.all(rings[2].ov_k[:, :4] == 1.0)        # sinks copied, nothing shared
    assert torch.all(rings[2].ov_k[:, 4:] == 0.0)
    assert kvwin.ctx_for(b["kv"], 200) is None                  # the window is cold until W + MAX_DRAFT rows are written again
    assert kvwin.ctx_for(b["kv"], 200 + 128 + kvwin.MAX_DRAFT) is not None


def test_small_rewinds_add_up():
    st = _packed(300)
    kvwin.note_rewind(st, 300, 290)
    assert kvwin.ctx_for(st, 290) is not None
    kvwin.note_rewind(st, 290, 280)                             # 20 rows below the furthest one written
    assert kvwin.ctx_for(st, 280) is None
    other = _packed(300)
    SI.restore_prefix({"kv": other}, {"kv": ("n", 100)})        # a prompt-end mark moves the counter too
    assert kvwin.ctx_for(other, 100) is None


@pytest.mark.parametrize("fresh", [True, False])
def test_a_restored_session_runs_on_the_pool_alone_until_its_reset(fresh):
    tree = kv_disk.torch_dump(_sess(_packed(300), 300), 300)
    st = _packed(50)
    if fresh:                                                   # buffers too small to be written in place: allocated anew
        for k in ("kk", "vv", "sk", "sv"):
            st[k] = st[k][:, :256].clone()
    ring = st["_kvwin"]
    assert kv_disk.torch_restore(_sess(st, 50), tree, list(range(300)), 300)
    assert st["_kvwin"] is ring and kvwin.ctx_for(st, 10_000) is None                        # its sink rows are another sequence's
    SI.reset_states({"kv": st})
    assert kvwin.ctx_for(st, 10_000) is not None


def test_the_batched_packed_path_leaves_a_ringed_state_to_the_per_session_loop():
    from kyojin_core.backends import torch_static_store as S
    states = [_packed(10), _packed(10)]
    assert S._packed_sessions(None, None, None, None, states, 1, 2, 2, 64) is None
