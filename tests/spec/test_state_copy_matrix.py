"""Generic state-copy matrix: every torch row store x every mark / clone / into_buffers / disk restore / rewind path across fresh and previously-long
sessions (specifically guards against stale `_ring*` flags when a short chat reuses a session that previously exceeded its sliding window)."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import tokidx_static as TI  # noqa: E402
from kyojin_core.engine import kv_ring  # noqa: E402
from kyojin_core.engine.kv_disk_adapters import torch_dump, torch_restore  # noqa: E402
from kyojin_core.graph.mla_state import cap_bucket, window_room, window_store_rows  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.kv import live as LIVE, window_rows as WR  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402

O, W = get_ops("torch"), 2048
TEXT, NEXT, OTHER = ([a + i * b % 997 for i in range(30000)] for a, b in ((5, 31), (11, 17), (3, 13)))


def _rows(ids, a, b, d=4):
    x = torch.tensor(ids[a:b], dtype=torch.float32) * 7 + torch.arange(a, b)
    return x.remainder(2039)[:, None] + torch.arange(d)


class _Full:
    window = 0
    fresh = staticmethod(lambda need: {"spec": {}, "_win_rows": need})

    def write(self, st, ids, a, b):
        kv = _rows(ids, a, b).reshape(b - a, 1, 4)
        if "kk" not in st:
            kv_ring.alloc_static_kv(st, torch, 1, 4, b, 0, False, "cpu", torch.float16)
        elif st["kk"].shape[1] < b:
            LIVE.ensure_rows(st, ("kk", "vv"), b, a)
        kv_ring.write_window_kv(st, torch, kv, kv, a, 0, False)

    def at(self, st, pos):
        return st["kk"][0, pos]


class _Window(_Full):
    window = W
    fresh = staticmethod(lambda need: {"spec": {"window": W}, "_win_rows": need})

    def write(self, st, ids, a, b):
        kv = _rows(ids, a, b).reshape(b - a, 1, 4)
        if "kk" not in st:
            n = WR.live_rows(W, max(b - a, int(st["_win_rows"])))
            kv_ring.alloc_static_kv(st, torch, 1, 4, b, W, not n, "cpu", torch.float16)
            if n:
                st.update(kk=torch.zeros(1, n, 4).half(), vv=torch.zeros(1, n, 4).half(), n=0, _ring_win=W)
        elif not st.get("_ring") and st["kk"].shape[1] < b:
            WR.grow(st, b, a)
        kv_ring.write_window_kv(st, torch, kv, kv, a, W, True)

    def at(self, st, pos):
        return st["kk"][0, pos % st["kk"].shape[1]]


class _Latent:
    window = 0
    fresh = staticmethod(lambda need: {"spec": {}, "max_ctx": 65536})

    def write(self, st, ids, a, b):
        if "k" not in st:
            cap = cap_bucket(b) if not self.window else min(cap_bucket(b), window_store_rows(self.window))
            st.update(k=torch.zeros(cap, 4).half(), n=0, _latent=1)
            if self.window:
                st.update(_swin=self.window, _base=0, base=torch.zeros(1, dtype=torch.int32))
        if self.window:
            window_room(O, st, a, b)
        elif st["k"].shape[0] < b:
            st["k"] = torch.cat([st["k"][:a], torch.zeros(cap_bucket(b) - a, 4).half()])
        base = int(st["base"]) if self.window else 0
        assert base == st.get("_base", 0)
        st["k"][a - base:b - base] = _rows(ids, a, b).half()
        st["n"] = b

    def at(self, st, pos):
        return st["k"][pos - (int(st["base"]) if self.window else 0)]


class _LatentWindow(_Latent):
    window = 512


class _TokenIndex:
    window = 0
    fresh = staticmethod(lambda need: {"spec": {}, "max_ctx": 65536})

    def write(self, st, ids, a, b):
        TI.ensure(st, b, 4, "cpu")
        assert int(st["n"]) == a
        TI.append(st, _rows(ids, a, b), torch.arange(a, b))
        st["n"] = b

    def at(self, st, pos):
        return st["ikbuf"][pos]


def _feed(k, ss, ids, a, b, chunk=512):
    for p in range(a, b, chunk):
        k.write(ss["ex"].state["s"], ids, p, min(b, p + chunk))
    ss["pos"] = b


def _session(k, need):
    return {"ex": NS(state={"s": k.fresh(need)}, rope_delta=0), "pos": 0}


def _used(k, need, had):
    ss = _session(k, had or need)
    if had:
        _feed(k, ss, OTHER, 0, had)
        SI.reset_states(ss["ex"].state)
        ss["pos"] = 0
    return ss


def _p_mark(k, n, more, had):
    ss = _session(k, n + more)
    _feed(k, ss, TEXT, 0, n)
    SI.mark_prefix(ss, TEXT[:n])
    _feed(k, ss, TEXT, n, n + min(more, 900))
    return ss if SI.restore_prefix(ss["ex"].state, ss["psnap"][1], pos=ss["pos"]) else None


def _p_lead(k, n, more, had):
    ss = _session(k, n + more)
    _feed(k, ss, TEXT, 0, n)
    SI.mark_prefix(ss, TEXT[:n], lead=True)
    _feed(k, ss, TEXT, n, n + 5000)
    return ss if SI.restore_prefix(ss["ex"].state, ss["lead_snaps"][0][1], pos=ss["pos"]) else None


def _p_clone(k, n, more, had, ahead=0, moved=False):
    src, dst = _session(k, n + ahead), _used(k, n + more, had)
    _feed(k, src, TEXT, 0, n + ahead)
    buf = SI.buffers_of(dst["ex"].state)
    if not SI.clone_prefix(src["ex"].state, dst["ex"].state, n, src_pos=n + ahead):
        return None
    if moved:
        SI.into_buffers(dst["ex"].state, buf)
    _feed(k, src, TEXT, n + ahead, n + ahead + 300)
    return dst


def _p_store(k, n, more, had):
    src, dst = _session(k, n), _used(k, n + more, had)
    _feed(k, src, TEXT, 0, n)
    SI.mark_prefix(src, TEXT[:n])
    _feed(k, src, TEXT, n, n + 40)
    tree = torch_dump(src, n)
    return dst if tree is not None and torch_restore(dst, tree, TEXT[:n], n) else None


def _p_rewind(k, n, more, had):
    ss = _session(k, n + more)
    _feed(k, ss, TEXT, 0, n)
    snap = SI.snapshot_states(ss["ex"].state, light=True)
    _feed(k, ss, TEXT, n, n + 16)
    return ss if SI.rewind_states(ss["ex"].state, snap, 0) else None


PATHS = {
    "mark": _p_mark,
    "lead": _p_lead,
    "clone_end": _p_clone,
    "clone_back": lambda *a: _p_clone(*a, ahead=16),
    "clone_into_buffers": lambda *a: _p_clone(*a, moved=True),
    "disk_restore": _p_store,
    "rewind": _p_rewind,
}
KINDS = {
    "full_gqa": _Full(),
    "window_gqa_2048": _Window(),
    "latent_full": _Latent(),
    "latent_window_512": _LatentWindow(),
    "token_index": _TokenIndex(),
}


@pytest.mark.parametrize("kind_name", list(KINDS))
@pytest.mark.parametrize("path_name", list(PATHS))
def test_state_copy_matrix(kind_name, path_name):
    k, path = KINDS[kind_name], PATHS[path_name]
    for n in (600, 2040, 6000, 20000):
        for more in (50, 1500):
            for had in (0, 900, 3000):
                ss = path(k, n, more, had)
                if ss is None:
                    continue
                ids, ss["pos"] = TEXT[:n] + NEXT[n:], n
                _feed(k, ss, ids, n, n + more, 37)
                pos = torch.arange(max(0, n + more - k.window) if k.window else 0, n + more)
                if len(pos):
                    bad = int((k.at(ss["ex"].state["s"], pos).float() != _rows(ids, int(pos[0]), n + more).to(torch.float16).float()).any(-1).sum())
                    assert bad == 0, f"{kind_name}/{path_name} n={n} more={more} had={had}: {bad}/{len(pos)} wrong"
