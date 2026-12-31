"""MLX StateKinds on the generic spec state interface: kind matching, and the MLX lone wave (driven only by snapshot/rewind/restore_states) == plain greedy on ERNIE-like state
(swa_pool dict + fixed / growing MLA) and Hy4-like state (growing MLA + kpool + ngram history = in-place rewind; gated-delta recurrent = snapshot restore + replay). CPU, tiny."""
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
os.environ["KYOJIN_MAC_SPEC"] = "1"
mx.set_default_device(mx.cpu)
from kyojin_core.engine import state_kinds as K
from kyojin_core.engine.ngram_hash import engram_compute_ids
from kyojin_core.backends.mlx_sparse_mla import KpoolState
from kyojin_core.backends.mlx_gqa_gdn import RecState
from kyojin_core.backends.mlx_mla import FixedMlaKV, MlaKV
from kyojin_core.backends.mlx_stepper import Stepper
from kyojin_core.spec.state_iface import KINDS, restore_states, rewind_states, snapshot_states

V, D = 32, 8
TOKEN_MAP = np.arange(V)
IDS = [3, 5, 7, 11, 3, 5, 7, 11, 3, 5, 7, 11, 3, 5, 7]


def ngram(toks, st=None):
    """the engram token history after `toks` (engine/ngram_hash: a context of 5 tokens)"""
    st = {} if st is None else st
    engram_compute_ids(toks, st, ngram=6, heads=1, mult=[1] * 6, primes=[7] * 5, offs=[0] * 5, token_map=TOKEN_MAP, pad_id=0)
    return st


def kind_names(states):
    return {k: next((x.name for x in KINDS if x.matches(v)), None) for k, v in states.items() if v is not None and not (isinstance(v, dict) and not v)}


def test_kinds_registered_and_match():
    K.register_all(); n = len(KINDS)
    K.register_all()
    assert len(KINDS) == n                                              # idempotent
    st = {"a": {"wk": 1, "wpos": 2}, "b": FixedMlaKV(8), "c": MlaKV(), "d": KpoolState(), "e": ngram([]), "f": RecState(), "g": None, "h": {}}
    st["b"]["lat"] = 1
    assert kind_names(st) == {"a": "mlx_swa_pool", "b": "mlx_mla_fixed", "c": "mlx_mla_grow", "d": "mlx_kpool", "e": "engram_static", "f": "mlx_recurrent"}


def test_object_kinds_rewind_and_restore():
    st = {"kp": KpoolState(), "ng": ngram([1, 2, 3, 4, 5]), "mla": MlaKV()}
    r = np.random.default_rng(0)
    st["kp"].val = st["kp"].gate = mx.array(r.normal(size=(5, 3)).astype(np.float32)); st["kp"].n = 5
    st["mla"].append(mx.zeros((5, 2)), mx.zeros((5, 2)))
    sn = snapshot_states(st)
    st["kp"].val = st["kp"].gate = mx.concatenate([st["kp"].val, st["kp"].val[:4]], 0); st["kp"].n = 9
    ngram([9, 9, 9, 9], st["ng"])
    st["mla"].append(mx.zeros((4, 2)), mx.zeros((4, 2)))
    assert rewind_states(st, sn, 2)
    assert st["kp"].n == 7 and st["kp"].val.shape[0] == 7 and st["ng"]["toks"].tolist() == [3, 4, 5, 9, 9] and st["mla"].n == 7
    restore_states(st, sn)
    assert st["kp"].n == 5 and st["kp"].val.shape[0] == 5 and st["ng"]["toks"].tolist() == [1, 2, 3, 4, 5] and st["mla"].n == 5
    st["rec"] = RecState()
    assert not rewind_states(st, snapshot_states(st), 1)                 # recurrent: replay


def test_lazy_none_snapshot_rewinds_kpool_and_ngram():
    """Slots that were None when snapshot_states ran (lazily populated during draft) must rewind cleanly to keep rows without TypeError."""
    st = {"kp": None, "ng": None}
    sn = snapshot_states(st)
    assert sn == {"kp": None, "ng": None}
    kp = KpoolState()
    kp.val = kp.gate = mx.zeros((4, 3), dtype=mx.float32)
    kp.n = 4
    st["kp"], st["ng"] = kp, ngram([1, 2, 3, 4])
    assert rewind_states(st, sn, 0)
    assert st["kp"].n == 0 and st["kp"].val is None and st["ng"]["toks"].size == 0


class Hy4Toy:
    """tokens -> embedding -> growing MLA-like latent + kpool prefix sums + ngram (previous token) + gated-delta-like recurrence -> logits"""
    def __init__(self, rec):
        r = np.random.default_rng(3)
        self.E = mx.array(r.normal(size=(V, D)).astype(np.float32))
        self.Wk = mx.array((r.normal(size=(D, D)) / 3).astype(np.float32))
        self.Wl = mx.array(r.normal(size=(D * (4 if rec else 3), V)).astype(np.float32))
        self.rec = rec
        self.state = {"mla": MlaKV(), "kp": KpoolState(), "ng": {}, **({"rec": RecState()} if rec else {})}

    def run(self, tokens, pos, head_rows="last"):
        x, T = self.E[tokens], tokens.shape[0]
        s = self.state
        lat, _ = s["mla"].append(x @ self.Wk, x)
        feats = [mx.cumsum(lat, 0)[-T:] / (mx.arange(lat.shape[0])[-T:, None] + 1)]
        kp = s["kp"]
        kp.val = x if kp.val is None else mx.concatenate([kp.val, x], 0); kp.gate = kp.val; kp.n = kp.val.shape[0]
        feats.append(mx.cumsum(kp.val, 0)[-T:] ** 2 / 10)
        ng = s["ng"]
        ngram(tokens.tolist(), ng)
        h = ng["_hist"].tolist()
        prev = [h[len(h) - T + i - 1] if len(h) - T + i - 1 >= 0 else 0 for i in range(T)]
        feats.append(self.E[mx.array(prev, dtype=mx.int32)])
        if self.rec:
            rc = s["rec"]
            if rc.S is None:
                rc.S, rc.hist = mx.zeros((D,)), None
            S, outs = rc.S, []
            for t in range(T):
                S = S * 0.8 + mx.tanh(x[t] + S)
                outs.append(S)
            rc.S = S
            feats.append(mx.stack(outs, 0))
        lg = mx.concatenate(feats, -1) @ self.Wl
        return {"logits": lg if head_rows == "all" else lg[-1:]}


def plain(mk, ids, n):
    st = Stepper(mk(), chunk=7, compile=False)
    nxt, out = int(mx.argmax(st.prefill(ids)[-1]).item()), []
    for _ in range(n):
        out.append(nxt)
        nxt = int(mx.argmax(st.step([nxt])[-1]).item())
    return out


@pytest.mark.parametrize("rec", [False, True])
def test_hy4_like_spec_equals_plain(rec):
    mk = lambda: Hy4Toy(rec)
    from tests.mlx.test_mlx_spec_rewind import serve
    out, s, _ = serve(Stepper(mk(), chunk=7, compile=False), IDS, 40)
    assert out == plain(mk, IDS, 40)
    assert s["rewinds"] > 0 and s["drafted"] > 0, s
    assert (s["replays"] > 0) == rec, s                                   # kpool / ngram / MLA rewind in place; the recurrent slot forces restore + replay


def test_ernie_like_spec_equals_plain_and_rewinds():
    from tests.mlx.test_mlx_spec_rewind import ToyEx, plain as eplain, serve
    for fixed in (True, False):
        out, s, _ = serve(Stepper(ToyEx(fixed), chunk=7, compile=False), IDS, 40)
        assert out == eplain(fixed, IDS, 40)
        assert s["rewinds"] > 0 and s["replays"] == 0, s


def test_fixed_pos_kv_snapshot_holds_no_buffer():
    """position-indexed fixed KV: the snapshot keeps no array (a live reference would make the compiled step copy the whole buffer every verify),
    rewind and restore leave the buffers in place (the caller moves n back)"""
    from kyojin_core.backends.mlx_sparse_mla import FixedKpoolLn
    kv, kp = FixedMlaKV(16), FixedKpoolLn.__new__(FixedKpoolLn)
    dict.__init__(kp)
    kv["lat"], kv["kpe"], kp["rows"] = mx.ones((16, 4)), mx.zeros((16, 2)), mx.ones((16, 3))
    st = {"kv": kv, "kp": kp}
    snap = snapshot_states(st)
    assert snap == {"kv": {}, "kp": {}}
    lat = kv["lat"]
    assert rewind_states(st, snap, 1)
    restore_states(st, snap)
    assert st["kv"]["lat"] is lat and set(st["kv"]) == {"lat", "kpe"} and "rows" in st["kp"]
