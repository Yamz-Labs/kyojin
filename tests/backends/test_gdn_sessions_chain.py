"""Prompt slices of several sessions of a gated delta layer with states {hist, S}: one chain over all of them (rec_rows.delta_slices) gives each session its own rows,
state and prefix marks, as the same slices read one session at a time. A build without the chain (ROCm) reads them session by session: the same results."""
import types

import pytest

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@gpu
@pytest.mark.parametrize("H,HV,D", [(4, 8, 128), (2, 6, 64)])
@pytest.mark.parametrize("Ts,asks", [((211, 213, 210), ((), (), ())), ((200, 130, 90), ((150,), (64, 127), ())), ((1, 1, 140, 61, 2), ((), (), (3, 139), (), ())),
                                     ((2, 192, 70), ((1,), (192,), (69,)))])
def test_slices_of_several_sessions_match_each_session_alone(H, HV, D, Ts, asks):
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.rec_rows import delta_batch, delta_rows
    from kyojin_core.spec.state_iface import tap_device
    gen, width, NT = torch.Generator("cuda").manual_seed(D), (2 * H + HV) * D, sum(Ts)
    r = lambda *s: torch.randn(*s, device="cuda", generator=gen)
    be, taps, norm = TorchRef("cuda"), r(width, 4) * .5, torch.ones(D, device="cuda")
    p = r(NT, width), r(NT, HV * D), -r(NT, HV).abs() * .1, torch.sigmoid(r(NT, HV))
    kw = dict(n_k=H, n_v=HV, dk=D, dv=D, conv_k=4, eps=1e-6, conv=taps, norm=norm, gate_act="silu", dtype=torch.float32)
    start = [{"hist": r(3, width), "S": r(HV, D, D) * .05} for _ in Ts]

    def states():
        out = [{k: v.clone() for k, v in st.items()} for st in start]
        for st, a in zip(out, asks):
            if a:
                st["_tap_rows"] = 0, tuple(a)
        return out
    calls, f = [], be.chunk_sessions
    if f is not None:
        be.chunk_sessions = lambda *a: calls.append(1) or f(*a)
        be.chunk_sessions.takes = f.takes
    A, B, at = states(), states(), 0
    want = []
    for st, t in zip(A, Ts):
        want.append(delta_rows(be, tuple(x[at:at + t] for x in p), st, **kw))
        at += t
    got, want = delta_batch(be, p, B, list(Ts), **kw), torch.cat(want)
    rel = lambda x, y: float((x.float() - y.float()).norm() / y.float().norm())
    assert len(calls) == (f is not None)
    at = 0
    for a, b, t, ask in zip(A, B, Ts, asks):
        assert rel(got[at:at + t], want[at:at + t]) < 3e-3 and rel(b["S"], a["S"]) < 3e-3 and torch.equal(a["hist"], b["hist"])
        if tap_device(p[0].device):
            assert sorted(a.get("_at", {})) == sorted(b.get("_at", {})) == [m for m in sorted(ask) if "_tap_ok" in a and m % a["_tap_ok"] == 0]      # the rows this kernel says it can save at
            assert f is None or b["_tap_ok"] == 1                      # the chain: at any row
        for m in b.get("_at", {}):
            assert rel(b["_at"][m]["S"], a["_at"][m]["S"]) < 3e-3 and torch.equal(a["_at"][m]["hist"], b["_at"][m]["hist"])
        at += t


@gpu
def test_the_served_backend_keeps_the_marks_of_its_hooks():
    """a wrapper that lost `ragged` sent every prompt slice back to the per-session loop, without a word"""
    from kyojin_core.backends import torch_gdn_chunk as C
    from kyojin_core.graph import rec_rows as RR
    assert RR.gdn_batch.ragged and RR.gdn_batch.packs(types.SimpleNamespace(chunk_sessions=C.chunk_sessions))
    if torch.version.cuda:
        from kyojin_core.backends.cuda.backend import CudaBackend
        assert CudaBackend.gdn_batch.ragged and CudaBackend.kda_batch.ragged and CudaBackend.gdn_batch.packs(CudaBackend("cuda"))
