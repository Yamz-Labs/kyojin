"""In-place rewind of the kernel-path SWA ring + pool slot (graph.swa_ring.rewind) from its record of the last eager call (_rec: start n0 and
the ring / staging rows that call overwrote). The record describes ONE call: it may only serve a rewind whose snapshot is the state before that
call (the spec verify contract: snap n == n0, keep <= the call's rows). Captured decode replays do not clear it, and the prefix-reuse callers
pass {'n': 0} + an absolute keep: using the record there set n = n0 + keep and claimed success; the slot must refuse (restore a mark / replay)."""
import pytest

torch = pytest.importorskip("torch")
import kyojin_core.backends.attn_kernels as AK  # noqa: E402
from kyojin_core.graph import swa_ring as SR  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402


def _after_eager_call(n0=96, T=12, W=8, R=4, hd=16):
    g = torch.Generator().manual_seed(0)
    cap = W + 16
    st = {"ring_buf": torch.randn(cap, hd, generator=g).half(), "n": n0 + T, "pool": torch.randn(64, hd, generator=g).half(), "np": (n0 + T) // R,
          "_W": W, "_ratio": R, "kvc_buf": torch.randn(R, hd, generator=g), "sc_buf": torch.randn(R, hd, generator=g), "ent_buf": torch.zeros(hd)}
    idx_w = (n0 + torch.arange(T)) % cap
    old_ring = torch.randn(T, hd, generator=g).half()
    kv_w = st["ring_buf"][idx_w].clone()
    st["_rec"] = (n0, idx_w, old_ring, st["kvc_buf"].clone(), st["sc_buf"].clone(), kv_w, torch.randn(T, hd, generator=g),
                  torch.randn(T, hd, generator=g), cap, R)
    return st


def test_absolute_prefix_rewind_does_not_use_the_last_call_record():
    st = _after_eager_call()
    ok = SI.rewind_states({"a": st}, {"a": {"n": 0}}, 100)               # sessions.reuse_prefix / graph_mtp: back to position 100 from 0
    assert not ok or st["n"] == 100, st["n"]                              # trunk: True with n = 96 + 100 = 196


def test_record_older_than_the_snapshot_is_refused():
    st = _after_eager_call()
    assert not SR.rewind(st, {"n": 90}, 4)                          # snapshot of another call: the record does not describe it


def test_verify_contract_still_rewinds_in_place():
    st = _after_eager_call()
    ring_before = st["ring_buf"].clone()
    assert SI.rewind_states({"a": st}, {"a": {"n": 96, "np": 24, "_light": True}}, 5)
    assert st["n"] == 101 and st["np"] == 25 and st["_rec"] is None
    idx_w = (96 + torch.arange(12)) % st["ring_buf"].shape[0]
    assert torch.equal(st["ring_buf"][idx_w[:5]], ring_before[idx_w[:5]])  # kept rows of the call
    assert not torch.equal(st["ring_buf"][idx_w[5:]], ring_before[idx_w[5:]])  # dropped rows: the overwritten ring rows are back


@pytest.mark.skipif(not torch.cuda.is_available(), reason="kernel path (Triton) on a GPU")
@pytest.mark.parametrize("ratio", [0, 4])
def test_gpu_eager_call_then_prefix_reuse_rewind(ratio):
    """op level: prefill 96, a 12-row eager call (sets the record), rewind as prefix reuse does ({'n': 0}, keep 100): either refused, or the
    state continues exactly as a fresh prefill of 100 rows; and the verify contract (snap before the call, keep 4) continues exactly"""
    from kyojin_core.backends.torch_ref import TorchRef

    class Fast(AK.AttnKernels, TorchRef):
        pass

    dev, DT, H, hd, D, W = "cuda", torch.float16, 16, 128, 256, 32
    g = torch.Generator(device=dev).manual_seed(2)
    r = lambda *s, sc=1.0: torch.randn(*s, generator=g, device=dev) * sc  # noqa: E731
    w = dict(ckv=r(hd, D, sc=D ** -0.5).to(DT), cgate=r(hd, D, sc=D ** -0.5).to(DT), cape=r(max(ratio, 1), hd, sc=0.1), cnorm=(1 + 0.1 * r(hd)).to(DT),
             sinks=r(H))
    kw = dict(n_head=H, head_dim=hd, rope_dim=64, window=W, ratio=ratio, eps=1e-6, base=1e4, yarn=None, **w)
    be = Fast()
    rows = lambda T: (r(T, H * hd, sc=0.5).to(DT), r(T, hd).to(DT), r(T, D).to(DT))  # noqa: E731
    pre, ev, cont = [rows(48), rows(48)], rows(12), [rows(20), rows(1), rows(1)]

    def feed(st, calls, p0):
        out = []
        for q, kv, x in calls:
            T = q.shape[0]
            out.append(be.attn_swa_pool(q, kv, x, torch.arange(p0, p0 + T, device=dev), state=st, **kw))
            p0 += T
        return out

    def cut(c, k):
        return tuple(t[:k] for t in c)

    for keep_abs, snap_of in ((100, "zero"), (100, "before")):
        st = {}
        feed(st, pre, 0)
        snap = SI.snapshot_states({"a": st}) if snap_of == "before" else {"a": {"n": 0}}
        feed(st, [ev], 96)
        assert st.get("_rec") is not None, "the 12-row call did not record (eager path not taken)"
        keep = keep_abs if snap_of == "zero" else keep_abs - 96
        if not SI.rewind_states({"a": st}, snap, keep):
            assert snap_of == "zero"                                      # refusing is the correct answer to an absolute rewind
            continue
        assert st["n"] == keep_abs, st["n"]
        got = feed(st, cont, keep_abs)
        fresh = {}
        feed(fresh, pre, 0)
        feed(fresh, [cut(ev, keep_abs - 96)], 96)
        want = feed(fresh, cont, keep_abs)
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
