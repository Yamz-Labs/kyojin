"""Prompt-end snapshot of the SWA ring + compressor pool slot of the kernel path (attn_kernels.attn_swa_pool: ring_buf / kvc_buf / sc_buf written IN
PLACE by prefill, verify and decode). The mark must own its rows: a shallow ('refs') copy shares the tensors, and the ring only holds window + 16
rows, so 17 rows decoded past the mark overwrite the marked window; restoring it then reads rows of positions after the mark."""
import pytest

torch = pytest.importorskip("torch")
import kyojin_core.backends.attn_kernels as AK  # noqa: E402  (registers graph.swa_ring.RingPoolKind)
from kyojin_core.graph import swa_ring as SR  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402


def _slot(W=8, R=4, hd=16, n=29):
    g = torch.Generator().manual_seed(0)
    cap = W + 16
    st = {"ring_buf": torch.randn(cap, hd, generator=g).half(), "n": n, "pool": torch.randn(32, hd, generator=g).half(), "np": n // R,
          "_W": W, "_ratio": R, "kvc_buf": torch.randn(R, hd, generator=g), "sc_buf": torch.randn(R, hd, generator=g),
          "ent_buf": torch.zeros(hd)}
    return st


def test_mark_owns_the_ring_and_staging_rows():
    st = _slot()
    want = {k: st[k].clone() for k in ("ring_buf", "kvc_buf", "sc_buf")}
    want_pool = st["pool"][:st["np"]].clone()
    sn = SI.snapshot_prefix({"a": st})
    assert sn["a"][0] == "hook"                                           # not 'refs': the kernel path mutates these buffers in place
    ring_ptr = st["ring_buf"].data_ptr()
    st["ring_buf"].add_(1.0)                                              # what decode does after the mark (in place, every slot)
    st["kvc_buf"].add_(1.0)
    st["sc_buf"].add_(1.0)
    st["n"], st["np"] = st["n"] + 40, st["np"] + 10
    assert SI.restore_prefix({"a": st}, sn, pos=st["n"])
    for k, v in want.items():
        assert torch.equal(st[k], v), k
    assert torch.equal(st["pool"][:7], want_pool)
    assert st["n"] == 29 and st["np"] == 7 and st["_rec"] is None
    assert st["ring_buf"].data_ptr() == ring_ptr                          # restored in place (captured graphs keep the pointer)
    st["ring_buf"].add_(5.0)                                              # the mark is read-only: a second restore still gives the marked rows
    assert SI.restore_prefix({"a": st}, sn, pos=st["n"])
    assert torch.equal(st["ring_buf"], want["ring_buf"])
    assert SI.prefix_bytes(sn) > 0                                        # owned bytes are counted (lead-mark budget)


def test_clone_into_a_fresh_slot():
    st = _slot()
    sn = SI.snapshot_prefix({"a": st})
    dst = {}
    assert SR.RingPoolKind("torch").prefix_restore(dst, sn["a"][2])
    for k in ("ring_buf", "kvc_buf", "sc_buf"):
        assert torch.equal(dst[k], st[k]) and dst[k].data_ptr() != sn["a"][2][k].data_ptr()
    assert torch.equal(dst["pool"][:7], st["pool"][:7]) and dst["n"] == 29 and dst["np"] == 7 and dst["_W"] == 8 and dst["_ratio"] == 4
    assert "ent_buf" in dst


@pytest.mark.skipif(not torch.cuda.is_available(), reason="kernel path (Triton) on a GPU")
@pytest.mark.parametrize("ratio", [0, 4])
def test_restore_after_decoding_past_the_ring_equals_a_fresh_prefill(ratio):
    """op level: prefill P, mark, decode 40 rows (> the 16 slack rows), restore, continue: == a fresh state that read only the prefix"""
    from kyojin_core.backends.torch_ref import TorchRef

    class Fast(AK.AttnKernels, TorchRef):
        pass

    dev, DT, H, hd, D, W = "cuda", torch.float16, 16, 128, 256, 32
    g = torch.Generator(device=dev).manual_seed(1)
    r = lambda *s, sc=1.0: torch.randn(*s, generator=g, device=dev) * sc  # noqa: E731
    w = dict(ckv=r(hd, D, sc=D ** -0.5).to(DT), cgate=r(hd, D, sc=D ** -0.5).to(DT), cape=r(max(ratio, 1), hd, sc=0.1), cnorm=(1 + 0.1 * r(hd)).to(DT),
             sinks=r(H))
    kw = dict(n_head=H, head_dim=hd, rope_dim=64, window=W, ratio=ratio, eps=1e-6, base=1e4, yarn=None, **w)
    be = Fast()
    P, DEC, CONT = 96, 40, 24
    rows = lambda T: (r(T, H * hd, sc=0.5).to(DT), r(T, hd).to(DT), r(T, D).to(DT))  # noqa: E731
    pre = [rows(48), rows(48)]
    dec = [rows(1) for _ in range(DEC)]
    cont = [rows(CONT)] + [rows(1) for _ in range(4)]

    def feed(st, calls, p0):
        out = []
        for q, kv, x in calls:
            T = q.shape[0]
            out.append(be.attn_swa_pool(q, kv, x, torch.arange(p0, p0 + T, device=dev), state=st, **kw))
            p0 += T
        return out, p0

    st = {}
    _, p = feed(st, pre, 0)
    assert "ring_buf" in st, "kernel path not taken (torch-format state)"
    sn = SI.snapshot_prefix({"a": st})
    _, p = feed(st, dec, p)
    assert SI.restore_prefix({"a": st}, sn, pos=p)
    got, _ = feed(st, cont, P)
    fresh = {}
    feed(fresh, pre, 0)
    want, _ = feed(fresh, cont, P)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
