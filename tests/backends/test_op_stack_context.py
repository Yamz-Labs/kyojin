# SPDX-License-Identifier: MIT
"""A device backend that serves blocks from a separate op stack object (CudaBackend.fast) must lose nothing on the way: what the graph walker binds on the
backend for a run (device positions, host tokens, ...) is what the block reads, and every `<block>_batch` hook of the stack is found on the backend.
Both holes were silent: the block took its slow / per-session path and the output stayed right."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.registry import backend_class  # noqa: E402
from kyojin_core.graph import kpool_block  # noqa: E402

KW = dict(n_head=2, head_dim=4, top_k=8, kpool=4, select_tail=True, rope_dim=4, rope_base=1e4, eps=1e-6, attn_k=None, attn_q_b=None, k_norm=None, proj=None,
          ape=None, gate=None)


@pytest.fixture(params=["cuda", "rocm"])
def be(request):
    return backend_class(request.param)("cpu")


def test_block_reads_the_positions_bound_on_the_backend(be, monkeypatch):
    seen = []
    monkeypatch.setattr(kpool_block, "buffered", lambda *a, cur_pos, **k: seen.append(cur_pos))
    monkeypatch.setattr(kpool_block, "buffered_batch", lambda *a, pos, **k: seen.append(pos))
    be._cur_pos, be._batch_pos = p = torch.tensor([5]), torch.tensor([5, 9])
    be.kpool_indexer(None, None, state={}, **KW)
    be.kpool_indexer_batch(None, None, states=[{}, {}], rows=1, **KW)
    assert seen[0] is p[0] and seen[1] is p[1]


def test_run_context_is_one_object_both_ways():
    from kyojin_core.backends.torch_device import RUN_CONTEXT
    be = backend_class("cuda")("cpu")
    for name in RUN_CONTEXT:
        assert getattr(be.fast, name, "unset") == "unset"        # an unbound name keeps the reader's own default
        setattr(be, name, 3)
        assert getattr(be.fast, name) == 3
        setattr(be.fast, name, 4)                                # a block that re-slices the positions per session (mla_sessions)
        assert getattr(be, name) == 4


def test_every_batch_hook_of_the_stack_is_on_the_backend():
    from kyojin_core.backends.cuda.backend import CudaBackend, _FastRef
    hooks = {b + s for b in CudaBackend.STACKED for s in ("_batch", "_sessions") if hasattr(_FastRef, b + s)}
    assert "engram_batch" in hooks                               # the probe sees the stack
    assert not {h for h in hooks if not hasattr(CudaBackend, h)}


# ---- on a card: every hook == the per-session loop, on the backend class the server builds
N, PRE = 3, 21


def _r(seed, *shape, s=1.0):
    return (torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * s).cuda()


def _kda():
    H, dk, dv, D, C = 2, 64, 64, 128, 3 * 2 * 64
    kw = dict(heads=H, dk=dk, dv=dv, conv_k=4, eps=1e-6, qkv=_r(1, C, D, s=0.1), f_a=_r(2, 16, D, s=0.1), f_b=_r(3, H * dk, 16, s=0.1), g_a=_r(4, 16, D, s=0.1),
              g_b=_r(5, H * dv, 16, s=0.1), b=_r(6, H, D, s=0.1), o=_r(7, D, H * dv, s=0.1), conv=_r(8, C, 4, s=0.3), A_log=_r(9, H, s=0.3),
              dt_bias=_r(10, H * dk, s=0.3), o_norm=_r(11, dv).abs() + 0.5)
    return "kda", kw, lambda n, at: (_r(20 + at, n, D),)


def _attn_mla():
    H, R, P, nope, vd = 16, 128, 16, 48, 32
    kw = dict(n_head=H, kv_lora=R, rope_dim=P, window=0, k_b=_r(3, H, R, nope, s=0.1), v_b=_r(4, H, vd, R, s=0.1), sinks=_r(5, H))
    return "attn_mla", kw, lambda n, at: (_r(30 + at, n, H * (nope + P), s=0.5), _r(60 + at, n, R + P, s=0.5), "pos")


def _engram():
    from tests.backends.test_engram_pf_stage import HC, HD, Table, params, weights

    class NpTable(Table):
        def rows_np(self, ids):
            return self.rows(ids).float().cpu().numpy()
    kw = dict(hc=HC, head_dim=HD, table=NpTable(0, []), **params(0), **{k: v.cuda() for k, v in weights(0).items()})
    return "engram", kw, lambda n, at: (_r(40 + at, n, HC, 16), "tokens")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
@pytest.mark.parametrize("case", [_kda, _attn_mla, _engram], ids=lambda f: f.__name__[1:])
def test_batch_hook_equals_the_session_loop_on_the_served_backend(case):
    be = backend_class("rocm" if torch.version.hip else "cuda")("cuda")
    name, kw, rows_of = case()
    loop, bat = [{} for _ in range(N)], [{} for _ in range(N)]

    def ins(n, at):
        fill = {"pos": torch.arange(at, at + n).cuda(), "tokens": (torch.arange(n) * 7 % 11 + at % 5).cuda()}
        return [fill[a] if isinstance(a, str) else a for a in rows_of(n, at)]
    with torch.inference_mode():
        for i in range(N):                                       # each session at its own length
            for st in (loop[i], bat[i]):
                getattr(be, name)(*ins(PRE + i, 0), state=st, **kw)
        for step in range(3):
            per = [ins(1, PRE + i + step) for i in range(N)]
            want = torch.cat([getattr(be, name)(*a, state=loop[i], **kw) for i, a in enumerate(per)])
            flat = [torch.cat(x) for x in zip(*per)]
            be._host_tokens = flat[-1].tolist() if name == "engram" else None
            got = getattr(be, name + "_batch")(*flat, states=bat, rows=1, **kw)
            be._host_tokens = None
            assert got is not None, "the hook handed the step back to the per-session loop"
            assert (got.float() - want.float()).abs().max() <= 1e-3 * want.float().abs().max() + 1e-6, step
