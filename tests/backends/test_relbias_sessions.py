# SPDX-License-Identifier: MIT
"""attn_gqa_bias_sink, windowed attn_gqa and short_conv over N sessions, each session's own state or the slot arena: the answers and the states of the per-session calls"""
import types

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU only", allow_module_level=True)

from kyojin_core.backends.rocm.kernels.glue_short_conv import EPI_ADD  # noqa: E402
from kyojin_core.graph.arena import SlotArena  # noqa: E402
from kyojin_core.graph.conv_ring import conv_taps  # noqa: E402

NH, NKV, HD, EXT, C = 8, 2, 128, 64, 256
KW = dict(n_head=NH, n_kv=NKV, head_dim=HD, ext=EXT)


def _be():
    if getattr(torch.version, "hip", None):
        from kyojin_core.backends.torch_rocm import TorchRocmBackend
        return TorchRocmBackend("cuda")
    from kyojin_core.backends.cuda.backend import CudaBackend
    return CudaBackend("cuda")


def _rows(n):
    r = lambda *s: torch.randn(*s, device="cuda")
    return r(n, NH * HD) * 0.3, r(n, NKV * HD), r(n, NKV * HD), r(n, NH, EXT), r(n, NH)


def _prompts(be, lens, glob, window, sets=2):
    out = [[{"_win_rows": True} for _ in lens] for _ in range(sets)]
    for i, n in enumerate(lens):
        x = _rows(n)
        for states in out:
            for a in range(0, n, 400):
                b = min(n, a + 400)
                be.attn_gqa_bias_sink(*(t[a:b] for t in x), torch.arange(a, b, device="cuda"), glob=glob, window=window, state=states[i], **KW)
    return out


def _loop(be, x, pos, states, T, **kw):
    return torch.cat([be.attn_gqa_bias_sink(*(t[i * T:(i + 1) * T] for t in x), pos[i * T:(i + 1) * T], state=s, **KW, **kw) for i, s in enumerate(states)])


@pytest.mark.parametrize("T", [1, 3])
@pytest.mark.parametrize("glob,window,lens", [(True, 0, (5, 300, 1100, 40)), (False, 512, (5, 300, 40, 480)), (False, 512, (5, 1535, 700, 2000, 300)), (True, 0, (9,) * 16)])
def test_attention_of_n_sessions_is_that_of_each(T, glob, window, lens):
    torch.manual_seed(0)
    be, N, kw, fused = _be(), len(lens), dict(glob=glob, window=window), 0
    one, many = _prompts(be, lens, glob, window)
    at = list(lens)
    for _ in range(12):
        x, pos = _rows(N * T), torch.tensor([p + t for p in at for t in range(T)], device="cuda", dtype=torch.int32)
        ref = _loop(be, x, pos, one, T, **kw)
        y = be.attn_gqa_bias_sink_batch(*x, pos, states=many, rows=T, **KW, **kw)
        fused += y is not None
        y = _loop(be, x, pos, many, T, **kw) if y is None else y             # a store to grow: the loop's call
        assert y.shape == ref.shape and y.dtype == ref.dtype
        assert (y - ref).abs().max().item() < 5e-3
        at = [p + T for p in at]
        assert [s["n"] for s in many] == at == [s["n"] for s in one]
    assert fused >= 9
    for a, b in zip(one, many):
        assert torch.equal(a["kk"], b["kk"]) and torch.equal(a["vv"], b["vv"])


@pytest.mark.parametrize("glob,window,lens", [(True, 0, (5, 300, 700)), (False, 512, (5, 1535, 300))])
def test_attention_through_the_arena(glob, window, lens):
    torch.manual_seed(1)
    be = _be()
    one, many = _prompts(be, lens, glob, window)
    node = types.SimpleNamespace(state="a", block="attn_gqa_bias_sink", params={**KW, "glob": glob, "window": window}, weights={}, ins=())
    ar = SlotArena(types.SimpleNamespace(nodes=[node]), 4, 4096, "cuda")
    exs = [types.SimpleNamespace(state={"a": s}, g=types.SimpleNamespace(nodes=[node])) for s in many]
    assert ar.why_not(be, exs[0]) is None and all(ar.adopt(i, e) for i, e in enumerate(exs))
    at, ar.max_kv = list(lens), 2048
    for sids in ([0, 1, 2], [2, 0], [1, 2, 0]):                              # a leave, a join: the same launch, other slots; a bucket of 4, padding rows at position 0
        x, pos = _rows(4), torch.tensor([at[s] for s in sids] + [0] * (4 - len(sids)), device="cuda", dtype=torch.int32)
        slots = torch.tensor([ar.slot[s] for s in sids] + [ar.dummy] * (4 - len(sids)), device="cuda", dtype=torch.int32)
        for s in sids:
            assert many[s].get("_ring") or at[s] < many[s]["kk"].shape[1]
        ar.sync([exs[s] for s in sids], [ar.slot[s] for s in sids])
        y = be.attn_gqa_bias_sink_batch(*x, pos, states=ar.states_for("a", slots), rows=1, glob=glob, window=window, **KW)
        gate = torch.randn(4, NH * HD, device="cuda")                       # folded in the combine launch: the gate after it to the rounding (the write is repeated)
        folded = be.attn_gqa_bias_sink_batch(*x, pos, states=ar.states_for("a", slots), rows=1, glob=glob, window=window, gate=gate, **KW)
        n = len(sids)                                                      # the padding rows share one slot: only the live rows have an answer
        assert (folded[:n] - be.sigmoid_gate(y, gate)[:n]).abs().max().item() < 1e-6
        ref = _loop(be, [t[:n] for t in x], pos[:n], [one[s] for s in sids], 1, glob=glob, window=window)
        assert (y[:n] - ref).abs().max().item() < 5e-3
        for s in sids:
            at[s] += 1
            assert torch.equal(one[s]["kk"], many[s]["kk"]) and torch.equal(one[s]["vv"], many[s]["vv"])


@pytest.mark.parametrize("T", [1, 3])
@pytest.mark.parametrize("window", [0, 512])
def test_plain_attention_through_the_arena_is_that_of_the_per_set_launch(T, window):
    """live window stores, rings and a store that turns into its ring on the way (510 + rows > 512): the bits of the launch over the sessions' own list"""
    from kyojin_core.engine.graph_decode_inputs import DecodeInputs
    torch.manual_seed(3)
    be, dims = _be(), dict(n_head=NH, n_kv=NKV, head_dim=HD, window=window)
    lens = (5, 300, 510, 1535, 2000)
    one, per_set, many = ([{"_win_rows": True} for _ in lens] for _ in range(3))
    for i, n in enumerate(lens):
        q, k, v = _rows(n)[:3]
        for states in (one, per_set, many):
            for a in range(0, n, 400):
                b = min(n, a + 400)
                be.attn_gqa(q[a:b], k[a:b], v[a:b], torch.arange(a, b, device="cuda"), state=states[i], **dims)
    node = types.SimpleNamespace(state="a", block="attn_gqa", params=dims, weights={}, ins=("q", "k", "v", "pos"), outs=("a",))
    graph = types.SimpleNamespace(nodes=[node])
    ar = SlotArena(graph, 8, 4096, "cuda")
    exs = [types.SimpleNamespace(state={"a": s}, g=graph) for s in many]
    assert ar.why_not(be, exs[0]) is None and all(ar.adopt(i, e) for i, e in enumerate(exs)), ar.off_why
    at, ar.max_kv = list(lens), 4096
    for sids in ([0, 1, 2, 3, 4], [4, 2], [3, 0, 2], [2], [1, 4, 2, 0]):
        N, B = len(sids), 1 if len(sids) == 1 else 8 if len(sids) > 4 else 4
        for s in sids:
            for states in (one, per_set, many):
                DecodeInputs.grow_state(states[s], at[s], at[s] + T)
        ar.sync([exs[s] for s in sids], [ar.slot[s] for s in sids])
        x = _rows(B * T)[:3]
        pos = torch.tensor([at[s] + t for s in sids for t in range(T)] + [t for _ in range(B - N) for t in range(T)], device="cuda", dtype=torch.int32)
        slots = torch.tensor([ar.slot[s] for s in sids] + [ar.dummy] * (B - N), device="cuda", dtype=torch.int32)
        ar.at = ar.lone(B, [ar.slot[s] for s in sids])
        y = be.attn_gqa_batch(*x, pos, states=ar.states_for("a", slots), rows=T, **dims)
        live = [t[:N * T] for t in x]
        ref = torch.cat([be.attn_gqa(*(t[i * T:(i + 1) * T] for t in live), pos[i * T:(i + 1) * T], state=one[s], **dims) for i, s in enumerate(sids)])
        assert (y[:N * T] - ref).abs().max().item() < 5e-3
        if N > 1:
            batch = be.attn_gqa_batch(*live, pos[:N * T], states=[per_set[s] for s in sids], rows=T, **dims)
            assert batch is not None and torch.equal(y[:N * T], batch)
        else:
            be.attn_gqa(*live, pos[:T], state=per_set[sids[0]], **dims)
        for s in sids:
            at[s] += T
            many[s]["n"] = at[s]                                      # the graph's driver counts the rows of a replayed step
            assert per_set[s]["n"] == one[s]["n"] == at[s]
            used = min(at[s], one[s]["kk"].shape[1])
            assert torch.equal(one[s]["kk"][:, :used], many[s]["kk"][:, :used]) and torch.equal(one[s]["vv"][:, :used], many[s]["vv"][:, :used])
    assert not window or many[2].get("_ring")


@pytest.mark.parametrize("dynamic", [False, True])
def test_short_conv_through_the_arena(dynamic):
    torch.manual_seed(2)
    be, heads = _be(), C // 128
    kw = dict(k=4, channels=C, dynamic=dynamic, heads=heads, taps=torch.randn(C, 4, device="cuda"))
    one, many = ([{"spec": {"channels": 2 * C}} for _ in range(3)] for _ in range(2))
    at = [3, 21, 40]
    for i, n in enumerate(at):
        for off in (0, C):
            x, d = torch.randn(n, C, device="cuda"), torch.randn(n, heads * 4, device="cuda")
            for st in (one[i], many[i]):
                be._cur_pos = torch.arange(n, device="cuda", dtype=torch.int32)
                be.short_conv(x, *([d] if dynamic else []), off=off, state=st, **kw)
    node = types.SimpleNamespace(state="c", block="short_conv", params=dict(k=4, channels=C), weights={}, ins=())
    ar = SlotArena(types.SimpleNamespace(nodes=[node]), 4, 4096, "cuda")
    exs = [types.SimpleNamespace(state={"c": s}, g=types.SimpleNamespace(nodes=[node])) for s in many]
    assert ar.why_not(be, exs[0]) is None and all(ar.adopt(i, e) for i, e in enumerate(exs))
    for sids in ([0, 1, 2], [2, 0], [1]):
        B = 1 if len(sids) == 1 else 4
        pos = torch.tensor([at[s] for s in sids] + [0] * (B - len(sids)), device="cuda", dtype=torch.int32)
        slots = torch.tensor([ar.slot[s] for s in sids] + [ar.dummy] * (B - len(sids)), device="cuda", dtype=torch.int32)
        for off in (0, C):
            for lone in ((None,) if B > 1 else (ar.slot[sids[0]],)):
                x, d = torch.randn(B, C, device="cuda"), torch.randn(B, heads * 4, device="cuda")
                be._batch_pos, ar.at = pos, lone
                y = be.short_conv_batch(x, *([d] if dynamic else []), off=off, states=ar.states_for("c", slots), rows=1, **kw)
                res = torch.randn(B, C, device="cuda")                       # the residual the launch absorbs (the store is repeated)
                folded = be.short_conv_batch(x, *([d] if dynamic else []), off=off, states=ar.states_for("c", slots), rows=1, **kw, res=res, epi=EPI_ADD)
                for i, s in enumerate(sids):                                 # the bits of the launch of one session that absorbs it
                    solo = be._conv_rows(x[i:i + 1], one[s]["ring"][:, off:off + C].clone(), conv_taps(kw["taps"], 4, C), pos[i:i + 1],
                                         dyn=d[i:i + 1].reshape(1, heads, 4) if dynamic else None, res=res[i:i + 1], epi=EPI_ADD)
                    assert torch.equal(folded[i:i + 1], solo)
                assert (folded - y - res)[:len(sids)].abs().max().item() < 2e-6
                for i, s in enumerate(sids):
                    be._cur_pos = pos[i:i + 1]
                    ref = be.short_conv(x[i:i + 1], *([d[i:i + 1]] if dynamic else []), off=off, state=one[s], **kw)
                    assert torch.equal(y[i:i + 1], ref)
        for s in sids:
            at[s] += 1
            assert torch.equal(one[s]["ring"], many[s]["ring"])
