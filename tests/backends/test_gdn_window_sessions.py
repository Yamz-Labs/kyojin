"""One decode row of N sessions on the served gdn buffers (conv window [1, C, W], recurrent S [1, R, H, DK, DV]) in one launch a stage, against the served
kernels session by session: the same outputs and states to the rounding of two fp32 sums, step after step."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("triton")
from kyojin_core.backends import kda_triton as kt  # noqa: E402
from kyojin_core.backends.cuda.blocks_exl3_gdn_kda import served  # noqa: E402
from kyojin_core.graph.gdn_ops import gdn_conv_width  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.graph.rec_rows import window_sessions  # noqa: E402

DEV = "cuda"


@pytest.mark.parametrize("N,n_k,n_v,dk,dv,R", [(2, 16, 16, 128, 128, 1), (5, 16, 32, 128, 128, 1), (9, 8, 8, 128, 128, 4), (32, 16, 16, 128, 128, 1)])
def test_one_launch_matches_the_served_kernels(N, n_k, n_v, dk, dv, R):
    try:
        S = served()
    except Exception as e:                                                 # noqa: BLE001
        pytest.skip(f"no served kernels: {e}")
    gen = torch.Generator(DEV).manual_seed(N)
    rand = lambda *s: torch.randn(*s, device=DEV, generator=gen)
    C, K = 2 * n_k * dk + n_v * dv, 4
    taps, norm, eps = (rand(C, K) * 0.5).bfloat16(), torch.rand(dv, device=DEV, generator=gen) + 0.5, 1e-6
    W = gdn_conv_width(K, R)
    a = [(rand(1, C, W).bfloat16(), rand(1, R, n_v, dk, dv) * 0.1) for _ in range(N)]
    b = [(c.clone(), r.clone()) for c, r in a]
    gn = S.GatedRMSNorm(None, "norm", eps, out_dtype=torch.half, gate_activation="silu")
    gn.device, gn.weight, gn._numel = torch.device(DEV), torch.nn.Parameter(norm, requires_grad=False), dv
    slot = torch.zeros(1, dtype=torch.int32, device=DEV)
    for _ in range(6):
        mixed, z = rand(N, C).bfloat16(), rand(N, n_v, dv).bfloat16()
        g, beta = -torch.rand(N, n_v, device=DEV, generator=gen), torch.rand(N, n_v, device=DEV, generator=gen).bfloat16()
        got = window_sessions(get_ops("torch"), kt, (mixed, z, g, beta), a, conv=taps, norm=norm, eps=eps, dtype=torch.float16, sigmoid=False,
                              n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=K)
        assert got is not None and got.dtype == torch.float16 and got.shape == (N, n_v * dv)
        want = []
        for i, (c, r) in enumerate(b):
            m = S.conv(mixed_qkv=mixed[i][None, :, None].contiguous(), conv_state=c, recurrent_slots=slot, conv1d_weight=taps, conv1d_bias=None, history=False)
            y = S.rule(mixed_qkv=m, beta=beta[i][None, None], g=g[i][None, None], recurrent_state=r, recurrent_slots=slot, recurrent_base=None, history=False,
                       save_state=True, num_k_heads=n_k, num_v_heads=n_v, k_dim=n_k * dk, v_dim=n_v * dv, k_head_dim=dk, v_head_dim=dv, params={},
                       channelwise_g=False, g_cumsum=False)
            want.append(gn.forward(y, {}, gate=z[i][None, None]).reshape(1, -1))
        want = torch.cat(want).float()
        assert (got.float() - want).norm() / want.norm() < 6e-3          # the served chain passes its rows on in bf16 (2^-9), the one launch in fp32
        for (ca, ra), (cb, rb) in zip(a, b):
            assert torch.equal(ca[..., 1:], cb[..., 1:])                      # column 0 is older than the 4 taps
            assert (ra[:, 0] - rb[:, 0]).norm() / rb[:, 0].norm() < 6e-3
            assert torch.equal(ra[:, 1:], rb[:, 1:])


def _served_case(N, R=1):
    n_k = n_v = 4; dk = dv = 64
    gen = torch.Generator(DEV).manual_seed(N)
    C = 2 * n_k * dk + n_v * dv
    taps, norm = (torch.randn(C, 4, device=DEV, generator=gen) * 0.5).bfloat16(), torch.rand(dv, device=DEV, generator=gen) + 0.5
    st = [{"conv": torch.randn(1, C, gdn_conv_width(4, R), device=DEV, generator=gen).bfloat16(), "rec": torch.randn(1, R, n_v, dk, dv, device=DEV, generator=gen) * 0.1,
           "_K": 4, "_hist": R, "_hT": 0} for _ in range(N)]
    geo = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4)

    def step(states, rows, owners):
        return window_sessions(get_ops("torch"), kt, rows, [(s["conv"], s["rec"]) for s in states], conv=taps, norm=norm, eps=1e-6, dtype=torch.float16, sigmoid=False,
                               owners=states if owners else (), **geo)

    def rows(n):
        return (torch.randn(n, C, device=DEV, generator=gen).bfloat16(), torch.randn(n, n_v, dv, device=DEV, generator=gen).bfloat16(),
                -torch.rand(n, n_v, device=DEV, generator=gen), torch.rand(n, n_v, device=DEV, generator=gen).bfloat16())
    return st, [{k: v.clone() if torch.is_tensor(v) else v for k, v in s.items()} for s in st], step, rows


@pytest.mark.parametrize("kept", [0, 1, 2, 3])
def test_a_put_off_store_gives_the_same_bits_to_every_reader(kept, monkeypatch):
    from kyojin_core.graph.gdn_state_kinds import GdnRecurrent
    from kyojin_core.spec import kda_rec
    from kyojin_core.spec.state_iface import _clone_inplace
    monkeypatch.setattr(kt, "put_off", lambda Ss: True)
    st, ref, step, rows = _served_case(5)
    kind, early = GdnRecurrent(), GdnRecurrent().snapshot(ref[0])
    same = lambda a, b: torch.equal(a["rec"][:, 0], b["rec"][:, 0]) and torch.equal(a["conv"][..., :4], b["conv"][..., :4])
    for _ in range(4 + kept):
        p = rows(5)
        assert torch.equal(step(st, p, True), step(ref, p, False))
    assert int(st[0][kda_rec.COUNT][0]) == kept and all(torch.equal(s["rec"], r["rec"]) == (kept == 0) for s, r in zip(st, ref))
    snap = kind.snapshot(st[0])
    assert same(snap, ref[0]) and not set(snap) & {kda_rec.KEPT, kda_rec.COUNT, kda_rec.SCALAR}
    clone = _clone_inplace(st[1])
    assert torch.equal(clone["rec"].to(DEV), ref[1]["rec"])
    assert kind.arm(st[2], 4) and same(st[2], ref[2]) and kda_rec.KEPT not in st[2]
    kind.restore(st[0], early)
    assert same(st[0], early) and kda_rec.KEPT in st[0]
    kind.reset(st[3])
    assert not st[3]["rec"].any() and not st[3][kda_rec.COUNT].any()
    monkeypatch.setattr(kt, "put_off", lambda Ss: False)                   # a smaller batch stores at every step and takes over the kept rows
    p = rows(1)
    assert torch.equal(step(st[4:], p, True), step(ref[4:], p, False)) and torch.equal(st[4]["rec"], ref[4]["rec"])
    kind.restore(ref[0], early); monkeypatch.setattr(kt, "put_off", lambda Ss: True)
    p = rows(1)                                                            # a restored session goes on from the snapshot, not from the rows kept before
    assert torch.equal(step(st[:1], p, True), step(ref[:1], p, False))
    kda_rec.settle(st[0])
    assert same(st[0], ref[0])


def test_a_view_of_an_arena_or_an_armed_state_is_stored_at_every_step():
    from kyojin_core.spec import kda_rec
    pool = torch.zeros(3, 1, 4, 64, 64, device=DEV)
    conv = torch.zeros(1, 768, 4, device=DEV)
    assert kda_rec.live({"conv": conv, "rec": pool[1:2]}) is None
    assert kda_rec.live({"conv": conv, "rec": torch.zeros(1, 4, 4, 64, 64, device=DEV)}) is None
    assert kda_rec.live({"conv": conv, "rec": torch.zeros(1, 1, 4, 64, 64, device=DEV)}).shape == (4, 64, 64)


def test_the_capture_key_names_the_kept_rows():
    from kyojin_core.engine.graph_decode_ops import state_caps
    from kyojin_core.spec import kda_rec
    st = {"conv": torch.zeros(1, 768, 4, device=DEV), "rec": torch.zeros(1, 1, 4, 64, 64, device=DEV)}
    k = state_caps({"a": st})
    assert kda_rec.keep_of(st) is not None and state_caps({"a": st}) != k
