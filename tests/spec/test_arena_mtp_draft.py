"""BatchMTPDraft over a HeadArena (the MTP heads' KV of every session through one address table) drafts what each session's own PackMTPDrafter drafts."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import BatchMTPDraft, HeadArena, PackMTPDrafter  # noqa: E402
from kyojin_core.spec.heads.mtp_head import PackMTPHead  # noqa: E402

# head_dim=16 meets slot_arena_refusal (16..512), so accelerator runs take the Triton split-K kernel and capture/replay a real CUDA/HIP graph
D, V, NH, NKV, HD = 64, 50, 4, 2, 16
CFG = {"hidden_size": D, "vocab_size": V, "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "rms_norm_eps": 1e-6,
       "partial_rotary_factor": 0.5, "rope_theta": 1e4, "attn_output_gate": False}

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEQS = ([1, 2, 3, 4, 5], [9, 8, 7, 6, 5], [11, 13, 17, 19, 23])     # depth + 1 pending rows each: no pad row (a cat store would keep one)


def weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3
    P = "mtp.layers.0."
    w = {"mtp.fc.weight": r(D, 2 * D), "mtp.pre_fc_norm_embed.weight": 1 + r(D), "mtp.pre_fc_norm_hidden.weight": 1 + r(D), "mtp.norm.weight": 1 + r(D),
         "embed.weight": r(V, D) * 3, "head.weight": r(V, D) * 3, P + "attn_norm.weight": 1 + r(D), P + "ffn_norm.weight": 1 + r(D),
         P + "attn.q.weight": r(NH * HD, D), P + "attn.k.weight": r(NKV * HD, D), P + "attn.v.weight": r(NKV * HD, D), P + "attn.o.weight": r(D, NH * HD),
         P + "attn.q_norm.weight": 1 + r(HD), P + "attn.k_norm.weight": 1 + r(HD), P + "mlp.gate.weight": r(2 * D, D), P + "mlp.up.weight": r(2 * D, D),
         P + "mlp.down.weight": r(D, 2 * D)}
    return w.get


def hid(tok, pos):
    g = torch.Generator().manual_seed(1000 * int(tok) + int(pos))
    return torch.randn(1, D, generator=g)


def feed(dr, ids):
    dr.reset(ids)
    dr.state.n_ctx = 0
    dr.feed(torch.cat([hid(ids[j], j) for j in range(len(ids) - 1)]).to(DEV))
    return dr


def test_arena_and_batched_drafts_equal_the_solo_ones():
    W, depth = weights(1), 3
    make = lambda: PackMTPDrafter(PackMTPHead(TorchRef(DEV), lambda n: None if W(n) is None else W(n).to(DEV), CFG), depth=depth, graph=False)
    solo = [feed(make(), ids).propose(depth) for ids in SEQS]
    drs = [make() for _ in SEQS]
    batch = BatchMTPDraft(drs, graph=False).run([feed(d, ids).pending() for d, ids in zip(drs, SEQS)])
    assert batch.tolist() == solo
    ha = HeadArena(len(SEQS), NKV, HD, DEV, margin_gib=0.0)
    drs = [make() for _ in SEQS]
    pend = [feed(d, ids).pending() for d, ids in zip(drs, SEQS)]
    for i, d in enumerate(drs):
        d.reserve(64)
        assert ha.adopt(i, d.m)
    bd = BatchMTPDraft(drs[:1], warmups=1, arena=ha, bucket=len(SEQS))
    assert bd.run(pend, drs, list(range(len(SEQS)))).tolist() == solo
    # a subset of the bucket, not in slot order: the rest of the bucket drafts on the dummy slot
    drs = [make() for _ in SEQS[:2]]
    pend = [feed(d, ids).pending() for d, ids in zip(drs, SEQS)]
    for i, d in zip((2, 0), drs):
        assert ha.adopt(i, d.m)
    bd = BatchMTPDraft(drs[:1], warmups=1, arena=ha, bucket=len(SEQS))
    for _ in range(3 if DEV == "cuda" else 1):                      # CUDA: eager warmup, capture, replay
        assert bd.run(pend, drs, [2, 0]).tolist() == solo[:2]
    if DEV == "cuda":
        assert bd.gf is not None and bd.gf.n_capture == 1 and bd.gf.last_replayed


def test_arena_mrope_deltas_stay_per_session_regardless_of_graph_builder():
    """a HeadArena shared by a text session (delta 0) and a photo session (delta -7) must draft identically to solo regardless of which session built the graph,
    and pick up a changed delta on the next run via HeadArena.sync"""
    mcfg = {**CFG, "rope_parameters": {"mrope_section": [2, 2, 0], "mrope_interleaved": True}}
    W, depth = weights(2), 3
    seqs = ([1, 2, 3, 4, 5], [11, 12, 13, 14, 15])

    def make(delta, s):
        m = PackMTPHead(TorchRef(DEV), lambda n: None if W(n) is None else W(n).to(DEV), mcfg)
        m.set_rope_delta(delta)
        m.ensure(64, DEV)
        return feed(PackMTPDrafter(m, depth=depth, graph=False), s)

    for deltas in ((0, -7), (-7, 0), (0, 11)):
        solo = [make(d, s).propose(depth) for d, s in zip(deltas, seqs)]
        for builder in (0, 1):
            ha = HeadArena(2, NKV, HD, DEV, margin_gib=0.0)
            drs = [make(d, s) for d, s in zip(deltas, seqs)]
            pend = [dr.pending() for dr in drs]
            for i, dr in enumerate(drs):
                dr.reserve(64)
                assert ha.adopt(i, dr.m)
            bd = BatchMTPDraft([drs[builder]], warmups=1, arena=ha, bucket=2)
            got = bd.run(pend, drs, [0, 1]).tolist()
            assert got == solo, f"deltas={deltas} builder={builder}: {got} != {solo}"

    # reuse the same HeadArena + BatchMTPDraft after warm-up / capture / replay, then flip slot 1's delta from -7 to 0
    ha = HeadArena(2, NKV, HD, DEV, margin_gib=0.0)
    drs = [make(d, s) for d, s in zip((0, -7), seqs)]
    for i, dr in enumerate(drs):
        dr.reserve(64)
        assert ha.adopt(i, dr.m)
    bd = BatchMTPDraft([drs[0]], warmups=1, arena=ha, bucket=2)
    want_before = [make(d, s).propose(depth) for d, s in zip((0, -7), seqs)]
    for _ in range(3 if DEV == "cuda" else 1):                              # CUDA: eager warmup, capture, replay before flipping delta
        assert bd.run([dr.pending() for dr in drs], drs, [0, 1]).tolist() == want_before
        for dr, s in zip(drs, seqs):
            dr.m.reset()
            feed(dr, s)
    if DEV == "cuda":
        assert bd.gf is not None and bd.gf.n_capture == 1 and bd.gf.last_replayed
    drs[1].m.set_rope_delta(0)
    want_after = [make(d, s).propose(depth) for d, s in zip((0, 0), seqs)]
    for _ in range(2 if DEV == "cuda" else 1):                              # CUDA: replay the ALREADY captured graph with the new slot delta
        assert bd.run([dr.pending() for dr in drs], drs, [0, 1]).tolist() == want_after
        if DEV == "cuda":
            assert bd.gf.n_capture == 1 and bd.gf.last_replayed
        for dr, s in zip(drs, seqs):
            dr.m.reset()
            feed(dr, s)


def test_mrope_head_clamps_negative_image_positions_to_zero():
    """an mrope draft head fed image rows with a negative decode delta must never ask the backend for a rope position below 0"""
    from kyojin_core.graph import poshint

    mcfg = {**CFG, "rope_parameters": {"mrope_section": [2, 2, 0], "mrope_interleaved": True}}
    W = weights(3)
    seen = []

    class SpyRef(TorchRef):
        def rope_heads(self, x, pos, rope_pos=None, **kw):
            rp = pos if rope_pos is None else rope_pos
            seen.append(rp.detach().cpu())
            return super().rope_heads(x, pos, rope_pos=rope_pos, **kw)

    m = PackMTPHead(SpyRef(DEV), lambda n: None if W(n) is None else W(n).to(DEV), mcfg)
    m.set_rope_delta(-10)
    m.ensure(64, DEV)
    toks = torch.arange(1, 16, device=DEV)
    H = torch.cat([hid(j, j) for j in range(15)]).to(DEV)
    m.forward(toks, H, torch.arange(15, device=DEV))
    assert seen and all(int(rp.min()) >= 0 for rp in seen)
    assert torch.equal(seen[0], torch.arange(15).add(-10).clamp_min(0))
    neg = torch.tensor([-3, 0, 7])
    assert poshint.host_bounds(neg) == (-3, 7)
    be = TorchRef("cpu")
    prev = poshint.enter(be, neg)
    try:
        assert poshint.host_bounds(neg) == (-3, 7)
    finally:
        poshint.leave(be, prev)
