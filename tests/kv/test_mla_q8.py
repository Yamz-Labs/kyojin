"""KYOJIN_MLA_KV=q8 latent store: quant round trip, write / view, the eager shadow fold-back (CPU)."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.kv import mla_q8 as MQ  # noqa: E402


@pytest.mark.parametrize("R,P", [(512, 0), (512, 64), (128, 128)])
def test_roundtrip_error_bound(R, P):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(257, R + P, generator=g) * torch.rand(257, 1, generator=g) * 8
    x[3, 5] = 40.0                                           # an outlier only costs its own group
    c, s = MQ.quant(x, R, P)
    y = MQ.dequant(c, s, R, P, torch.float32)
    assert c.dtype == torch.int8 and s.shape == (257, MQ.n_groups(R, P))
    for g_, (a, b) in enumerate(MQ._bounds(R, P)):
        err = (y[:, a:b] - x[:, a:b]).abs().amax(1)
        assert bool((err <= x[:, a:b].abs().amax(1) / 254 * 1.01 + 1e-6).all())
    rel = ((y - x).norm() / x.norm()).item()
    assert rel < 0.01


def test_zero_rows_and_bytes():
    c, s = MQ.quant(torch.zeros(4, 576), 512, 64)
    assert bool((MQ.dequant(c, s, 512, 64, torch.float32) == 0).all())
    st = {}
    MQ.alloc(st, 1000, 512, 0, "cpu")
    assert st["k"].numel() * 1 + st["ks"].numel() * 2 == 1000 * 528      # vs 1024 B / token fp16


def test_supported_flag(monkeypatch):
    monkeypatch.delenv("KYOJIN_MLA_KV", raising=False)
    assert not MQ.supported(512, 0)
    monkeypatch.setenv("KYOJIN_MLA_KV", "q8")
    assert MQ.supported(512, 0) and MQ.supported(512, 64) and not MQ.supported(512, 32) and not MQ.supported(512, 0, window=128) and not MQ.supported(100, 0)


def test_eager_shadow_folds_new_rows_back():
    R, P = 128, 0
    st = {}
    MQ.alloc(st, 64, R, P, "cpu")
    g = torch.Generator().manual_seed(1)
    a = torch.randn(10, R, generator=g)
    MQ.write(st, a, 0)
    st["n"] = 10
    b = torch.randn(3, R, generator=g)

    def core(sh):                                             # the fp16 core: append b at [n, n + T)
        n = sh["n"]
        assert sh["k"].shape[0] == n + 3 and sh["k"].dtype == torch.float32
        assert torch.allclose(sh["k"][:n], MQ.dequant(st["k"][:n], st["ks"][:n], R, P, torch.float32))
        sh["k"][n:n + 3] = b
        sh["n"] = n + 3

    sh = MQ.shadow(st, 3, torch.float32)
    core(sh)
    MQ.fold(st, sh)
    assert st["n"] == 13
    got = MQ.dequant(st["k"][10:13], st["ks"][10:13], R, P, torch.float32)
    assert (got - b).abs().max() < b.abs().max() / 100


def test_decode_growth_keeps_codes_and_scales_paired():
    """the captured-decode growth (graph_decode._grow_state) of a q8 latent store must grow the scales with the codes: growing `k` alone left
    `ks` short, and the next eager write past it failed (glm 8K prefix hit on hip: 'expanded size (18) must match (90)'). CPU-only."""
    from kyojin_core.backends.cuda.graph_decode import _grow_state
    R, P, cap, n = 512, 64, 300, 290
    st = {}
    MQ.alloc(st, cap, R, P, "cpu")
    rows = torch.randn(n, R + P)
    MQ.write(st, rows, 0)
    st["n"], st["max_ctx"] = n, 4096
    _grow_state(st, n, n + 90)
    assert st["k"].shape[0] == st["ks"].shape[0] >= n + 90
    new = torch.randn(90, R + P)
    MQ.write(st, new, n)                                               # the eager fold-back of a 90-row prefill chunk
    got = MQ.dequant(st["k"][:n + 90], st["ks"][:n + 90], R, P, torch.float32)
    ref = torch.cat([rows, new])
    assert (got - ref).abs().max() <= ref.abs().max() / 100


def test_ensure_repairs_a_store_grown_codes_only():
    R, P = 512, 0
    st = {}
    MQ.alloc(st, 100, R, P, "cpu")
    st["n"] = 100
    st["k"] = torch.cat([st["k"], torch.zeros(50, R, dtype=torch.int8)])  # codes grown without scales (the old path)
    MQ.ensure(st, 120)
    assert st["k"].shape[0] == st["ks"].shape[0] >= 120


def test_q8_layout_is_one_contract():
    """kpool_mla_op and ctx_plan read the q8 latent layout from kv/mla_q8 (no second copy of the group size / count / index)"""
    from kyojin_core.backends import kpool_mla_op as MLO
    from kyojin_core.engine import ctx_plan as CP
    assert MLO.q8_num_groups is MQ.n_groups and MLO.q8_group_index is MQ.group_index and MLO.Q8_GROUP_SIZE == MQ.G
    for R, P in ((512, 64), (512, 0), (256, 128), (576, 0)):
        spec = {"kind": "kv", "kv_lora": R, "rope_dim": P}
        assert MQ.layout_ok(R, P)
        assert CP.slot_cost(spec, {}, "q8")[0] == R + P + 2 * MQ.n_groups(R, P)
        assert [MQ.group_index(c, R) for c in (0, 63, 64, R - 1, R, R + P - 1 if P else R)][:4] == [0, 0, 1, R // MQ.G - 1]
    assert not MQ.layout_ok(500, 64) and not MQ.layout_ok(512, 32) and not MQ.layout_ok(512, 64, window=128)
    assert CP.slot_cost({"kind": "kv", "kv_lora": 512, "rope_dim": 64, "window": 128}, {}, "q8")[0] == (512 + 64) * 2
