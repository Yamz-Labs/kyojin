"""The one Drafter contract (kyojin_core/spec/drafters.py): every block-head implementation is behind it, with the same surface."""
import pytest

from kyojin_core.spec.drafters import BlockConf, Drafter


def test_drafter_contract_defaults():
    d = Drafter()
    assert d.name == "none" and d.needs_taps is False
    d.reset([1, 2])
    d.push([3])
    assert d.propose(4) == []
    assert issubclass(BlockConf, Drafter)


def test_torch_block_drafters_implement_the_contract():
    pytest.importorskip("torch")
    from kyojin_core.spec.heads.context_drafter import FixedDepthDrafter
    from kyojin_core.spec.heads.context_drafter import ContextDrafter
    for cls in (FixedDepthDrafter, ContextDrafter):
        assert issubclass(cls, Drafter)
        assert cls.needs_taps is True
    assert issubclass(ContextDrafter, BlockConf)
    assert ContextDrafter.extend_conf is BlockConf.extend_conf
    assert callable(getattr(ContextDrafter, "propose_conf", None))


def test_mlx_block_drafters_implement_the_contract():
    pytest.importorskip("mlx.core")
    from kyojin_core.spec.heads.context_drafter import FixedDepthDrafter
    from kyojin_core.spec.heads.context_drafter import ContextDrafter
    for cls in (ContextDrafter, FixedDepthDrafter):
        assert issubclass(cls, Drafter)
        assert cls.needs_taps is True
    assert issubclass(ContextDrafter, BlockConf)
    assert callable(getattr(ContextDrafter, "batch_propose", None))
    assert callable(getattr(FixedDepthDrafter, "propose", None))


def test_every_drafter_answers_the_two_numbers_admission_reads():
    """a drafter without kv_bytes_per_token made the admission of a request raise, which admits: N users were all let in and ran out of memory"""
    from types import SimpleNamespace as NS

    from kyojin_core.server.batch_vram import drafter_kv
    from kyojin_core.spec.heads.context_drafter import ContextDrafter
    from kyojin_core.spec.lookup_mix import LookupMixDrafter
    for dr in (Drafter(), object.__new__(ContextDrafter), LookupMixDrafter()):
        assert drafter_kv({"dr": dr}) == (0.0, 0), type(dr).__name__
    head = NS(kv_bytes_per_token=lambda: 512, kv_rows=lambda: 7, state=NS(n_ctx=0), needs_taps=True, depth=3)
    assert drafter_kv({"dr": LookupMixDrafter(head)}) == (512.0, 7)                  # the mix forwards its head's


def test_a_block_drafter_reports_the_rings_it_allocates_whole():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace as NS

    from kyojin_core.server.batch_vram import drafter_fixed
    from kyojin_core.spec.heads.context_drafter import ContextDrafter
    dr = object.__new__(ContextDrafter)
    dr.head = NS(OPS="torch")
    ring = lambda: torch.zeros(1, 8, 16, 4, dtype=torch.float16)
    dr.__dict__["_st"] = NS(n_ctx=0, k=[ring(), ring()], v=[ring(), ring()], p=[torch.zeros(16), torch.zeros(16)])
    assert drafter_fixed({"dr": dr}) == 4 * 8 * 16 * 4 * 2 + 2 * 16 * 4
    assert drafter_fixed({"dr": Drafter()}) == 0 and drafter_fixed(None) == 0
