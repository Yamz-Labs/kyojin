"""the native nextn MTP drafter is bound by default for the Mac engine."""
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")
from kyojin_core.server import mlx_meta  # noqa: E402
from kyojin_core.spec.heads import mtp_head  # noqa: E402
from kyojin_core.spec.heads.mtp_meta import nextn_names  # noqa: E402
from tests.mlx.test_mlx_mtp_gate import HY  # noqa: E402


def test_hy4_mtp_default_on(monkeypatch):
    for k in ("KYOJIN_MAC_SPEC", "KYOJIN_SPEC", "KYOJIN_SPEC_HEAD", "KYOJIN_SPEC_DEPTH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(mtp_head, "MTPHead", lambda g, be, W, io, *a, **k: SimpleNamespace(tap=io["tap"], g=g))
    names, log = {*nextn_names(42).values(), "token_embd.weight", "output.weight"}, []

    def bind(have):
        return mlx_meta._bind_drafter("/absent", HY, None, None, lambda n: n if n in have else None, 64, log=log.append)
    b, copy_only = bind(names)
    assert (b.head.layer_idx, b.head.shift, b.taps, b.depth, b.window) == (42, 0, ("hidden",), 2, 64) and not copy_only, log
    b, copy_only = bind(names - {"blk.42.nextn.hnorm.weight"})
    assert b.head is None and copy_only
    assert not any("not bound" in m for m in log), log
