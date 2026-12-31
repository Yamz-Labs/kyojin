"""metal_nax.nax_status is probed once per process: the answer describes the GPU, whatever the default device of the first caller."""
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def test_probe_does_not_depend_on_the_default_device(monkeypatch):
    from kyojin_core.ext.mlx import metal_nax as NX
    from kyojin_core.ext.mlx import sdpa_dec
    old, got = mx.default_device(), []
    try:
        for dev in (mx.gpu, mx.cpu):
            mx.set_default_device(dev)
            monkeypatch.setattr(NX, "_status", None)
            got.append(NX.nax_status())
        assert got[0] == got[1] and got[0]["arch"].startswith("applegpu")
        assert not sdpa_dec.nax_ok()                         # a Metal kernel is never routed to on the cpu
    finally:
        mx.set_default_device(old)
