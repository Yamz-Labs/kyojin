# SPDX-License-Identifier: MIT
"""Verify that `inkling2_loop` routes through the native generic MLX stepper (no legacy `backends/ink2` or `mlx_inkling2` wrapper)
and matches the float32 numpy reference on the native-format twin (inkling2_twin.py)."""
import json
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

import inkling2_ref as R                                  # noqa: E402
import inkling2_twin as TW                                # noqa: E402
from kyojin_core import identity                          # noqa: E402
from kyojin_core.server import mlx_engine as ME           # noqa: E402

IDS = [5, 11, 3, 27, 8, 19, 40, 2, 17, 33, 1, 22, 9, 36]


@pytest.fixture(scope="module", autouse=True)
def _fp32_stream():
    """the reference is float32 numpy: pin the fp32 residual stream (the MLX default is fp16 since 4df15fcc1, V1 numerics)"""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KYOJIN_MLX_STREAM", "fp32")
        yield


@pytest.fixture(scope="module")
def twin(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("twin"))
    TW.make_twin(d, 0)
    return d


@pytest.fixture(scope="module")
def ref(twin):
    return R.run(twin, IDS, log=lambda *a: None)


@pytest.fixture(scope="module")
def make(twin):
    cfg = json.load(open(os.path.join(twin, "config.json")))
    return ME.generic_stepper_factory(twin, cfg, 64, 4, log=lambda *a: None)


def test_inkling2_routes_to_generic_stepper_without_legacy_wrapper():
    assert "inkling2_loop" not in ME.STEPPERS
    assert ME.stepper_builder("inkling2_loop")[0] is ME.generic_stepper_factory
    assert ME.stepper_builder("unknown_arch")[0] is ME.generic_stepper_factory


def test_generic_inkling2_matches_reference_and_is_native(make, ref):
    identity.clear_external()
    st = make()
    lg = st.prefill(IDS[:6])
    np.testing.assert_allclose(np.array(lg[-1]), ref["logits"][5], rtol=2e-4, atol=5e-4)
    for i in range(6, len(IDS)):
        lg = st.step([IDS[i]])
        assert lg.shape[0] == 1
        np.testing.assert_allclose(np.array(lg[0]), ref["logits"][i], rtol=2e-4, atol=5e-4)
    assert st.n == len(IDS)
    assert identity.external_deps() == []


def test_generic_inkling2_snapshot_restore_exact(make):
    st = make()
    st.prefill(IDS[:8])
    snap = st.snapshot()
    a = [np.array(st.step([t])) for t in IDS[8:12]]
    st.restore(snap)
    assert st.n == 8
    b = [np.array(st.step([t])) for t in IDS[8:12]]
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_engine_greedy_on_twin(make):
    """MlxEngine over generic Inkling 2 stepper: greedy tokens match manual prefill+step and second request reuses prefix."""
    st = make()
    lg = st.prefill(IDS)
    want = []
    t = int(mx.argmax(lg[-1]).item())
    for _ in range(5):
        want.append(t)
        t = int(mx.argmax(st.step([t])[-1]).item())
    eng = ME.MlxEngine(make, ctx=64, log=lambda *a: None)
    eng.start()
    eng.ready.wait(60)
    assert eng.load_error is None
    try:
        for _ in range(2):
            h = eng.submit(IDS, max_new=5)
            got = []
            while True:
                ev = h.events.get(timeout=60)
                if ev[0] == "done":
                    break
                got.append(ev[1])
            assert got == want
    finally:
        eng.stop()
