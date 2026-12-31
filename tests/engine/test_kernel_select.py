# SPDX-License-Identifier: MIT
"""kernel_select: the shared selector must pick exactly what the two original choose_variant bodies picked."""
from __future__ import annotations

import itertools
import sys

import pytest

pytest.importorskip("torch")
from kyojin_core.backends import triton_qsa_op as qsa
from kyojin_core.engine import kernel_select as ks


class FakeTuner:
    def __init__(self, pick):
        self.pick, self.calls = pick, []

    def lookup(self, op, key):
        self.calls.append(key)
        return self.pick


# ---- original bodies (verbatim logic from before the refactor), tuner injected ----
def ref_qsa(T, need, nh, nkv, hd, r, btk, *, triton_ok, hip_ok, tuner):
    tri_en = bool(triton_ok) and qsa.triton_shape_ok(nh, nkv, hd, r)
    hip_en = bool(hip_ok) and qsa.hip_shape_ok(T, nh, nkv, hd, r, btk)
    if not tri_en and not hip_en:
        return None
    if tri_en and not hip_en:
        return "triton"
    if hip_en and not tri_en:
        return "hip"
    key = qsa.key_of(T, need, nh, nkv, hd, r, btk)
    pick = tuner.lookup(None, key)
    if pick in qsa.VARIANTS:
        return pick
    return "hip"


PICKS = [None, "hip", "triton", "bogus"]


def test_qsa_matches_reference():
    shapes = [  # (T, need, nh, nkv, hd, r, btk)
        (128, 4096, 16, 2, 256, 4, 256),   # both
        (32, 4096, 16, 2, 256, 4, 256),    # T<64: triton only
        (128, 4096, 16, 4, 256, 4, 256),   # nkv!=2: triton only
        (128, 4096, 16, 2, 100, 4, 256),   # neither
        (128, 4096, 16, 2, 256, 4, 1024),  # btk too big
        (256, 8192, 24, 2, 256, 4, 512),
    ]
    n = 0
    for sh, tok, hok, pick in itertools.product(shapes, (True, False), (True, False), PICKS):
        t1, t2 = FakeTuner(pick), FakeTuner(pick)
        want = ref_qsa(*sh, triton_ok=tok, hip_ok=hok, tuner=t1)
        got = qsa.choose_variant("cpu", *sh, triton_ok=tok, hip_ok=hok, tuner=t2, op=object())
        assert got == want, (sh, tok, hok, pick)
        assert t1.calls == t2.calls
        n += 1
    assert n >= 20


# ---- neutral helpers ----
def test_select_variant_paths():
    look = lambda k: pytest.fail("lookup must not run")  # noqa: E731
    kf = lambda: pytest.fail("key must not be built")  # noqa: E731
    V = ("triton", "hip")
    assert ks.select_variant({"triton": False, "hip": False}, variants=V, key_of=kf, lookup=look) is None
    assert ks.select_variant({"triton": False, "hip": False}, variants=V, key_of=kf, lookup=look, none="x") == "x"
    assert ks.select_variant({"triton": True, "hip": False}, variants=V, key_of=kf, lookup=look) == "triton"
    assert ks.select_variant({"triton": False, "hip": True}, variants=V, key_of=kf, lookup=look) == "hip"
    both = {"triton": True, "hip": True}
    assert ks.select_variant(both, variants=V, key_of=lambda: (1,), lookup=lambda k: "triton") == "triton"
    assert ks.select_variant(both, variants=V, key_of=lambda: (1,), lookup=lambda k: None) == "hip"
    assert ks.select_variant(both, variants=V, key_of=lambda: (1,), lookup=lambda k: "zzz") == "hip"
    assert ks.select_variant(both, variants=V, key_of=lambda: (1,), lookup=lambda k: None, fallback="triton") == "triton"


def test_cached_op_builds_once_per_device():
    cache, calls = {}, []
    mk = lambda d: calls.append(d) or object()  # noqa: E731
    a = ks.cached_op(cache, "cuda", mk)
    assert ks.cached_op(cache, "cuda", mk) is a
    assert ks.cached_op(cache, "cuda:1", mk) is not a
    assert calls == ["cuda", "cuda:1"]


def test_tuner_lookup_prefers_given_tuner():
    t = FakeTuner("hip")
    assert ks.tuner_lookup("cpu", "op", (1,), t) == "hip"
    assert t.calls == [(1,)]


def test_no_backend_import():
    src = open(ks.__file__).read()
    for m in ("torch", "triton", "hip"):
        assert f"import {m}" not in src and f"from {m}" not in src
