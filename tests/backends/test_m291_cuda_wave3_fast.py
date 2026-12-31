# SPDX-License-Identifier: MIT
"""CPU unit tests and C++/CUDA/ROCm source contract checks for mission m291:
1. Cancellable idle-tune (hgemm.cu, kyojin_bindings.cpp, gemm_idle.py, engine.py)
2. CUDA EXL3 MR=8 sweep tile + batch-invariant dense_parts (exl3_sweep.cuh, exl3_dense_rows.cu, exl3_rows.py)
3. Graphed BlockDraftHead for N > 1 + pair_fn packed merge + zero-sync head_ops.block_forward
"""
from __future__ import annotations

import pathlib
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core import ext as kext  # noqa: E402
from kyojin_core import tune  # noqa: E402
from kyojin_core.backends import exl3_rows as E  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.server import gemm_idle  # noqa: E402
from kyojin_core.spec import head_ops as HO  # noqa: E402
from kyojin_core.spec.heads.block_drafter import BlockDraftHead  # noqa: E402
from kyojin_core.weights.tensor import Tensor  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Non-blocking, cancellable idle-tune (CUDA & ROCm)
# ---------------------------------------------------------------------------
def test_gemm_idle_cancel_legacy_safe_and_clears_under_cv(monkeypatch):
    monkeypatch.setattr(tune, "_TUNERS", [])
    # No extension
    monkeypatch.setattr(kext, "_EXT", None, raising=False)
    gemm_idle.cancel_tune(True)
    assert gemm_idle._CANCELLED is True

    # Legacy extension lacking hgemm_tune_cancel
    legacy = SimpleNamespace(hgemm_tune_pending_count=lambda: 1, hgemm_tune_pending=lambda k: 1)
    monkeypatch.setattr(kext, "_EXT", legacy, raising=False)
    gemm_idle.cancel_tune(True)
    assert gemm_idle.tune_one() == 1 and gemm_idle._CANCELLED is False

    # Full extension: verify cancel_tune(False) runs while cv is STILL held before tune_one
    events = []
    cv = threading.Condition()

    class FakeCancelExt:
        def __init__(self):
            self.n = 1
            self.cancelled = True

        def hgemm_tune_pending_count(self):
            return self.n

        def hgemm_tune_cancel(self, flag):
            events.append(("cancel", bool(flag), cv._is_owned()))
            self.cancelled = bool(flag)

        def hgemm_tune_pending(self, k):
            events.append(("tune", cv._is_owned(), self.cancelled))
            if self.cancelled:
                return 0
            self.n -= 1
            return 1

    ext = FakeCancelExt()
    monkeypatch.setattr(kext, "_EXT", ext, raising=False)
    with cv:
        gemm_idle.idle_wait(cv, lambda: False, 0.01)
    assert events == [("cancel", False, True), ("tune", False, False)]
    assert ext.n == 0

    # Race check: submit calls cancel_tune(True) after reset; tune_one skips tune.idle_all too
    ran = []

    class DummyTuner:
        last = None

        def pending(self):
            return 1

        def idle(self, budget_s):
            ran.append(budget_s)
            return 1

    ext.n = 0
    monkeypatch.setattr(tune, "_TUNERS", [DummyTuner()])
    gemm_idle.cancel_tune(True)
    assert gemm_idle.tune_one(reset=False) == 0 and ran == []


def test_engine_calls_cancel_tune_on_submit_stop_and_ctl(monkeypatch):
    from kyojin_core.server import engine as eng_mod

    seen = []
    monkeypatch.setattr(gemm_idle, "cancel_tune", lambda flag=True: seen.append(bool(flag)))
    src = _read("kyojin_core/server/engine.py")
    assert src.count("gemm_idle.cancel_tune(True)") == 3

    # Smoke-test Engine.stop() and Engine.run_exclusive() directly without starting threads
    e = object.__new__(eng_mod.Engine)
    e.cv = threading.Condition()
    e._stop = False
    e._thread = None
    e.disk = None
    e.stop()
    assert e._stop is True and seen == [True]

    e.ctl = []
    e._closed = True
    e._run_ctl = lambda: e.ctl.pop().run()
    e._thread = SimpleNamespace(is_alive=lambda: True)
    assert e.run_exclusive(lambda: 42, timeout=1.0) == 42
    assert seen == [True, True]


def test_hgemm_cu_and_bindings_cancel_contract():
    cu = _read("kyojin_core/ext/csrc/hgemm.cu")
    bindings = _read("kyojin_core/ext/csrc/kyojin_bindings.cpp")

    assert "#include <atomic>" in cu
    assert "static std::atomic<bool> g_tune_cancel{false};" in cu
    assert "void hgemm_tune_cancel(bool cancel)" in cu
    assert 'g_tune_cancel.store(cancel, std::memory_order_relaxed);' in cu

    # Bound unconditionally (outside USE_ROCM / !USE_ROCM)
    assert "void hgemm_tune_cancel(bool cancel);" in bindings
    assert 'm.def("hgemm_tune_cancel", &hgemm_tune_cancel, "hgemm_tune_cancel", py::arg("cancel"));' in bindings
    bind_block = bindings.split("m.def(\"hgemm_tune_pending\"", 1)[1].split("#if defined(USE_ROCM)", 1)[0]
    assert 'hgemm_tune_cancel' in bind_block

    # Both dtune and ltune hold g_mutex for handle/workspace safety, only honor g_tune_cancel when cancelled != nullptr
    # (so EXL3_*_GEMM_TUNE_INLINE=1 is never aborted by submit()), abort without caching, and re-queue on cancel via RAII
    assert cu.count("std::lock_guard<std::mutex> lock(g_mutex);") >= 8
    assert "std::unique_lock<std::mutex>" not in cu
    assert "lock.unlock();" not in cu
    assert cu.count("static void push_pending(const Pend& p)") == 2
    assert cu.count("auto should_cancel = [&] { return cancelled && g_tune_cancel.load(std::memory_order_relaxed); };") == 2
    assert cu.count("if (cancelled && g_tune_cancel.load(std::memory_order_relaxed))") == 2
    assert cu.count("if (should_cancel()) return aborted();") == 12
    assert "cancelled ? &tune_cancelled : nullptr" in cu
    assert cu.count("cancelled ? &tune_cancelled : nullptr") == 2
    assert "struct ForceInlineGuard" in cu
    assert "ForceInlineGuard guard(tn::g_force_inline);" in cu
    assert "tn::push_pending(p);" in cu
    assert "if (cancelled)" in cu

    # dtune & ltune must guard g_cache insertion (never insert on cancel)
    for ns in ("namespace dtune", "namespace ltune"):
        body = cu.split(ns, 1)[1].split("} // namespace", 1)[0]
        assert "if (tune_cancelled" in body
        assert body.index("if (tune_cancelled") < body.index("g_cache[key] =")


# ---------------------------------------------------------------------------
# 2. CUDA EXL3 R=2..8 dense routing + MR=8 sweep tile
# ---------------------------------------------------------------------------
def test_exl3_rows_dense_parts_batch_invariant():
    # dense_parts depends strictly on (blocks, K, units, bits), never on row count (exl3_dense_rows.cu:4 contract)
    import inspect

    assert list(inspect.signature(E.dense_parts).parameters) == ["blocks", "K", "units", "bits"]
    assert not hasattr(E, "_dense_reserve_parts")
    shapes = (136, 5120), (68, 5120), (32, 5120), (32, 2048), (96, 4096), (20, 17408), (16, 8192), (8, 8192), (1, 128)
    assert [[E.dense_parts(b, k, 82, bits) for b, k in shapes] for bits in (3, 4)] == [
        [3, 6, 5, 5, 4, 8, 5, 10, 1],
        [4, 2, 5, 5, 3, 8, 5, 10, 1],
    ]


def test_exl3_rows_dense_calls_dense_parts_without_rows(monkeypatch):
    seen = []
    orig = E.dense_parts

    def spy(blocks, K, units, bits):
        seen.append((blocks, K, units, bits))
        return orig(blocks, K, units, bits)

    monkeypatch.setattr(E, "dense_parts", spy)
    monkeypatch.setattr(E, "dense_lib", lambda: (lambda *a: 0))
    monkeypatch.setattr(E, "_units", lambda dev: 82)
    monkeypatch.setattr(E, "dense_reserve", lambda *a: (torch.zeros(1, dtype=torch.float16), torch.zeros(1)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0))

    tr = torch.zeros(16, 16, 16 * 6, dtype=torch.int16)
    su = torch.ones(256, dtype=torch.float16)
    sv = torch.ones(256, dtype=torch.float16)
    for T in (1, 4, 8, 9, 16):
        E.dense(torch.zeros(T, 256, dtype=torch.float16), [(tr, su, sv)], [torch.empty(T, 256, dtype=torch.float16)], 6, "mul1")
    assert seen == [(1, 256, 82, 6)] * 5


def test_exl3_sweep_and_dense_rows_mr8_contracts():
    sweep = _read("kyojin_core/ext/csrc/quant/exl3_sweep.cuh")
    dense_cu = _read("kyojin_core/ext/csrc/quant/exl3_dense_rows.cu")

    # MR = 16 default kept intact for exl3_expert_groups.cu
    assert "constexpr int MR = 16," in sweep
    assert "template <int B, int M = MR> constexpr int stage_bytes" in sweep
    assert "template <int B, int M = MR> constexpr size_t block_bytes" in sweep
    assert "template <int B, int CB, int SIDES, int M = MR, typename Row>" in sweep
    assert "static_assert(M == 8 || M == 16" in sweep
    # Critical ldsm4 and red bounds guards for M=8
    assert "a_at(lane & (M - 1)," in sweep
    assert "for (int h = 0; h < (M > 8 ? 2 : 1); h++)" in sweep
    # dense_mid templated on M and dispatches 8 vs 16 with matching block_bytes
    assert "template <int B, int CB, int M>" in dense_cu
    assert "sweep<B, CB, 1, M>" in dense_cu
    assert "if (P.T <= 8) dense_mid<B, CB, 8><<<P.blocks * P.S, GT, block_bytes<B, 8>(1), st>>>(P);" in dense_cu
    assert "else          dense_mid<B, CB, 16><<<P.blocks * P.S, GT, block_bytes<B, 16>(1), st>>>(P);" in dense_cu


# ---------------------------------------------------------------------------
# 3. Graphed BlockDraftHead for N > 1 + pair_fn merge + zero-sync block_forward
# ---------------------------------------------------------------------------
def _nvfp4_tensor(name: str, n: int, k: int, s2: float, seed: int) -> Tensor:
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
    sc = rng.integers(40, 60, (n, k // 16), dtype=np.uint8)
    g2 = np.array([s2], dtype=np.float32).view(np.uint8)
    mk = lambda arr, nm: Tensor(nm, nm, "u8", arr.shape, arr.nbytes, lambda a=arr: a)
    return Tensor(name, name, "nvfp4", (n, k), w.nbytes + sc.nbytes + 4, None,
                  parts={"weight": mk(w, name + ".w"), "scale": mk(sc, name + ".s"), "weight_scale_2": mk(g2, name + ".s2")},
                  meta={"group_size": 16})


def test_block_drafter_pair_fn_merges_compatible_packed_and_falls_back(tmp_path):
    pytest.importorskip("safetensors")
    from tests.spec import block_pack as BP
    from tests.spec.test_torch_block_drafter import _head

    # Compatible packed gate/up merge into 1-element list [joined] and run 1 _mm call in _halves
    def _build_with_pair(s2_gate: float, s2_up: float):
        h = object.__new__(BlockDraftHead)
        h.OPS = "torch"
        h.dev = torch.device("cpu")
        h.dt = torch.float32
        h.cap = 16
        h.n_embed = h.n_head = None
        h.D = 32
        h.NH, h.NKV, h.HD = 2, 1, 16
        h.kvd = 16
        h.block = 4
        h.max_draft = 3
        h.mask_id = 0
        h.eps = 1e-5
        h.theta = 10000.0
        h.sfa = False
        h.vocab = 64
        h.in_scale = h.out_mult = 1.0
        g_t = _nvfp4_tensor("g", 16, 32, s2_gate, 0)
        u_t = _nvfp4_tensor("u", 16, 32, s2_up, 1)
        one = torch.ones(32)
        raw = {
            "fc.weight": torch.zeros(32, 32),
            "hidden_norm.weight": one,
            "norm.weight": one,
            "embed_tokens.weight": torch.zeros(64, 32),
            "lm_head.weight": torch.zeros(64, 32),
            "layers.0.input_layernorm.weight": one,
            "layers.0.post_attention_layernorm.weight": one,
            "layers.0.self_attn.q_norm.weight": torch.ones(16),
            "layers.0.self_attn.k_norm.weight": torch.ones(16),
            "layers.0.self_attn.q_proj.weight": torch.zeros(32, 32),
            "layers.0.self_attn.k_proj.weight": torch.zeros(16, 32),
            "layers.0.self_attn.v_proj.weight": torch.zeros(16, 32),
            "layers.0.self_attn.o_proj.weight": torch.zeros(32, 32),
            "layers.0.mlp.gate_proj.weight": g_t,
            "layers.0.mlp.up_proj.weight": u_t,
            "layers.0.mlp.down_proj.weight": torch.zeros(32, 16),
        }
        d = {"bb": {"num_hidden_layers": 1}, "causal": [0]}
        h._init_weights(raw, {}, d)
        return h

    merged = _build_with_pair(0.25, 0.25)
    split = _build_with_pair(0.25, 0.5)
    assert isinstance(merged.layers[0].wgu, list) and len(merged.layers[0].wgu) == 1
    assert merged.layers[0].wgu[0].shape == (32, 32)
    assert isinstance(split.layers[0].wgu, list) and len(split.layers[0].wgu) == 2

    # Parity and launch count of _halves on merged [joined] vs split [g, u]
    rng = np.random.default_rng(7)
    wg = torch.tensor(rng.standard_normal((16, 32)).astype(np.float32))
    wu = torch.tensor(rng.standard_normal((16, 32)).astype(np.float32))
    x = torch.tensor(rng.standard_normal((4, 32)).astype(np.float32))
    h = _head(tmp_path, "dflash")
    calls = []
    orig_mm = h._mm

    def spy_mm(inp, w):
        calls.append(tuple(w.shape))
        return orig_mm(inp, w)

    h._mm = spy_mm
    gm, um = h._halves(x, [torch.cat([wg, wu], 0)])
    assert calls == [(32, 32)]
    calls.clear()
    gs, us = h._halves(x, [wg, wu])
    assert calls == [(16, 32), (16, 32)]
    torch.testing.assert_close(gm, gs)
    torch.testing.assert_close(um, us)


def test_block_drafter_n_gt_1_graph_capture_and_zero_sync(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    from tests.spec import block_pack as BP
    from tests.spec.test_draft_host_reads import count_reads
    from tests.spec.test_torch_block_drafter import _ctx, _head

    h = _head(tmp_path, "dflash")
    sts = []
    for n, T in enumerate((10, 7, 15)):
        st = h.new_state()
        h.observe(st, _ctx(np.random.default_rng(n).standard_normal((T, 2 * BP.D)).astype(np.float32)), 0)
        sts.append(st)

    # Eager reference for two different (anchors, poss) calls
    monkeypatch.setattr(h, "_capt", False)
    ref1 = h.draft_conf_many(sts, [4, 9, 2], [10, 7, 15], h.max_draft)
    ref2 = h.draft_conf_many(sts, [1, 3, 5], [10, 7, 15], h.max_draft)

    # Fake graph_fn that executes make() once at capture and replays the closure on static buffers
    o = get_ops("torch")
    captures = []

    def fake_graph_fn(fn, caps, states, **kw):
        captures.append(caps())
        return SimpleNamespace(run=fn, live=lambda: True)

    monkeypatch.setattr(o, "graph_fn", fake_graph_fn)
    monkeypatch.setattr(h, "_capt", True)
    h._behind = "stale"
    h._ran = "stale"

    got1 = h.draft_conf_many(sts, [4, 9, 2], [10, 7, 15], h.max_draft)
    assert h._behind is None and h._ran is None
    rows = min(h.max_draft, h.block - (0 if h.sfa else 1))        # several slots: the key also holds the drafts asked of each lane
    assert len(captures) == 1 and captures[0][0] == ("many", 3, 0, rows)
    assert got1[0] == ref1[0]
    np.testing.assert_allclose(np.array(got1[1]), np.array(ref1[1]), atol=1e-5)

    # Second call with new anchors reuses the exact same captured graph (no recapture)
    got2 = h.draft_conf_many(sts, [1, 3, 5], [10, 7, 15], h.max_draft)
    assert len(captures) == 1
    assert got2[0] == ref2[0]
    np.testing.assert_allclose(np.array(got2[1]), np.array(ref2[1]), atol=1e-5)

    # Verify head_ops.block_forward with a [N] device tensor performs ZERO host reads (.item/.tolist)
    reads = count_reads(monkeypatch)
    x = h._embed(h._block_ids(torch.tensor([4, 9, 2], dtype=torch.long)))
    HO.block_forward(o, h, x, torch.tensor([10, 7, 15], dtype=torch.long), 3,
                     lambda n, i: (sts[n].k[i], sts[n].v[i], sts[n].p[i]))
    assert reads == [], reads
