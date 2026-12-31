"""Milestone 1 CPU tests: anti-delegation native-only gate, live /health identity,
generic MLX stepper routing & state handling, GGUF-only load_meta + MlxPackWeights,
and disk-backed F_NOCACHE MlxRowTable."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core import identity
from kyojin_core.weights.names import family_for
pytest.importorskip("mlx")

from kyojin_core.backends.mlx_stepper import Stepper
from kyojin_core.server import mlx_engine
from kyojin_core.server import mlx_meta
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights, MlxRowTable
from kyojin_core.weights.tensor import Tensor


def _write_minimal_gguf(path: Path, arch: str = "qwen3_5", eos_id: int = 151645) -> None:
    """Write a minimal valid GGUF v3 header with architecture, context_length, and EOS id."""
    def w_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, w_str(arch)),
        (f"{arch}.block_count", 4, struct.pack("<I", 2)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", 64)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", 4)),
        (f"{arch}.context_length", 4, struct.pack("<I", 131072)),
        ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", eos_id)),
    ]
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)           # version 3
    buf += struct.pack("<Q", 0)           # tensor_count = 0
    buf += struct.pack("<Q", len(kvs))    # kv_count
    for k, vtype, raw in kvs:
        buf += w_str(k) + struct.pack("<I", vtype) + raw
    path.write_bytes(bytes(buf))


def test_identity_tracks_external_and_native_only_blocks(monkeypatch):
    identity.clear_external()
    try:
        monkeypatch.delenv("KYOJIN_NATIVE_ONLY", raising=False)

        i0 = identity.identity("mlx")
        assert i0["native"] is True
        assert i0["external_deps"] == []
        assert "native=true" in identity.banner("mlx")

        identity.record_external("exllamav3_ext", "/fake/tree")
        i1 = identity.identity("rocm")
        assert i1["native"] is False
        assert i1["external_deps"] == [{"source": "exllamav3_ext", "detail": "/fake/tree"}]
        b1 = identity.banner("rocm")
        assert "native=false" in b1 and "exllamav3_ext" in b1

        monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
        with pytest.raises(identity.NativeOnlyError, match="KYOJIN_NATIVE_ONLY=1"):
            identity.record_external("mlx/backends.ink2", "copied 1.x inkling2")
    finally:
        identity.clear_external()


def test_dynamic_health_reflects_lazy_external_load(monkeypatch):
    import threading
    import urllib.request
    from kyojin_core.server import App, make_server
    from tests.server.fakes import ByteTok, FakeEngine, FakeFamily

    identity.clear_external()
    try:
        monkeypatch.delenv("KYOJIN_NATIVE_ONLY", raising=False)
        monkeypatch.setattr(identity, "build_sha", lambda: "deadbeef")
        app = App(FakeEngine(), ByteTok(), FakeFamily(), "fake-model", defaults={"temperature": 0.0}, stop_ids={0})
        app.identity = lambda: identity.identity("rocm")
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            d0 = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{s.server_address[1]}/health", timeout=5).read())
            assert d0["native"] is True and d0["external_deps"] == []

            # Simulate lazy external tree load after server startup
            identity.record_external("qc_static/exllamav3", "/old/tree")
            d1 = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{s.server_address[1]}/health", timeout=5).read())
            assert d1["native"] is False
            assert d1["external_deps"] == [{"source": "qc_static/exllamav3", "detail": "/old/tree"}]
        finally:
            s.shutdown()
            s.server_close()
    finally:
        identity.clear_external()


def test_stepper_builder_generic_fallback_and_native_only(monkeypatch):
    monkeypatch.delenv("KYOJIN_NATIVE_ONLY", raising=False)

    for mt in ("qwen3_5", "glm5_next", "hy_v4_flash", "deepseek_v41", "inkling2_loop", "future_model_x"):
        fn, chunk_fn = mlx_engine.stepper_builder(mt)
        assert fn is mlx_engine.generic_stepper_factory
        assert callable(chunk_fn)

    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    fn_nat, _ = mlx_engine.stepper_builder("inkling2_loop")
    assert fn_nat is mlx_engine.generic_stepper_factory


def test_all_states_fixed_allows_fixed_and_rejects_growing_states():
    g_fixed = SimpleNamespace(
        states={"s0": {"kind": "kv"}, "s1": {"kind": "swa_pool"}, "s2": {"kind": "recurrent"}},
        required_blocks=lambda: {"embed", "attn_gqa", "gdn", "rmsnorm"},
    )
    assert mlx_meta._all_states_fixed(g_fixed) is True

    g_dsv4 = SimpleNamespace(
        states={"s0": {"kind": "kv", "mla_dsa": True}},
        required_blocks=lambda: {"embed", "attn_mla_absorbed"},
    )
    assert mlx_meta._all_states_fixed(g_dsv4) is True     # mla_dsa states lend their arrays to compiled steps

    g_kpool = SimpleNamespace(
        states={"s0": {"kind": "kpool"}},
        required_blocks=lambda: {"embed", "kpool_index"},
    )
    assert mlx_meta._all_states_fixed(g_kpool) is False


def test_load_meta_and_mlx_pack_weights_from_gguf_directory(monkeypatch, tmp_path):
    pytest.importorskip("tokenizers")
    gguf_file = tmp_path / "model.gguf"
    _write_minimal_gguf(gguf_file, arch="qwen3_5", eos_id=151645)
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": {"<unk>": 0, "hello": 1}, "unk_token": "<unk>"},
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok_json))

    meta = mlx_meta.load_meta(str(tmp_path))
    assert meta.fmt == "gguf"
    assert meta.model_type == "qwen3_5"
    assert meta.cfg.get("block_count") == 2
    assert meta.cfg.get("context_length") == 131072
    assert 151645 in meta.eos

    # open_weights resolves a directory holding a .gguf to that file
    w = MlxPackWeights(str(tmp_path), family=family_for("qwen3_5"))
    assert w.ws.kind == "gguf"
    w.close()


def test_mlx_row_table_f32_and_f8_e4m3_from_disk(tmp_path):
    # f32 test
    arr = np.arange(12 * 4, dtype=np.float32).reshape(12, 4)
    bin_path = tmp_path / "table.bin"
    offset = 16
    bin_path.write_bytes(b"\x00" * offset + arr.tobytes())
    t = Tensor("engram.weight", "engram.weight", "f32", (12, 4), arr.nbytes, lambda: arr.tobytes(), loc=(str(bin_path), offset))
    rt = MlxRowTable(t)
    try:
        got = rt.rows_np([[1, 9], [3, 11]])
        assert got.shape == (2, 2, 4)
        np.testing.assert_allclose(got[0, 0], arr[1])
        np.testing.assert_allclose(got[0, 1], arr[9])
        np.testing.assert_allclose(got[1, 1], arr[11])
        with pytest.raises(IndexError):
            rt.rows_np([12])
    finally:
        rt.close()

    # f8_e4m3 test: 0x38 = +1.0, 0x40 = +2.0, 0xB8 = -1.0, 0x00 = 0.0 + prefetch + big (>=2048) path
    raw_u8 = np.array([[0x38, 0x40], [0xB8, 0x00]], dtype=np.uint8)
    fp8_path = tmp_path / "fp8.bin"
    fp8_path.write_bytes(raw_u8.tobytes())
    t8 = Tensor("engram.fp8", "engram.fp8", "f8_e4m3", (2, 2), raw_u8.nbytes, lambda: raw_u8.tobytes(), loc=(str(fp8_path), 0))
    rt8 = MlxRowTable(t8)
    try:
        from kyojin_core.weights import rowtable as RT
        hits0 = RT.STATS["prefetch_hits"]
        skips0 = RT.STATS.get("queue_skips", 0)
        fut = rt8.prefetch([1, 0])
        assert fut is not None
        got8 = rt8.rows_np([1, 0])
        assert RT.STATS["prefetch_hits"] == hits0 + 1 or RT.STATS.get("queue_skips", 0) == skips0 + 1
        np.testing.assert_allclose(got8, np.array([[-1.0, 0.0], [1.0, 2.0]], dtype=np.float32))
    finally:
        rt8.close()

    # Big (>=2048 unique rows, 96-byte f8_e4m3 rows like Hy4 Engram): SsdRowTable native_io / memmap path bit-identical
    big_n, big_d = 3000, 96
    big_raw = (np.arange(big_n * big_d, dtype=np.uint32) % 64).astype(np.uint8).reshape(big_n, big_d)
    big_path = tmp_path / "big_fp8.bin"
    big_path.write_bytes(big_raw.tobytes())
    tbig = Tensor("engram.big", "engram.big", "f8_e4m3", (big_n, big_d), big_raw.nbytes, lambda: big_raw.tobytes(), loc=(str(big_path), 0))
    rtbig = MlxRowTable(tbig)
    try:
        q = np.arange(2500, dtype=np.int64)[::-1]
        rtbig.prefetch(q)
        got_big = rtbig.rows_np(q)
        assert got_big.shape == (2500, big_d)
        from kyojin_core.weights.pack_bind import _F8_E4M3_LUT
        np.testing.assert_array_equal(got_big, _F8_E4M3_LUT[big_raw[q]])
    finally:
        rtbig.close()


def test_stepper_snapshot_restore_preserves_and_resets_non_dict_states():
    class CustomState:
        def __init__(self, count=0):
            self.count = count
            self.items = []

    ex = SimpleNamespace(state={"d": {"x": 1}, "c": CustomState(0), "n": None})
    st = Stepper(ex, chunk=4, compile=False)
    snap0 = st.snapshot()

    # Mutate both dict and non-dict states (simulating warmup / request 1)
    ex.state["d"]["x"] = 99
    ex.state["c"].count = 42
    ex.state["c"].items.append("leaked")
    st.n = 17

    # Restore empty snapshot -> zero state leakage
    st.restore(snap0)
    assert st.n == 0
    assert ex.state["d"] == {"x": 1}
    assert ex.state["c"].count == 0
    assert ex.state["c"].items == []


def test_fdpool_chunked_pread_handles_multiple_chunks(tmp_path, monkeypatch):
    from kyojin_core.weights.pack_bind import _FdPool

    payload = bytes(range(256)) * 13
    fp = tmp_path / "blob.bin"
    fp.write_bytes(payload)
    pool = _FdPool()
    monkeypatch.setattr(pool, "_PREAD_CHUNK", 500)
    try:
        got = pool.pread(str(fp), 17, len(payload) - 17)
        assert bytes(got) == payload[17:]
    finally:
        pool.close()


def test_qwen35_graph_emits_weight_offset_and_reads_rope_parameters():
    from kyojin_core.graph.builders.hf_hybrid import build_qwen3_5

    cfg = {
        "model_type": "qwen3_5",
        "text_config": {
            "num_hidden_layers": 2,
            "rms_norm_eps": 1e-6,
            "head_dim": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "full_attention_interval": 2,
            "attn_output_gate": True,
            "vocab_size": 128,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0},
        },
    }
    g = build_qwen3_5(cfg)
    rms_nodes = [n for n in g.nodes if n.block == "rmsnorm"]
    assert rms_nodes and all(n.params.get("weight_offset") == 1.0 for n in rms_nodes)
    rope_nodes = [n for n in g.nodes if n.block == "rope_heads"]
    assert rope_nodes and all(n.params["dims"] == 16 and n.params["base"] == 10000000.0 for n in rope_nodes)
    # optional=True must include rmsnorm weights so release_source() never drops them
    assert "final_norm.weight" in g.weight_names(optional=True)
    assert "layers.0.attn_norm.weight" in g.weight_names(optional=True)


def test_mlx_rmsnorm_weight_offset_and_rope_neox_first_dims():
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx import MLXBackend

    be = MLXBackend()
    x = mx.array([[1.0, 2.0, 3.0, 4.0]], dtype=mx.float32)
    w = mx.array([0.0, 0.5, -0.5, 1.0], dtype=mx.float32)
    y_off = np.array(be.rmsnorm(x, eps=1e-6, weight=w, weight_offset=1.0))
    y_ref = np.array(be.rmsnorm(x, eps=1e-6, weight=w + 1.0))
    np.testing.assert_allclose(y_off, y_ref, rtol=1e-5, atol=1e-5)

    # Partial rotary neox rotates FIRST dims; trailing dims remain untouched
    q = mx.array(np.arange(1, 17, dtype=np.float32).reshape(2, 8))  # T=2, 1 head, hd=8
    pos = mx.array([3, 4], dtype=mx.int32)
    out = np.array(be.rope_heads(q, pos, dims=4, base=10000.0, head_dim=8, mode="neox"))
    np.testing.assert_allclose(out[:, 4:], np.array(q)[:, 4:], atol=1e-6)
    assert not np.allclose(out[:, :4], np.array(q)[:, :4])


def test_mlx_km_blocks_external_in_native_only_and_records_external(monkeypatch, tmp_path):
    import sys
    pytest.importorskip("mlx.core")                                    # kyojin_core.backends.mlx needs MLX: skipped on torch-only boxes
    from kyojin_core import identity
    from kyojin_core.backends import mlx as mlx_mod

    pkg = tmp_path / "kyojin_mlx"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "_dummy_ext_probe.py").write_text("VALUE = 123\n")

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("KYOJIN_MLX_PATH", str(tmp_path))
    monkeypatch.delitem(sys.modules, "kyojin_mlx._dummy_ext_probe", raising=False)
    monkeypatch.delitem(sys.modules, "kyojin_mlx", raising=False)
    identity.clear_external()
    try:
        monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
        with pytest.raises(identity.NativeOnlyError):
            mlx_mod._km("_dummy_ext_probe")

        monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "0")
        m = mlx_mod._km("_dummy_ext_probe")
        assert m.VALUE == 123
        deps = identity.external_deps()
        assert any(d["source"] == "kyojin_mlx" for d in deps)
        assert identity.identity("mlx")["native"] is False
    finally:
        sys.modules.pop("kyojin_mlx._dummy_ext_probe", None)
        sys.modules.pop("kyojin_mlx", None)
        identity.clear_external()
