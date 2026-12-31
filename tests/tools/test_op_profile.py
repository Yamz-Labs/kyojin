"""tools/op_profile.py: one op profiler, schema v1 JSON (docs/OP_PROFILE_SCHEMA.md) rendered by tools/optable_gen.py. CPU only: two synthetic tiny
families (dense GQA + sliding, MoE + MLA) through the real Executor on torch_ref; the CUDA / HIP trace mapping and the record_function hook chain on
fakes; the MLX timer on the MLX CPU device when mlx is installed."""
import copy, glob, json, os, subprocess, sys, types

import pytest

torch = pytest.importorskip("torch")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import op_profile as OP  # noqa: E402
import optable_gen  # noqa: E402
from opprof import cost as C, timers as TM, tiny  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402

FAST = ["--bw-gbs", "100", "--tflops", "1", "--reps", "2", "--prof-reps", "2", "--warm", "1"]


def run(tmp_path, fam, modes="decode,rows:4,prefill:32", ctx="48,96", extra=()):
    out = tmp_path / "json"
    files = OP.main(["--fake-tiny", fam, "--device", "cpu", "--modes", modes, "--ctx", ctx, "--machine", "mac", "--out", str(out),
                     "--md", str(tmp_path / f"mac_tiny-{fam}.md"), *FAST, *extra])
    return files, [json.load(open(f)) for f in files]


@pytest.mark.parametrize("fam", tiny.FAMILIES)
def test_schema_v1_per_goal_and_ctx(tmp_path, fam):
    files, ps = run(tmp_path, fam)
    assert len(files) == 6 and all(os.path.basename(f).startswith(f"mac_tiny-{fam}_") for f in files)
    assert {(p["goal"], p["ctx"], p["rows_per_pass"]) for p in ps} == {(g, c, r) for g, r in (("decode_t1", 1), ("decode_rows", 4), ("prefill", 32)) for c in (48, 96)}
    for f, p in zip(files, ps):
        optable_gen.load_profile(f)                                       # required fields + schema 1
        assert p["schema"] == 1 and p["backend"] == "cpu" and p["model"] == f"tiny-{fam}" and p["wall_ms"] > 0
        assert p["bandwidth_gbs"] == 100 and p["flops_peak_tflops"] == 1 and p["tool"].startswith("op_profile@")
        assert {o["class"] for o in p["ops"]} <= set(optable_gen.CLASS_IDS)
        for o in p["ops"]:
            assert o["ms"] >= 0 and o["bytes"] >= 0 and o["flops"] >= 0
        by = {}
        for o in p["ops"]:
            by.setdefault(o["class"], []).append(o)
        assert sum(o["bytes"] for o in by["dense_linear"]) > 0 and sum(o["flops"] for o in by["attention"]) > 0
        assert {"dense_linear", "attention", "norm", "rope", "lm_head", "glue"} <= set(by)
        if fam == "moe":
            assert {"moe_router", "moe_experts"} <= set(by) and {o["node"] for o in by["attention"]} == {"mla"}
            assert any(o["node"].endswith(":shared_expert") for o in by["dense_linear"])
        else:
            assert {o["node"] for o in by["attention"]} == {"gqa", "sliding"} and "moe_experts" not in by
        if p["goal"] == "decode_rows":
            assert any(o["exact_rows"] is not None for o in p["ops"])
            assert {o["node"]: o["exact_rows"] for o in by["glue"]}["embed"] is True            # a row gather is exact
        else:
            assert all(o["exact_rows"] is None for o in p["ops"])
    md = (tmp_path / f"mac_tiny-{fam}.md").read_text()
    assert md.startswith("# OP TABLE: mac x tiny-") and "| attention (MLA / GQA / sliding / pool) | " in md


def test_optable_gen_cli_renders_the_jsons(tmp_path):
    files, _ = run(tmp_path, "dense", modes="decode,rows:4,rows:8,prefill:32", ctx="2048,3072")
    out = tmp_path / "X.md"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "optable_gen.py"), *sorted(glob.glob(str(tmp_path / "json" / "*.json"))), "-o", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rows = {l.split("|")[1].strip(): [c.strip() for c in l.split("|")[2:-1]] for l in out.read_text().splitlines() if l.startswith("| ")}
    for cls in ("dense linear (quantised formats)", "attention (MLA / GQA / sliding / pool)", "norm"):
        t1, mx_, r4, r8, pf = rows[cls][:5]
        assert "?" not in t1 and "?" not in mx_ and "?" not in r4 and "?" not in r8 and "?" not in pf, (cls, rows[cls])
    assert "[ctx 3072]" in out.read_text()                                  # the @max ctx column uses the larger ctx file


def test_bytes_and_flops_model():
    g, w, meta = tiny.family("moe")
    info = {k: v for k, v in meta.items()}
    nodes = {n.id: n for n in g.nodes}
    ex = nodes["l0.experts"]
    wi = {r: info[nm] for r, nm in ex.weights.items()}
    E, K = tiny.DIMS["E"], tiny.DIMS["K"]
    full = sum(i[1] for i in wi.values())
    b1, f1 = C.node_cost(ex, 1, 100, wi, topk=K)
    b4, _ = C.node_cost(ex, 4, 100, wi, topk=K)
    assert b1 == pytest.approx(full * K / E) and b4 == pytest.approx(full * (1 - (1 - K / E) ** 4))
    assert f1 == pytest.approx(2 * K * sum(i[1] / 4 for i in wi.values()) / E)
    dg, _, dm = tiny.family("dense")
    sl = next(n for n in dg.nodes if n.block == "attn_gqa" and n.params["window"])
    full_att = next(n for n in dg.nodes if n.block == "attn_gqa" and not n.params["window"])
    win = tiny.DIMS["WIN"]
    assert C.node_cost(sl, 1, 10 * win, {})[0] == C.node_cost(sl, 1, 20 * win, {})[0]        # sliding: window-capped KV
    assert C.node_cost(full_att, 1, 20 * win, {})[0] > C.node_cost(full_att, 1, 10 * win, {})[0]
    emb = nodes["embed"]
    assert C.node_cost(emb, 3, 0, {"table": info["token_embd.weight"]})[0] == pytest.approx(3 * info["token_embd.weight"][1] / tiny.DIMS["V"])


def test_classes_come_from_blocks_only():
    g, _, _ = tiny.family("moe")
    cls = C.classify(g)
    renamed = [copy.copy(n) for n in g.nodes]
    for i, n in enumerate(renamed):
        object.__setattr__(n, "id", f"node{i}") if hasattr(n, "__dataclass_fields__") else setattr(n, "id", f"node{i}")
    assert [C.op_class(n) for n in renamed] == [cls[n.id] for n in g.nodes]
    by = {}
    for n in g.nodes:
        by.setdefault(n.block, set()).add(cls[n.id])
    assert by["linear"] == {"dense_linear"} and by["dense_mlp"] == {"dense_linear"} and by["rmsnorm"] == {"norm"} and by["rope_heads"] == {"rope"}
    assert by["moe_route"] == {"moe_router"} and by["moe_experts"] == {"moe_experts"} and by["attn_mla"] == {"attention"} and by["lm_head"] == {"lm_head"}
    assert by["embed"] == {"glue"} and by["add"] == {"glue"}
    for b, want in (("hc_gates", "mhc"), ("attn_swa_pool", "attention"), ("head_norm_clip", "norm"), ("logit_multimax", "lm_head"), ("sigmoid_gate", "glue")):
        assert C.op_class(types.SimpleNamespace(block=b, params={})) == want, b


# ---------------------------------------------------------------------------------------------------------------------------- state snapshots
class ObjKV:
    """object state (like mlx_mla.MlaKV: attributes + .n), dict-style access for the reference attention, arrays kept in a mutable list"""

    def __init__(self):
        self.parts, self.d = [], {}

    @property
    def n(self):
        return sum(int(p.shape[0]) for p in self.parts)

    def __contains__(self, k):
        return k in self.d

    def __getitem__(self, k):
        return self.d[k]

    def __setitem__(self, k, v):
        self.d[k] = v
        if k == "k":
            self.parts.append(v[-1:])


def test_snapshot_keeps_object_and_dict_states():
    g, w, _ = tiny.family("dense")
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    ns = lambda slot, spec: ObjKV() if slot == "kv0" else new_state(slot, spec)          # noqa: E731
    m = OP.Model(g, TorchRef(), w, ns, xp="torch", device="cpu", name="obj-dict")
    ex = Executor(g, m.be, w, ns)
    ex.run(tokens=m.ids(range(10)), pos=m.ids(range(10)))
    assert isinstance(ex.state["kv0"], ObjKV) and type(ex.state["kv1"]) is dict
    base = OP.snapshot(ex.state, True)
    assert isinstance(base["kv0"], ObjKV) and type(base["kv1"]) is dict and base["kv0"] is not ex.state["kv0"]
    n0 = base["kv0"].n
    outs = []
    for _ in range(2):
        ex.state = OP.snapshot(base, True)
        outs.append(ex.run(tokens=m.ids([5]), pos=m.ids([10]))["logits"])
        assert ex.state["kv0"].n == n0 + 1 and isinstance(ex.state["kv0"], ObjKV)
    assert base["kv0"].n == n0 and torch.equal(outs[0], outs[1])          # the base never moves: every timed pass runs at the same ctx
    a = types.SimpleNamespace(pack=None)
    a = type("A", (), dict(seed=0, chunk=4, warm=0, reps=1, prof_reps=1, no_exact=False, out="."))()
    ps = OP.profile_ctx(m, a, 10, [("decode_t1", 1), ("decode_rows", 2)], {"bandwidth_gbs": 1.0, "flops_peak_tflops": 1.0}, {"schema": 1, "machine": "t", "model": "m"})
    assert [p["goal"] for p in ps] == ["decode_t1", "decode_rows"] and all(p["wall_ms"] > 0 for p in ps)


def test_mlx_sync_reaches_the_device():
    calls = []
    fake = types.SimpleNamespace(synchronize=lambda: calls.append("sync"))
    m = OP.Model(None, None, None, None, xp="mlx", device="mlx", name="mlx-sync", mx=fake)
    m.sync()
    assert calls == ["sync"]


# ---------------------------------------------------------------------------------------------------------------------------- GPU timers on fakes
def _trace():
    U = "user_annotation"
    return [
        {"cat": U, "name": "opprof:a", "ts": 0, "dur": 10}, {"cat": U, "name": "opprof:b", "ts": 10, "dur": 10}, {"cat": U, "name": "other", "ts": 0, "dur": 30},
        {"cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1, "dur": 1, "args": {"correlation": 1}},
        {"cat": "cuda_runtime", "name": "hipLaunchKernel", "ts": 3, "dur": 1, "args": {"correlation": 2}},
        {"cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 12, "dur": 1, "args": {"correlation": 3}},
        {"cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 25, "dur": 1, "args": {"correlation": 4}},
        {"cat": "cuda_runtime", "name": "cudaStreamSynchronize", "ts": 14, "dur": 4, "args": {}},
        {"cat": "cuda_runtime", "name": "hipDeviceSynchronize", "ts": 27, "dur": 2, "args": {}},
        {"cat": "cuda_runtime", "name": "cudaMemcpyAsync", "ts": 28, "dur": 2, "args": {"correlation": 9}},
        {"cat": "kernel", "name": "gemv", "ts": 100, "dur": 5, "args": {"correlation": 1}},
        {"cat": "kernel", "name": "gemv", "ts": 107, "dur": 3, "args": {"correlation": 2}},     # 2 us idle
        {"cat": "kernel", "name": "attn", "ts": 110, "dur": 4, "args": {"correlation": 3}},
        {"cat": "kernel", "name": "cast", "ts": 120, "dur": 1, "args": {"correlation": 4}},     # 6 us idle, launched outside every node range
    ]


def test_map_trace_kernels_to_nodes_gaps_syncs():
    r = TM.map_trace(_trace())
    assert r["node_s"] == pytest.approx({"a": 8e-6, "b": 4e-6, "__unmapped__": 1e-6})
    assert r["node_kernels"] == {"a": 2, "b": 1, "__unmapped__": 1}
    assert r["device_ms"] == pytest.approx(0.013) and r["gpu_idle_ms"] == pytest.approx(0.008)
    # cudaStreamSynchronize at ts=14 sits inside opprof:b (counted); hipDeviceSynchronize at ts=27 is after all nodes (end-of-pass wait, excluded)
    assert r["host_sync_count"] == 1 and r["host_sync_ms"] == pytest.approx(0.004)
    assert r["kernels"][0] == {"name": "gemv", "count": 2, "total_ms": pytest.approx(0.008)}


def test_torch_prof_timer_hook_chain_on_a_fake_profiler(tmp_path):
    log = []

    class RF:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            log.append(("enter", self.name))

        def __exit__(self, *a):
            log.append(("exit", self.name))

    class Prof:
        def __init__(self, activities):
            self.activities = activities

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def export_chrome_trace(self, path):
            json.dump({"traceEvents": _trace()}, open(path, "w"))
    fake = types.SimpleNamespace(profiler=types.SimpleNamespace(record_function=RF, profile=Prof, ProfilerActivity=types.SimpleNamespace(CPU="cpu", CUDA="cuda")),
                                 cuda=types.SimpleNamespace(synchronize=lambda: log.append("sync")))
    nodes = [types.SimpleNamespace(id="a"), types.SimpleNamespace(id="b")]
    t = TM.TorchProfTimer(nodes, str(tmp_path / "tr"), torch_mod=fake)
    t.start()
    t.hook(nodes[0], {})
    t.hook(nodes[1], {})
    with t.region("sampler"):
        pass
    r = t.stop()
    assert log[:4] == [("enter", "opprof:a"), ("exit", "opprof:a"), ("enter", "opprof:b"), ("exit", "opprof:b")]
    assert ("enter", "opprof:sampler") in log and "sync" in log
    assert r["node_calls"] == {"a": 1, "b": 1} and r["node_kernels"]["a"] == 2 and r["gpu_idle_ms"] == pytest.approx(0.008)
    assert not os.listdir(tmp_path / "tr")                                # trace file removed unless KYOJIN_OPPROF_KEEP_TRACE


def test_mlx_timer_end_to_end_on_mlx_cpu(tmp_path):
    pytest.importorskip("mlx.core")
    files = OP.main(["--fake-tiny", "moe", "--device", "mlx", "--mlx-cpu", "--modes", "decode,rows:2", "--ctx", "24", "--machine", "mac",
                     "--out", str(tmp_path / "j"), "--md", "none", *FAST])
    ps = [json.load(open(f)) for f in files]
    assert [p["backend"] for p in ps] == ["metal", "metal"] and ps[0]["timer"]["kind"] == "mlx_eval_fence"
    att = [o for o in ps[0]["ops"] if o["class"] == "attention"]
    assert att and att[0]["node"] == "mla" and att[0]["count"] == tiny.DIMS["NL"]


def test_calibrate_cpu_and_env_capture(tmp_path, monkeypatch):
    monkeypatch.setenv("KYOJIN_FP32_MM", "fast")
    monkeypatch.setenv("KYOJIN_HF_TOKEN", "x")
    files = OP.main(["--fake-tiny", "dense", "--device", "cpu", "--modes", "decode", "--ctx", "16", "--machine", "mac", "--out", str(tmp_path / "j"),
                     "--md", "none", "--calib-mib", "16", "--reps", "1", "--prof-reps", "1"])
    p = json.load(open(files[0]))
    assert p["calibration"]["measured"]["bandwidth_gbs"] > 0 and p["bandwidth_gbs"] == p["calibration"]["measured"]["bandwidth_gbs"]
    assert p["env"].get("KYOJIN_FP32_MM") == "fast" and "KYOJIN_HF_TOKEN" not in p["env"]


def test_rocm_pack_binds_through_the_served_load(tmp_path, monkeypatch):
    """--pack on rocm = graph, backend, weights and state of server/graph_engine.load_pack (the served binding: MLA absorbed k_b, GGUF file
    names), never a second wiring; info() still reads the stored tensors for the byte floors."""
    from kyojin_core.add import source, wire
    from kyojin_core.server import graph_engine

    class T:
        fmt, nbytes, shape = "q8_0", 1088, (32, 32)

    class WS:
        def names(self):
            return ["blk.0.attn_q.weight"]

        def __contains__(self, n):
            return n == "blk.0.attn_q.weight"

        def get(self, n):
            return T()
    served = types.SimpleNamespace(graph=object(), backend=object(), weights=object(), new_state=object())
    calls = []
    monkeypatch.setattr(source, "detect_format", lambda p: "gguf")
    monkeypatch.setattr(source, "read_config", lambda p, f: {"format": "gguf", "raw": {}, "model_type": "m"})
    monkeypatch.setattr(wire, "open_ws", lambda p, c: WS())
    monkeypatch.setattr(graph_engine, "load_pack", lambda pack, device="cuda", arch=None: calls.append((pack, device, arch)) or served)
    monkeypatch.setattr(wire, "load_backend", lambda *a, **k: pytest.fail("second wiring used on rocm"))
    a = OP.argparse.Namespace(pack=str(tmp_path), model=None, loader=None, device="rocm", src_config=None, weights_factory=None)
    m = OP.load_pack(a)
    assert calls == [(str(tmp_path), "cuda", None)]
    assert (m.g, m.be, m.w, m.new_state) == (served.graph, served.backend, served.weights, served.new_state)
    assert m.device == "cuda" and m.xp == "torch" and m.kv_elt == 2
    assert m.info("blk.0.attn_q.weight") == ("q8_0", 1088, (32, 32))


def test_auto_timer_is_synced_per_node_on_a_rocm_torch(tmp_path, monkeypatch):
    """a ROCm torch names its GPU device "cuda" (the Model's device): timer auto must still pick the synced per-node timer there (kineto
    records no events on ROCm), and keep the trace timer on CUDA."""
    m = types.SimpleNamespace(xp="torch", device="cuda", g=types.SimpleNamespace(nodes=[]))
    a = types.SimpleNamespace(timer="auto", out=str(tmp_path))
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)
    assert isinstance(OP.make_timer(m, a), TM.SyncTimer)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert not isinstance(OP.make_timer(m, a), TM.SyncTimer)


def test_hashed_lookup_table_costs_the_gathered_rows_only():
    """a node with a `table` weight outside embed (hashed n-gram rows) reads (ngram - 1) * heads rows per token, not the table: a 63 GB
    fp8 table [660M, 96] with ngram 3 / heads 8 costs 16 rows x 96 B per token plus its other weights; the table adds no FLOPs."""
    n = types.SimpleNamespace(block="engram", params={"ngram": 3, "heads": 8, "hc": 4, "head_dim": 96}, id="l1.engram")
    rows, w = 660006416, 96
    winfo = {"table": ("f8_e4m3", rows * w, (rows, w)), "kv": ("q8_0", 25_000_000, (4096, 768 * 8))}
    for T in (1, 4):
        by, fl = C.node_cost(n, T, 2048, winfo)
        assert by == pytest.approx(25_000_000 + T * 16 * w)
        assert fl == pytest.approx(2.0 * T * 4096 * 768 * 8)
    assert C.gathered_rows({"primes": list(range(12))}) == 12 and C.gathered_rows({}) == 1


def test_gguf_file_names_resolve_to_stored_info(tmp_path, monkeypatch):
    """GGUF graphs name weights by their file name (blk.N.*) while the weight source lists canonical names: info() must return the stored
    (fmt, bytes, shape) of the file name too, never fall back to the size of the served object."""
    from kyojin_core.add import source, wire
    from kyojin_core.server import graph_engine

    class T:
        fmt, nbytes, shape, native = "q8_0", 1088, (32, 32), "blk.0.attn_q.weight"

    class WS:
        def names(self):
            return ["l0.attn_q"]

        def __contains__(self, n):
            return n == "l0.attn_q"

        def get(self, n):
            return T()
    served = types.SimpleNamespace(graph=object(), backend=object(), weights=lambda n: None, new_state=object())
    monkeypatch.setattr(source, "detect_format", lambda p: "gguf")
    monkeypatch.setattr(source, "read_config", lambda p, f: {"format": "gguf", "raw": {}, "model_type": "m"})
    monkeypatch.setattr(wire, "open_ws", lambda p, c: WS())
    monkeypatch.setattr(graph_engine, "load_pack", lambda pack, device="cuda", arch=None: served)
    m = OP.load_pack(OP.argparse.Namespace(pack=str(tmp_path), model=None, loader=None, device="rocm", src_config=None, weights_factory=None))
    assert m.info("blk.0.attn_q.weight") == ("q8_0", 1088, (32, 32)) and m.info("l0.attn_q") == ("q8_0", 1088, (32, 32))


def test_gguf_graph_sees_the_file_names(tmp_path, monkeypatch):
    """the graph op_profile builds itself (no served load) must test tensor presence with the GGUF file names too, as graph_engine does:
    with canonical names alone the MLA-MoE builder took its fallback branches (q without lora, dense FFN layers)"""
    from kyojin_core.add import source, wire

    class T:
        fmt, nbytes, shape = "q8_0", 1088, (32, 32)

        def __init__(self, native):
            self.native = native

    natives = {"l0.attn.q_a": "blk.0.attn_q_a.weight", "l0.moe.router": "blk.0.ffn_gate_inp.weight"}

    class WS:
        def names(self):
            return list(natives)

        def __contains__(self, n):
            return n in natives

        def get(self, n):
            return T(natives[n])
    seen = {}

    class Stop(Exception):
        pass

    def graph_of(w, config, names):
        seen["names"] = set(names)
        raise Stop
    monkeypatch.setattr(source, "detect_format", lambda p: "gguf")
    monkeypatch.setattr(source, "read_config", lambda p, f: {"format": "gguf", "raw": {}, "model_type": "m"})
    monkeypatch.setattr(wire, "open_ws", lambda p, c: WS())
    monkeypatch.setattr(OP, "_graph_of", graph_of)
    with pytest.raises(Stop):
        OP.load_pack(OP.argparse.Namespace(pack=str(tmp_path), model=None, loader=None, device="cpu", src_config=None, weights_factory=None))
    assert seen["names"] == set(natives) | set(natives.values())


# ---------------------------------------------------------------------------------------------------------------------------- served parity & profiler fixes
def test_host_syncs_excludes_end_of_pass_and_sampler_wait():
    """RTX prefill audit: a 285 ms / 511 ms cudaDeviceSynchronize after the last node (or inside sampler) waits for GPU work already counted
    in device_ms. Only blocking syncs inside a graph-node range belong to host_syncs."""
    U = "user_annotation"
    ev = [
        {"cat": U, "name": "opprof:l0.embed", "ts": 0, "dur": 1000},
        {"cat": U, "name": "opprof:l0.attn", "ts": 1000, "dur": 5000},
        {"cat": U, "name": "opprof:sampler", "ts": 6000, "dur": 285000},
        {"cat": "cuda_runtime", "name": "cudaStreamSynchronize", "ts": 200, "dur": 510, "args": {}},      # inside l0.embed -> counted
        {"cat": "cuda_runtime", "name": "cudaMemcpyDtoH", "ts": 6100, "dur": 285000, "args": {}},         # inside sampler -> excluded
        {"cat": "cuda_runtime", "name": "cudaDeviceSynchronize", "ts": 292000, "dur": 511000, "args": {}},  # post-pass stop() -> excluded
        {"cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1500, "dur": 10, "args": {"correlation": 1}},
        {"cat": "kernel", "name": "attn_fwd", "ts": 1600, "dur": 200000, "args": {"correlation": 1}},
    ]
    r = TM.map_trace(ev, [types.SimpleNamespace(id="l0.embed"), types.SimpleNamespace(id="l0.attn")])
    assert r["host_sync_count"] == 1
    assert r["host_sync_ms"] == pytest.approx(0.51)
    assert r["device_ms"] == pytest.approx(200.0)


def test_launch_gaps_equals_wall_minus_device_never_exceeds_wall(monkeypatch):
    """launch_gaps = max(0, wall_ms - device_ms), never > wall_ms even when the profiled trace's gpu_idle_ms is inflated by profiler overhead."""
    assert OP.launch_gaps_ms(28.658, 10.254) == pytest.approx(18.404)
    assert OP.launch_gaps_ms(22.5, 22.3) == pytest.approx(0.2)
    assert OP.launch_gaps_ms(22.0, 22.5) == 0.0
    assert OP.launch_gaps_ms(10.0, 0.0) == pytest.approx(10.0)

    g, w, meta = tiny.family("dense")
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    m = OP.Model(g, TorchRef("cpu"), w, new_state, xp="torch", device="cpu", name="fake-gpu", info=lambda n: meta.get(n))

    class FakeGpuTimer:
        kind = "torch_profiler"
        floor_s = 0.0

        def start(self):
            pass

        def hook(self, n, vals):
            pass

        def region(self, name):
            import contextlib
            return contextlib.nullcontext()

        def stop(self):
            return {
                "node_s": {n.id: 1e-5 for n in g.nodes},
                "node_calls": {n.id: 1 for n in g.nodes},
                "node_kernels": {n.id: 1 for n in g.nodes},
                "device_ms": len(g.nodes) * 0.01,
                "gpu_idle_ms": 999.0,          # wildly > wall_ms (profiler overhead artifact)
                "host_sync_count": 1,
                "host_sync_ms": 0.05,
                "kernels": [{"name": "gemm", "count": len(g.nodes), "total_ms": len(g.nodes) * 0.01}],
                "region_s": {"sampler": 0.0},
            }

    monkeypatch.setattr(OP, "make_timer", lambda _m, _a: FakeGpuTimer())
    a = types.SimpleNamespace(seed=0, chunk=8, warm=0, reps=2, prof_reps=1, no_exact=True, out=".", graph="off")
    ps = OP.profile_ctx(m, a, 16, [("decode_t1", 1)], {"bandwidth_gbs": 100.0, "flops_peak_tflops": 1.0},
                        {"schema": 1, "machine": "rtx", "model": "fake-gpu", "backend": "cuda"})
    p = ps[0]
    expected_gap = OP.launch_gaps_ms(p["wall_ms"], p["device_ms"])
    assert p["gpu_idle_ms"] == pytest.approx(expected_gap)
    assert 0.0 <= p["gpu_idle_ms"] <= p["wall_ms"]
    lg_row = [o for o in p["ops"] if o["class"] == "launch_gaps"][0]
    assert lg_row["ms"] == pytest.approx(expected_gap)
    assert p["timer"]["trace_gpu_idle_ms"] == pytest.approx(999.0)


def _pin_cpu_caps(monkeypatch):
    """these tests drive a CPU TorchRef: pin the process caps to the plain CPU profile so a CUDA / ROCm host (caps.current().accel, the ROCm no-device 2048-row profile) does not change the expectation"""
    from kyojin_core.backends import caps
    monkeypatch.setattr(caps, "current", lambda _t=None: caps._TORCH_CPU)
    monkeypatch.setattr(caps, "_PROFILES", {k: caps._TORCH_CPU if not k[1] else v for k, v in caps._PROFILES.items()})


def test_served_prefill_chunk_and_default_modes(monkeypatch, capsys):
    """prefill with no explicit chunk mirrors graph_spec / mlx_engine and logs + stores served_config."""
    _pin_cpu_caps(monkeypatch)
    assert OP.parse_modes("decode,rows:4,prefill") == [("decode_t1", 1), ("decode_rows", 4), ("prefill", None)]
    assert OP.parse_modes("prefill:auto") == [("prefill", None)]
    assert OP.parse_modes("prefill:4096") == [("prefill", 4096)]

    # CPU torch_ref -> graph_spec.PREFILL_CHUNK (1024)
    g, w, meta = tiny.family("dense")
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    m_cpu = OP.Model(g, TorchRef("cpu"), w, new_state, xp="torch", device="cpu", name="tiny-cpu", info=lambda n: meta.get(n))
    ch, src = OP.served_prefill_chunk(m_cpu, 2048)
    assert ch == 1024 and "graph_spec" in src

    # CUDA with KYOJIN_PREFILL_CHUNK env override
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "4096")
    ch2, _ = OP.served_prefill_chunk(m_cpu, 8192)
    assert ch2 == 4096
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK", raising=False)

    # MLX with budget_chunk halving 8192 -> 4096 when free memory is tight
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    fake_mx = types.SimpleNamespace(get_active_memory=lambda: 0)
    m_mlx = OP.Model(g, object(), w, new_state, xp="mlx", device="mlx", name="tiny-mlx", mx=fake_mx)
    monkeypatch.delenv("KYOJIN_MLX_CHUNK", raising=False)
    monkeypatch.setattr(ME, "stepper_builder", lambda mt: (None, lambda ctx=None: 8192))
    monkeypatch.setattr(mlx_memory, "_ced_attn_cfg", lambda _g: None)
    monkeypatch.setattr(mlx_memory, "_ram_bytes", lambda: 256 * 2**30)
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda _mx: 8192 * ME.CHUNK_ROW_BYTES - 1)   # just below 8192 -> halves to 4096
    ch_m, src_m = OP.served_prefill_chunk(m_mlx, 8192)
    assert ch_m == 4096 and "budget_chunk" in src_m

    # End-to-end profile_ctx logs served config and resolves prefill:None
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "32")
    a = types.SimpleNamespace(seed=0, chunk=0, warm=0, reps=1, prof_reps=1, no_exact=True, out=".", graph="auto")
    ps = OP.profile_ctx(m_cpu, a, 16, [("prefill", None)], {"bandwidth_gbs": 100.0, "flops_peak_tflops": 1.0},
                        {"schema": 1, "machine": "mac", "model": "tiny-cpu", "backend": "cpu"})
    assert ps[0]["rows_per_pass"] == 32
    assert ps[0]["served_config"]["prefill_chunk"] == 32
    assert ps[0]["served_config"]["fill_chunk"] == 32
    assert ps[0]["served_config"]["head_last"] is True
    assert "served config prefill_chunk=32" in capsys.readouterr().err


def test_head_last_lm_head_on_graph_without_row_select():
    """A graph without a row_select node (e.g. Qwen3.5 27B, tiny dense) still runs lm_head on 1 row during prefill (via head_last_row())."""
    g, w, meta = tiny.family("dense")
    assert not any(n.block == "row_select" for n in g.nodes)
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    seen_rows = []
    be = TorchRef("cpu")
    orig_lm = be.lm_head

    def spy_lm(x, *args, **kw):
        out = orig_lm(x, *args, **kw)
        seen_rows.append(int(out.shape[0]))
        return out
    be.lm_head = spy_lm
    m = OP.Model(g, be, w, new_state, xp="torch", device="cpu", name="tiny-hl", info=lambda n: meta.get(n))
    a = types.SimpleNamespace(seed=0, chunk=8, warm=0, reps=1, prof_reps=1, no_exact=True, out=".", graph="off")
    ps = OP.profile_ctx(m, a, 16, [("prefill", 32), ("decode_rows", 4)], {"bandwidth_gbs": 100.0, "flops_peak_tflops": 1.0},
                        {"schema": 1, "machine": "mac", "model": "tiny-hl", "backend": "cpu"})
    pf, r4 = ps[0], ps[1]
    assert pf["served_config"]["head_last"] is True and pf["served_config"]["head_rows"] == 1
    assert r4["served_config"]["head_last"] is False and r4["served_config"]["head_rows"] == 4
    # KV fill + prefill passes all returned 1 logit row; decode_rows passes returned 4 logit rows
    assert 32 not in seen_rows and 1 in seen_rows and 4 in seen_rows
    pf_lm = [o for o in pf["ops"] if o["class"] == "lm_head" and o["node"] != "sampler"][0]
    r4_lm = [o for o in r4["ops"] if o["class"] == "lm_head" and o["node"] != "sampler"][0]
    assert pf_lm["flops"] * 4 == pytest.approx(r4_lm["flops"])       # prefill ran 1 row, R=4 ran 4 rows


def test_served_graph_mode_and_graph_decode_replay(monkeypatch):
    """served_graph_mode mirrors caps + capture_safe; when active, profile_ctx measures wall_ms through GraphDecode replay."""
    g, w, meta = tiny.family("dense")
    from kyojin_core.backends import caps
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    from kyojin_core.backends.cuda import graph_decode as GD
    _pin_cpu_caps(monkeypatch)
    be = TorchRef("cpu")
    monkeypatch.setattr(be, "capture_safe", lambda: True, raising=False)
    monkeypatch.setattr(be, "capture_safe_multi", lambda: False, raising=False)
    m = OP.Model(g, be, w, new_state, xp="torch", device="cpu", name="tiny-gd", info=lambda n: meta.get(n))
    ex = Executor(g, be, w, new_state)

    # On CPU: caps.accel is False -> eager
    assert OP.served_graph_mode(m, ex, "decode_t1", 1, "auto")[0] is False
    # Mock CUDA accelerator caps: decode_t1 = True, decode_rows = False (capture_safe_multi=False), prefill = False
    monkeypatch.setattr(caps, "current", lambda _t=None: caps._TORCH_GPU_NV)
    assert OP.served_graph_mode(m, ex, "decode_t1", 1, "auto")[0] is True
    assert OP.served_graph_mode(m, ex, "decode_rows", 4, "auto")[0] is False
    assert OP.served_graph_mode(m, ex, "prefill", 32, "auto")[0] is False
    assert OP.served_graph_mode(m, ex, "decode_t1", 1, "off")[0] is False

    # Fake GraphDecode to verify profile_ctx warms + replays it for wall_ms
    gd_calls = []

    class FakeGD:
        def __init__(self, ex_, rows=1, wrap=None):
            self.ex, self.rows, self.wrap = ex_, rows, wrap
            self.n_capture = 1

        def step(self, tok, pos):
            gd_calls.append(("step", tok, pos))
            return self.ex.run(tokens=m.ids([tok]), pos=m.ids([pos]), head_rows="last")["logits"]

    monkeypatch.setattr(GD, "GraphDecode", FakeGD)
    a = types.SimpleNamespace(seed=0, chunk=8, warm=1, reps=2, prof_reps=1, no_exact=True, out=".", graph="auto")
    ps = OP.profile_ctx(m, a, 16, [("decode_t1", 1)], {"bandwidth_gbs": 100.0, "flops_peak_tflops": 1.0},
                        {"schema": 1, "machine": "rtx", "model": "tiny-gd", "backend": "cuda"})
    p = ps[0]
    assert p["served_config"]["graph_mode"] is True and p["served_config"]["graph_captured"] is True
    assert len(gd_calls) == 5                                        # max(warm=1, 3) + reps=2


def test_recorded_raw_jsons_and_rtx_prefill_repair():
    """Verify optable_gen + launch_gaps_ms invariants on recorded raw JSONs (when present on host) and on an RTX-shaped prefill record."""
    # Self-contained RTX-shaped prefill record (reproducing the 285 ms sync + inflated gpu_idle_ms > wall_ms bug)
    rtx_pf = {
        "schema": 1, "machine": "rtx", "backend": "cuda", "model": "q27", "goal": "prefill",
        "ctx": 8192, "rows_per_pass": 2048, "wall_ms": 1355.4, "device_ms": 1347.6,
        "bandwidth_gbs": 884.2, "flops_peak_tflops": 132.2,
        "ops": [
            {"class": "dense_linear", "node": "dense_mlp", "ms": 759.7, "count": 640, "bytes": 0, "flops": 70.1e12},
            {"class": "attention", "node": "gdn+gqa", "ms": 384.2, "count": 128, "bytes": 0, "flops": 30.0e12},
            {"class": "norm", "node": "rmsnorm", "ms": 40.0, "count": 128, "bytes": 0, "flops": 0},
            {"class": "glue", "node": "other", "ms": 163.7, "count": 200, "bytes": 0, "flops": 0},
            {"class": "launch_gaps", "node": "gpu idle between kernels", "ms": OP.launch_gaps_ms(1355.4, 1347.6), "count": None, "bytes": 0, "flops": 0},
            {"class": "host_syncs", "node": "sync / blocking copy calls", "ms": 0.5, "count": 3, "bytes": 0, "flops": 0},
        ],
        "_path": "rtx_q27_prefill_c2048_ctx8192.json",
    }
    rules, _ = optable_gen.load_rules()
    md = optable_gen.build_table([rtx_pf], rules, {})
    assert "classified 1355.90 ms vs wall 1355.40 ms" in md
    assert OP.launch_gaps_ms(rtx_pf["wall_ms"], rtx_pf["device_ms"]) == pytest.approx(7.8)

    # Real recorded JSONs in ~/work/raw and ~/work/optable/json (run when present on host)
    raw_dirs = [
        os.path.expanduser("~/work/raw/ds41-opprof-20261216/out"),
        os.path.expanduser("~/work/optable/json"),
    ]
    found = []
    for d in raw_dirs:
        if os.path.isdir(d):
            found.extend(sorted(glob.glob(os.path.join(d, "*.json"))))
    if not found:
        pytest.skip("no local recorded raw JSONs on this host")
    for path in found:
        p = optable_gen.load_profile(path)
        assert p["schema"] == 1 and p["wall_ms"] > 0
        if p.get("device_ms") is not None:
            gap = OP.launch_gaps_ms(p["wall_ms"], p["device_ms"])
            assert 0.0 <= gap <= p["wall_ms"]


def test_snapshot_keeps_shared_state_caches_shared():
    """Two state slots sharing one cache object (MlaDsaState layers) must still share it in a deep snapshot, cloned once."""
    class Cache:
        pass

    class State:
        def __init__(self, cache):
            self.cache = cache

        def __deepcopy__(self, memo):
            st = State.__new__(State)
            memo[id(self)] = st
            cid = id(self.cache)
            if cid not in memo:
                memo[cid] = copy.deepcopy(self.cache, memo)
            st.cache = memo[cid]
            return st

    c = Cache()
    snap = OP.snapshot({"kv0": State(c), "kv1": State(c)}, deep=True)
    assert snap["kv0"].cache is snap["kv1"].cache and snap["kv0"].cache is not c
