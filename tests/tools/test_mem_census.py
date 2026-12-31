"""tools/mem_census.py per-model CLI (tools/census_model.py) and tools/profile_load.py --phases (tools/load_phases.py): accounting rules on fake
caches, the analytic KV formulas, and CPU dry runs on the tiny fixture pack (tests/tools/fixtures/tiny_family.py)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))                        # first: an older census_model on PYTHONPATH / another worktree must not win
import census_model as CM  # noqa: E402
assert Path(CM.__file__).resolve().parent == ROOT / "tools", f"census_model imported from {CM.__file__}, not {ROOT / 'tools'}"


def test_kv_formulas_gqa_mla_window_and_packed(monkeypatch):
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False)
    st = {"a": {"kind": "kv", "n_kv": 4, "head_dim": 128}, "w": {"kind": "kv", "n_kv": 4, "head_dim": 128, "window": 1024},
          "m": {"kind": "kv", "kv_lora": 512, "rope_dim": 64}, "r": {"kind": "recurrent", "conv_k": 4}}
    k = CM.kv_at(st, 8192)
    assert k["bytes"] == 4 * 128 * 4 * 8192 + 4 * 128 * 4 * 1024 + (512 + 64) * 2 * 8192 and k["unmodeled"] == ["r:recurrent"]
    for env in ("4,4", "4", "4/4"):                                      # qc_static.bits: '4' = 4,4
        monkeypatch.setenv("KYOJIN_KV_BITS", env)
        k4 = CM.kv_at({"a": st["a"]}, 8192)
        assert k4["packed_env"] and k4["bits"] == [4, 4] and k4["elem_bytes"] == [0.5, 0.5]
        assert k4["bytes"] == (4 * 128 * (4 + 4) // 8 + 2 * (4 * 128 // 32) * 2) * 8192           # codes + one fp16 scale per 32 values, k and v
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,8")
    k = CM.kv_at(dict(st, s={"kind": "kv", "n_kv": 2, "head_dim": 128, "sinks": True}, o={"kind": "kv", "n_kv": 2, "head_dim": 80}), 1000)
    row = 4 * 128 * 12 // 8 + 2 * 16 * 2
    assert k["packed_slots"] == 1 and sorted(k["fp16_slots_under_bits"]) == ["m", "o", "s", "w"]
    assert k["bytes"] == row * 1024 + 4 * 128 * 4 * 1000 + (512 + 64) * 2 * 1000 + 2 * 128 * 4 * 1000 + 2 * 80 * 4 * 1000   # packed: 256-row pages
    for env in ("16", "off", "", "junk"):
        monkeypatch.setenv("KYOJIN_KV_BITS", env)
        assert not CM.kv_at({"a": st["a"]}, 8)["packed_env"]


def test_flags_on_fake_caches():
    """weights cache + backend copies: fp32 embed stored bf16, the same weight in two dtypes, a GDN [b; a] next to both halves, a dense KV
    with packed KV on, a spec head with its own [vocab, hidden] table"""
    V, D = 64, 16
    emb = torch.zeros(V, D)
    b, a_ = torch.zeros(8, D), torch.zeros(8, D)
    norm = torch.zeros(D)

    class Be:
        pass
    be = Be()
    be._t = {("layers.0.gdn.b.weight", None): b, ("layers.0.gdn.a.weight", None): a_, ("ba", "layers.0.gdn.b.weight"): torch.cat([b, a_]).half(),
             ("layers.0.attn_norm.weight", None): norm.half()}
    w = CM.Walk()
    w.walk("weights", {"embed.weight": emb, "layers.0.attn_norm.weight": norm})
    w.walk("backend", vars(be))
    w.walk("spec_head", {"mtp.embed": torch.zeros(V, D)})
    leaves = [("kv0", "k", "float16", 1024), ("kv0", "pos", "int64", 64)]
    shapes = {(V, D)}
    f = CM.find_flags(w, {"embed.weight": "bf16"}, True, leaves, shapes)
    kinds = {(x["flag"], x["name"]) for x in f}
    assert ("fp32_copy", "embed.weight") in kinds
    assert ("dtype_copy", "layers.0.attn_norm.weight") in kinds           # fp32 in the weights cache, fp16 in the backend: two dtypes, one device
    assert ("gdn_ba_halves_kept", "layers.0.gdn.b.weight") in kinds
    assert ("dense_kv_with_packed", "kv0.k") in kinds and ("dense_kv_with_packed", "kv0.pos") not in kinds
    assert ("mtp_unshared_embed_head", "mtp.embed") in kinds
    dup = next(x for x in f if x["flag"] == "dtype_copy")
    assert dup["bytes"] == D * 2 and dup["copies"] == 2                     # everything but the largest copy
    quiet = {x["flag"] for x in CM.find_flags(w, {"embed.weight": "f32"}, False, leaves, set())}
    assert quiet == {"dtype_copy", "gdn_ba_halves_kept"}                    # stored f32, packed KV off, no head shapes: those 3 flags stay off
    w2 = CM.Walk()                                                          # one storage seen twice (a view): one entry, no duplicate
    w2.walk("weights", {"x.weight": emb})
    w2.walk("backend", {("x.weight", None): emb[:8]})
    assert len(w2.storages) == 1 and not [x for x in CM.find_flags(w2, {}, False, [], set()) if x["flag"] == "duplicate"]


def test_backend_census_dups_are_merged():
    w = CM.Walk()
    bc = {"dups": {"head.weight": [("_w", "torch.float32", 400), ("_t", "torch.float16", 200)]}}
    f = CM.find_flags(w, {}, False, [], set(), bc)
    assert f == [{"flag": "duplicate", "name": "head.weight", "bytes": 200, "copies": 2, "where": ["_t:torch.float16", "_w:torch.float32"]}]


@pytest.fixture
def tiny(tmp_path):
    pytest.importorskip("tokenizers")
    pytest.importorskip("safetensors")
    sys.path.insert(0, str(ROOT))
    from tests.tools.fixtures import tiny_family as tf
    tf.register()
    p = tf.write_pack(str(tmp_path / "pack"))
    yield p
    tf.unregister()


def test_mem_census_cli_dry_run_on_tiny_pack(tiny, capsys, monkeypatch):
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False)
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    import mem_census
    assert mem_census.main(["--pack", tiny, "--device", "cpu", "--ctx", "4096", "--probe-tokens", "32", "--top", "3",
                            "--import", "tests.tools.fixtures.tiny_family"]) == 0
    r = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    disk = os.path.getsize(os.path.join(tiny, "model.safetensors"))
    assert r["tool"] == "mem_census" and r["weights_disk_bytes"] == disk and r["backend"] == "TorchRef"
    assert r["kv"]["bytes"] == 2 * 1 * 8 * 4 * 4096 and r["kv"]["probe"]["tokens"] == 32
    assert r["kv"]["probe_state_bytes"] == 2 * (2 * 32 * 8 * 4 + 32 * 8)          # k + v fp32 [32, 1, 8] + pos int64 [32], 2 layers
    assert r["weights_used_bytes"] == r["weights_stored_bytes"] and 0 < r["weights_stored_bytes"] < disk           # every tensor loaded; the header
    assert r["disk_not_used"]["files_minus_index"] == disk - r["weights_stored_bytes"] and r["disk_not_used"]["index_not_in_graph"] == 0
    assert r["overhead_bytes"] == r["resident_bytes"] - r["weights_used_bytes"] - r["kv"]["probe_state_bytes"] and "overhead_formula" in r
    assert r["pack_file_bytes"] == {"model.safetensors": disk}
    assert all(x["overhead"] == x["resident_walked"] - x["stored_used"] for x in r["weights_by_role"].values())
    assert r["tensors_resident_bytes"] == sum(v["bytes"] for v in r["by_role"].values()) and len(r["top"]) == 3
    fp32 = {x["name"] for x in r["flags"] if x["flag"] == "fp32_copy"}
    assert fp32 == {"embed.weight", "head.weight"}                               # stored bf16 in the fixture, resident fp32 on torch_ref
    assert r["backend_census_error"] is None and r["backend_cache_bytes"] == 0      # TorchRef._t (a method) no longer crashes census()
    roles = r["weights_by_role"]
    assert roles["mlp"] == {"disk": 12288, "resident_walked": 12288, "stored_used": 12288, "overhead": 0} and roles["embed"]["resident_walked"] == 2 * roles["embed"]["disk"]
    assert sum(x["disk"] for x in roles.values()) < disk and r["weights_resident_bytes"] == r["resident_bytes"] - r["kv"]["probe_state_bytes"]


def test_profile_load_phases_cold_warm_on_tiny_pack(tiny, tmp_path):
    out = tmp_path / "pl.json"
    env = dict(os.environ)
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "profile_load.py"), tiny, str(out), "--phases", "--runs", "2", "--device", "cpu",
                        "--import", "tests.tools.fixtures.tiny_family"], cwd=ROOT, capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(out.read_text())
    names = ["open_index", "graph_build", "read", "upload", "materialize", "warmup"]
    first = r["first"]
    assert first == "warm0" if not hasattr(os, "posix_fadvise") else first in ("cold", "warm0")      # a just-written file may stay cached (dirty)
    assert (first == "cold") == (r["first_note"] is None)
    for run in (r[first], r["warm"]):
        assert [x["name"] for x in run["phases"]] == names
    ph = {x["name"]: x for x in r[first]["phases"]}
    stored = os.path.getsize(os.path.join(tiny, "model.safetensors"))
    assert 0 < ph["read"]["bytes"] == ph["open_index"]["bytes"] < stored and ph["upload"]["skipped"] == "cpu device"
    assert ph["graph_build"]["graph_weights"] == ph["open_index"]["tensors"] == 21 and ph["warmup"]["tokens"] == 16
    assert ph["materialize"]["dequant_repack_bytes"] > 0 and r[first]["evict"] and set(r[f"{first}_vs_warm_s"]) == set(names)
    assert len(r["runs"]) == 2 and r["runs"][0]["stages"][0]["name"] == "open_index"


def test_child_argv_from_namespace_and_first_run_label(monkeypatch, tmp_path):
    """the child command comes from the parsed options (any order, --runs=N); run 0 is "cold" only when its eviction ran"""
    import argparse
    import load_phases as LP
    a = argparse.Namespace(pack="~/p", device="cpu", probe_tokens=4, slots=2, ctx=64, imports=["m.x"], runs=3)
    assert LP.child_argv(a) == ["~/p", "--phases", "--device", "cpu", "--probe-tokens", "4", "--slots", "2", "--ctx", "64", "--import", "m.x"]
    seen = []

    def fake(evicted, frac=0.0):
        def run(cmd, capture_output, text):
            seen.append(cmd)
            o = cmd[3]
            ev = (evicted if "--evict" in cmd else None)
            json.dump({"extra": {"phases": [{"name": "read", "s": 2.0 if ev else 1.0}], "evict": ev, "page_cache_frac_start": frac if ev else 1.0,
                                 "cold": bool(ev) and frac < 0.05}}, open(o, "w"))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return run
    monkeypatch.setattr(LP.subprocess, "run", fake(LP.EVICTED))
    r = LP.run_children(["PACK", "--phases"], 2, str(tmp_path / "o.json"))
    assert r["first"] == "cold" and r["cold_vs_warm_s"] == {"read": [2.0, 1.0]} and "warm0" not in r and r["first_note"] is None
    monkeypatch.setattr(LP.subprocess, "run", fake(LP.EVICTED, frac=0.87))     # DONTNEED ran but the pages stayed (mapped elsewhere): not cold
    r = LP.run_children(["PACK", "--phases"], 2, str(tmp_path / "o.json"))
    assert r["first"] == "warm0" and "cold" not in r and "0.87" in r["first_note"]
    assert seen[0][2:4] == ["PACK", str(tmp_path / "o.json") + ".run0.json"] and "--evict" in seen[0] and "--evict" not in seen[1]
    monkeypatch.setattr(LP.subprocess, "run", fake("unsupported on this OS (macOS: sudo purge before the run)"))
    r = LP.run_children(["PACK", "--phases"], 2, str(tmp_path / "o.json"))
    assert r["first"] == "warm0" and "cold" not in r and r["warm0_vs_warm_s"] == {"read": [2.0, 1.0]} and "no eviction" in r["first_note"]


def test_pack_files_follows_symlinked_dirs_once(tmp_path):
    import load_phases as LP
    real = tmp_path / "shards"
    real.mkdir()
    (real / "a.gguf").write_bytes(b"x")
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "s").symlink_to(real, target_is_directory=True)
    (pack / "b.safetensors").write_bytes(b"y")
    (pack / "again.gguf").symlink_to(real / "a.gguf")
    got = LP.pack_files(str(pack))
    assert len(got) == 2 and {os.path.realpath(p) for p in got} == {str((real / "a.gguf").resolve()), str((pack / "b.safetensors").resolve())}


def test_profile_load_parent_handles_runs_equals_and_any_order(monkeypatch, tmp_path):
    import profile_load as PL
    import load_phases as LP
    got = {}

    def fake(argv, runs, out):
        got.update(argv=argv, runs=runs, out=out)
        return {"first": "warm0", "warm0_vs_warm_s": {"read": [1.0, 0.5]}}
    monkeypatch.setattr(LP, "run_children", fake)
    out = str(tmp_path / "x.json")
    monkeypatch.setattr(sys, "argv", ["profile_load.py", "--runs=3", "--device", "cpu", "--phases", "PK", out, "--probe-tokens", "0"])
    PL.main()
    assert got["runs"] == 3 and got["out"] == out and got["argv"][:2] == ["PK", "--phases"] and "--runs" not in " ".join(got["argv"])
    assert json.load(open(out))["first"] == "warm0"


def test_mla_source_and_derived_flag():
    """a backend _kvb_cache with an fp16 derived copy of an fp32 source -> one flag; an entry of views of its source -> none"""
    class Be:
        pass
    src = torch.zeros(4, 3, 8)                                               # k_b [H, R, nope] fp32
    vsrc = torch.zeros(4, 5, 8)                                              # v_b [H, vd, R]
    be = Be()
    be._kvb_cache = {("mla_split_kvb", 1, 2, torch.float16, "cpu", True): (src.transpose(1, 2).half().contiguous(),
                                                                         vsrc.transpose(1, 2).half().contiguous(), src, vsrc)}
    (f,) = CM.mla_flags(be)
    assert f["flag"] == "mla_source_and_derived" and f["layers"] == 1 and f["bytes"] == (4 * 3 * 8 + 4 * 5 * 8) * 2
    assert f["source_bytes"] == (4 * 3 * 8 + 4 * 5 * 8) * 4 and f["why"] == ["dtype"] and f["derived_dtype"] == ["float16"]
    be._kvb_cache = {("mla_split_kvb", 1, 2, torch.float32, "cpu", True): (src.transpose(1, 2), vsrc.transpose(1, 2), src, vsrc)}
    assert CM.mla_flags(be) == [] and CM.mla_flags(None) == [] and CM.mla_flags(Be()) == []


def test_census_skips_a_method_named_like_a_cache():
    """TorchRef / TorchRocmBackend: `_t` is a METHOD (torch_ref.py), not a cache; census() used to call .items() on it"""
    import mem_census

    class Be:
        def _t(self, w):
            return w
    be = Be()
    be._w = {("layers.0.attn.q.weight", None): torch.zeros(4, 4)}
    c = mem_census.census(be)
    assert c["total"] == 64 and [r[:2] for r in c["rows"]] == [("_w", "layers.0.attn.q.weight")]
    from kyojin_core.backends.torch_ref import TorchRef
    assert mem_census.census(TorchRef("cpu"))["total"] == 0


class FakeExpertStack:
    """stands for exl3_kernels.ExpertStack: device parts kept in lists / dicts, keyed by ids under backend._k1"""
    _census_role = "experts"

    def __init__(self, n):
        self.keep = [{"trellis": torch.zeros(n, 64, dtype=torch.int16), "suh": torch.zeros(n, 8, dtype=torch.float16)}]
        self.slabs = {"d": (torch.zeros(n, 32, dtype=torch.int16),)}
        self.tabs = {"g": (torch.zeros(n, dtype=torch.long),)}


def test_walk_counts_lazy_expert_banks_as_experts():
    class Be:
        pass
    be = Be()
    be._k1 = {"lin": {}, ("stk", 11, 12, 13): FakeExpertStack(4), ("keep", 11, 12, 13): (None, None, None)}
    w = CM.Walk()
    w.walk("backend", vars(be))
    roles = {e["role"] for e in w.storages.values()}
    assert roles == {"experts"} and w.total() == 4 * 64 * 2 + 4 * 8 * 2 + 4 * 32 * 2 + 4 * 8


def test_weights_check_flags_unmodeled_weights():
    disk_roles = {"experts": 90_000, "attn": 9_000, "embed": 1_000}
    by_role = {"attn": {"bytes": 9_000, "tensors": 3}, "embed": {"bytes": 1_000, "tensors": 1}}
    chk, flags = CM.weights_check(100_000, 10_500, 500, disk_roles, by_role, "torch_allocated")       # GLM-like: experts never built
    assert chk["weights_resident_bytes"] == 10_000 and chk["weights_by_role"]["experts"] == {"disk": 90_000, "resident_walked": 0,
                                                                                            "hint": CM.ROLE_GAP_HINT["experts"]}
    (f,) = flags
    assert f["flag"] == "unmodeled_weights" and f["roles"] == ["experts"] and f["bytes"] == 90_000 and f["basis"] == "torch_allocated"
    by_role["experts"] = {"bytes": 90_000, "tensors": 12}
    chk, flags = CM.weights_check(100_000, 100_400, 500, disk_roles, by_role, "torch_allocated")
    assert flags == [] and chk["weights_by_role"]["experts"]["resident_walked"] == 90_000
    assert CM.weights_check(0, 0, 0, {}, {}, "rss") == ({"weights_resident_bytes": 0, "weights_by_role": {}}, [])


def test_census_role_is_an_explicit_attribute_not_a_name():
    """a class NAMED like an expert bank but without _census_role keeps the name-based roles; _census_skip keeps a back-reference to
    the backend out of the role; every expert bank class of kyojin_core carries the attribute, the lazy views do not"""
    class Backend:
        pass

    class LazyExpertView:                                      # PerExpertStack-like: holds the backend, owns no tensor
        def __init__(self, be):
            self.backend = be

    class OwnedExperts:
        _census_role = "experts"
        _census_skip = ("backend",)

        def __init__(self, be):
            self.W = torch.zeros(4, 4)
            self.backend = be
    be = Backend()
    be._w = {("layers.0.attn.q.weight", None): torch.zeros(2, 2)}
    w = CM.Walk()
    w.walk("weights", {"layers.0.moe.view": LazyExpertView(be), "layers.0.moe.own": OwnedExperts(be)})
    roles = sorted((e["role"], e["bytes"]) for e in w.storages.values())
    assert roles == [("attn", 16), ("experts", 64)]
    from kyojin_core.backends import torch_weights_backend
    from kyojin_core.graph.exl3_experts import ExpertStack
    from kyojin_core.backends import torch_weights_backend as gguf_common
    from kyojin_core.add import wire
    assert ExpertStack._census_role == "experts"
    from kyojin_core.weights.gguf_common import ExpertMat
    assert ExpertMat._census_skip == ("src",)
    assert not hasattr(gguf_common.PerExpertStack, "_census_role") and not hasattr(wire._RawExpertStack, "_census_role")


def test_copy_kind_keys_on_regions_not_names():
    """the same region twice = an alias; parts of different sizes under one name = no copy; one per device = host_shadow; same device,
    same dtype = duplicate; same device, two dtypes = dtype_copy"""
    a = torch.zeros(8, 4)
    reg = lambda t: (t.untyped_storage().data_ptr(), t.storage_offset() * t.element_size(), t.numel() * t.element_size())
    c = lambda t, dev="cpu": (reg(t), tuple(t.shape), str(t.dtype), dev)
    assert CM.copy_kind([c(a), c(a), c(a.view(32))]) is None                          # one tensor, two keys and a view
    assert CM.copy_kind([c(a), c(torch.zeros(4, 4))]) is None                         # trellis / suh style parts
    assert CM.copy_kind([c(a), c(a.clone(), "cuda:0")]) == "host_shadow"
    assert CM.copy_kind([c(a), c(a.clone())]) == "duplicate"
    assert CM.copy_kind([c(a), c(a.half())]) == "dtype_copy"
    assert CM.copy_kind([c(a[:4]), c(a[4:])]) is None or reg(a[:4]) != reg(a[4:])  # two halves of one storage: distinct regions
    w = CM.Walk()                                                                     # Walk: parts of one quantised weight under one name
    w.walk("backend", {"lin": {"layers.0.attn.q.weight": {"trellis": torch.zeros(16, 8, dtype=torch.int16), "suh": torch.zeros(16).half()}}})
    assert not [x for x in CM.find_flags(w, {}, False, [], set()) if x["flag"] in ("duplicate", "dtype_copy", "host_shadow")]


def test_backend_census_regions_drop_aliases():
    import mem_census
    t = torch.zeros(4, 4)

    class Be:
        pass
    be = Be()
    be._w = {"layers.0.attn.q.weight": t}
    be._t = {("layers.0.attn.q.weight", "float32"): t}                               # .to(same dtype) returns the same tensor: an alias
    be._lin = {("layers.0.attn.k.weight", "f"): t.clone(), ("layers.0.attn.k.weight", "h"): t.half()}
    c = mem_census.census(be)
    assert set(c["dups"]) == {"layers.0.attn.q.weight", "layers.0.attn.k.weight"}       # census() itself still lists by name
    f = {x["name"]: x["flag"] for x in CM.find_flags(CM.Walk(), {}, False, [], set(), c)}
    assert f == {"layers.0.attn.k.weight": "dtype_copy"}


def test_names_by_id_lazy_stacks_unnamed_paths():
    class Raw:                                                                        # a weight object (B3 Tensor) the backend keys by id()
        name, nbytes = "layers.3.moe.experts.gate_up.weight", 8000

    class LazyStack:                                                                  # gguf_common.LazyStack
        def __init__(self, t, touched):
            self.t, self.n_experts, self.cap, self.cache = t, 8, 96, {e: torch.zeros(4, 4) for e in range(touched)}
    LazyStack.__module__ = "kyojin_core.weights.gguf_common"
    r = Raw()
    w = CM.Walk()
    w.name_id(r, r.name)
    w.walk("backend", {"_lin": {id(r): torch.zeros(2, 2)}, "_raw": {("_lazy", r.name, "cpu"): LazyStack(r, 3)}, "_ctl": {7: torch.zeros(3)}})
    ents = list(w.storages.values())
    named = {e["name"] for e in ents}
    assert r.name in named and None in named
    assert {e["role"] for e in ents if e["name"] == r.name} == {"experts"}
    assert w.lazy == [{"name": r.name, "touched": 3, "total": 8, "lru_cap": 96, "disk_bytes": 8000}]
    (anon,) = [e for e in ents if not e["name"]]
    assert anon["path"] == "backend[_ctl][7]"


def test_spec_head_bind_error_is_recorded(monkeypatch):
    probe = {}
    pk = type("P", (), {"graph": None, "backend": None, "weights": None, "new_state": None})()
    assert CM.bind_spec_head(pk, "cpu", probe) is None and probe["spec_head"].startswith("error: ")


def test_walk_names_backrefs_slots_namespaces_closures():
    """GLM 'rocm' x 934: a class label is not a weight name, and a back-reference to the backend does not re-enter it; __slots__ objects,
    SimpleNamespace holders and project closures are walked"""
    from types import SimpleNamespace

    class Backend:
        name = "rocm"

    class Op:
        def __init__(self, be, t):
            self.owner, self.w = be, t

    class Slots:
        __slots__ = ("t", "n_out")

        def __init__(self, t):
            self.t, self.n_out = t, 4
    for c in (Backend, Op, Slots):
        c.__module__ = "kyojin_core.backends.fake"
    be = Backend()
    be._k1 = {"lin": {"layers.0.attn.q.weight": Op(be, torch.zeros(4, 4))}}
    be._ns = SimpleNamespace(head=torch.zeros(3, 2))
    be._st = {"layers.1.moe.shared.weight": Slots(torch.zeros(5, 2))}
    cache = {"head.weight": torch.zeros(6, 2)}

    def weights(n):
        return cache.get(n)
    weights.__module__ = "kyojin_core.add.wire"
    be._fn = weights
    be.big = torch.zeros(7, 7)
    w = CM.Walk()
    w.walk("backend", vars(be), seen={id(be)})
    names = sorted((e["name"] or "") for e in w.storages.values())
    assert "rocm" not in names and len(w.storages) == 5
    assert {e["name"] for e in w.storages.values() if e["shape"] in ([4, 4], [5, 2], [6, 2])} == {"layers.0.attn.q.weight",
                                                                                                  "layers.1.moe.shared.weight", "head.weight"}
    assert len([r for r in w.refs if r.name == "layers.0.attn.q.weight"]) == 1           # the Op's back-reference added nothing
    w2 = CM.Walk()                                                                       # without the seed, the backend object is re-entered once
    w2.walk("backend", {"x": Op(be, torch.zeros(1, 1))})
    assert "rocm" not in {r.name for r in w2.refs}


def test_states_by_kind_constant_growing_and_mtp():
    st = {"kv0": {"kind": "kv", "n_kv": 2, "head_dim": 64}, "rec0": {"kind": "recurrent"}, "rec1": {"kind": "recurrent"},
          "kpool0": {"kind": "kpool", "kpool": 4}, "kv_mtp": {"kind": "kv", "n_kv": 2, "head_dim": 64}, "kpool_mtp": {"kind": "kpool"},
          "odd0": {"kind": "kv", "heads": 1}}
    leaves = [("rec0", "s", "float32", 1000), ("rec0", "c", "float32", 24), ("rec1", "s", "float32", 1024), ("kpool0", "pk", "float16", 160),
              ("kpool_mtp", "pk", "float16", 40), ("odd0", "k", "float16", 64)]
    k = CM.states_by_kind(st, leaves, 16, 1024, {"kv0", "kv_mtp"})
    assert k["recurrent"] == {"slots": 2, "probe_bytes": 2048, "at_ctx_bytes": 2048, "basis": "probe (constant in ctx)"}
    assert k["kpool"]["at_ctx_bytes"] == 160 * 64 and k["kpool"]["basis"].startswith("estimate") and k["kpool_mtp"]["probe_bytes"] == 40
    assert k["kv"]["slots"] == 1 and "kv_mtp" not in k                                   # odd0 (no formula) only; modeled slots left out
    kv = CM.kv_at(st, 1024)
    assert kv["modeled_slots"] == ["kv0", "kv_mtp"] and kv["mtp_bytes"] == 2 * 64 * 4 * 1024 and kv["unmodeled"][-1] == "odd0:kv?"


def test_stored_index_used_vs_unused(monkeypatch):
    class T:
        def __init__(self, nb):
            self.nbytes = nb

    class WS:
        d = {"layers.0.moe.experts.0.gate.weight": T(100), "layers.0.moe.experts.1.gate.weight": T(100), "layers.0.attn.q.weight": T(50),
             "mtp.layers.0.attn.q.weight": T(30), "blk.0.weird": T(7)}

        def names(self):
            return list(self.d)

        def get(self, n):
            return self.d[n]
    import kyojin_core.add.source as src
    import kyojin_core.add.wire as wire
    monkeypatch.setattr(wire, "open_ws", lambda pack, cfg: WS())
    monkeypatch.setattr(src, "read_config", lambda pack, fmt: {})
    monkeypatch.setattr(src, "detect_format", lambda pack: "x")
    i = CM.stored_index("p", {"layers.0.moe.experts.gate.weight", "layers.0.attn.q.weight"})
    assert i["stored_bytes"] == 287 and i["used_bytes"] == 250 and i["unused_bytes"] == 37
    assert i["roles_used"] == {"experts": 200, "attn": 50} and i["roles"]["mtp"] == 30
    assert i["unused_top"] == {"mtp.layers.0.attn.q.weight": 30, "blk.0.weird": 7} and i["other_examples"] == {"blk.0.weird": 7}



def test_gdn_ba_views_are_not_halves_kept():
    """gdn_serve.joint_ba: T(b) / T(a) as row views of [b; a] share its storage, so no gdn_ba_halves_kept flag; separate copies still flag"""
    ba = torch.zeros(16, 8).half()
    w = CM.Walk()
    w.walk("backend", {"_t": {("ba", "l.0.gdn.b.weight"): ba, ("l.0.gdn.b.weight", None): ba[:8], ("l.0.gdn.a.weight", None): ba[8:]}})
    assert not [f for f in CM.find_flags(w, {}, False, [], set()) if f["flag"] == "gdn_ba_halves_kept"]
    w2 = CM.Walk()
    w2.walk("backend", {"_t": {("ba", "l.0.gdn.b.weight"): ba, ("l.0.gdn.b.weight", None): ba[:8].clone(), ("l.0.gdn.a.weight", None): ba[8:].clone()}})
    (f,) = [f for f in CM.find_flags(w2, {}, False, [], set()) if f["flag"] == "gdn_ba_halves_kept"]
    assert f["bytes"] == 2 * 8 * 8 * 2


# ------------------------------------------------------------------ census v3 fixes (version 2)
def _reg(t):
    return (t.untyped_storage().data_ptr(), t.storage_offset() * t.element_size(), t.numel() * t.element_size())


def _copy_flags(w, bc=None):
    return {x["name"]: x for x in CM.find_flags(w, {}, False, [], set(), bc) if x["flag"] in ("duplicate", "dtype_copy", "host_shadow")}


def test_freed_temporaries_never_merge_live_holders():
    """regression (flaky 1 / 4 before): a tensor walked then freed lent its data_ptr to the next same-size tensor, so two live holders became one
    storage (copies 2 instead of 3). The Walk keeps every walked / id-named object alive: 200 rounds, the freed memory is never reused.
    No gc.collect(): these objects have no cycle (refcounting frees them), and 200 full collections of a long-lived test process took > 150 s."""
    import weakref
    for _ in range(200):
        w = CM.Walk()
        w.walk("backend", {"_a": {"x.weight": torch.zeros(64).half()}})
        w.walk("weights", {"x.weight": torch.zeros(64).half()})
        assert len(w.storages) == 2 and _copy_flags(w)["x.weight"]["copies"] == 2
    w = CM.Walk()
    o = type("Obj", (), {})()
    ref = weakref.ref(o)
    w.name_id(o, "layers.0.attn.q.weight")
    del o
    assert ref() is not None                                     # its id stays a valid key of names_by_id


def test_quant_components_stress():
    for _ in range(50):
        test_quant_components_of_one_holder_are_not_copies()


def test_quant_components_of_one_holder_are_not_copies():
    """an EXL3 weight object: trellis + suh / svh of one size + mcg / mul1 scalars (the GLM 'x 8 across fp16 / int16 / int32' entries) =
    components; the same weight in two DIFFERENT holders is still a duplicate, its bytes = everything but the largest holder"""
    class LinearEXL3:
        def __init__(self, n):
            self.trellis = torch.zeros(4, 8, 16, dtype=torch.int16)
            self.suh, self.svh = torch.zeros(n).half(), torch.zeros(n).half()
            self.mcg, self.mul1 = torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)
    LinearEXL3.__module__ = "kyojin_core.backends.exl3_kernels"
    nm = "layers.0.mlp.gate.weight"
    w = CM.Walk()
    w.walk("backend", {"_lin": {nm: LinearEXL3(64), "layers.1.mlp.gate.weight": LinearEXL3(64)}})
    assert not _copy_flags(w)
    dense = torch.zeros(8, 8).half()
    w.walk("weights", {nm: dense})
    w.walk("backend", {"_w": {nm: dense.clone()}}, seen=set())
    f = _copy_flags(w)
    assert set(f) == {nm} and f[nm]["flag"] == "duplicate" and f[nm]["copies"] == 3
    assert f[nm]["bytes"] == 2 * 128 and set(f[nm]["holders"]) == {"weights[layers.0.mlp.gate.weight]", "backend[_w][layers.0.mlp.gate.weight]",
                                                                    "backend[_lin][layers.0.mlp.gate.weight]"}


def test_foreign_quant_moe_slabs_are_one_holder_and_recorded():
    """foreign_quant_kernels._upload_moe_kq entry: g / u / d slabs (uint8) + pointer tables (int64), keyed by the gate name (the Hy4
    'experts.gate x 6 across int64 / uint8' entries) = components; the walk records the whole stack"""
    g = "layers.1.moe.experts.gate.weight"
    ent = {"E": 8, "g_buf": torch.zeros(8, 4, 6, dtype=torch.uint8), "u_buf": torch.zeros(8, 4, 6, dtype=torch.uint8),
           "d_buf": torch.zeros(8, 4, 6, dtype=torch.uint8), "g_ptrs": torch.zeros(8, dtype=torch.int64), "u_ptrs": torch.zeros(8, dtype=torch.int64),
           "d_ptrs": torch.zeros(8, dtype=torch.int64), "g_stride": 6}
    w = CM.Walk()
    w.walk("backend", {"_fq": {"moe": {(g, g.replace("gate", "up"), g.replace("gate", "down"), "cpu"): ent}}})
    assert not _copy_flags(w) and w.slabs == [{"name": g, "experts": 8}]
    assert {e["role"] for e in w.storages.values()} == {"experts"}


def test_views_of_one_storage_are_aliases():
    """two slices of one packed buffer (Q27 'ba' / 'nb' views) are one allocation: never copies, with or without holders"""
    a = torch.zeros(8, 4)
    c = lambda t, h=None: (_reg(t), tuple(t.shape), str(t.dtype), "cpu") + ((h,) if h else ())
    assert CM.copy_kind([c(a[:4]), c(a[4:])]) is None
    assert CM.copy_kind([c(a[:4], "x"), c(a[4:], "y")]) is None
    assert CM.copy_kind([c(a[:4], "x"), c(a[:4].clone(), "y")]) == "duplicate"


def test_backend_census_tag_first_keys_are_derived_not_copies():
    import mem_census

    class Be:
        pass
    be = Be()
    t = torch.zeros(4, 4)
    be._t = {("ba", "layers.0.gdn.b.weight"): torch.zeros(4, 4), ("ba", "layers.1.gdn.b.weight"): torch.zeros(4, 4),
             ("nb", "layers.0.norm.weight", 1e-6): torch.zeros(4), ("nb", "layers.1.norm.weight", 1e-6): torch.zeros(4),
             ("layers.0.attn.q.weight", None): t, ("layers.0.attn.q.weight", "h"): t.half(),
             ("layers.0.norm.weight", None): torch.zeros(4)}                           # the weight next to its derived (w + 1) tensor
    c = mem_census.census(be)
    assert set(c["dups"]) == {"layers.0.attn.q.weight"}
    assert ("_t", "layers.0.gdn.b.weight", "ba", 64) in c["rows"]
    assert set(_copy_flags(CM.Walk(), c)) == {"layers.0.attn.q.weight"}


def test_roles_gguf_native_names_and_kda():
    r = CM.role_of
    assert r("layers.3.kda.qkv.weight") == "attn" and r("blk.0.attn_q_a.weight") == "attn" and r("blk.0.attn_kv_a_norm.weight") == "attn"
    assert r("blk.0.attn_norm.weight") == "norm" and r("blk.0.ffn_norm.weight") == "norm"
    assert r("blk.1.ffn_gate_exps.weight") == "experts" and r("blk.1.ffn_up_shexp.weight") == "moe_shared"
    assert r("blk.1.ffn_gate_inp.weight") == "moe_shared" and r("blk.0.ffn_gate.weight") == "mlp" and r("layers.0.attn.q_a.weight") == "attn"


def test_canonical_names_walk_stored_index_and_formats(monkeypatch):
    """a GGUF graph asks for blk.N.* and the source resolves it to the canonical tensor: the walk, the used bytes and the formats use the
    canonical name (Hy4: attn / moe_shared / mlp were 0 walked, all in 'other')"""
    class T:
        def __init__(self, name, nb, fmt="q8_0"):
            self.name, self.nbytes, self.fmt = name, nb, fmt

    class WS:
        d = {"layers.0.attn.q_a.weight": T("layers.0.attn.q_a.weight", 50), "layers.0.moe.shared.up.weight": T("layers.0.moe.shared.up.weight", 20)}
        native = {"blk.0.attn_q_a.weight": "layers.0.attn.q_a.weight", "blk.0.ffn_up_shexp.weight": "layers.0.moe.shared.up.weight"}

        def names(self):
            return list(self.d)

        def __contains__(self, n):
            return n in self.d or n in self.native

        def get(self, n):
            return self.d[self.native.get(n, n)]
    import kyojin_core.add.source as src
    import kyojin_core.add.wire as wire
    monkeypatch.setattr(wire, "open_ws", lambda pack, cfg: WS())
    monkeypatch.setattr(src, "read_config", lambda pack, fmt: {})
    monkeypatch.setattr(src, "detect_format", lambda pack: "x")
    g = ["blk.0.attn_q_a.weight", "blk.0.ffn_up_shexp.weight"]
    i = CM.stored_index("p", g)
    assert i["used_bytes"] == 70 and i["roles_used"] == {"attn": 50, "moe_shared": 20} and i["unused_bytes"] == 0
    cn = CM.canonical_names("p", g)
    assert cn == dict(WS.native)
    assert CM.stored_formats("p", g)["layers.0.attn.q_a.weight"] == "q8_0"
    w = CM.Walk()
    w.canon.update(cn)
    w.walk("weights", {"blk.0.attn_q_a.weight": torch.zeros(4)})
    (e,) = w.storages.values()
    assert e["name"] == "layers.0.attn.q_a.weight" and e["role"] == "attn"


def test_mla_absorb_entries_are_named_mla_derived():
    """mla_absorb keys its entries by id(k_b) / id(v_b) (torch tensors): named through names_by_id, tag mla_derived (Hy4 'unnamed
    backend[][][]' 1.06 GB, 84 tensors)"""
    k_b, v_b = torch.zeros(4, 8, 2), torch.zeros(4, 2, 8)
    w = CM.Walk()
    w.name_id(k_b, "layers.0.attn.k_b.weight")
    kb_t, vb_t = torch.zeros(4, 2, 8).half(), torch.zeros(4, 8, 2).half()
    w.walk("backend", {"_kvb_cache": {("mla_split_kvb", id(k_b), id(v_b), torch.float16, "cpu", True): (kb_t, vb_t, k_b, v_b)}})
    ents = list(w.storages.values())
    assert len(ents) == 4 and {e["name"] for e in ents} == {"layers.0.attn.k_b.weight"} and {e["tag"] for e in ents} == {"mla_derived"}
    assert {e["role"] for e in ents} == {"attn"}


def test_spec_head_kv_model(monkeypatch):
    """the MTP head's own static KV (PackMTPHead.ensure): from the drafter's state spec or the config; the server pool keeps it fp16 under
    KYOJIN_KV_BITS (the Q27 OOM path), a single session takes the packed store"""
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False)
    d = type("D", (), {})()
    d.mtp = type("M", (), {})()
    d.mtp.state = {"kv": {"spec": {"kind": "kv", "n_kv": 4, "head_dim": 256}}}
    sp = CM.head_kv_spec(d, None)
    assert sp == {"n_kv": 4, "head_dim": 256, "layers": 1, "source": "drafter"}
    assert CM.head_kv_spec(None, {"text_config": {"mtp_num_hidden_layers": 1, "num_key_value_heads": 4, "head_dim": 256}})["source"] == "config"
    assert CM.head_kv_spec(None, {"num_key_value_heads": 4}) is None
    k = CM.head_kv_at(sp, 16000)
    assert k["cap_rows"] == 16384 and k["pool_fp16_bytes"] == 2 * 4 * 16384 * 256 * 2 == k["session_bytes"] and not k["session_packed"]
    assert CM.head_kv_at(sp, 100)["cap_rows"] == 2048
    monkeypatch.setenv("KYOJIN_KV_BITS", "4")
    k4 = CM.head_kv_at(sp, 16000)
    assert k4["pool_fp16_bytes"] == k["pool_fp16_bytes"] and k4["session_packed"] and k4["session_bytes"] == 16384 * (1024 + 2 * 32 * 2)


def test_draft_probe_and_mtp_hint(monkeypatch):
    import kyojin_core.spec.graph_spec as GS

    class FakeSpec:
        def __init__(self, ex, d, taps, graph=None):
            assert graph is False and taps == ["xr"]
            self.rounds, self.drafted, self.acc = 0, 0, 0

        def generate(self, ids, n):
            self.rounds, self.drafted, self.acc = 2, 6, 4
    monkeypatch.setattr(GS, "GraphSpec", FakeSpec)
    d = type("D", (), {"tap_names": ["xr"]})()
    assert CM.draft_probe(None, d, [1, 2, 3], 8) == {"tokens": 8, "rounds": 2, "drafted": 6, "accepted": 4}

    class Bad(FakeSpec):
        def generate(self, ids, n):
            raise RuntimeError("boom")
    monkeypatch.setattr(GS, "GraphSpec", Bad)
    assert CM.draft_probe(None, d, [1], 4)["error"] == "RuntimeError: boom"
    roles = CM.weights_check(100, 100, 0, {"mtp": 10}, {}, "rss", spec_bound=True)[0]["weights_by_role"]
    assert roles["mtp"]["hint"] == CM.ROLE_GAP_HINT["mtp_bound"]
    assert CM.weights_check(100, 100, 0, {"mtp": 10}, {}, "rss")[0]["weights_by_role"]["mtp"]["hint"] == CM.ROLE_GAP_HINT["mtp"]


def test_census_v2_fields_on_tiny_pack(tiny, capsys, monkeypatch):
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False)
    import mem_census
    assert mem_census.main(["--pack", tiny, "--device", "cpu", "--ctx", "1024", "--import", "tests.tools.fixtures.tiny_family"]) == 0
    r = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert r["version"] == 3 and r["lazy_experts"]["mode"] == "none found" and r["kv"]["spec_head_kv"] is None
    assert isinstance(r["resident_other_examples"], list)


# ------------------------------------------------------------------ pinned_by_base (version 3)
def test_pinned_by_base_after_a_data_repoint():
    """a reshape view re-pointed with `.data =` (the Hy4 MLA FREE bug): its _base keeps the old storage alive, unseen by the walk. The flag
    gives those bytes, once per storage; a plain view (same storage) and a detached tensor give nothing"""
    src = (torch.randn(64, 32) * 2).reshape(4, 16, 32)                       # a view: _base = the [64, 32] product, 8192 bytes fp32
    twin = src._base.reshape(2, 32, 32)                                       # a second view of the SAME base: counted once
    der = torch.zeros(4, 16, 32, dtype=torch.float16)
    src.data, twin.data = der, der.reshape(2, 32, 32)
    w = CM.Walk()
    w.walk("weights", {"layers.0.attn_k_b.weight": src, "layers.0.attn_v_b.weight": twin})
    assert w.total() == 4 * 16 * 32 * 2 and w.pinned_bytes() == 64 * 32 * 4
    (f,) = [x for x in CM.find_flags(w, {}, False, [], set()) if x["flag"] == "pinned_by_base"]
    assert f["bytes"] == 64 * 32 * 4 and f["storages"] == 1 and f["dtypes"] == ["float32->float16"]

    plain = torch.randn(64, 32).reshape(4, 16, 32)                           # a view on its own base storage: walked normally, no flag
    fixed = torch.randn(64, 32).reshape(4, 16, 32).detach()                  # the gguf_common fix: no _base
    fixed.data = der
    w2 = CM.Walk()
    w2.walk("weights", {"a.weight": plain, "b.weight": fixed})
    assert w2.pinned_bytes() == 0 and not [x for x in CM.find_flags(w2, {}, False, [], set()) if x["flag"] == "pinned_by_base"]


def test_pinned_base_also_walked_is_not_extra():
    """when a walked holder keeps the base storage itself, those bytes are already in total(): no pinned bytes, no flag"""
    base = torch.randn(64, 32)
    v = base.reshape(4, 16, 32)
    v.data = torch.zeros(4, 16, 32, dtype=torch.float16)
    w = CM.Walk()
    w.walk("weights", {"x.weight": v, "y.weight": base})
    assert w.pinned_bytes() == 0 and w.total() == 64 * 32 * 4 + 4 * 16 * 32 * 2
    assert not [x for x in CM.find_flags(w, {}, False, [], set()) if x["flag"] == "pinned_by_base"]


def test_read_phase_finds_a_gguf_graph_built_on_native_names(tmp_path, monkeypatch):
    """a GGUF graph names its weights blk.N.* (the file's names); ws.names() lists them under their canonical names. The read phase
    filtered on ws.names() and read 0 bytes on GGUF packs, so the cold disk cost landed in warmup first_call"""
    import dataclasses
    import types
    import load_phases as LP
    from kyojin_core.weights import source as S
    from tests.weights.synth import write_gguf
    p = tmp_path / "m.gguf"
    a, b = bytes(range(256)) * 4, bytes(reversed(range(256))) * 2
    write_gguf(str(p), {"general.architecture": "x"}, [("blk.0.attn_q.weight", [256], 0, a), ("blk.0.ffn_up.weight", [128], 0, b)])
    raw = S.open_weights(str(p))
    ws = S.WeightSource("gguf", None, {})
    ws._closers = raw._closers
    for nat, canon in (("blk.0.attn_q.weight", "layers.0.attn.q.weight"), ("blk.0.ffn_up.weight", "layers.0.mlp.up.weight")):
        ws._add(canon, dataclasses.replace(raw.get(nat), name=canon))          # what the family name table does
    g = types.SimpleNamespace(weight_names=lambda optional=True: ["blk.0.attn_q.weight", "blk.0.ffn_up.weight", "blk.0.absent.weight"])
    assert [n for n in g.weight_names() if n in set(ws.names())] == []          # the old filter
    gw = LP.graph_weights(g, ws)
    assert gw == ["blk.0.attn_q.weight", "blk.0.ffn_up.weight"]
    monkeypatch.setenv("KYOJIN_LOAD_NOCACHE", "0")
    raws, nb = LP.read_weights(ws, gw)
    assert nb == len(a) + len(b) and raws[0].tobytes() == a and raws[1].tobytes() == b
    assert LP.read_mode(ws).startswith("mmap")
    monkeypatch.setenv("KYOJIN_LOAD_NOCACHE", "1")
    raws, nb = LP.read_weights(ws, gw)                                           # the macOS default path: pread F_NOCACHE, same bytes
    assert nb == len(a) + len(b) and raws[0].tobytes() == a and LP.read_mode(ws).startswith("pread")
    g2 = types.SimpleNamespace(weight_names=lambda optional=True: ["layers.0.attn.q.weight", "blk.0.attn_q.weight"])
    assert LP.graph_weights(g2, ws) == ["blk.0.attn_q.weight"]                   # one entry per stored tensor (canonical and native alias)


def test_materialize_bytes_count_weight_objects():
    """materialize divided the time of every resolved weight by the bytes of the plain tensors only: ModelOpt experts / quant linears
    (objects holding tensors) were uploaded in that time but not counted (Inkling /base: 3.2 GB counted of 17.5 GB)"""
    import types
    import load_phases as LP
    a, b, shared = torch.zeros(10, 10), torch.zeros(4, dtype=torch.float16), torch.zeros(8)
    experts = types.SimpleNamespace(w={"gate_up": torch.zeros(3, 5, dtype=torch.uint8), "scale": [torch.zeros(2), shared]}, n=3, name="x")
    nb, nt, no = LP.resident_bytes([a, b, experts, shared, shared[2:], None])
    assert nb == 400 + 8 + 15 + 8 + 32 and nt == 5 and no == 1             # the view and the repeat count once
