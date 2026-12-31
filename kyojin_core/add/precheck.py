"""Can this repo be served, and what does it take? Answered from the file headers, before the weights are downloaded.

skeleton() writes a local copy of the repo in which every weight file has its real header and size and no data (a sparse file, a few MB on the disk).
check() then opens it with the code that loads a real pack (config, name table, graph builder, KV cost), so the answer is the engine's own and a new
model needs no rule here. The values are not there: what is checked is that every weight the graph asks for exists, not that the model is right.

    kyojin check REPO [--file GLOB] [--memory GIB] [--ctx N] [--json]"""
import argparse
import fnmatch
import json
import os
import shutil
import struct
import sys
import tempfile

from .errors import AddError

GiB = 2 ** 30
SMALL = 64 << 20                       # config, index and template files up to this size are copied whole
FIRST = 1 << 20                        # first read of a weight file: most headers fit in it
MAX_HEADER = 1 << 30
SKIP = ("tokenizer.json", "vocab.json", "added_tokens.json")


class HubFiles:
    """the files of a Hugging Face repo: sizes, and byte ranges of them"""

    def __init__(self, repo, revision=None):
        try:
            from huggingface_hub import HfFileSystem
        except ImportError:
            raise AddError("huggingface_hub is not installed: pip install huggingface_hub")
        self.fs, self.root, self.rev = HfFileSystem(), repo, revision

    def sizes(self):
        try:
            found = self.fs.find(self.root, detail=True, revision=self.rev)
        except Exception as e:                                     # noqa: BLE001  network, auth, no such repo
            raise AddError(f"cannot list {self.root!r}: {type(e).__name__}: {e}") from e
        return {p[len(self.root) + 1:].split("/", 1)[-1] if p.startswith(self.root + "@") else p[len(self.root) + 1:]: int(d["size"]) for p, d in found.items()}

    def branches(self):
        """the other branches: some repos keep one version of the model in each"""
        try:
            from huggingface_hub import HfApi
            return sorted(b.name for b in HfApi().list_repo_refs(self.root).branches if b.name != (self.rev or "main"))
        except Exception:                                          # noqa: BLE001  only a hint in a message
            return []

    def read(self, name, start, end):
        return self.fs.cat_file(f"{self.root}/{name}", start=start, end=end, revision=self.rev)


def pick(sizes, pattern=None):
    """the weight files of the one model to check: the safetensors set, else one GGUF (all its shards); several GGUFs need `pattern`"""
    from kyojin_core.weights.ggml import SHARD_RE
    match = lambda n: pattern is None or fnmatch.fnmatch(n, pattern) or fnmatch.fnmatch(os.path.basename(n), pattern)      # noqa: E731
    st = [n for n in sizes if n.endswith(".safetensors") and match(n)]
    if st:
        return st
    sets, total = {}, {}
    for n in sizes:
        if n.endswith(".gguf") and match(n) and not os.path.basename(n).startswith("mmproj"):
            m = SHARD_RE.match(n)
            k = m.group(1) if m else n
            sets.setdefault(k, []).append(n)
            total[k] = int(m.group(3)) if m else 1
    part = {k: f"{len(v)} of {total[k]} files are there" for k, v in sets.items() if len(v) < total[k]}
    if not sets:
        raise AddError("no .safetensors or .gguf file" + (f" matches {pattern!r}" if pattern else " in this repo"))
    if len(sets) > 1:
        raise AddError("several GGUF models, choose one with --file:\n" + "\n".join(f"  {k}  {sum(sizes[n] for n in v) / GiB:.1f} GiB{'  (incomplete: ' + part[k] + ')' if k in part else ''}" for k, v in sorted(sets.items())))
    if part:
        raise AddError("incomplete: " + "; ".join(f"{k}, {v}" for k, v in part.items()))
    return sorted(next(iter(sets.values())))


def header(files, name, size):
    """the bytes of a weight file that describe its tensors"""
    head = files.read(name, 0, min(FIRST, size))
    if name.endswith(".safetensors"):
        if len(head) < 8 or (n := 8 + struct.unpack("<Q", head[:8])[0]) > min(size, MAX_HEADER):
            raise AddError(f"{name}: not a safetensors file")
        return head[:n] if len(head) >= n else head + files.read(name, len(head), n)
    from kyojin_core.weights.gguf import parse_header
    if head[:4] != b"GGUF":
        raise AddError(f"{name}: not a GGUF file")
    while True:                                                    # a GGUF header does not say how long it is
        try:
            parse_header(head)
            return head
        except Exception as e:                                     # noqa: BLE001  cut in the middle of a value
            if len(head) >= min(size, MAX_HEADER):
                raise AddError(f"{name}: unreadable GGUF header ({e})") from e
            head += files.read(name, len(head), min(size, 4 * len(head)))


def skeleton(files, dest, pattern=None):
    """the repo at `dest` without its weights' data; returns the path to open and the bytes read"""
    from concurrent.futures import ThreadPoolExecutor
    sizes = files.sizes()
    try:
        weights = pick(sizes, pattern)
        if weights[0].endswith(".safetensors") and not {"config.json", "params.json"} & set(sizes):
            raise AddError("no config.json in this repo")
    except AddError as e:
        other = files.branches() if str(e).startswith("no ") else []
        raise AddError(f"{e}; its other branches, for --revision: {', '.join(other)}") from e if other else e
    small = [n for n, s in sizes.items() if n.endswith((".json", ".jinja")) and s <= SMALL and os.path.basename(n) not in SKIP]

    def fetch(n):
        p = os.path.join(dest, n)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        data = header(files, n, sizes[n]) if n in weights else files.read(n, 0, sizes[n])
        with open(p, "wb") as f:
            f.write(data)
            f.truncate(sizes[n])
        return len(data)
    with ThreadPoolExecutor(8) as ex:
        read = sum(ex.map(fetch, small + weights))
    idx = os.path.join(dest, "model.safetensors.index.json")
    if pattern is None and os.path.exists(idx):
        with open(idx) as f:
            gone = sorted(set(json.load(f).get("weight_map", {}).values()) - set(sizes))
        if gone:
            raise AddError(f"incomplete: {len(gone)} files the index names are not in the repo ({gone[0]}{' ..' if len(gone) > 1 else ''})")
    read += _config_tensors(files, dest, weights)
    return (dest if weights[0].endswith(".safetensors") else os.path.join(dest, weights[0])), read


def _config_tensors(files, dest, weights):
    """the few small tensors a family's config is made from (weights/hf_config.py "tensors"): their real values"""
    from kyojin_core.weights import hf_config as HC
    from kyojin_core.weights.safetensors import read_header
    try:
        with open(os.path.join(dest, "config.json")) as f:
            tab = HC.needs_map(json.load(f))
    except (OSError, ValueError):
        return 0
    want, read = set((tab.spec["builder_config"].get("tensors") or {}).values()) if tab is not None else set(), 0
    for n in weights if want else ():
        with open(os.path.join(dest, n), "r+b") as f:
            base, hdr = read_header(f)
            for t in want & set(hdr):
                a, b = (base + x for x in hdr[t]["data_offsets"])
                if b - a > SMALL:
                    raise AddError(f"{t}: {(b - a) / 2 ** 20:.0f} MiB, too large for a config table")
                f.seek(a)
                f.write(files.read(n, a, b))
                read += b - a
    return read


def missing_weights(graph, ws):
    """the weights the graph needs that the pack does not store under any layout the loaders bind"""
    from kyojin_core.weights.pack_descriptor import stored_in_parts
    return sorted(n for n in graph.weight_names() if n not in ws and not stored_in_parts(ws, n))


def missing_blocks(graph, kind):
    """the graph's blocks the backend class `kind` does not implement; None when that class cannot be loaded on this host"""
    from kyojin_core.backend import Backend
    from kyojin_core.backends import registry
    try:
        C = registry.backend_class(kind, None)
    except Exception:                                              # noqa: BLE001  no such library here
        return None
    return sorted(b for b in graph.required_blocks() if getattr(C, b, None) in (None, getattr(Backend, b, None)))


def check(path, ctx=32768, memory=None, backends=("cuda", "rocm", "mlx")):
    """{"ok", "problems", "model_type", bytes ..} of a pack, whole or skeleton. memory: bytes for weights and conversations -> how many users fit"""
    from kyojin_core.engine import ctx_plan as CP
    from kyojin_core.graph import builders
    from kyojin_core.weights import residency
    from . import source, wire
    r = {"ok": False, "problems": [], "notes": []}
    try:
        config = source.read_config(path, source.detect_format(path))
        r["model_type"], r["format"] = config["model_type"], config["format"]
        ws = wire.open_ws(path, config)
        cfg = wire.graph_config(config)
        graph = builders.build(cfg, wire.graph_names(ws, config))
    except Exception as e:                                         # noqa: BLE001  the loader's own refusal is the answer
        r["problems"].append(str(e).split(" (known: ")[0][:600] or type(e).__name__)
        return r
    r["layers"], r["formats"] = sum(1 for n in graph.nodes if n.block.startswith("attn")), {str(k): v if isinstance(v, int) else 1 for k, v in ws.formats().items()}
    if (miss := missing_weights(graph, ws)):
        r["problems"].append(f"{len(miss)} weights the graph needs are not in the pack: {', '.join(miss[:4])}{' ..' if len(miss) > 4 else ''}")
    r["backends"] = {}
    for kind in backends:
        gone = missing_blocks(graph, kind)
        r["backends"][kind] = "not checked on this host" if gone is None else "missing " + ", ".join(gone) if gone else "ok"
    if r["backends"] and all(v.startswith("missing") for v in r["backends"].values()):
        r["problems"].append("no backend implements every block of this model")
    tables = ws.ssd_tables()
    r["weight_bytes"] = residency.device_bytes(ws, ws.names(), tables)
    r["disk_table_bytes"] = sum(int(ws.get(n).nbytes) for n in tables)
    r["declared_ctx"] = CP.declared_max_ctx(cfg) or CP.declared_max_ctx(config["raw"])
    r["ctx"] = min(int(ctx), r["declared_ctx"] or int(ctx))
    cost = CP.state_cost(graph.states, cfg, window_ctx=r["ctx"], pooled_static="mlx" not in backends)
    grown = [CP.lane_state_bytes(graph.states[s], cfg, r["ctx"]) for s in cost.growing]        # compressed / pooled caches: bounded by their geometry
    r["user_bytes"] = int(cost.per_token * r["ctx"] + cost.fixed + sum(grown)) if None not in grown else None
    if r["user_bytes"] is None:
        r["notes"].append(f"{grown.count(None)} caches of this model have no size rule: the memory per user is known only once it runs")
    if memory is not None:
        room = int(memory) - r["weight_bytes"]
        r["users"] = 0 if room < 0 else room // r["user_bytes"] if r["user_bytes"] else None
        if room < 0:
            r["notes"].append(f"the weights alone need {r['weight_bytes'] / GiB:.1f} GiB, {-room / GiB:.1f} GiB more than the memory given")
    r["ok"] = not r["problems"]
    return r


def check_repo(repo, pattern=None, revision=None, files=None, **kw):
    """check() of a Hugging Face repo from its headers, or of a local pack as it is"""
    if files is None and os.path.exists(repo):
        return dict(check(repo, **kw), repo=repo, read_bytes=0)
    tmp = tempfile.mkdtemp(prefix="kyojin-check-")
    try:
        path, read = skeleton(files or HubFiles(repo, revision), tmp, pattern)
        return dict(check(path, **kw), repo=repo, read_bytes=read)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def text(r):
    g = lambda b: f"{b / GiB:.1f} GiB"                             # noqa: E731
    L = [f"{r['repo']}: {'the engine can load it' if r['ok'] else 'the engine cannot load it'} ({r.get('model_type', '?')}, {r.get('format', '?')})"]
    L += [f"  problem: {p}" for p in r["problems"]]
    if "weight_bytes" in r:
        L.append(f"  weights in memory: {g(r['weight_bytes'])}" + (f", read from the disk: {g(r['disk_table_bytes'])}" if r["disk_table_bytes"] else ""))
        L.append(f"  one user at {r['ctx']} tokens: " + ("unknown" if r["user_bytes"] is None else f"{r['user_bytes'] / 2 ** 20:.0f} MiB") + (f" (the model goes up to {r['declared_ctx']})" if r["declared_ctx"] else ""))
        if r.get("users") is not None:
            L.append(f"  users that fit: {r['users']} (weights and conversations only, working memory not counted)")
        L.append("  blocks: " + ", ".join(f"{k} {v}" for k, v in r["backends"].items()))
    L += [f"  note: {n}" for n in r["notes"]]
    L.append(f"  read {r['read_bytes'] / 2 ** 20:.1f} MiB; the output itself is not verified")
    return "\n".join(L)


def add_parser(sub):
    _arguments(sub.add_parser("check", help="can this model be served here, and with how much memory? reads the file headers only"))


def _arguments(ap):
    ap.add_argument("repo", help="Hugging Face repo id or local pack")
    ap.add_argument("--file", help="the weight files to check (glob), for a repo with several models")
    ap.add_argument("--revision")
    ap.add_argument("--ctx", type=int, default=32768, help="tokens per user")
    ap.add_argument("--memory", type=float, help="GiB for weights and conversations: how many users fit")
    ap.add_argument("--json", action="store_true")
    return ap


def main(argv=None, files=None):
    return check_main(_arguments(argparse.ArgumentParser(prog="kyojin check")).parse_args(argv), files)


def check_main(a, files=None):
    try:
        r = check_repo(a.repo, a.file, a.revision, files=files, ctx=a.ctx, memory=None if a.memory is None else int(a.memory * GiB))
    except AddError as e:
        print(f"kyojin check: {e}", file=sys.stderr)
        return 2
    print(json.dumps(r, indent=1) if a.json else text(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
