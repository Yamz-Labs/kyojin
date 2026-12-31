"""Step 1-2: get the files, detect the format, read the model config."""
import json
import os
import re
import struct

from .errors import AddError

_ALLOW = ["*.json", "*.safetensors", "*.gguf", "*.model", "*.txt", "*.jinja", "tokenizer*"]


def download(repo, dest=None, revision=None, allow=None, fetch=None):
    """Local dir/file (used as is) or HF repo id. `fetch(repo, dest, revision, allow)` is injectable for tests."""
    if os.path.exists(repo):
        return os.path.abspath(repo)
    if fetch is None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise AddError("huggingface_hub is not installed: pip install huggingface_hub, or pass a local directory")

        def fetch(r, d, rev, al):
            return snapshot_download(r, local_dir=d, revision=rev, allow_patterns=al)
    try:
        return fetch(repo, dest, revision, allow or _ALLOW)
    except Exception as e:  # network, auth, 404
        raise AddError("download of %r failed: %s" % (repo, e))


def detect_format(path):
    if os.path.isfile(path):
        if path.endswith(".safetensors"):
            return "safetensors"
        if path.endswith(".gguf"):
            return "gguf"
        raise AddError("unsupported model file %s" % path)
    names = os.listdir(path)
    from kyojin_core.weights.safetensors import VISION_SIDECAR
    if any(n.endswith(".safetensors") and n != VISION_SIDECAR for n in names):
        return "safetensors"
    if any(n.endswith(".gguf") for n in names):
        return "gguf"
    raise AddError("no .safetensors or .gguf file in %s" % path)


def _safetensors_files(d):
    """the shards of a safetensors directory that hold weights of the pack: with an index, the indexed files plus the unindexed ones that add a
    tensor the index does not list (sidecars: vision, MTP, engram shards); a stale copy of indexed tensors is not one"""
    from kyojin_core.weights import safetensors as S
    top = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".safetensors"))
    try:
        with open(os.path.join(d, "model.safetensors.index.json"), encoding="utf-8") as fh:
            wm = json.load(fh).get("weight_map") or {}
    except (OSError, ValueError):
        return top
    if not wm:
        return top
    out = [p for p in (os.path.normpath(os.path.join(d, rel)) for rel in sorted(set(wm.values()))) if os.path.isfile(p)]
    have = {os.path.realpath(p) for p in out}
    for p in top:
        if os.path.realpath(p) in have:
            continue
        try:
            with open(p, "rb") as fh:
                names = S.read_header(fh)[1]
        except Exception:                                              # noqa: BLE001  (unreadable: still downloading, counted)
            names = None
        if names is None or os.path.basename(p) == S.VISION_SIDECAR or any(n != "__metadata__" and n not in wm for n in names):
            out.append(p)
    return out


def _gguf_files(first):
    """a .gguf and the other shards of its split set"""
    d, name = os.path.split(first)
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", name)
    if not m:
        return [first]
    shard = re.compile(re.escape(m.group(1)) + r"-\d{5}-of-" + m.group(2) + r"\.gguf$")
    return sorted(os.path.join(d, f) for f in os.listdir(d or ".") if shard.match(f))


def weight_files(path):
    """the weight files of the source open_weights(path) selects, with its sidecars (vision, MTP / draft head). Never every weight-like file of
    the directory: a stray file or link of another format is not part of the pack. A .safetensors file: itself."""
    from kyojin_core.ext.mlx import foreign_gguf as GF
    from kyojin_core.vision.mmproj import find_mmproj
    from kyojin_core.weights.safetensors import VISION_SIDECAR
    from kyojin_core.weights.source import mtp_side_dir
    p = str(path)
    if os.path.isfile(p) and not p.endswith(".gguf"):
        return [p]
    if os.path.isdir(p) and any(f.endswith(".safetensors") and f != VISION_SIDECAR for f in os.listdir(p)):
        files = _safetensors_files(p)
    else:
        try:
            first = p if os.path.isfile(p) else GF.find_gguf(p)
        except Exception:                                              # noqa: BLE001  (several unrelated files: the open refuses them)
            first = ""
        files = _gguf_files(first) if first else []
        if first:                                                      # the vision tower next to a GGUF model
            d = os.path.dirname(first)
            files += [f for f in (find_mmproj(d), os.path.join(d, VISION_SIDECAR)) if f and os.path.isfile(f)]
    side = mtp_side_dir(p) if files else None
    if side and os.path.isdir(side):
        files += sorted(os.path.join(side, f) for f in os.listdir(side) if f.endswith(".safetensors"))
    elif side and os.path.isfile(side):
        files += _gguf_files(side) if side.endswith(".gguf") else [side]
    return list(dict.fromkeys(files))


def weight_bytes(path):
    """bytes of weight_files(path)"""
    try:
        return sum(os.path.getsize(f) for f in weight_files(path))
    except OSError:
        return 0


def gguf_of(pack):
    """the GGUF a pack is served from (the file, the single .gguf of a directory, the first shard of a split set), None for any other pack"""
    from kyojin_core.ext.mlx import foreign_gguf as GF
    p = str(pack)
    if os.path.isfile(p):
        return p if p.endswith(".gguf") else None
    if not os.path.isdir(p) or not any(f.endswith(".gguf") and not f.startswith("mmproj") for f in os.listdir(p)):
        return None
    return GF.find_gguf(p)


def _gguf_kv(fp):
    """GGUF metadata through the core reader (arrays up to 2^26 elements: Hy4's engram.token_map has 120832 entries and the engram block indexes it); the minimal reader below is the fallback."""
    try:
        import mmap
        from kyojin_core.weights import gguf as _g
        with open(fp, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            return dict(_g.parse_header(mm)[1])
    except Exception:
        return _gguf_kv_min(fp)


def _gguf_kv_min(fp):
    """Minimal GGUF v2/v3 metadata reader (scalars + strings; arrays over 4096 elements become the string '<array N>')."""
    sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rd(f, c):
        return struct.unpack("<" + c, f.read(struct.calcsize(c)))[0]

    def val(f, t):
        if t in sizes:
            return rd(f, sizes[t])
        if t == 8:
            return f.read(rd(f, "Q")).decode("utf-8", "replace")
        if t == 9:
            et, n = rd(f, "I"), rd(f, "Q")
            arr = [val(f, et) for _ in range(n)]
            return arr if n <= 4096 else "<array %d>" % n
        raise AddError("unsupported GGUF value type %d" % t)

    with open(fp, "rb") as f:
        if f.read(4) != b"GGUF":
            raise AddError("%s is not a GGUF file" % fp)
        ver = rd(f, "I")
        if ver < 2:
            raise AddError("GGUF version %d unsupported" % ver)
        rd(f, "Q")
        n = rd(f, "Q")
        kv = {}
        for _ in range(n):
            k = f.read(rd(f, "Q")).decode()
            kv[k] = val(f, rd(f, "I"))
        return kv


def read_config(path, fmt):
    """Normalised dict: model_type + raw config. For GGUF the metadata is mapped under `gguf`."""
    if fmt == "safetensors":
        base = os.path.dirname(path) if os.path.isfile(path) else path
        p = os.path.join(base, "config.json")
        from kyojin_core.weights import params_json as MN
        if MN.is_params_json_pack(base) or (os.path.isdir(base) and MN.has_params_pack(base)):     # consolidated*.safetensors + params.json, or a repack that keeps params.json beside config.json
            try:
                cfg = MN.read_params(base)
            except ValueError as e:
                raise AddError(str(e)) from e
            return {"model_type": cfg["model_type"], "format": fmt, "raw": cfg, "path": path}
        if not os.path.exists(p):
            raise AddError("config.json missing in %s" % base)
        cfg = json.load(open(p))
        mt = cfg.get("model_type")
        if not mt:
            raise AddError("config.json has no model_type")
        return {"model_type": mt, "format": fmt, "raw": cfg, "path": path}
    kv = _gguf_kv(gguf_of(path))
    arch = kv.get("general.architecture")
    if not arch:
        raise AddError("GGUF has no general.architecture")
    return {"model_type": arch, "format": fmt, "raw": kv, "path": path}
