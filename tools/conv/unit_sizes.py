"""Units of the conversion planner: (layer x tensor class), their byte sizes, and the class patterns shared by the sweep driver and the planner.

A UNIT is "L<k>.<cls>" (cls = exp / attn / shared / dense) or "head". Strategy keys of conv_generic.py: exp -> L<k>.exp, attn -> L<k>.attn,
shared and dense -> L<k>.mlp (the converter's family "mlp"); the head has no strategy key (--head-bits).
Bytes of a unit at b bits = const + per_bit * b, with per_bit = params / 8 and const = (rows + cols) * 2 per tensor (su / sv vectors, fp16).
"""
import json, os, re, struct, glob

# (class, regex on the tensor name). First match wins. Override with --class-patterns json {cls: regex} (a list is kept in order).
CLASS_PATTERNS = [
    ("exp", r"\.experts\.(\d+\.|gate_up|down|w\d)"),
    ("shared", r"shared_expert|latent_proj|\.shared\."),
    ("attn", r"self_attn|\.attn\.|attention"),
    ("dense", r"\.mlp\.|\.feed_forward\.|\.ffn\."),
    ("head", r"lm_head|embed_tokens|output\.weight"),
]
STRATEGY_FAMILY = {"exp": "exp", "attn": "attn", "shared": "mlp", "dense": "mlp"}
SKIP = re.compile(r"scale|norm|bias|hyper|router|\.gate\.|e_score|alpha|sink|\.ape|vha_|offset|indexer")


def classify(name, patterns=None):
    """(layer or None, class or None) of a tensor name; None class = not a quantised linear (norms, scales, routers...)."""
    if SKIP.search(name) and not re.search(r"latent_proj\.weight$", name):
        return None, None
    m = re.search(r"layers\.(\d+)\.", name)
    layer = int(m.group(1)) if m else None
    for cls, rx in (patterns or CLASS_PATTERNS):
        if re.search(rx, name):
            if cls == "head": return None, "head"
            return (layer, cls) if layer is not None else (None, None)
    return None, None


def read_shapes(path):
    """{tensor: shape} from a shapes.json ({name: [dtype, shape]}), a safetensors index dir, or a dir/file of safetensors (header only)."""
    out = {}
    if os.path.isfile(path) and path.endswith(".json"):
        for k, v in json.load(open(path)).items():
            out[k] = list(v[1]) if isinstance(v, list) and len(v) == 2 and isinstance(v[1], list) else list(v)
        return out
    files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "*.safetensors"), recursive=True))
    for f in files:
        with open(f, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            for k, v in json.loads(h.read(n)).items():
                if k != "__metadata__": out[k] = list(v["shape"])
    return out


def build_units(shapes, patterns=None, bytes_per_bit_override=None):
    """{unit: {layer, cls, params, ntensors, per_bit, const}} from a {name: shape} map (2-D weights only)."""
    units = {}
    for name, shp in shapes.items():
        if len(shp) < 2 or not name.endswith("weight") and "latent_proj" not in name and ".experts." not in name: continue
        layer, cls = classify(name, patterns)
        if cls is None: continue
        uid = "head" if cls == "head" else f"L{layer}.{cls}"
        u = units.setdefault(uid, {"layer": layer, "cls": cls, "params": 0, "ntensors": 0, "per_bit": 0.0, "const": 0.0})
        p = 1
        for d in shp: p *= int(d)
        u["params"] += p; u["ntensors"] += 1; u["per_bit"] += p / 8.0; u["const"] += (shp[-2] + shp[-1]) * 2.0
    for uid, v in (bytes_per_bit_override or {}).items():
        if uid in units: units[uid]["per_bit"] = v
    return units


def unit_bytes(u, bits):
    return float(u.get("const", 0.0)) + float(u.get("per_bit", 0.0)) * float(bits)


def strategy_key(uid):
    if uid == "head": return None
    L, cls = uid[1:].split(".", 1)
    return f"L{L}.{STRATEGY_FAMILY[cls]}"


def keep_regex(cls, patterns=None):
    """SWAP_KEEP regex of eval_stream.py for a class (the tensors of that class only; the rest of the swapped layer stays reference)."""
    return dict(patterns or CLASS_PATTERNS)[cls]
