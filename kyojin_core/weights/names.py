"""Name mapping = data. A table is tables/<family>.json:
  {"family": str, "model_types": [..], "gguf_arch": [..], "gguf": [[native, canonical], ..], "hf": [[native, canonical], ..], "derive": [..],
   "concat": [[canonical, [native part, ..]], ..]}   (optional: a tensor the graph reads fused that a file stores in parts, rows concatenated in order;
                                                        used only when the file has every part and no tensor under the canonical name)
"model_types" (optional): the HF / mlx-lm model_type spellings this table serves when they differ from the file name (glm5_next -> glm); a table that
declares them is found through them only, never by a model_type prefix guess (glm4moe is GLM-4 MoE, not the GLM-5 table).
Patterns are literal except {L} (layer) and {E} (expert), digits; a canonical name may shift an index: {L+1}. First match wins. A new model adds a table.
A rule may carry a condition on the file's other tensors: [native, canonical, {"if": native}] / {"unless": native} (same {L} / {E}): one
native name with two meanings by layer kind (o_proj after a grouped o_a, or alone). "hf_vocab": true: an "hf" name no rule of the table matches is looked up
in the shared Hugging Face vocabulary (weights/hf_vocab.py), minus the names in "hf_vocab_skip". "derive": tensors read in another layout than stored (weights/derive.py).
"row_shards": [[canonical, native with one {L}], ..]: a row table a checkpoint splits by layer, its parts laid end to end in layer order (read by row).
"block_rules": {"prefixes": [..], "rules": [[native, canonical], ..]}: HF names indexed by block (mixer + ffn) for a graph indexed by sublayer of
config "hybrid_layer_pattern"; {L} = the block, {M} = its mixer sublayer, {F} = where its ffn lives (a dense ffn its own sublayer, else the mixer's).
"builder_config": how a config.json of the family becomes the config its graph builder reads (weights/hf_config.py)."""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Optional

from . import hf_vocab

TABLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")


def rx(pat: str) -> "re.Pattern":
    out = re.escape(pat).replace(r"\{L\}", r"(?P<L>\d+)").replace(r"\{E\}", r"(?P<E>\d+)")
    return re.compile("^" + out + "$")


class NameTable:
    def __init__(self, spec: dict):
        self.family = spec["family"]
        self.spec = spec
        self.gguf_arch = list(spec.get("gguf_arch", []))
        self.model_types = list(spec.get("model_types", []))
        self._ssd = [rx(x) for x in spec.get("ssd_rows", [])]      # canonical names of SSD-resident row tables (a model only marks its tensors)
        self.rules = {k: [(rx(r[0]), r[1], r[2] if len(r) > 2 else None) for r in spec.get(k, [])] for k in ("gguf", "hf")}
        self.hf_vocab = bool(spec.get("hf_vocab", False))
        self.hf_vocab_skip = frozenset(spec.get("hf_vocab_skip", []))
        self.derive = list(spec.get("derive", []))
        self.concat = [(canon, list(parts), rx(parts[0])) for canon, parts in spec.get("concat", [])]
        self.row_shards = [(canon, rx(native)) for canon, native in spec.get("row_shards", [])]
        br = spec.get("block_rules") or {}
        self.block_prefixes = tuple(br.get("prefixes", ()))
        self.block_rules = [(rx(a), b) for a, b in br.get("rules", [])]
        self.layout = dict(spec.get("layout", {}))       # stored-layout flags the binders read (experts_gate_up, act_fp8_fake_quant)

    def is_ssd(self, canon: str) -> bool:
        return any(rx.match(canon) for rx in self._ssd)

    def map_block(self, native: str, blocks) -> Optional[str]:
        """blocks: [(mixer kind, mixer sublayer, ffn kind, ffn sublayer)] per HF block; None when no block rule names `native`"""
        for pre in self.block_prefixes:
            if not native.startswith(pre):
                continue
            tail = native[len(pre):]
            for pat, canon in self.block_rules:
                m = pat.match(tail)
                if m and int(m.group("L")) < len(blocks):
                    _, mix, fk, ffn = blocks[int(m.group("L"))]
                    return canon.format(**m.groupdict(), M=mix, F=ffn if fk == "-" else mix)
        return None

    def map(self, kind: str, native: str, present=None) -> Optional[str]:
        """present: the file's native names (a set / dict), needed by conditional rules; a conditional rule never matches without it"""
        for rx, canon, cond in self.rules[kind]:
            m = rx.match(native)
            if m:
                gd = m.groupdict()
                if cond is not None:
                    if present is None:
                        continue
                    if "if" in cond and cond["if"].format(**gd) not in present:
                        continue
                    if "unless" in cond and cond["unless"].format(**gd) in present:
                        continue
                canon = re.sub(r"\{([LE])([+-]\d+)\}", lambda x: str(int(gd[x.group(1)]) + int(x.group(2))), canon)   # {L+1}: index shift (HF numbers the 23 depth queries 0..22, the GGUF blocks 1..23)
                return canon.format(**gd)
        return hf_vocab.lookup(native, self.hf_vocab_skip) if kind == "hf" and self.hf_vocab else None


_CACHE: Dict[str, NameTable] = {}


def load_table(family: str, table_dir: Optional[str] = None) -> NameTable:
    d = table_dir or TABLE_DIR
    key = d + "|" + family
    if key not in _CACHE:
        with open(os.path.join(d, family + ".json")) as f:
            _CACHE[key] = NameTable(json.load(f))
    return _CACHE[key]


def family_for_model_type(model_type: str, table_dir: Optional[str] = None) -> Optional[str]:
    """the table that declares `model_type` in its "model_types", None when none does"""
    d = table_dir or TABLE_DIR
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json") and model_type in load_table(fn[:-5], d).model_types:
            return fn[:-5]
    return None


def family_for_gguf_arch(arch: str, table_dir: Optional[str] = None) -> Optional[str]:
    d = table_dir or TABLE_DIR
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json") and arch in load_table(fn[:-5], d).gguf_arch:
            return fn[:-5]
    return None


def family_for(model_type: str, table_dir: Optional[str] = None) -> Optional[str]:
    """the weight table serving a config's model_type or a GGUF architecture: its own name, a name a table declares (model_types / gguf_arch), the same
    without hyphens, dots, underscores or the `_text` suffix of a multimodal config, last a prefix guess among the tables that declare no model_types"""
    d = table_dir or TABLE_DIR
    fams = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))
    bare = {f.replace("_", ""): f for f in reversed(fams)}
    norm = str(model_type).replace("-", "_").replace(".", "_")
    for n in dict.fromkeys((str(model_type), norm, norm.removesuffix("_text"))):
        flat = n.replace("_", "")
        fam = (n if n in fams else bare.get(flat)) or family_for_model_type(n, d) or family_for_gguf_arch(n, d) or family_for_gguf_arch(flat, d)
        if fam:
            return fam
    for f in fams:                                                      # a table that declares its model_types is not guessed by prefix
        if norm and (norm.startswith(f) or f.startswith(norm)) and not load_table(f, d).model_types:
            return f
    return None
