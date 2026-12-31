"""config.json -> the config keys a graph builder written on llama.cpp names reads. The rules are data, in the family's weight table:
  "builder_config": {"map": {builder key: rule}, "skip": [shared keys the family must not inherit], "require": {config key: accepted value},
                     "tensors": {config key: native tensor}}
The keys most checkpoints spell the same way come from vocab/hf_config.json; the family's own rules win. A shared key whose source is absent is left out,
a missing source of a family rule is an error, and so is a `require` key with another value: that is another architecture, never a guess.
Rules (a string or {"key": ..} reads the flattened config; dots go down into dicts):
  {"value": v}                                 a constant the checkpoint does not carry
  {"key": k, "map": {str(value): v}}           a value, or each item of a list, looked up (v may itself be a rule)
  {"key": k, "add": n}                         an offset on a number, or on each item of a list
  {"key": k, "div": k2}                        an exact division by another key
  {"ngram": "primes" | "offsets" | "multipliers" | "token_map"}   hashed n-gram tables (ngram_tables)
`tensors`: small tensors of the pack the config needs (a token map); read_tensors adds them to the flat config under their config key.
apply() is called by graph/builders for every backend; Names lets the builder ask for `blk.N.*` in a pack that has canonical names."""
from __future__ import annotations

import functools
import json
import os

from .ids.traits import plain_rope

VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab", "hf_config.json")
_NONE = object()


class ConfigMapError(ValueError):
    pass


@functools.lru_cache(maxsize=None)
def shared() -> dict:
    with open(VOCAB) as f:
        return json.load(f)


def table_for(model_type: str):
    """the weight table of `model_type` when it describes a builder config, else None"""
    from .names import family_for, load_table
    fam = family_for(str(model_type or ""))
    tab = load_table(fam) if fam else None
    return tab if tab is not None and tab.spec.get("builder_config") else None


def needs_map(cfg: dict):
    """the table to map `cfg` with, None when it already holds the builder's keys (GGUF metadata) or its family has no rules"""
    return None if "block_count" in cfg or "num_hidden_layers" not in flat(cfg) else table_for(cfg.get("model_type"))


def flat(cfg: dict) -> dict:
    t = cfg.get("text_config")
    return {**t, **{k: v for k, v in cfg.items() if k != "text_config"}} if isinstance(t, dict) else cfg


def _read(c: dict, path: str):
    if path in c:
        return c[path]
    v = c
    for p in path.split("."):
        if not isinstance(v, dict) or p not in v:
            return _NONE
        v = v[p]
    return v


def _rule(c: dict, rule, dst: str):
    """the value of one rule, _NONE when its source is absent"""
    if isinstance(rule, str):
        return _read(c, rule)
    if "value" in rule:
        return rule["value"]
    if "ngram" in rule:
        return ngram_tables(c)[rule["ngram"]]
    if "sum" in rule:
        got = [_read(c, k) for k in rule["sum"]]
        return _NONE if any(x is _NONE or x is None for x in got) else sum(got)
    v = _read(c, rule["key"])
    if v is _NONE or v is None:
        if "default" not in rule:
            return v
        v = rule["default"]                                            # what the model's own config class assumes
    if "map" in rule:
        def one(x):
            if str(x) not in rule["map"]:
                raise ConfigMapError(f"{rule['key']}: {x!r} is not a value the {dst!r} rule knows ({sorted(rule['map'])})")
            y = rule["map"][str(x)]
            y = _rule(c, y, dst) if isinstance(y, (str, dict)) else y
            if y is _NONE:
                raise ConfigMapError(f"{dst}: config.json lacks the key {rule['map'][str(x)]!r} needs")
            return y
        v = [one(x) for x in v] if isinstance(v, list) else one(v)
    if "add" in rule:
        v = [x + rule["add"] for x in v] if isinstance(v, list) else v + rule["add"]
    if "div" in rule:
        d = _read(c, rule["div"])
        if d is _NONE or not d or v % d:
            raise ConfigMapError(f"{dst}: {rule['key']} = {v!r} is not a multiple of {rule['div']}")
        v //= d
    return v


def ngram_tables(c: dict) -> dict:
    """The hashed n-gram tables of a config that lists its bucket sizes per layer: primes and row offsets of the layers' tables laid end to end, the hash
    multipliers (seeded by layer id, bounded by the number of token classes) and the token map (tokens past the checkpoint's table map to themselves)."""
    import itertools

    import numpy as np
    from ..ext.mlx.engram_rows import EngramSpec
    lut = c.get("engram_token_map")
    if lut is None:
        raise ConfigMapError("the n-gram token map is a tensor of the pack and was not read (weights/hf_config.read_tensors)")
    lut = [int(x) for x in np.asarray(lut).reshape(-1)]
    ids, n, heads = list(c["engram_layer_ids"]), int(c["engram_max_ngram_size"]), int(c["engram_n_head_per_ngram"])
    if int(c.get("engram_seed", 0)) != 0:
        raise ConfigMapError(f"engram_seed: {c['engram_seed']!r}, only 0 is supported")
    sizes = [[int(p) for g in c["engram_layer_head_vocab_sizes"][str(i)] for p in g] for i in ids]
    if any(len(s) != (n - 1) * heads for s in sizes):
        raise ConfigMapError(f"engram_layer_head_vocab_sizes: {[len(s) for s in sizes]} sizes per layer, expected {(n - 1) * heads}")
    primes = [p for s in sizes for p in s]
    spec = EngramSpec(tuple(ids), (), n, 0, heads, 0, 0, max(lut) + 1)
    return {"primes": primes, "offsets": [0, *itertools.accumulate(primes[:-1])], "multipliers": [int(x) for x in spec.multipliers().reshape(-1)],
            "token_map": lut + list(range(len(lut), int(c["vocab_size"])))}


def apply(cfg: dict, tab) -> dict:
    """the builder's config: mapped keys only, plus model_type"""
    c, spec = flat(cfg), tab.spec["builder_config"]
    for k, want in spec.get("require", {}).items():
        got = _read(c, k)
        want = _rule(c, want, k) if isinstance(want, dict) else want
        if got is _NONE or got != want:
            raise ConfigMapError(f"{k}: {'absent' if got is _NONE else repr(got)}, this builder supports only {want!r}")
    for k, want in shared()["only"].items():
        if (got := _read(c, k)) is not _NONE and got is not None and got != want:
            raise ConfigMapError(f"{k}: {got!r}, this builder supports only {want!r}")
    plain_rope(c)
    out, own = {"model_type": cfg["model_type"]}, spec.get("map", {})
    for dst, rule in shared()["map"].items():
        if dst not in own and dst not in spec.get("skip", ()):
            v = _rule(c, rule, dst)
            if v is not _NONE and v is not None:
                out[dst] = v
    ngram = None
    for dst, rule in own.items():
        if isinstance(rule, dict) and "ngram" in rule:                       # one computation for the four tables
            ngram = ngram or ngram_tables(c)
            out[dst] = ngram[rule["ngram"]]
            continue
        v = _rule(c, rule, dst)
        if v is _NONE or v is None:
            raise ConfigMapError(f"{dst}: config.json has no {rule if isinstance(rule, str) else rule.get('key') or rule['sum']!r}")
        out[dst] = v
    return out


def read_tensors(cfg: dict, pack: str) -> dict:
    """cfg with the pack tensors its builder config needs (cfg itself when none is needed or it is already there)"""
    tab = needs_map(cfg)
    want = {k: n for k, n in (tab.spec["builder_config"].get("tensors", {}) if tab is not None else {}).items() if k not in cfg}
    if not want or not pack or not os.path.exists(pack):
        return cfg
    from . import safetensors as S
    return {**cfg, **S.read_small(pack, want)}


class Names:
    """the tensor names of a pack, asked with the builder's file names or with canonical ones; per-expert tensors count as their stack"""

    def __init__(self, names, tab):
        self.names, self.tab = names if isinstance(names, (set, frozenset, dict)) else set(names), tab

    def __contains__(self, n) -> bool:
        c = self.tab.map("gguf", n) or n
        return c in self.names or (".moe.experts." in c and c.replace(".moe.experts.", ".moe.experts.0.") in self.names)

    def __iter__(self):
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)


def canonical_weights(graph, tab):
    """the graph with every weight named as the pack's source serves it (canonical), not as llama.cpp files spell it"""
    for n in graph.nodes:
        for role, name in n.weights.items():
            canon = tab.map("gguf", name)
            if canon is None:
                raise ConfigMapError(f"{n.id}: the {tab.family} table has no rule for {name!r}")
            n.weights[role] = canon
    return graph
