"""Strict config mapping, driven by data: the schema is the "config" section of the family's weight table (weights/tables/<family>.json).
No model name here. Every key of config.json is in exactly one table of the schema:
  mapped   key -> attribute name of the returned dict (the value is validated by `checks` where a range matters)
  assert   key -> the only accepted value (a different value means a different architecture: hard error)
  noop     key -> reason it has no effect on inference through the core
  blocked  key -> {"why", "only"}: unresolved; only `only` is accepted and the key is reported in `attrs["blocked"]`
Any key in none of the tables is a hard error (`ConfigError`), as is a missing required key. Other schema entries:
  checks       key -> {"eq": v} | {"min": v} | {"pow2": true} (a range the builder relies on; RANGE_CHECKS = False skips them, for toy dims)
  layer_kinds  {"key", "length", "kinds": {str(value): kind}, "all_present"}: per-layer list -> attrs["layer_kind"]
  quant        {"default": {k: v}, "default_doc", "alt": {quant_method: {"codebook": [..], "codebook_default"}}}
  const        attributes the checkpoint does not carry (copied into attrs; also read by the builder through consts())"""
from __future__ import annotations

RANGE_CHECKS = True                                     # tests with toy dims set False (the builder itself never needs the pinned sizes)


class ConfigError(ValueError):
    pass


def schema(model_type: str) -> dict:
    """the "config" section of the weight table serving `model_type` ({} when the table has none)"""
    from kyojin_core.weights.names import family_for, load_table
    fam = family_for(model_type)
    return dict(load_table(fam).spec.get("config") or {}) if fam else {}


def consts(cfg: dict) -> dict:
    """the schema's `const` attributes for this config's model_type"""
    return dict(schema(str(cfg.get("model_type", ""))).get("const") or {})


def _check(rule: dict, v) -> bool:
    if "eq" in rule and v != rule["eq"]:
        return False
    if "min" in rule and not v >= rule["min"]:
        return False
    if rule.get("pow2") and not (v > 0 and v & (v - 1) == 0):
        return False
    return True


def map_config(cfg: dict, sch: "dict | None" = None) -> dict:
    """config.json dict -> attrs dict (const attributes included). Raises ConfigError on anything unknown. sch: the schema (default: the table's)."""
    sch = schema(str(cfg.get("model_type", ""))) if sch is None else sch
    if not sch:
        raise ConfigError(f"no strict config schema for model_type {cfg.get('model_type')!r} (weights/tables/<family>.json \"config\")")
    mapped, asserted, noop, blocked_t = sch.get("mapped", {}), sch.get("assert", {}), sch.get("noop", {}), sch.get("blocked", {})
    known = set(mapped) | set(asserted) | set(noop) | set(blocked_t)
    extra = sorted(set(cfg) - known)
    if extra:
        raise ConfigError(f"unmapped config keys (add to MAPPED / ASSERT / NOOP with a reason, or fix the checkpoint): {extra}")
    need = (set(mapped) | set(asserted)) - {"quantization_config"}
    missing = sorted(need - set(cfg))
    if missing:
        raise ConfigError(f"missing config keys: {missing}")
    for k, want in asserted.items():
        if cfg[k] != want or type(cfg[k]) is not type(want):
            raise ConfigError(f"{k}: {cfg[k]!r}, this builder supports only {want!r}")
    attrs = {a: cfg[k] for k, a in mapped.items() if k in cfg}
    if RANGE_CHECKS:
        for k, rule in sch.get("checks", {}).items():
            if k in mapped and not _check(rule, cfg[k]):
                raise ConfigError(f"{k}: unsupported value {cfg[k]!r}")
    blocked = []
    for k, b in blocked_t.items():
        if k in cfg:
            if cfg[k] != b["only"]:
                raise ConfigError(f"{k}: {cfg[k]!r}; only {b['only']!r} is accepted ({b['why']})")
            blocked.append(k)
    lk = sch.get("layer_kinds")
    if lk:
        vals, n, kinds = cfg[lk["key"]], cfg[lk["length"]], lk["kinds"]
        ok = len(vals) == n and ({str(v) for v in vals} == set(kinds) if lk.get("all_present") else {str(v) for v in vals} <= set(kinds))
        if not ok:
            want = "{" + ", ".join(sorted(kinds, key=lambda s: -int(s))) + "}"
            raise ConfigError(f"{lk['key']}: need {n} entries in {want}, got {len(vals)} / {sorted(set(vals))}")
        attrs["layer_kind"] = [kinds[str(v)] for v in vals]
    qs = sch.get("quant")
    if qs:
        q = cfg.get("quantization_config") or {}
        alt = qs.get("alt", {}).get(q.get("quant_method"))
        if alt is not None:                                   # converted pack (e.g. EXL3): weights checked by its resolver
            cb = q.get("codebook", alt.get("codebook_default"))
            bad = {} if "codebook" not in alt or cb in alt["codebook"] else {"codebook": q.get("codebook")}
        else:
            bad = {k: q.get(k) for k, v in qs["default"].items() if q.get(k) != v}
        if bad:
            raise ConfigError(f"quantization_config differs from {qs.get('default_doc', 'the native format')}: {bad}")
    attrs.update(sch.get("const") or {})
    attrs["blocked"] = blocked
    return attrs
