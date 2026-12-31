"""Model builders: config -> Graph, from catalog blocks only. A builder is selected by config["model_type"]; the registry is the
only place where a model name appears. A family builder (register_family) carries no model name at all: the weight table of a model_type
names it (weights/tables/<family>.json "config": {"builder": ...}, see graph/config_strict.py)."""
from __future__ import annotations

from typing import Callable

_BUILDERS: dict[str, Callable] = {}
# model_type -> generic family builder (config-driven families registered by their own name)
FAMILY: dict[str, str] = {"inkling2": "looped_hybrid", "inkling2_loop": "looped_hybrid", "inkling2_loop_text": "looped_hybrid"}


def _registrar(reg: dict, doc: str):
    def register_for(*names):
        def deco(fn):
            for n in names:
                reg[n] = fn
            return fn
        return deco
    register_for.__doc__ = doc
    return register_for


_FAMILIES: dict[str, Callable] = {}                 # family builder name -> (config, tensors) -> Graph
_DRAFTS: dict[str, Callable] = {}                   # family builder name -> (config, **kw) -> draft graphs
_MTP_BUILDERS: dict[str, Callable] = {}
register = _registrar(_BUILDERS, "model_type -> trunk builder")
register_family = _registrar(_FAMILIES, 'a builder with no model name: the model_types whose weight table says "config": {"builder": name} use it')
register_draft = _registrar(_DRAFTS, "the draft-head graphs builder of a family builder (see build_draft)")
register_mtp = _registrar(_MTP_BUILDERS, "a trunk model_type's native MTP layer graph builder: (config, tensors) -> Graph with inputs (x, pos), output hidden")


def _load():
    from . import looped_hybrid, moe_gqa, mla_moe, hf_hybrid, hc_hybrid, wide_stream_hybrid  # noqa: F401  (register)


def _spellings(mt: str) -> tuple:
    """pack spellings of a model_type: glm5-next, deepseek_v41_text, qwen3.5 ..."""
    u = mt.replace("-", "_")
    return (u, u.removesuffix("_text"), u.replace(".", "_"))


def _live(fn):
    """the module attribute the registered function was defined as, read at call time (a monkeypatched builder is the one called)"""
    import sys
    return getattr(sys.modules.get(fn.__module__), fn.__name__, fn)


def build(config: dict, tensors=None, **kw):
    """config: normalised config dict with "model_type". tensors: optional set of tensor names (to resolve optional weights). kw: builder options."""
    _load()
    from kyojin_core.weights.ids.traits import implied
    config = implied(config)                                  # what the model_type implies, as config keys (weights/ids)
    mt = config["model_type"]
    mt = FAMILY.get(mt, mt)
    if mt not in _BUILDERS:
        for cand in _spellings(mt):
            cand = FAMILY.get(cand, cand)
            if cand in _BUILDERS:
                mt = cand
                break
    fn = _BUILDERS.get(mt) or _family_fn(config["model_type"], _FAMILIES)
    if fn is None:
        from ..spec import GraphError
        raise GraphError(f"no builder for model_type {mt!r} (known: {known()})")
    g = _mapped(_live(fn), config, tensors, **kw)
    g.validate()
    return g


def _mapped(fn, config: dict, tensors, **kw):
    """fn(config, tensors); a config.json whose family describes its builder config (weights/hf_config.py) is translated first, and the graph then names
    its weights as the pack's source serves them"""
    from kyojin_core.weights import hf_config as HC
    tab = HC.needs_map(config)
    if tab is None:
        return fn(config, tensors, **kw)
    return HC.canonical_weights(fn(HC.apply(config, tab), None if tensors is None else HC.Names(tensors, tab), **kw), tab)


def known() -> list:
    _load()
    return sorted(set(_BUILDERS) | set(FAMILY) | set(_family_types()))


def _family_fn(model_type: str, reg: dict):
    from ..config_strict import schema
    for cand in (model_type, *_spellings(model_type)):
        name = schema(cand).get("builder")
        if name:
            return reg.get(name)
    return None


def _family_types() -> list:
    """the model_types served by a family builder (from the weight tables)"""
    import os
    from kyojin_core.weights.names import TABLE_DIR, load_table
    out = []
    for fn in sorted(os.listdir(TABLE_DIR)):
        if fn.endswith(".json"):
            t = load_table(fn[:-5])
            if (t.spec.get("config") or {}).get("builder") in _FAMILIES:
                out += t.model_types or [t.family]
    return out


def build_draft(config: dict, **kw):
    """the draft-head graphs of a trunk config (e.g. (ctx_graph, draft_graph) for a block-draft head), or None when its family registers none"""
    _load()
    fn = _family_fn(str(config.get("model_type", "")), _DRAFTS)
    return None if fn is None else _live(fn)(config, **kw)


def _check_single_mtp_layer(config: dict, tensors=None) -> None:
    """Refuse multi-layer MTP packs explicitly instead of silently binding only layer 0 (which would collapse acceptance)."""
    tc = config.get("text_config") or config
    if tensors is not None:
        nl = int(tc.get("num_hidden_layers") or 0)
        has = tensors.__contains__ if hasattr(tensors, "__contains__") else (lambda k: False)
        probes = ("mtp.layers.1.attn.q.weight", "mtp.layers.1.attn_norm.weight", "mtp.layers.1.hc.attn.norm.weight",
                  *(f"layers.{nl + 1}.mtp.eh_proj.weight" for _ in (0,) if nl > 0),
                  *(f"blk.{nl + 1}.nextn.eh_proj.weight" for _ in (0,) if nl > 0))
        if any(has(k) for k in probes):
            raise ValueError("multi-layer MTP pack detected (>1 MTP layer): only 1 MTP layer is currently supported")
        return
    n_mtp = int(tc.get("mtp_num_hidden_layers") or tc.get("num_nextn_predict_layers") or config.get("num_nextn_predict_layers") or 0)
    if n_mtp > 1:
        raise ValueError(f"multi-layer MTP pack ({n_mtp} layers): only 1 MTP layer is currently supported")


def build_mtp(config: dict, tensors=None):
    """the MTP layer graph of a trunk config, or None when its model_type registers none"""
    _load()
    fn = _MTP_BUILDERS.get(str(config.get("model_type", "")))
    if fn is None:
        return None
    from kyojin_core.weights.ids.traits import implied
    config = implied(config)
    from kyojin_core.weights import hf_config as HC
    if HC.needs_map(config) is not None and not HC.flat(config).get("num_nextn_predict_layers"):
        return None                                           # this config.json declares no MTP layer
    _check_single_mtp_layer(config, tensors)
    g = _mapped(fn, config, tensors)
    g.validate()
    return g
