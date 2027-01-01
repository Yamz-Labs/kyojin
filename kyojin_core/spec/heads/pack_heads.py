# SPDX-License-Identifier: MIT
"""The draft heads a pack or a drafter pack can bind, ONE copy for every engine: which head, its drafter class, the target values it reads, its depth
and tap window -> BoundHead. spec/binder.find_head decides the order; the engines only differ in how a target hands its values over: a graph engine
makes them graph outputs (tap_outputs), the lazy stepper captures them by name. A builder raises when the head it found does not bind."""
from __future__ import annotations

import dataclasses
import os
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable

from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.graph.ops import traces
from kyojin_core.spec.heads.context_drafter import ContextDrafter

VERIFY_ROWS = 8                                                  # rows of one verify pass the window states can take back


@dataclasses.dataclass
class Target:
    """what a head binds on: the OpTable kind, the target graph, its backend, weights and state factory"""
    kind: str
    graph: Any
    backend: Any
    weights: Any
    new_state: Any = None
    cap: int = 8192
    dirs: tuple = ()                                             # where a head file may lie
    streams: bool = True                                         # False: mHC stages stay unbound
    load: Callable | None = None                                 # load(name): resolve one weight of a graph head now

    def has(self, name: str) -> bool:
        """False only when the weights can tell that they lack `name`, a draft head weight"""
        W = self.weights
        if hasattr(type(W), "__contains__"):
            return name in W
        stored = getattr(W, "has_draft_head", None)
        return stored() if stored is not None else True


@dataclasses.dataclass
class BoundHead:
    head: Any
    taps: tuple                                                  # target graph values it reads
    depth: int
    window: int                                                  # tap rows of a prompt it can use
    what: str
    drafter_cls: Any = ContextDrafter
    depth_fixed: int = 0                                         # the depth of rounds the measured controller does not drive (0: depth)
    mean: bool = False                                           # its taps are parallel streams [T, hc, D], read as their mean; False: handed over whole
    window_rewind: bool = False                                  # its rounds take rows back from the target's window states

    def new(self):
        return self.drafter_cls(self.head)

    def arm(self, stepper):
        """a fresh drafter on a stepper"""
        stepper.drafter = dr = self.new()
        if (attach := getattr(dr, "attach_trunk", None)) is not None:    # a drafter that reads its own session's K/V
            attach(stepper.ex)
        stepper.spec_depth, stepper.spec_depth_fixed, stepper.tap_window = self.depth, self.depth_fixed, self.window
        return stepper


def _depth(default: int) -> int:
    return int(_flags.value("spec_depth") or default)


def external_head(t: Target, sources, log=print) -> BoundHead | None:
    """the first external drafter pack (spec/binder.draft_sources: DF2P `.pack` files, then directories and .gguf files) that binds on the target graph"""
    from kyojin_core.spec.binder import first_bound
    from kyojin_core.spec.heads.block_drafter import BlockDraftHead
    from kyojin_core.spec.block_draft import load_config
    from kyojin_core.spec.heads.df2p_head import df2p_head

    def make(d):
        own = load_config(d) if d.endswith(".gguf") else {}
        if "mtp_config" in own:
            return rnn_head(t, {**t.graph.config, "mtp_config": own["mtp_config"]}, d)
        if os.path.isdir(d) or d.endswith(".gguf"):
            head = BlockDraftHead(t.kind, d, t.graph, t.backend, t.weights, t.cap, log=log)
        else:
            head = df2p_head(t.kind, d, SimpleNamespace(graph=t.graph, backend=t.backend, weights=t.weights), log=log)
        return BoundHead(head, tuple(head.taps), head.depth, head.tap_window, f"external block drafter {os.path.basename(str(d).rstrip('/'))}")

    return first_bound(sources, make, log)


def rnn_head(t: Target, cfg: dict, path: str) -> BoundHead:
    """the rnn_hidden head of `cfg` (the target's config with its mtp_config) stored in `path`: mtp.safetensors, or a .gguf drafter"""
    from kyojin_core.spec.heads.markov_rnn_head import DsparkRnnHead
    from kyojin_core.spec.heads.rnn_head_cfg import tap_names
    taps = tap_names(cfg)
    if not taps or not has_values(t.graph, taps):
        raise KeyError(f"target graph lacks one of the values {list(taps)} the draft head reads")
    lazy = traces(t.kind)                                        # a traced draft takes the embedding / head weights, not the target's nodes
    h = DsparkRnnHead(t.kind, cfg, t.backend, t.weights, path, graph=None if lazy else t.graph, cap=t.cap)
    # depth measured on the lazy engine: d3 97.8 > d6 94.4 > d4 75 tok/s
    return BoundHead(h, taps, _depth(min(3, h.block - 1) if lazy else h.depth), t.cap, f"DSpark rnn head ({h.L} layers, block={h.block})")


def own_head(t: Target, cfg: dict) -> BoundHead | None:
    """the block head stored with the pack: mHC stages, the rnn_hidden head file, or stages as graphs over the target's blocks"""
    from kyojin_core.spec.heads.block_head import has_head
    from kyojin_core.spec.heads.mtp_meta import has_mhc_dspark, mhc_dspark_tap_names
    from kyojin_core.spec.heads.rnn_head_cfg import mtp_cfg, mtp_file, tap_names
    if cfg.get("draft.kv_layers"):
        return shared_kv_head(t, cfg)
    if t.streams and hasattr(type(t.weights), "__contains__") and has_mhc_dspark(cfg, t.weights):
        from kyojin_core.spec.heads.mhc_dspark import MhcDsparkHead
        h = MhcDsparkHead(t.kind, cfg, t.backend, t.weights)
        d = _depth(h.block)                                      # the pass drafts the whole block: the measured controller picks how much of it to verify
        return BoundHead(h, mhc_dspark_tap_names(cfg), d, h.window, f"DSpark MTP head ({h.n_stages} stages, block={h.block})", mean=True,
                         depth_fixed=min(d, h.depth))
    path = mtp_file(*t.dirs) if mtp_cfg(cfg) else None
    if path is not None and tap_names(cfg) and has_values(t.graph, tap_names(cfg)):
        return rnn_head(t, cfg, path)
    if has_head(cfg) and t.has("dspark.markov_w1") and t.has("dspark.markov_w2"):
        return graph_block_head(t.kind, cfg, t.backend, t.weights, t.new_state, depth=min(_depth(4), VERIFY_ROWS - 1), load=t.load)
    return None


def shared_kv_head(t: Target, cfg: dict) -> BoundHead | None:
    """the block drafter that reads the target's own latent MLA K/V (spec/heads/shared_kv): anchor-sampled blocks only"""
    from functools import partial
    from kyojin_core.spec.heads.shared_kv import KEEP, SharedKvDrafter, SharedKvHead
    if not cfg.get("draft.from_anchor") or not has_values(t.graph, ("hidden",)):
        return None
    h = SharedKvHead(cfg, t.weights, kind=t.kind, be=t.backend)
    d = min(_depth(4), h.block)
    return BoundHead(h, h.taps, h.block, KEEP, f"shared-KV block drafter ({len(h.layers)} layers, block={h.block})",
                     drafter_cls=partial(SharedKvDrafter, depth=d), depth_fixed=d)


def graph_block_head(kind: str, cfg: dict, be, W, new_state, *, depth: int = 4, rope: str = "yarn", load=None) -> BoundHead | None:
    """the head whose stages are graphs over the target's blocks (graph.builders.build_draft): None without a builder for the family or without
    its weights. load(name): resolve every weight now. rope: 'yarn' (SGLang) | 'plain' (vLLM)"""
    from kyojin_core.graph.builders import build_draft
    from kyojin_core.spec.heads.block_head import bind_block_head, tap_names
    graphs = build_draft(dict(cfg), rope=rope)
    if graphs is None:
        return None
    if load is not None:
        for nm in sorted({n for g in graphs for n in g.weight_names()}):
            load(nm)
    h = bind_block_head(cfg, graphs, be, W, new_state, kind=kind)
    if h is None:
        return None
    d = min(depth, h.block)
    h.depth = d
    return BoundHead(h, tuple(tap_names(cfg)), d, int(h.window), f"block-draft head (block={h.block}, rope {rope})",
                     drafter_cls=ContextDrafter, mean=True, window_rewind=True)


def mtp_layer_head(t: Target, cfg: dict, depth=None) -> BoundHead | None:
    """the trunk's own MTP layer (spec/heads/mtp_head.mtp_layer_head); None without one. A nextn layer drafts under the per-request depth gate; a
    head with a confidence is driven by the measured controller (propose_conf), which picks 0..depth per round: it may reach the policy's deepest
    draft, the rounds it does not drive (sampling, KYOJIN_SPEC_POLICY=0) keep the head's own depth"""
    from kyojin_core.spec import policy as P
    from kyojin_core.spec.heads import mtp_head
    from kyojin_core.spec.heads.paired_mtp import ConfMtpDrafter, MtpDrafter
    h = mtp_head.mtp_layer_head(t.kind, cfg, t.backend, t.weights, t.new_state, t.dirs)
    if h is None:
        return None
    asked = int(depth or 0) or _depth(0)
    if h.use_depth_gate:                                         # lazy engine, served, 1u: d2 65.1 / 57.2 > d3 62.2 > d4 57.1 / 44.3 tok/s
        d = asked or (2 if traces(t.kind) else 4)
        return BoundHead(h, (h.tap,), d, t.cap, f"nextn MTP head (layer={h.layer_idx})", drafter_cls=partial(MtpDrafter, depth=d))
    d = fixed = asked or h.depth
    if not asked and P.policy_enabled():
        d = max(d, int(P.policy_config()["maxd"]))
    return BoundHead(h, (h.tap,), d, t.cap, f"MTP layer graph {h.g.model_type}", drafter_cls=partial(ConfMtpDrafter, depth=fixed), depth_fixed=fixed)


def has_values(g, names) -> bool:
    return set(names) <= {o for n in g.nodes for o in n.outs} | set(g.inputs)


def mean_streams_taps(g, taps) -> tuple:
    """values kept as parallel streams ([T, S, D]) that the head reads as their mean: (the graph with a node right after each value, the means' names)"""
    from kyojin_core.graph.spec import Node
    if not has_values(g, taps):
        raise KeyError(f"target graph lacks one of the values {list(taps)} the draft head reads")
    nodes, want = [], set(taps)
    for n in g.nodes:
        nodes.append(n)
        nodes += [Node(f"tap.{o}", "mean_streams", (o,), (f"tap.{o}",)) for o in n.outs if o in want]
    return dataclasses.replace(g, nodes=nodes), tuple(f"tap.{t}" for t in taps)


def tap_outputs(pack, b: BoundHead) -> BoundHead:
    """a graph engine's side of a bound head: the values it reads become outputs of the pack's graph"""
    from kyojin_core.spec.heads.mtp_gqa import with_taps
    g, taps = mean_streams_taps(pack.graph, b.taps) if b.mean else (pack.graph, b.taps)
    pack.graph = with_taps(g, taps)
    return dataclasses.replace(b, taps=tuple(taps))
