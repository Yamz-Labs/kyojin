"""Who writes a backend's weights-graph flags (_weights_graph_ok, _graph_multi_ok / the CUDA backend's counterparts).

One backend object plans every Executor's graph through plan_weights: the trunk first (load / warm-up runs it before any draft), then each
draft head's own graph at its first run (MtpDrafter, ERNIE's DSpark BlockHead with its two Executors). The flags gate the TRUNK's
captured graphs (decode, verify, batch). Rule: only the trunk's planning writes them, in either direction. A head whose verdict is False
(Hy4 nextn: bf16 experts) must not turn the trunk's capture off (every verify ran eager), and a head whose verdict is True (ERNIE's
BlockHead: no moe_experts) must not turn on a capture the trunk's planner refused (wrong-output risk). Every graph keeps its own verdict,
which its own graph path reads (verdict(); torch_rocm.capture_safe_for, the MTP graph)."""
import weakref


def _ref(graph):
    """a reference that dies with graph: an id() alone is reused by the next object once graph is freed (a stale verdict / trunk)"""
    try:
        return weakref.ref(graph)
    except TypeError:                                                    # not weak-referenceable: keep it alive, so its id stays its own
        return lambda g=graph: g


def _built(graph):
    """the graph as built: the load plans that one, an Executor plans the copy its fusion passes rewrote (graph/spec.rewrite)"""
    src = getattr(graph, "source", None)
    return graph if src is None else src


def _same(entry, graph) -> bool:
    return entry is not None and entry[0]() is graph


def note(be, graph, ok) -> bool:
    """record graph's own verdict on backend be; -> True when the caller writes the backend flags from this plan: the trunk (the first graph
    planned on this backend)"""
    v = be.__dict__.get("_plan_verdict")
    if v is None:
        v = be._plan_verdict = {}
    v[id(graph)] = (_ref(graph), bool(ok))
    trunk = be.__dict__.get("_plan_trunk")
    if trunk is None:                                                    # the first graph planned here is the trunk, for good (a later
                                                                         # graph never inherits the role, even once the trunk is freed)
        be._plan_trunk = (_ref(_built(graph)),)
        return True
    return trunk[0]() is _built(graph)


def verdict(be, graph):
    """graph's own recorded verdict on be: True / False, None when never planned there"""
    e = (be.__dict__.get("_plan_verdict") or {}).get(id(graph))
    return e[1] if _same(e, graph) else None


def is_trunk(be, graph) -> bool:
    t = be.__dict__.get("_plan_trunk")
    return t is not None and t[0]() is _built(graph)
