"""Why a pack's 1-row decode does (not) run as a captured graph: prints each term of SessionPool._graph_ok. usage: python tools/graph_why.py PACK"""
import gc, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kyojin_core.server.batch_engine import BatchGraphEngine
from kyojin_core.server.graph_engine import load_pack
from kyojin_core.backends import caps
pk = load_pack(sys.argv[1], "cuda", None)
eng = BatchGraphEngine.from_pack(pk, 1024, slots=1)
pool = eng.pool; be = pool.be
from kyojin_core.graph.exec import Executor
print("backend", type(be).__name__, "plan_error", [getattr(o, "plan_error", None) for o in gc.get_objects() if isinstance(o, Executor)])
for k in ("_weights_graph_ok", "_graph_ok", "_graph_multi_ok", "_graph_why", "_has_moe", "_moe_exl3_dec", "_moe_raw_gguf", "_has_window"):
    print(k, getattr(be, k, "<unset>"))
print("merge groups", len(getattr(be, "_merge_groups", ())))
for name in ("capture_safe", "capture_safe_multi", "_capture_env_ok"):
    try:
        print(name, getattr(be, name)())
    except Exception as e:                               # a backend without the attribute a term reads: name it, print the others
        print(name, "RAISES", repr(e))
print("accel", caps.current().accel, "on_accel", caps.on_accel(pool.dev), "graph_ok(1)", pool._graph_ok(1))
print("GRAPHWHY_DONE")
