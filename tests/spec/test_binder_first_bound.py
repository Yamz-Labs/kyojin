from kyojin_core.spec import binder


def test_first_bound_skips_failures_and_logs():
    logs = []

    def make(d):
        if d == "bad":
            raise ValueError("x")
        return d.upper()
    assert binder.first_bound(["bad", "ok", "later"], make, logs.append) == "OK"
    assert len(logs) == 1 and "bad" in logs[0]
    assert binder.first_bound([], make) is None
    assert binder.first_bound(["bad"], make, logs.append) is None


def test_pack_dir_of():
    class P:
        path = "/p"
    assert binder.pack_dir_of("/a") == "/a"
    assert binder.pack_dir_of(P()) == "/p"
    assert binder.pack_dir_of(P(), "/z") == "/z"
    assert binder.pack_dir_of(object()) is None


def test_every_engine_walks_the_kinds_through_one_loop():
    import inspect
    from kyojin_core.server import mlx_meta
    from kyojin_core.spec.heads import pack_heads as PH
    assert "first_bound(sources, make, log)" in inspect.getsource(PH.external_head)
    assert "find_head(" in inspect.getsource(binder.bind_head) and "find_head(" in inspect.getsource(mlx_meta._bind_drafter)
