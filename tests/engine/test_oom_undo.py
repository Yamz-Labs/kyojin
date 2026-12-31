"""An out-of-memory step leaves no trace: session positions go back with the states, and a compiled step backs off (CPU only)."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.lane_store_torch import TorchLaneStore  # noqa: E402
from kyojin_core.engine import graph_decode_ops as G  # noqa: E402
from kyojin_core.engine import stepper_ops  # noqa: E402
from kyojin_core.graph import batch as B  # noqa: E402
from kyojin_core.graph import sessions as S  # noqa: E402

OOM = "CUDA out of memory"


def _mixed(monkeypatch, fail: int):
    """two decoders and one image prompt through LaneStore.mixed; the image prefill runs out of memory `fail` times"""
    Ex = type("Ex", (), {})                                            # as an Executor: takes a weak reference
    pool = S.SessionPool.__new__(S.SessionPool)
    pool.sess = {}
    for sid, pos in ((1, 4), (2, 9), (3, 0)):
        ex = Ex()
        ex.state, ex.vision = {"s": {"spec": {"kind": "kv"}, "k": torch.zeros(64), "n": pos}}, None
        pool.sess[sid] = {"pos": pos, "ex": ex}
    pool.max_ctx, pool.dev, pool.spec_head, pool.be, pool._last_taps = 64, "cpu", None, None, {}
    pool._check_rows = lambda *a: None
    pool._image_rows = lambda sid, n: sid == 3
    fed, left = [], [fail]

    def run_batch(execs, tokens, pos, head_idx=None, **kw):
        rows = list(zip(torch.as_tensor(tokens).tolist(), torch.as_tensor(pos).tolist()))
        fed.append(rows)
        return {"logits": torch.tensor([[float(100 * t + p)] for t, p in (rows if head_idx is None else [rows[i] for i in head_idx])])}

    def prefill(sid, ids, chunk=None):
        if left[0]:
            left[0] -= 1
            raise RuntimeError(OOM)
        pool.sess[sid]["pos"] += len(ids)
        return torch.tensor([float(sum(ids))])
    monkeypatch.setattr(B, "run_batch", run_batch)
    pool.prefill = prefill
    store = TorchLaneStore.__new__(TorchLaneStore)
    store.host = SimpleNamespace(pool=pool, _free_for_retry=lambda: None, _copy_ahead=lambda rows: True)
    lanes, parts = [SimpleNamespace(sid=s) for s in (1, 2, 3)], [[7], [8], [1, 2, 3]]
    return pool, fed, lambda: store.mixed(lanes, parts, [0, 1, 2], 2)


def test_an_oom_in_an_image_prefill_feeds_the_decoders_the_same_position_again(monkeypatch):
    pool, fed, step = _mixed(monkeypatch, 0)
    clean = [r.tolist() for r in step()], {s: v["pos"] for s, v in pool.sess.items()}
    pool, fed, step = _mixed(monkeypatch, 1)
    assert ([r.tolist() for r in step()], {s: v["pos"] for s, v in pool.sess.items()}) == clean
    assert fed == [[(7, 4), (8, 9)]] * 2


def test_a_second_oom_leaves_every_position_where_it_was(monkeypatch):
    pool, _, step = _mixed(monkeypatch, 2)
    with pytest.raises(RuntimeError) as err:
        step()
    assert err.value.rewound and {s: v["pos"] for s, v in pool.sess.items()} == {1: 4, 2: 9, 3: 0}


def test_a_compiled_step_that_ran_out_of_memory_is_not_traced_at_the_next_token(monkeypatch):
    traces = []

    def program_round(o, progs, key, *a, **kw):                        # the trace dies of memory; everything else is the real state machine
        def build():
            traces.append(key)
            raise RuntimeError(OOM)
        return progs.call(key, run=None, build=build, eager=lambda warm: None, msg=kw["msg"])
    monkeypatch.setattr(stepper_ops, "program_round", program_round)
    monkeypatch.setattr(stepper_ops, "ple_states", lambda states: None)
    st = SimpleNamespace(o=object(), progs={}, _eager_progs=set(), stats={"traced": 0, "trace_s": []}, _rope=False, _row_tables=lambda: None)

    def token():
        return stepper_ops._program(st, "k", None, None, [0], None, first=0, dev=False)
    for _ in range(1 + G.OOM_RETRY_USES):
        assert token() is None
    assert traces == ["k"]
    token()
    assert traces == ["k", "k"]


def test_the_seen_trim_keeps_the_oom_back_off():
    oom, seen, built = {}, {}, []

    def build():
        built.append(1)
        raise RuntimeError(OOM)

    def call(key, **kw):
        # a Programs per call, as the steppers and the graph slots make it
        return G.Programs({}, seen, set(), oom=oom).call(key, run=None, build=build, eager=lambda warm: "eager", msg="{exc_type} {exc_msg}", **kw)
    call("k")
    for i in range(4):                                                 # other keys warm up and trim `seen`
        call(i, after=1, max_seen=2)
    assert len(seen) <= 2 and call("k") == ("eager", False) and built == [1]
