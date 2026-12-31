"""A kept session used by a batched decode, then rewound IN PLACE to a shared prefix by a lone request (reuse_prefix + prefill of the tail):
the continuation must equal a cold prefill (tiny Qwen hybrid: GDN + full attention, CPU)."""
import pytest

torch = pytest.importorskip("torch")
from tests.graph.test_prefix_snapshot import _qpool, _run, _toks  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402


def _decode(pool, sid, ids, steps):
    out = []
    lg = pool.sess[sid]["logits"]
    for _ in range(steps):
        t = int(lg.argmax())
        out.append(t)
        lg = pool.decode_round({sid: t})[sid]
    return out


@pytest.mark.parametrize("mark_at", [None, 32])
@pytest.mark.parametrize("batched", [False, True])
def test_in_place_rewind_after_batch(batched, mark_at):
    P = _toks(48, 1)
    A = P + _toks(30, 2)
    B = P + _toks(30, 3)
    ref = _qpool(2)
    r = ref.open()
    ref.prefill(r, B)
    want = _decode(ref, r, B, 6)

    pool = _qpool(3, max_ctx=512)
    s, o = pool.open(), pool.open()
    pool.prefill(s, A[:mark_at or len(P)])
    SI.mark_prefix(pool.sess[s], A[:mark_at or len(P)], lead=True)
    pool.prefill(s, A[mark_at or len(P):])
    SI.mark_prefix(pool.sess[s], A)
    pool.prefill(o, _toks(40, 9))
    fed = list(A)
    nxt = {s: int(pool.sess[s]["logits"].argmax()), o: 1}
    for _ in range(5):
        if batched:
            lg = pool.decode_round(dict(nxt))
        else:
            lg = {s: pool.decode_round({s: nxt[s]})[s]}
        fed.append(nxt[s])
        nxt = {k: int(v.argmax()) for k, v in lg.items()}
        if batched:
            nxt.setdefault(o, 1)
        else:
            nxt = {s: nxt[s]}
    n = pool.reuse_prefix(s, B, fed)
    assert n > 0
    pool.prefill(s, B[n:])
    assert _decode(pool, s, B, 6) == want


def test_mark_past_its_row_needs_the_tapped_values_of_every_value_snapshot_slot():
    """a mark at row `at` of a state already past it: a slot that snapshots its live values (QSA indexer hook, recurrent) without a tap at `at`
    would store the longer state (qsa counter 2128 on a KV at 2112 -> attn mask 2144 vs 2128 keys, HTTP 500 on the restore): refused"""
    t = pytest.importorskip("kyojin_core.spec.state_iface")
    qsa = {"n": 2128, "tail_k": torch.zeros(4, 8), "blk_k": torch.zeros(8, 8), "_tap_ok": 1}
    kv = {"k": torch.zeros(2, 4, 8), "v": torch.zeros(2, 4, 8), "n": 2128}
    assert t.tapped_where_past({"kv3": kv, "qsa3": qsa}, 2112, None) is True          # no pos: the caller does not know, as before
    assert t.tapped_where_past({"kv3": kv, "qsa3": qsa}, 2112, 2112) is True          # the state is exactly the mark
    assert t.tapped_where_past({"kv3": kv, "qsa3": qsa}, 2112, 2128) is False         # past it, qsa has no tap
    qsa["_at"] = {2112: {"n": 2112}}
    assert t.tapped_where_past({"kv3": kv, "qsa3": qsa}, 2112, 2128) is True
    assert t.tapped_where_past({"kv3": kv}, 2112, 2128) is True                       # row counters are set back by _rows_at
