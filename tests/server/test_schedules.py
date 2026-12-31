"""Interleavings of admissions, steps, stops and cancels, replayed by hand on one thread (tests/server/schedule_fuzz.py): every answer equals the same request alone."""
import pytest

pytest.importorskip("torch")
from tests.server import schedule_fuzz as SF  # noqa: E402

A, B, C, D = ([33 + (i * k + k) % 61 for i in range(200)] for k in (7, 11, 17, 23))
GO, NONE = ("step",), frozenset()


def ask(ids, n, stops=NONE):
    return ("submit", ids, n, stops)


@pytest.fixture(params=["torch", "mlx"])
def kind(request):
    if request.param == "mlx":
        pytest.importorskip("mlx.core")
    return request.param


def test_a_lane_taken_over_does_not_get_the_token_of_the_request_before(monkeypatch):
    """a request ends on a stop token while the next decode step is already launched for it; the queued request that takes its lane is not in that step"""
    pytest.importorskip("mlx.core")
    from tests.server.test_mlx_batch_4u import ref
    stop = frozenset(ref(B[:70], 6)[5:6])
    assert SF.play(monkeypatch, "mlx", 2, False, [ask(A[:86], 30), ask(B[:70], 19, stop), ask(A[:86], 4)]) == []


def test_a_kept_session_evicted_by_a_failed_copy_is_not_rewound(monkeypatch):
    """a full pool: copying one kept session evicts another that also matches the prompt; the last resort must not cut back the evicted one"""
    q = B[:102]
    ops = [ask(q, 1)] + [GO] * 12 + [ask(q[:20] + C[:20], 1), ask(q[:20] + D[:2], 2), ask(q[:100] + A[:1], 1)]
    for first in ([], [ask(A[:170], 1), ask(D[:2], 1), GO, ask(A[:170], 1)] + [GO] * 3 + [ask(C[:1], 26)] + [GO] * 11):
        assert SF.play(monkeypatch, "torch", 2, False, first + ops) == []


@pytest.mark.parametrize("spec", [False, True], ids=["plain", "spec"])
@pytest.mark.parametrize("slots,mix", [(2, "0"), (4, "0"), (4, "64")])
def test_random_schedules_answer_as_alone(monkeypatch, kind, spec, slots, mix):
    if kind == "torch" and mix != "0":
        pytest.skip("the rows knob of the mixed step is read by the MLX wave")
    monkeypatch.setenv("KYOJIN_MLX_MIX_ROWS", mix)
    for seed in (*range(12), 16, 26, 80, 115, 135, 146):
        with monkeypatch.context() as mp:
            assert SF.play(mp, kind, slots, spec, SF.schedule(seed)) == [], f"schedule {seed}"


@pytest.mark.parametrize("spec", [False, True], ids=["plain", "spec"])
@pytest.mark.parametrize("at", [1, 2, 7, 20])
def test_a_request_that_arrives_mid_decode_does_not_wait_for_the_whole_reply(monkeypatch, kind, spec, at):
    """a slot is free: the lone request goes on in a batch lane and the new one joins it; both say what they say alone"""
    eng, solo, logs = SF.make(monkeypatch, kind, 2, spec)
    eng.company_min = 2                                                # one queued request is company (torch: 3 by default, measured)
    a, bs, left = eng.submit(A[:70], max_new=60), [], None
    push = a.session.push

    def pushed(tok):                                                   # one step may take many tokens of a lone request: the new one arrives inside it
        out = push(tok)
        if a.session.n_gen >= at and not bs:
            bs.append(eng.submit(B[:20], max_new=5))
        return out
    a.session.push = pushed
    while eng.q or eng._busy():
        eng._guarded_step()
        if left is None and bs and bs[0].session.done_sent:
            left = 60 - a.session.n_gen
    b = bs[0]
    assert left and left > 20, f"the second request ended with {left} tokens of the first one left"
    for h, ids, n in ((a, A[:70], 60), (b, B[:20], 5)):
        toks, end = SF.drain(h)
        assert (toks, end[0]) == ([ord(c) for c in solo(ids, n)], "length")
    assert not [x for x in logs if "Traceback" in x]


@pytest.mark.parametrize("spec", [False, True], ids=["plain", "spec"])
@pytest.mark.parametrize("slots", [2, 4])
def test_a_failed_device_call_never_changes_an_answer(monkeypatch, kind, slots, spec):
    """an allocation that fails (KV pool full, buffer limit) or a lost device ends requests with an error, or is retried: no wrong token, nothing left behind"""
    for seed in range(20):
        ops = SF.with_faults(SF.schedule(seed), seed)
        with monkeypatch.context() as mp:
            assert SF.play(mp, kind, slots, spec, ops) == [], seed
