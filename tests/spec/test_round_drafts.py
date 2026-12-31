"""spec.round.run_batch contract used by the MLX engine's verify adapter: caller-drafted rows (drafts=), the verify handle's commit
before the drafters see the emitted tokens, and the depth policy told how many drafts the round had."""
from kyojin_core.spec.adapt import RateDepth
from kyojin_core.spec.drafters import Drafter
from kyojin_core.spec.round import SpecState, run_batch


class _Log(Drafter):
    def __init__(self, log):
        self.log = log

    def propose(self, depth):
        raise AssertionError("drafts= given: run_batch must not propose")

    def push(self, toks):
        self.log.append(("push", list(toks)))


class _Target:
    """argmax after row i = target[i]; commit logged"""
    def __init__(self, target, log):
        self.target, self.log = target, log

    def spec_verify_bc(self, bc, token_lists):
        self.argmax = [list(self.target[:len(token_lists[0])])]
        return self

    def commit(self, acc):
        self.log.append(("commit", list(acc)))


def test_caller_drafts_commit_before_push_and_depth_update():
    log = []
    gate = RateDepth(4)
    s0, f0 = gate.S, gate.F
    st = SpecState(_Log(log), gate)
    r = run_batch(_Target([5, 6, 9, 9], log), None, [(None, st, 1, 100, 0)], depths=[3], drafts=[[5, 6, 7]])[0]
    assert (r.emitted, r.drafted, r.accepted) == ([5, 6, 9], 3, 2)
    assert log == [("commit", [2]), ("push", [5, 6, 9])]
    assert gate.S != s0 and gate.F != f0                  # RateDepth.update(accepted, drafted) counted the round (drafted=None would not)
    assert (st.rounds, st.drafted, st.accepted) == (1, 3, 2)


def test_empty_caller_draft_is_a_plain_row():
    log = []
    st = SpecState(_Log(log), RateDepth(4))
    r = run_batch(_Target([8], log), None, [(None, st, 1, 100, 0)], drafts=[[]])[0]
    assert (r.emitted, r.drafted, r.accepted) == ([8], 0, 0)
    assert log == [("commit", [0]), ("push", [8])] and st.plain_rows == 1 and st.rounds == 0
