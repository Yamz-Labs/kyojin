"""default_cuts: with no template cut, the prefix-reuse snapshot sits 1 token before the prompt end, so a follow-up whose
tokenization merges the last prompt token (BPE '.\\n\\n' + '\\n\\n' -> '.\\n\\n\\n\\n') still finds a usable recurrent snapshot."""
from kyojin_core.engine.sched import default_cuts


def test_no_cut_gets_a_tail_cut(monkeypatch):
    monkeypatch.delenv("KYOJIN_PC_KEEP", raising=False)
    assert default_cuts(list(range(1000))) == (999,)


def test_caller_cuts_win_and_are_clipped():
    assert default_cuts(list(range(1000)), (0, 400, 1000, 1200)) == (400,)


def test_short_prompt_or_off_keeps_the_prompt_end(monkeypatch):
    assert default_cuts(list(range(100))) == ()                      # below KYOJIN_PC_MIN (128): no reuse anyway
    monkeypatch.setenv("KYOJIN_PC_KEEP", "0")
    assert default_cuts(list(range(1000))) == ()


def test_pure_kv_engine_skips_the_tail(monkeypatch):
    monkeypatch.delenv("KYOJIN_PC_KEEP", raising=False)
    assert default_cuts(list(range(1000)), tail=False) == ()
    assert default_cuts(list(range(1000)), (400,), tail=False) == (400,)


class _Arr:
    shape = (2, 2)


def test_prefix_rewinds_anywhere_only_for_row_counter_kv():
    from kyojin_core.spec.state_iface import prefix_rewinds_anywhere
    kv = {"k": _Arr(), "v": _Arr(), "n": 7}
    assert prefix_rewinds_anywhere({"L0": kv, "L1": dict(kv), "L2": None}) is True
    assert prefix_rewinds_anywhere({"L0": kv, "L1": {"S": _Arr(), "hist": _Arr()}}) is False      # a recurrent slot needs its exact snapshot
    assert prefix_rewinds_anywhere({"L0": kv, "L1": object()}) is False                          # an object state: cannot tell, keep snapshots
    assert prefix_rewinds_anywhere({"L0": {}, "L1": None}) is None                               # nothing prefilled yet
