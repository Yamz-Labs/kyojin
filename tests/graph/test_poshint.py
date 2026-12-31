# SPDX-License-Identifier: MIT
"""graph.poshint: the executor reads a pass's first position once and the backends reuse it only for that very tensor (sub-slices and other
tensors fall back to a read); the executor restores the previous hint."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import poshint  # noqa: E402


class _Be:
    pass


def test_hint_only_for_the_same_tensor(monkeypatch):
    be = _Be()
    pos = torch.arange(700, 708)
    be._pos0_hint = poshint.pos0_hint(pos)
    assert be._pos0_hint[0] is pos and be._pos0_hint[1] == 700
    assert poshint.host_pos0(be, pos) == 700
    sub = pos[3:5]                                                       # batch / spec loops hand nodes a slice: never the hint
    assert poshint.host_pos0(be, sub) == 703
    other = torch.tensor([5])
    assert poshint.host_pos0(be, other) == 5
    be._pos0_hint = (pos, 999)                                           # a stale hint for another object must not leak
    assert poshint.host_pos0(be, other) == 5
    assert poshint.host_pos0(_Be(), pos) == 700                          # no hint at all
    assert poshint.pos0_hint(None) is None and poshint.pos0_hint(torch.empty(0)) is None


def test_executor_publishes_and_restores_hint(monkeypatch):
    from kyojin_core.graph import exec as gexec
    seen = []

    class Fake:
        _cur_pos = None
        _pos0_hint = "outer"

    be = Fake()
    ex = object.__new__(gexec.Executor) if hasattr(gexec, "Executor") else None
    if ex is None:
        pytest.skip("no Executor class")
    pos = torch.arange(40, 44)

    def body(**inputs):
        seen.append(be._pos0_hint)
        raise RuntimeError("stop")
    # drive only the hint bookkeeping of _run_plain: patch the first call after it to capture the hint
    ex.be, ex._wplan, ex.g = be, None, type("G", (), {"config": {}, "outputs": []})()
    monkeypatch.setattr(gexec, "mrope_fill", lambda *a, **k: None)
    monkeypatch.setattr(gexec, "mrope_prepare", lambda *a, **k: None)
    ex.default_head_rows = lambda: "last"
    ex._submitter = lambda every: body(pos=pos)
    with pytest.raises(RuntimeError):
        ex._run_plain(pos=pos)
    assert seen and seen[0][0] is pos and seen[0][1] == 40
    assert be._pos0_hint == "outer"                                      # restored after the pass


def _reads(monkeypatch):
    n = []
    real = poshint._listed
    monkeypatch.setattr(poshint, "_listed", lambda x: n.append(1) or real(x))
    return n


def test_one_host_copy_answers_for_the_pass(monkeypatch):
    be, n = _Be(), _reads(monkeypatch)
    pos = torch.tensor([700, 41, 42, 9])
    prev = poshint.enter(be, pos)
    try:
        assert be._pos0_hint[0] is pos and be._pos0_hint[1] == 700
        assert poshint.host_pos(pos, -1) == 9 and poshint.host_max(pos.reshape(-1)) == 700 and poshint.host_list(pos.view(2, 2)) == [700, 41, 42, 9]
        assert poshint.host_pos(pos[1:3]) == 41 and poshint.host_pos(pos[1:3], -1) == 42 and poshint.host_pos0(be, pos[3:]) == 9      # a session's rows
        assert len(n) == 1
        assert poshint.host_list(pos[::2]) == [700, 42] and poshint.host_list(pos.clone()) == [700, 41, 42, 9]      # not a part of it: read
        assert poshint.host_pos(pos.to(torch.int32)[1:]) == 41 and len(n) == 3
    finally:
        poshint.leave(be, prev)
    assert be._pos0_hint is None and poshint._known(pos) is None


def test_passes_nest():
    be, a, b = _Be(), torch.arange(4), torch.arange(8, 10)
    pa = poshint.enter(be, a)
    pb = poshint.enter(be, b)
    assert poshint._known(b) == [8, 9] and poshint._known(a) is None
    poshint.leave(be, pb)
    assert poshint._known(a) == [0, 1, 2, 3]
    poshint.leave(be, pa)


def test_a_lazy_array_is_read_only_when_asked(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    be, n, pos = _Be(), _reads(monkeypatch), mx.arange(5, 9)
    prev = poshint.enter(be, pos)
    try:
        assert not n and be._pos0_hint is None
        assert [poshint.host_pos(pos), poshint.host_pos(pos, -1), poshint.host_max(pos)] == [5, 8, 8] and len(n) == 1
    finally:
        poshint.leave(be, prev)


def test_rows_built_from_host_values_are_not_read_back(monkeypatch):
    """a positions tensor that carries (version, values) is published without a read; written again, it is read"""
    reads = _reads(monkeypatch)
    be, pos = _Be(), torch.arange(10, 14)
    pos.host_rows = (pos._version, [10, 11, 12, 13])
    prev = poshint.enter(be, pos)
    assert poshint.host_pos(pos, -1) == 13 and poshint.host_list(pos[1:3]) == [11, 12] and not reads
    poshint.leave(be, prev)
    pos.add_(100)
    prev = poshint.enter(be, pos)
    assert poshint.host_pos(pos) == 110 and len(reads) == 1
    poshint.leave(be, prev)
