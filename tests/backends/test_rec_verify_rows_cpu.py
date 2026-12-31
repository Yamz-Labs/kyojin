"""rec_rows.one_launch of an armed verify: the set's verify() takes it when every session records, else the per-session loop (no GPU)."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import rec_rows as RR  # noqa: E402


class _Rec(RR.InPlaceRec):
    records = staticmethod(lambda o, state, rows, how: state.get("records"))


class _Set(RR.Stages):
    def sessions(self, p, hists, Ss, T, **geo):
        return "plain", hists, Ss

    def verify(self, p, hists, Ss, recs, T, **geo):
        return ("verify", list(recs)), hists, Ss


@pytest.mark.parametrize("records,want", [((None, None), "plain"), (("a", "b"), ("verify", ["a", "b"])), (("a", None), None)])
def test_an_armed_verify_takes_one_launch_only_when_every_session_records(records, want):
    be, p = SimpleNamespace(OPS=None, rec=_Rec), (torch.zeros(4, 3),)
    states = [{"hist": torch.zeros(3, 3), "S": torch.zeros(1, 2, 2), "records": r} for r in records]
    geo = dict(n_v=1, dk=2, dv=2, conv_k=4)
    assert RR.one_launch(be, _Set(), p, states, 2, **geo) == want
    if any(records):                                                    # a set without verify(): the loop
        assert RR.one_launch(be, RR.Stages(), p, states, 2, **geo) is None
