"""A lone request's move into the batch wave that fails ends that request and nothing else. Fake stepper on the real MlxEngine, no GPU."""
import pytest

pytest.importorskip("mlx.core")

from tests.server.fakes import Gate  # noqa: E402
from tests.server.test_mlx_batch_4u import C, Lane, drain, eng4, ref  # noqa: E402,F401

LONG = [5 + (i * 31) % 80 for i in range(12 * C + 5)]
SHORT = [[5 + (i * (43 + 2 * k)) % 80 for i in range(20 + k)] for k in range(2)]


class Fails(Lane):
    """the lane stepper of the batch wave fails once: while it is built, or when the lone lane's state is restored on it"""
    at = ""
    hit: list = []
    is_lane = False

    def rebuild(self):
        Fails._once("new lane")
        lane = Fails()
        lane.is_lane = True
        return lane

    def restore(self, snap):
        if self.is_lane:
            Fails._once("restore")
        return super().restore(snap)

    @staticmethod
    def _once(at):
        if Fails.at == at and not Fails.hit:
            Fails.hit.append(at)
            raise RuntimeError(f"injected: {at}")


@pytest.mark.parametrize("point", ["new lane", "restore"])
def test_a_promotion_that_fails_ends_its_request_and_the_engine_goes_on(eng4, monkeypatch, point):  # noqa: F811
    monkeypatch.setattr("tests.server.test_mlx_batch_4u.Lane", Fails)
    Fails.at, Fails.hit = "", []
    eng, st = eng4(budget=None)
    Fails.at = point                                                # armed after the start: its warm-up builds lanes too
    gate = Gate()
    st.gate = gate                                                  # the lone prompt is held: the second request is queued when it ends
    a = eng.submit(LONG, max_new=4)
    gate.reached()
    b = eng.submit(SHORT[0], max_new=2)
    gate.set()
    assert drain(a)[1] == "error" and Fails.hit == [point]
    assert drain(b)[0] == ref(SHORT[0], 2)
    assert drain(eng.submit(SHORT[1], max_new=3))[0] == ref(SHORT[1], 3)
    assert eng.stats["errors"] == 1
