"""graph/mla_state.shared_offsets: which latent stores may answer one attention launch, and where each session's new rows go"""
from kyojin_core.graph import mla_state as S


def _held(n):
    st = S.MlaKV({"kind": "kv"})
    st.lat = type("Rows", (), {"shape": (n, 4)})()
    return st


def test_fixed_stores_write_at_the_step_positions():
    assert S.shared_offsets([S.FixedMlaKV(64), S.FixedMlaKV(64)]) is None


def test_growing_stores_append_behind_their_own_rows():
    assert S.shared_offsets([_held(7), S.MlaKV({}), _held(1500)]) == [7, 0, 1500]


def test_a_mix_and_other_stores_do_not_share():
    class Other(S.MlaKV):
        def put(self, o, s, lat, kpe, pos): return None

    assert S.shared_offsets([_held(7), S.FixedMlaKV(64)]) is False
    assert S.shared_offsets([Other({}), Other({})]) is False
    assert S.shared_offsets([{}, {}]) is False
