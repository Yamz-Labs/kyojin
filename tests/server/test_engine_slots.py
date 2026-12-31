from kyojin_core.server.engine import Engine


class Eng(Engine):
    def __init__(self):
        self.held = [[1, 2, 3], [4]]
    def _held_ids(self): return self.held
    def _drop_held(self): self.held = []


def test_slot_contract_over_held_prefixes():
    e = Eng()
    assert e.slot_tokens() == 3
    assert e.slot_erase() == 3 and e.slot_tokens() == 0
