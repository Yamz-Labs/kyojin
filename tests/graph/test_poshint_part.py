# SPDX-License-Identifier: MIT
"""A batched pass on an array library without torch storage (MLX): the lane slices of the positions are answered from the one host copy, so a
block that asks for its first position does not drain the device queue once per lane and layer."""
from kyojin_core.graph import poshint
from kyojin_core.graph.batch import split_node


class Arr:
    """a device array that counts its reads"""
    ndim, dtype = 1, "int32"

    def __init__(self, v, reads):
        self.v, self.reads = list(v), reads
        self.shape, self.size = (len(self.v),), len(self.v)

    def __getitem__(self, k):
        return Arr(self.v[k] if isinstance(k, slice) else [self.v[k]], self.reads)

    def reshape(self, *_):
        return self

    def tolist(self):
        self.reads.append(len(self.v))
        return list(self.v)

    def __int__(self):
        self.reads.append(1)
        return self.v[0]


class Be:
    seen: list
    _cur_pos = None

    def node(self, pos):
        assert pos is self._cur_pos                       # one object for the node's input and the backend's positions
        self.seen.append((poshint.host_pos(pos), poshint.host_pos(pos, -1), poshint.host_pos(self._cur_pos)))
        return pos


def test_lane_slices_read_the_positions_once():
    reads, be = [], Be()
    be.seen = []
    pos = Arr([5, 6, 7, 40, 41], reads)
    prev = poshint.enter(be, pos)
    try:
        for _ in range(3):                                # three stateful nodes
            split_node(be, "node", [pos], {}, [(0, 3), (3, 5)], 5, pos)
    finally:
        poshint.leave(be, prev)
    assert be.seen == [(5, 7, 5), (40, 41, 40)] * 3
    assert reads == [5]                                   # the whole pass, once
    assert poshint.part(pos, 3, 5).v == [40, 41]          # outside a pass: a plain slice
