# SPDX-License-Identifier: MIT
"""Host rows of a step that arrive while its first layers run (no framework import)."""
from __future__ import annotations


class LateRows:
    """the n-gram table rows of one step, one group a table node for all sessions of the step. `start` asks for every row, node after node (the drive
    serves the first one read first), `finish(node)` waits for one group and puts it in the static buffers. A captured step runs `finish` just before
    the part that reads the group, so the layers before it run while the drive works; the rows are only asked for once the first part is launched."""

    def __init__(self, work: list):
        self.work, self.sites, self.done = [(st, tok) for st, tok in work if st._engram_nodes], None, set()      # done: nodes whose rows are in
        self.nodes = {n.id: n for st, _ in self.work for n in st._engram_nodes}

    def states(self, node_id: str) -> list:
        """the host states of the sessions at a node"""
        state = self.nodes[node_id].state
        return [s for st, _ in self.work if isinstance(s := st.ex.state.get(state), dict)]

    def start(self) -> None:
        if self.sites is not None:
            return
        self.sites = {}
        for node_id, node in self.nodes.items():
            for st, tok in self.work:
                mine = st.ex.state.get(node.state)
                self.sites.setdefault(node_id, []).extend((st, site) for site in st._start_engram(tok, take=lambda s: s is mine))

    def finish(self, node_id: str) -> None:
        if node_id in self.done:
            return
        self.start()
        for st, site in self.sites.get(node_id, ()):
            st._finish_engram([site])
        self.done.add(node_id)

    def again(self) -> None:
        """the rows go into the buffers once more: a failed capture rolled the states back to before them"""
        self.done.clear()

    def drain(self) -> None:
        """the groups no part of the step asked for"""
        for node_id in self.nodes:
            self.finish(node_id)
