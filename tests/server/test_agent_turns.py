# SPDX-License-Identifier: MIT
"""An agent's next turn reads its new tokens, not the conversation: ten turns over the real HTTP server (tests/server/agent_turns), toy packs on the CPU."""
import importlib.util
import threading

import pytest

from tests.server import agent_turns as A

DEVICES = ["cpu", pytest.param("mlx", marks=pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs mlx"))]
DISK = {"KYOJIN_KV_DISK_OFF": "0", "KYOJIN_KV_DISK_MIN": "1", "KYOJIN_KV_DISK_FLOOR_GIB": "0"}
REPLY = 64                                                             # a reply + the generation prompt: the most a turn may read again


def _talk(srv, mode, turns, agents=1, together=False):
    cl = [A.Client(srv, mode, chr(97 + i)) for i in range(agents)]
    _more(cl, turns, together)
    return cl


def _more(cl, turns, together=False):
    for _ in range(turns):
        if not together:
            for c in cl:
                c.ask()
            continue
        errors = []

        def ask(c):
            try:
                c.ask()
            except Exception as exc:                                   # noqa: BLE001
                errors.append(exc)
        th = [threading.Thread(target=ask, args=(c,)) for c in cl]
        for t in th:
            t.start()
        for t in th:
            t.join()
        assert not errors, errors


def _near_floor(cl, first=1):
    for c in cl:
        over = [r["read"] - r["floor"] for r in c.rows[first:]]
        assert max(over) <= REPLY, (c.name, [(r["prompt"], r["read"], r["floor"]) for r in c.rows])


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("arch,mode", [("gqa", "agent"), ("sliding", "edit"), ("recurrent", "agent")])
def test_ten_turns_of_two_agents_on_one_slot(tmp_path, dev, arch, mode):
    if dev == "cpu":                                                      # the torch engine serves it
        pytest.importorskip("torch")
    pack = A.write_pack(str(tmp_path), arch)
    texts = []
    for env in ({}, {"KYOJIN_PC_KEEP": "0"}):
        srv = A.Server(pack, dev, str(tmp_path / "log"), slots=1, env=env)
        try:
            cl = _talk(srv, mode, 10, agents=2)
        finally:
            srv.stop()
        if not env:
            _near_floor(cl)
        texts.append([[m.get("content") for m in c.messages] for c in cl])
    assert texts[0] == texts[1]                                        # the same replies as a server that reads every prompt from row 0


@pytest.mark.parametrize("dev", DEVICES)
def test_one_agent_on_a_server_of_several_slots(tmp_path, dev):
    if dev == "cpu":                                                      # the torch engine serves it
        pytest.importorskip("torch")
    srv = A.Server(A.write_pack(str(tmp_path), "gqa"), dev, str(tmp_path / "log"), slots=4)
    try:
        _near_floor(_talk(srv, "agent", 10))                           # a new user turn takes the old reasoning out: a short hit is still taken
    finally:
        srv.stop()


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs mlx")
@pytest.mark.parametrize("arch", ["gqa", "recurrent"])
def test_every_conversation_survives_a_restart(tmp_path, arch):
    """agents answered in one wave: each of them has its checkpoint (one out of two was missing), and the wave's compiled rounds do not fail"""
    pack, env = A.write_pack(str(tmp_path), arch), {**DISK, "KYOJIN_KV_DISK": str(tmp_path / "kv")}
    srv = A.Server(pack, "mlx", str(tmp_path / "log"), slots=4, env=env)
    try:
        cl = _talk(srv, "agent", 3, agents=4, together=True)
    finally:
        srv.stop()
    srv = A.Server(pack, "mlx", str(tmp_path / "log2"), slots=4, env=env)
    try:
        for c in cl:
            c.server = srv
        _more(cl, 1)
    finally:
        srv.stop()
    _near_floor(cl, first=3)
