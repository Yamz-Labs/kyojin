"""llama.cpp /slots (F8, server/slot_files.py) over HTTP on the CPU torch engines: save the kept session, start a NEW engine + server (the restart),
restore the file, and the next request is a prefix hit with the tokens of a cold run. Bad filenames, other namespaces, unknown actions / slots and
an empty slot are 400s that leave the server up; without --slot-save-path the routes do not exist."""
import json
import os
import threading
import urllib.error
import urllib.request

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.engine import kv_disk as K  # noqa: E402
from kyojin_core.server import App, make_server  # noqa: E402
from kyojin_core.server import slot_files  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from tests.server.fakes import ByteTok, FakeFamily  # noqa: E402
from tests.server.test_graph_kv_disk import ToyPool, ToyPool3  # noqa: E402


def _qwen():
    from tests.engine.test_kv_disk import _pool
    return _pool("qwen")


MAKERS = {"graph": lambda: BatchGraphEngine(ToyPool(), slots=1, ctx=512), "batch": lambda: BatchGraphEngine(ToyPool3(), ctx=512, slots=2),
          "graph-qwen": lambda: BatchGraphEngine(_qwen(), slots=1, ctx=512)}
PROMPT = "slot " * 70 + "end"                                      # 353 tokens: over KYOJIN_PC_MIN (256)
MORE = " and more"


class SmallTok(ByteTok):
    """bytes folded into the qwen3_5 toy vocab (64): 'a'..'z' -> 1..26, the rest -> 27..59"""

    def encode(self, text):
        return [(b - 96) if 97 <= b <= 122 else 27 + b % 33 for b in text.encode("utf-8")]

    def decode(self, ids):
        return "".join(chr(96 + i) if 1 <= i <= 26 else "#" for i in ids)


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    for k in ("KYOJIN_KV_DISK", "KYOJIN_KV_DISK_OFF", "KYOJIN_KV_BITS", "KYOJIN_PC_KEEP", "KYOJIN_PC_MIN", "KYOJIN_SPEC"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KYOJIN_SLOT_SAVE_PATH", str(tmp_path / "slots"))


class Server:
    def __init__(self, mk):
        self.eng = mk()
        self.eng.log = lambda *a: None
        self.eng.start()
        assert self.eng.ready.wait(60)
        app = App(self.eng, SmallTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids=set())
        self.s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()
        self.u = f"http://127.0.0.1:{self.s.server_address[1]}"

    def call(self, path, body=None):
        post = body is not None or path.startswith("/slots/")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.u + path, data=data, headers={"Content-Type": "application/json"}, method="POST" if post else "GET")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def complete(self, prompt=PROMPT, n=8):
        code, out = self.call("/v1/completions", {"prompt": prompt, "max_tokens": n, "temperature": 0})
        assert code == 200, out
        return out["choices"][0]["text"], (out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)

    def close(self):
        self.s.shutdown()
        self.s.server_close()
        self.eng.stop()


@pytest.mark.parametrize("name", sorted(MAKERS))
def test_save_restart_restore_is_a_prefix_hit_with_the_cold_tokens(name):
    a = Server(MAKERS[name])
    try:
        assert a.call("/slots/0?action=save", {"filename": "s.bin"})[0] == 400          # nothing kept yet: empty slot
        cold, c0 = a.complete()
        held = a.eng.kept[-1][0] if hasattr(a.eng, "kept") else a.eng.sid
        a.eng.pool.sess[held]["ex"].rope_delta = 5                    # an M-RoPE delta is NOT restored from a slot: the next request sets it
        code, out = a.call("/slots/0?action=save", {"filename": "s.bin"})
        assert code == 200 and out["id_slot"] == 0 and out["filename"] == "s.bin" and out["n_saved"] > 0, out
        n_saved = out["n_saved"]
        assert a.call("/slots")[1][0]["n_past"] > 0
    finally:
        a.close()
    b = Server(MAKERS[name])                                         # the restart
    try:
        code, out = b.call("/slots/0?action=restore", {"filename": "s.bin"})
        assert code == 200 and out["n_restored"] == n_saved, out
        assert getattr(b.eng.pool.sess[b.eng.sid]["ex"], "rope_delta", 0) == 0 and "rope_delta" not in b.eng.pool.sess[b.eng.sid]
        warm, c1 = b.complete(PROMPT + MORE)                         # the conversation goes on from the restored slot
        assert c0 == 0 and c1 == n_saved, (c1, n_saved)
        b.call("/slots/0?action=erase")
        ref, c2 = b.complete(PROMPT + MORE)                          # the same request cold (an erased slot prefills everything)
        assert c2 == 0 and warm == ref
        code, out = b.call("/slots/0?action=erase")
        assert code == 200 and set(out) == {"id_slot", "n_erased"} and out["n_erased"] > 0, out
        assert b.call("/slots")[1][0]["n_past"] == 0
    finally:
        b.close()


def test_errors_are_400_and_the_server_stays_up(tmp_path, monkeypatch):
    a = Server(MAKERS["graph"])
    try:
        a.complete()
        for body, q in (({"filename": "../x"}, "save"), ({"filename": ".hidden"}, "save"), ({"filename": "a/b"}, "restore"), ({}, "save"),
                        ({"filename": "nope"}, "restore"), ({"filename": "x"}, "bogus")):
            code, out = a.call(f"/slots/0?action={q}", body)
            assert code == 400 and out["error"]["message"], (body, q, out)
        assert not (tmp_path / "x").exists() and not (tmp_path / "slots" / ".hidden").exists()
        code, out = a.call("/slots/0?action=save", {"filename": str(tmp_path / "escape")})   # an absolute name would leave the slot directory
        assert code == 400 and not (tmp_path / "escape").exists()
        assert a.call("/slots/1?action=erase")[0] == 400
        assert a.call("/slots/0?action=save", {"filename": "ok"})[0] == 200
        monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")                  # another KV format = another namespace: refused, the message says why
        code, out = a.call("/slots/0?action=restore", {"filename": "ok"})
        assert code == 400 and "env" in out["error"]["message"], out
        monkeypatch.delenv("KYOJIN_KV_BITS")
        p = tmp_path / "slots" / "ok"
        raw = bytearray(p.read_bytes())
        raw[-3] ^= 0xFF                                              # one flipped bit in the data: crc mismatch, 400
        p.write_bytes(bytes(raw))
        assert a.call("/slots/0?action=restore", {"filename": "ok"})[0] == 400
        p.write_bytes(p.read_bytes()[:-9])                           # torn file: 400, nothing restored
        assert a.call("/slots/0?action=restore", {"filename": "ok"})[0] == 400
        assert a.complete()[0]                                       # still serving
    finally:
        a.close()


def test_routes_absent_without_slot_save_path(monkeypatch):
    monkeypatch.delenv("KYOJIN_SLOT_SAVE_PATH")
    a = Server(MAKERS["graph"])
    try:
        assert a.call("/slots")[0] == 404 and a.call("/slots/0?action=erase")[0] == 404
    finally:
        a.close()


def test_slot_file_is_the_tier_format_written_atomically(tmp_path, monkeypatch):
    a = Server(MAKERS["graph"])
    try:
        a.complete()
        calls = []
        real = os.replace
        monkeypatch.setattr(K.os, "replace", lambda x, y: (calls.append(os.path.basename(y)), real(x, y)))
        assert a.call("/slots/0?action=save", {"filename": "f"})[0] == 200
        assert calls == ["f"]
        head, _ = K.read_file(str(tmp_path / "slots" / "f"))
        assert head["kind"] == "slot" and head["n"] == len(head["ids"]) and head["ns"] == slot_files.slot_namespace(a.eng)[0]
    finally:
        a.close()


@pytest.mark.parametrize("name", ["graph", "batch"])
def test_unrelated_prompt_after_restore_is_served_cold_and_right(name):
    """a restored state the next prompt does not share: the decoder must reset it (it never ran on this engine: its 'fresh state' flag was wrong)"""
    other = "zq " * 120
    a = Server(MAKERS[name])
    try:
        a.complete()
        a.call("/slots/0?action=save", {"filename": "s"})
        ref = a.complete(other)
    finally:
        a.close()
    b = Server(MAKERS[name])
    try:
        assert b.call("/slots/0?action=restore", {"filename": "s"})[0] == 200
        assert b.complete(other) == (ref[0], 0)
    finally:
        b.close()
