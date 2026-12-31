"""A web page must not use the local server; the programs, the /ui page and a tunnel must (server/web_origin.py)."""
import http.client
import json
import threading

import pytest

from kyojin_core.server import App, make_server
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily

TUNNEL = "x.trycloudflare.com"


@pytest.fixture
def ask():
    app = App(FakeEngine(ctx=4096), ByteTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids={1}, log=lambda *_: None)
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def go(method, path, **headers):
        c = http.client.HTTPConnection(*srv.server_address[:2], timeout=10)
        body = json.dumps({"prompt": "hi"}) if method == "POST" else None
        c.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
        r = c.getresponse()
        out = r.status, r.read().decode()
        c.close()
        return out
    yield go
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("headers,status", [
    ({}, 200),
    ({"Host": TUNNEL}, 200),
    ({"Host": "host.docker.internal:8080"}, 200),
    ({"Origin": "https://evil.example", "Content_Type": "text/plain", "Sec_Fetch_Site": "cross-site"}, 403),
    ({"Origin": "https://evil.example"}, 403),
    ({"Origin": "null"}, 403),
    ({"Origin": "http://6.6.6.6"}, 403),
    ({"Origin": "http://evil.example:8080", "Host": "evil.example:8080"}, 403),
    ({"Origin": "http://localhost.evil.example"}, 403),
    ({"Origin": "http://[bad"}, 403),
    ({"Origin": "http://localhost:3000"}, 200),
    ({"Origin": "http://127.0.0.1:8080"}, 200),
    ({"Origin": "http://tauri.localhost"}, 200),
    ({"Origin": "chrome-extension://abcdef"}, 200),
    ({"Origin": "vscode-webview://abcdef"}, 200),
    ({"Origin": "app://obsidian.md"}, 200),
    ({"Origin": "file://"}, 200),
    ({"Origin": "http://mymac.local:8080", "Host": "mymac.local:8080"}, 200),
    ({"Origin": "http://10.0.0.5:8080", "Host": "10.0.0.5:8080"}, 200),
    ({"Origin": f"https://{TUNNEL}", "Host": TUNNEL, "Sec_Fetch_Site": "same-origin"}, 200),
    ({"Origin": "https://evil.example", "Host": TUNNEL, "Sec_Fetch_Site": "cross-site"}, 403),
])
def test_post(ask, headers, status):
    assert ask("POST", "/tokenize", **headers)[0] == status


@pytest.mark.parametrize("path,headers,status", [
    ("/health", {}, 200),
    ("/health", {"Host": "mymac"}, 200),
    ("/health", {"Host": "mymac.local:8080"}, 200),
    ("/health", {"Host": "[::1]:8080"}, 200),
    ("/health", {"Host": "10.0.0.5:8080"}, 200),
    ("/health", {"Host": "evil.example:8080"}, 403),
    ("/health", {"Host": "evil.example."}, 403),
    ("/v1/stats", {"Host": "evil.example:8080"}, 403),
    ("/metrics", {"Host": "evil.example:8080"}, 403),
    ("/slots", {"Host": "evil.example:8080"}, 403),
    ("/admin/flags", {"Host": "evil.example:8080"}, 403),
    ("/v1/models", {"Host": TUNNEL}, 200),
    ("/ui", {"Host": TUNNEL}, 200),
    ("/v1/stats", {"Host": TUNNEL, "Sec_Fetch_Site": "same-origin"}, 200),
    ("/v1/stats", {"Host": TUNNEL, "Sec_Fetch_Site": "none"}, 200),
])
def test_get(ask, path, headers, status):
    assert ask("GET", path, **headers)[0] == status


def test_the_refusal_names_the_setting_and_the_setting_lifts_it(ask, monkeypatch):
    page = {"Origin": "http://ai.corp.example", "Host": "ai.corp.example"}
    status, text = ask("POST", "/tokenize", **page)
    assert status == 403 and "KYOJIN_ALLOWED_HOSTS=ai.corp.example" in json.loads(text)["error"]["message"]
    for value in ("ai.corp.example", "other.example, https://ai.corp.example/", "*"):
        monkeypatch.setenv("KYOJIN_ALLOWED_HOSTS", value)
        assert ask("POST", "/tokenize", **page)[0] == 200 and ask("GET", "/v1/stats", Host="ai.corp.example")[0] == 200
    monkeypatch.setenv("KYOJIN_ALLOWED_HOSTS", "other.example")
    assert ask("POST", "/tokenize", **page)[0] == 403
