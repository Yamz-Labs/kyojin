# SPDX-License-Identifier: MIT
"""Unit tests for the built-in Kyojin V2 live telemetry dashboard (/ui)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import types
import urllib.request

import pytest

from kyojin_core.server.app import App
from kyojin_core.server.dashboard import DASHBOARD_HTML
from kyojin_core.ux import top


def test_dashboard_html_valid_and_zero_deps():
    text = DASHBOARD_HTML.decode("utf-8")
    assert "<!DOCTYPE html>" in text
    assert "KYOJIN V2" in text
    assert "/health" in text and "/v1/stats" in text
    assert "https://" not in text and "http://" not in text  # strictly zero external CDN deps


def test_the_vision_badge_reads_what_health_sends():
    """/health sends null without a tower, else Vision.info(): it has no "enabled" key, so the badge said OFF on every vision model"""
    from kyojin_core.vision.base import Vision
    info = Vision(type("Tower", (), {"image_token_id": 1})()).info()
    text = DASHBOARD_HTML.decode("utf-8")
    assert "enabled" not in info and "h.vision?'ON':'OFF'" in text and "h.vision.enabled" not in text


def test_http_serves_dashboard_on_root_and_ui():
    from kyojin_core.server.http import make_server

    class _DummyEngine:
        ctx = 32768
        def status(self):
            return {"device": "cpu", "ctx": 32768, "native": True}

    class _DummyFamily:
        name = "test"

    class _DummyApp:
        model_id = "test-model"
        owned_by = "kyojin"
        t0 = 0.0
        engine = _DummyEngine()
        family = _DummyFamily()
        def stats(self):
            return {"requests": 0, "completion_tokens": 0}
        def sampling_effective(self):
            return {}
        def vision_info(self):
            return {"enabled": False}

    srv = make_server(_DummyApp(), "127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for path in ("/", "/ui"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as resp:
                assert resp.status == 200
                assert "text/html" in resp.headers.get("Content-Type", "")
                body = resp.read()
                assert body == DASHBOARD_HTML
    finally:
        srv.shutdown()
        srv.server_close()


def _real_app(prefix=None):
    """the real App.stats() / Metrics over an engine that reports what Engine.status() does"""
    engine = types.SimpleNamespace(status=lambda: {"slots": 2, "decoding": 0}, max_step_gap=None, stats={}, spec_policy_last=None, prefix=prefix)
    app = App.__new__(App)
    from kyojin_core.server.metrics import Metrics
    app.engine, app.t0, app.count, app.request_errors, app.identity, app.memguard = engine, time.time(), 3, 0, None, None
    app.metrics = Metrics("m")
    app.vision_info = lambda: None
    app.defaults, app.sampling_sources = {}, {}                      # no flag, no pack default: greedy
    return app


def _running(app, n_gen, age=2.0):
    slot = app.metrics.begin()
    slot["handle"] = types.SimpleNamespace(session=types.SimpleNamespace(n_prompt=10, n_gen=n_gen, t_first=time.perf_counter() - age))
    return slot


def test_stats_sends_every_counter_the_page_and_top_read():
    app = _real_app(prefix=types.SimpleNamespace(entries={1: 0, 2: 0}, resident=[0]))
    done = app.metrics.begin()
    app.metrics.observe({"prompt_tokens": 100, "cached_tokens": 40, "queue_s": 0.0, "ttft_s": 0.5, "total_s": 1.5}, 20, "stop", done)
    app.metrics.end(done)
    _running(app, 21)
    s = app.stats()
    assert (s["completion_tokens"], s["prompt_tokens"], s["cached_tokens"]) == (41, 100, 40)
    assert s["active_requests"] == 1 and s["prefix_cache_entries"] == 3 and s["prefill_tok_s"] == 120.0
    assert 9.0 < s["decode_tok_s"] <= 10.0
    assert s["slots"] == 2 and s["requests"] == 3 and s["request_errors"] == 0 and "uptime_s" in s
    frame = top.format_frame({"model": "m"}, s, top.TopState(), color=False)
    assert "active 1" in frame and "out 41" in frame and "cached 40" in frame and "reuse 40%" in frame


def test_stats_of_an_idle_engine_without_a_prefix_cache():
    s = _real_app().stats()
    assert s["completion_tokens"] == 0 and s["decode_tok_s"] == 0.0 and s["active_requests"] == 0
    assert "prefix_cache_entries" not in s


def test_the_token_counter_never_counts_twice_nor_drops_a_stopped_reply():
    app = _real_app()
    slot = _running(app, 8)
    app.metrics.observe({}, 8, "stop", slot)                # counted, and the HTTP handler has not left yet
    assert app.stats()["completion_tokens"] == 8
    app.metrics.end(slot)
    gone = _running(app, 5)
    app.metrics.end(gone)                                   # the client left: no observe
    assert app.stats()["completion_tokens"] == 13 and app.stats()["active_requests"] == 0


def test_a_request_not_yet_submitted_breaks_neither_stats_nor_metrics():
    app = _real_app()
    app.metrics.begin()                                     # still rendering: handle is None
    assert app.stats()["active_requests"] == 1
    engine = types.SimpleNamespace(status=lambda: {"slots": 1}, ctx=100)
    assert b"llamacpp:kv_cache_usage_ratio 0" in app.metrics.render(engine)


def _chat_js() -> str:
    scripts = re.findall(r"<script>(.*?)</script>", DASHBOARD_HTML.decode("utf-8"), re.S)
    return next(js for js in scripts if "chatForm" in js)


def test_the_chat_box_is_on_the_page_and_never_writes_html():
    text = DASHBOARD_HTML.decode("utf-8")
    for ident in ("chatLog", "chatForm", "chatInput", "chatStop", "chatNew"):
        assert f'id="{ident}"' in text
    js = _chat_js()
    assert "/v1/chat/completions" in js and "AbortController" in js
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", js)


_DOM = r"""
const ids={};
class Node{
  constructor(){this.children=[];this.on={};this.text='';this.value='';this.disabled=false;this.className='';}
  set textContent(v){this.text=String(v);this.children=[];}
  get textContent(){return this.text+this.children.map(c=>c.textContent).join('|');}
  set innerHTML(v){throw new Error('innerHTML used');}
  appendChild(n){this.children.push(n);return n;}
  addEventListener(k,f){this.on[k]=f;}
}
globalThis.document={getElementById:i=>ids[i]||(ids[i]=new Node()),createElement:()=>new Node()};
const sent=[];
const sse=d=>'data: '+JSON.stringify({choices:[{delta:d}]})+'\n\n';
globalThis.fetch=async(url,opt)=>{
  sent.push(JSON.parse(opt.body).messages);
  const whole=Buffer.from(': waiting\n\n'+sse({reasoning_content:'hm'})+sse({content:'<img src=x> é'})+sse({content:' <b>'}));
  const cut=whole.indexOf(Buffer.from('é'))+1;          // a read boundary inside a character and inside a line
  const parts=[whole.subarray(0,cut),whole.subarray(cut)];
  const hang=sent.length===2;
  return {ok:true,body:{getReader:()=>({read:()=>{
    if(parts.length)return Promise.resolve({done:false,value:parts.shift()});
    if(!hang)return Promise.resolve({done:true});
    return new Promise((_,no)=>opt.signal.addEventListener('abort',()=>{const e=new Error('x');e.name='AbortError';no(e);}));
  }})}};
};
"""

_DRIVE = r"""
const tick=()=>new Promise(r=>setTimeout(r,20));
const submit=async t=>{ids.chatInput.value=t;ids.chatForm.on.submit({preventDefault(){}});await tick();};
(async()=>{
  await submit('one');
  const first={shown:ids.chatLog.children[1].textContent,sendOff:ids.chatSend.disabled};
  await submit('two');
  const during={sendOff:ids.chatSend.disabled,stopOff:ids.chatStop.disabled};
  ids.chatStop.on.click();await tick();
  const stopped={shown:ids.chatLog.children[3].textContent,sendOff:ids.chatSend.disabled,stopOff:ids.chatStop.disabled};
  await submit('three');
  ids.chatNew.on.click();
  console.log(JSON.stringify({first,during,stopped,sent:sent[2],cleared:ids.chatLog.textContent}));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page script")
def test_the_chat_script_streams_stops_and_keeps_model_text_as_text():
    out = subprocess.run(["node", "-e", _DOM + _chat_js() + _DRIVE], capture_output=True, text=True, timeout=30, check=True)
    r = json.loads(out.stdout)
    assert r["first"] == {"shown": "thinking|hm|<img src=x> é <b>", "sendOff": False}
    assert r["during"] == {"sendOff": True, "stopOff": False}
    assert r["stopped"] == {"shown": "thinking|hm|<img src=x> é <b>|stopped", "sendOff": False, "stopOff": True}
    assert [m["role"] for m in r["sent"]] == ["user", "assistant", "user", "assistant", "user"]
    assert r["cleared"] == ""
