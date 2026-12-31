# SPDX-License-Identifier: MIT
"""Regression tests for Round 1 / Cold-Audit R2 fixes (CPU-only, fast)."""
from __future__ import annotations

import collections
import json
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kyojin_core.chat.events import split_events
from kyojin_core.chat.glm import HY4_SUFFIX, GlmParser, Hy4Parser
from kyojin_core.chat.mistral5 import Mistral5Family, Mistral5Parser
from kyojin_core.chat.qwen import QwenParser
from kyojin_core.engine import kv_budget, scheduler as S
from kyojin_core.server.anthropic_routes import _strip_billing_system
from kyojin_core.server.structured import ConstrainedPick, Grammar, Machine, Vocab, compile_schema
from kyojin_core.spec.policy import AdaptGate
from kyojin_core.ux.connect import Endpoints, hermes_snippet, merge_hermes
from kyojin_core.vision.base import Plan, Prepared, Span, Vision, VisionOut, encode_need
from kyojin_core.vision.image_cache import ImageCache


_WRITE_TOOL = [{
    "type": "function",
    "function": {
        "name": "write_file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
}]


# ------------------------------------------------------------------ R2 #1: tool close tag inside argument
def test_qwen_xml_and_json_tool_close_tag_inside_arg():
    qxml = lambda p, c: (
        f"<tool_call>\n<function=write_file>\n<parameter=path>\n{p}\n</parameter>\n"
        f"<parameter=content>\n{c}\n</parameter>\n</function>\n</tool_call>"
    )
    raw = qxml("/a.txt", "see </tool_call> here") + "\n" + qxml("/b.txt", "second")
    for chunks in ([raw], list(raw)):
        p = QwenParser(False, _WRITE_TOOL, True)
        ev = []
        for ch in chunks:
            ev += p.feed(ch)
        ev += p.finish()
        m = split_events(ev)
        assert not m["content"]
        assert len(m["tool_calls"]) == 2
        assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"path": "/a.txt", "content": "see </tool_call> here"}
        assert json.loads(m["tool_calls"][1]["function"]["arguments"]) == {"path": "/b.txt", "content": "second"}

    qjson = lambda p, c: "<tool_call>\n" + json.dumps({"name": "write_file", "arguments": {"path": p, "content": c}}) + "\n</tool_call>"
    p = QwenParser(False, _WRITE_TOOL, True)
    m = split_events(p.feed(qjson("/a.txt", "see </tool_call> here") + "\n" + qjson("/b.txt", "second")) + p.finish())
    assert not m["content"] and len(m["tool_calls"]) == 2
    assert json.loads(m["tool_calls"][0]["function"]["arguments"])["content"] == "see </tool_call> here"


def test_glm_and_hy4_tool_close_tag_inside_arg():
    gxml = lambda p, c: f"<tool_call>write_file<arg_key>path</arg_key><arg_value>{p}</arg_value><arg_key>content</arg_key><arg_value>{c}</arg_value></tool_call>"
    p = GlmParser(False, True, _WRITE_TOOL)
    m = split_events(p.feed(gxml("/a.txt", "see </tool_call> here") + gxml("/b.txt", "second")) + p.finish())
    assert not m["content"] and len(m["tool_calls"]) == 2
    assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"path": "/a.txt", "content": "see </tool_call> here"}

    s = HY4_SUFFIX
    hxml = lambda p, c: f"<tool_call{s}>write_file<arg_key{s}>path</arg_key{s}><arg_value{s}>{p}</arg_value{s}><arg_key{s}>content</arg_key{s}><arg_value{s}>{c}</arg_value{s}></tool_call{s}>"
    p = Hy4Parser(False, True, _WRITE_TOOL)
    m = split_events(p.feed(f"<tool_calls{s}>" + hxml("/a.txt", f"see </tool_calls{s}> and </tool_call{s}>") + hxml("/b.txt", "second") + f"</tool_calls{s}>") + p.finish())
    assert len(m["tool_calls"]) == 2
    assert f"</tool_calls{s}>" in json.loads(m["tool_calls"][0]["function"]["arguments"])["content"]


def test_mistral5_tool_close_tag_inside_arg():
    m5 = lambda p, c: f'[TOOL_CALLS]write_file[ARGS]{json.dumps({"path": p, "content": c}, ensure_ascii=False)}'
    raw = "[THINK]hm[/THINK]Ok." + m5("/a.txt", "see [TOOL_CALLS] here") + m5("/b.txt", "second")
    for chunks in ([raw], list(raw)):
        p = Mistral5Parser(_WRITE_TOOL, True)
        ev = []
        for ch in chunks:
            ev += p.feed(ch)
        ev += p.finish()
        m = split_events(ev)
        assert m["content"] == "Ok." and len(m["tool_calls"]) == 2
        assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"path": "/a.txt", "content": "see [TOOL_CALLS] here"}
        assert json.loads(m["tool_calls"][1]["function"]["arguments"]) == {"path": "/b.txt", "content": "second"}


# ------------------------------------------------------------------ R2 #2, #11, Small #3: structured.py
class _TinyTok:
    all_special_ids = {0}
    _toks = {0: "<eos>", 1: "{", 2: "}", 3: '"', 4: ":", 5: ",", 6: "a", 7: "1", 8: "[", 9: "]", 10: " ", 11: '{"', 12: "c"}

    def decode(self, ids):
        return "".join(self._toks[i] for i in ids)


def _machine(schema):
    defs = {}
    return Machine(compile_schema(schema, defs), defs)


def test_structured_empty_closed_object_refuses_quote_without_error():
    m = _machine({"type": "object", "properties": {}, "additionalProperties": False})
    v = Vocab(_TinyTok(), 13, {0})
    g = Grammar(m, v)
    st = g.advance(m.start(), 1)  # "{"
    assert st is not None
    assert g.advance(st, 3) is None  # '"' refused cleanly, no TypeError
    assert g.advance(st, 2) is not None  # "}" accepted


def test_structured_root_ref_and_required_without_properties():
    v = Vocab(_TinyTok(), 13, {0})
    g_ref = Grammar(_machine({"type": "object", "properties": {"c": {"type": "array", "items": {"$ref": "#"}}}, "required": ["c"]}), v)
    st = g_ref.m.start()
    for ch in '{"c":[]}':
        st = g_ref.m.step(st, ch)
        assert st
    assert g_ref.m.accepting(st)

    g_req = Grammar(_machine({"type": "object", "required": ["a"]}), v)
    st = g_req.m.start()
    for ch in '{"a":"a"}':
        st = g_req.m.step(st, ch)
        assert st
    assert g_req.m.accepting(st)


def test_structured_greedy_fastpath_skips_mask_when_argmax_valid(monkeypatch):
    torch = pytest.importorskip("torch")
    v = Vocab(_TinyTok(), 13, {0})
    g = Grammar(_machine({"type": "object", "properties": {"a": {"type": "integer"}}}), v)
    calls = {"mask": 0}
    orig_cached = g.cached_mask

    def spy(*a, **kw):
        calls["mask"] += 1
        return orig_cached(*a, **kw)

    monkeypatch.setattr(g, "cached_mask", spy)
    pick = ConstrainedPick(g, NS(greedy=True), None)
    vec = torch.zeros(13, dtype=torch.float32)
    vec[1] = 10.0  # "{" is valid at start
    assert pick(vec) == 1
    assert calls["mask"] == 0
    # Speculative verify fast-path: valid raw argmax skips mask too
    logits = torch.zeros((2, 13), dtype=torch.float32)
    logits[0, 3] = 10.0  # '"' valid after '{'
    logits[1, 6] = 10.0  # 'a' valid after '{"'
    assert pick.verify(logits, [3]) == [3, 6]
    assert calls["mask"] == 0
    # Premature EOS must NOT bypass mask (must be refused while JSON is incomplete)
    vec_eos = torch.zeros(13, dtype=torch.float32)
    vec_eos[0] = 100.0  # <eos>
    vec_eos[3] = 5.0    # '"' closes key "a"
    assert pick(vec_eos) == 3
    assert calls["mask"] == 1


# ------------------------------------------------------------------ R2 #4: kv_budget eviction stops at fits(reuse)
def test_kv_budget_eviction_stops_when_reuse_fits():
    mib = 1 << 20
    free = [4046 * mib]  # 50 MiB short of 4096 MiB margin
    victims = [10, 11, 12, 13]
    evicted = []

    def evict_one(spare):
        for sid in list(victims):
            if sid not in spare:
                victims.remove(sid)
                evicted.append(sid)
                free[0] += 1800 * mib
                return True
        return False

    ops = NS(
        evict=True,
        free=lambda: free[0],
        dev_free=lambda: free[0],
        cached=lambda: 0,
        reclaimable=lambda: len(victims) * 1800 * mib,
        kept=lambda: len(victims) + 1,
        spare=lambda: [99],
        in_place=lambda: True,
        held=lambda: 10000 * mib,
        evict_one=evict_one,
        reset_solo=lambda: False,
        flush=lambda: None,
        running=lambda: False,
        note=lambda *a: None,
        trace=lambda *a: None,
    )
    ok = kv_budget.admit_ladder(need=10000 * mib, kv=10000 * mib, hard=0, fixed=0, owed_fix=0, margin=4096 * mib, ops=ops)
    assert ok is True
    assert evicted == [10]


# ------------------------------------------------------------------ R2 #5: scheduler backfill does not starve behind coalesce hold
def test_scheduler_backfill_skips_starvation_cap_on_coalesce_hold(monkeypatch):
    class _E(S.PrefillCuts, S.EngineLifecycleMixin):
        nslots = 8

        def __init__(self):
            self.q = collections.deque()
            self.stats = collections.Counter()
            self._lanes_set = None
            self.ctl = ()
            self.act = {}

        def _admit_allow(self, r):
            return not self._coalesce_hold(r) and self._kv_cap_ok(r)

    clock = [0.0]
    monkeypatch.setattr(S, "time", NS(monotonic=lambda: clock[0], perf_counter=lambda: clock[0]))
    req = lambda ids: NS(ids=ids, cached=0, rope=None, handle=NS(cancelled=threading.Event()))
    e = _E()
    long = list(range(10, 200_010))
    e.act[1] = NS(s=req(long), off=8192, nxt=None, coal=0, coal_marked=False)
    e.q.append(req(long[:190_000] + [1, 2, 3]))
    for k in range(3):
        e.q.append(req([500_000 + k] * 2000))
    for t in (0.0, 31.0, 120.0):
        clock[0] = t
        if len(e.q) < 4:
            e.q.append(req([700_000 + int(t)] * 2000))
        got = e._next_request()
        assert got is not None and len(got.ids) == 2000


# ------------------------------------------------------------------ R2 #6: vision encode_need
def test_vision_encode_need_uncached_then_cached():
    class _DummyTower:
        image_token_id = 999

        def encode(self, prep):
            return VisionOut(np.zeros((prep.n_tokens, 4), np.float32))

    v = Vision(_DummyTower(), cache=ImageCache())
    pl = Plan(b"k1", Prepared(np.zeros((4096, 3), np.float32), (1, 64, 64), 1024, b"k1"), (1 << 30,))
    sp = Span(10, pl, v)
    assert not v.is_cached(b"k1")
    assert encode_need([sp], 0, 5) == 0
    assert encode_need([sp], 0, 20) >= (2 << 30)
    v.out(pl)
    assert v.is_cached(b"k1")
    assert encode_need([sp], 0, 20) == 0


# ------------------------------------------------------------------ R2 #7: AdaptGate.keeps(N) preserves N-1 win
def test_adapt_gate_keeps_when_n_minus_1_wins():
    g = AdaptGate({})
    g.ad[2] = {"win": True, "probed": True, "t_plain": 0.01}
    g.ad[3] = {"win": False, "probed": True, "t_plain": 0.012}
    g.ad[8] = {"win": False, "probed": True, "t_plain": 0.025}
    assert g.keeps(3) is True
    assert g.keeps(8) is False


# ------------------------------------------------------------------ R2 #9: Anthropic billing header stripped
def test_anthropic_strip_billing_system():
    blocks = [
        {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=abcd"},
        {"type": "text", "text": "You are Claude Code."},
    ]
    out = _strip_billing_system(blocks)
    assert len(out) == 1 and out[0]["text"] == "You are Claude Code."
    assert _strip_billing_system("x-anthropic-billing-header: foo\nReal prompt") == "Real prompt"


# ------------------------------------------------------------------ R2 #10: Mistral 5 lead cut shares tools block
def test_mistral5_lead_cut_shares_tools_across_conversations():
    mf = Mistral5Family(None, "/tmp")
    sys_msg = {"role": "system", "content": "You are a helpful coding assistant." * 5}
    r1 = mf.render({"messages": [sys_msg, {"role": "user", "content": "Task alpha"}], "tools": _WRITE_TOOL})
    r2 = mf.render({"messages": [sys_msg, {"role": "user", "content": "Task beta"}], "tools": _WRITE_TOOL})
    shared = {str(c) for c in r1.cut_texts} & {str(c) for c in r2.cut_texts}
    assert max((len(x) for x in shared), default=0) > 300


# ------------------------------------------------------------------ R2 #12: merge_hermes column-0 and PyYAML key order
def test_merge_hermes_column0_and_sorted_keys():
    yaml = pytest.importorskip("yaml")
    ep1 = Endpoints("http://127.0.0.1:8000", "http://127.0.0.1:8000/v1", "http://127.0.0.1:8000/v1/messages")
    col0 = yaml.safe_dump({"custom_providers": [{"name": "Other", "base_url": "http://x/v1"}], "model": "other"})
    m1 = merge_hermes(col0, hermes_snippet(ep1, "my-model", "kyojin", 524288))
    d1 = yaml.safe_load(m1)
    assert [p["name"] for p in d1["custom_providers"]] == ["Other", "Kyojin"]
    re_dumped = yaml.safe_dump(d1)  # base_url precedes name
    ep2 = Endpoints("http://127.0.0.1:9000", "http://127.0.0.1:9000/v1", "http://127.0.0.1:9000/v1/messages")
    m2 = merge_hermes(re_dumped, hermes_snippet(ep2, "my-model", "kyojin", 262144))
    d2 = yaml.safe_load(m2)
    assert len(d2["custom_providers"]) == 2
    ky = next(p for p in d2["custom_providers"] if p["name"] == "Kyojin")
    assert ky["base_url"] == "http://127.0.0.1:9000/v1" and ky["models"]["my-model"]["context_length"] == 262144


# ------------------------------------------------------------------ Cold-Audit R3 regression tests
def test_r3_value_close_tags_and_muse_eom_and_mistral_html_s():
    from kyojin_core.chat.ds41_parse import DSML, StreamParser as Ds41Parser
    from kyojin_core.chat.muse import MuseParser

    # Qwen / GLM / HY4 / DS4.1 / Muse: value close tag inside argument value
    q = "<tool_call>\n<function=write_file>\n<parameter=path>\n/a\n</parameter>\n<parameter=content>\nfoo </parameter> bar\n</parameter>\n</function>\n</tool_call>"
    m = split_events(QwenParser(False, _WRITE_TOOL, True).feed(q) + [])
    assert json.loads(m["tool_calls"][0]["function"]["arguments"])["content"] == "foo </parameter> bar"

    g = "<tool_call>write_file<arg_key>path</arg_key><arg_value>/a</arg_value><arg_key>content</arg_key><arg_value>foo </arg_value> bar</arg_value></tool_call>"
    p = GlmParser(False, True, _WRITE_TOOL)
    m = split_events(p.feed(g) + p.finish())
    assert json.loads(m["tool_calls"][0]["function"]["arguments"])["content"] == "foo </arg_value> bar"

    ds = (f"<{DSML} calls>\n<{DSML} invoke name=\"write_file\">\n"
          f"<{DSML} parameter name=\"path\" string=\"true\">/a</{DSML} parameter>\n"
          f"<{DSML} parameter name=\"content\" string=\"true\">foo </{DSML} parameter> bar</{DSML} parameter>\n"
          f"</{DSML} invoke>\n</{DSML} calls>")
    p = Ds41Parser(False, True, _WRITE_TOOL)
    m = split_events(p.feed(ds) + p.finish())
    assert json.loads(m["tool_calls"][0]["function"]["arguments"])["content"] == "foo </｜DSML｜ parameter> bar"

    mu = ' to=write_file<|message|><atem:function_calls><atem:invoke name="write_file"><atem:parameter name="path">/a</atem:parameter><atem:parameter name="content">hi <|eom|> and </atem:parameter> bye</atem:parameter></atem:invoke></atem:function_calls><|eot|>'
    p = MuseParser(False, _WRITE_TOOL, True)
    m = split_events(p.feed(mu) + p.finish())
    assert json.loads(m["tool_calls"][0]["function"]["arguments"])["content"] == "hi <|eom|> and </atem:parameter> bye"

    # R3 #2: Mistral HTML </s> stays in text and tool args
    p = Mistral5Parser(_WRITE_TOOL, True)
    m = split_events(p.feed("<s>old</s> kept") + p.finish())
    assert m["content"] == "<s>old</s> kept"


def test_r3_glm_effort_none_and_tool_name_resolution():
    from kyojin_core.chat.ds41_parse import DSML, StreamParser as Ds41Parser
    from kyojin_core.chat.glm import GlmFamily

    fam = GlmFamily(NS(chat_template=None), "", None, {"reasoning_effort": "none"})
    r = fam.render({"messages": [{"role": "user", "content": "hi"}]})
    assert not r.thinking_first and r.prompt.endswith("<think></think>")

    # R3 #4: qualified tool name (write_file.run -> write_file) on GLM and DS4.1
    p = GlmParser(False, True, _WRITE_TOOL)
    m = split_events(p.feed("<tool_call>write_file.run<arg_key>path</arg_key><arg_value>/a</arg_value><arg_key>content</arg_key><arg_value>x</arg_value></tool_call>") + p.finish())
    assert m["tool_calls"][0]["function"]["name"] == "write_file"

    p = Ds41Parser(False, True, _WRITE_TOOL)
    ds = f"<{DSML} calls><{DSML} invoke name=\"write_file.run\"><{DSML} parameter name=\"path\" string=\"true\">/a</{DSML} parameter></{DSML} invoke></{DSML} calls>"
    m = split_events(p.feed(ds) + p.finish())
    assert m["tool_calls"][0]["function"]["name"] == "write_file"


def test_r3_prefix_cache_evict_one_reserves_heads_and_engram_qk_ssd_reads():
    from kyojin_core.engine.prefix_cache import PrefixCache
    from kyojin_core.graph.exec import Executor

    # R3 #9: evict_one preserves active heads for last
    pc = PrefixCache(None, 256, 10**12, max_entries=64)
    for k, b in (((1000, "sys"), 10), ((40000, "chatA"), 400), ((50000, "chatB"), 500)):
        pc.entries[k] = (None, b, None)
        pc.bytes += b
    pc.reuse[(1000, "sys")] = 8
    pc.evict_one(None)
    assert [k[1] for k in pc.entries] == ["sys", "chatB"]                   # leaf evicted first, sys head spared

    # R3 #10: engram_qk detected by ssd_row_reads via CATALOG.stateful == "ngram"
    ex = object.__new__(Executor)
    ex.g = NS(nodes=[NS(block="engram_qk", weights={"table": "w_tbl"})])
    ex.w = lambda name: NS(prefetch=lambda *a: None)
    assert ex.ssd_row_reads() is True


def test_r3_missing_closing_tag_does_not_corrupt_following_calls():
    """Opus audit #1: a missing </function> / </tool_call> / </invoke> must not merge two tool calls into one."""
    from kyojin_core.chat.ds41_parse import DSML, StreamParser as Ds41Parser

    # Qwen: missing </function> on single call
    q1 = "<tool_call>\n<function=write_file>\n<parameter=path>\n/a\n</parameter>\n</tool_call>"
    p = QwenParser(False, _WRITE_TOOL, True)
    m = split_events(p.feed(q1) + p.finish())
    assert len(m["tool_calls"]) == 1 and json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"path": "/a"}

    # Qwen: missing </function> before a second call -> two clean calls, never merged
    q2 = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\n/a\n</parameter>\n</tool_call>\n"
        "<tool_call>\n<function=write_file>\n<parameter=path>\n/b\n</parameter>\n</function>\n</tool_call>"
    )
    p = QwenParser(False, _WRITE_TOOL, True)
    m = split_events(p.feed(q2) + p.finish())
    assert [json.loads(c["function"]["arguments"])["path"] for c in m["tool_calls"]] == ["/a", "/b"]

    # DS4.1: missing </invoke> before </calls>
    ds = f"<{DSML} calls><{DSML} invoke name=\"write_file\"><{DSML} parameter name=\"path\" string=\"true\">/a</{DSML} parameter></{DSML} calls>"
    p = Ds41Parser(False, True, _WRITE_TOOL)
    m = split_events(p.feed(ds) + p.finish())
    assert len(m["tool_calls"]) == 1 and json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"path": "/a"}


def test_r3_sampled_hit_drafter_ok_uses_sampled_gate():
    """Opus audit #2: _hit_drafter_ok must consult the sampled AdaptGate for sampled requests, not the greedy gate."""
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine

    eng = object.__new__(BatchGraphEngine)
    eng.nslots = 4
    eng.sid = 0
    eng._lanes_set = {1: NS(pick=NS(greedy=False), dr=None)}
    eng.q = []
    eng._company = lambda: False
    eng._batch_spec_ready = lambda: True
    eng._feed = lambda s: s.ids
    eng._reread_pays = lambda s, c: True
    eng.pool = NS(sess={0: {}, 1: {"dr": None}})
    g_greedy, g_sampled = AdaptGate({}), AdaptGate({})
    g_greedy.ad[2] = {"win": False, "probed": True, "t_plain": 0.01}
    g_sampled.ad[2] = {"win": True, "probed": True, "t_plain": 0.01}
    eng._bs_gates = {"adapt": g_greedy, "adapt_sampled": g_sampled}
    req = NS(ids=[1, 2, 3, 4], max_new=512)
    # Sampled gate won at width 2 -> long cached prefix without drafter must NOT be kept (returns False to re-prefill with drafter)
    sampled_pick = NS(greedy=False, sp=NS(temperature=0.8), grammar=None)
    assert eng._hit_drafter_ok((1, 10000), req, sampled_pick) is False
    # Greedy gate lost at width 2 -> greedy request keeps the long prefix without re-prefill
    eng._lanes_set = {1: NS(pick=None, dr=None)}
    assert eng._hit_drafter_ok((1, 10000), req, None) is True


def test_startup_growth_label_when_planned_probe_skipped():
    """planned=True with probe returning None must not stamp '(explicit -c)' in ctx_plan."""
    from kyojin_core.engine.startup import measure_growth
    g = measure_growth(65536, True, ["kv0"], 1100.0, 4096, 4096,
                       probe=lambda *a: None, probe_rows=lambda p: p, peak=lambda *a: None, peak_rows=lambda: 1)
    assert "explicit -c" not in g.basis and "explicit -c" not in g.t_basis
    assert "probe skipped" in g.basis and "probe skipped" in g.t_basis


def test_r4_missing_call_close_between_two_calls():
    """R4 #1: omitting call-close between two calls must still produce two clean calls across GLM, HY4, DS4.1, Muse, Qwen."""
    from kyojin_core.chat.ds41_parse import DSML, StreamParser as Ds41Parser
    from kyojin_core.chat.muse import MuseParser
    H = HY4_SUFFIX
    cases = [
        ("qwen", lambda: QwenParser(False, _WRITE_TOOL, True),
         "<tool_call>\n<function=write_file>\n<parameter=path>\n/a\n</parameter>\n<parameter=content>\none\n</parameter>\n</function>\n</tool_call>\n"
         "<tool_call>\n<function=write_file>\n<parameter=path>\n/b\n</parameter>\n<parameter=content>\ntwo\n</parameter>\n</function>\n</tool_call>"),
        ("qwen, both closing tags left out", lambda: QwenParser(False, _WRITE_TOOL, True),
         "<tool_call>\n<function=write_file>\n<parameter=path>\n/a\n</parameter>\n<parameter=content>\none\n</parameter>\n"
         "<tool_call>\n<function=write_file>\n<parameter=path>\n/b\n</parameter>\n<parameter=content>\ntwo\n</parameter>\n</function>\n</tool_call>"),
        ("glm", lambda: GlmParser(False, True, _WRITE_TOOL),
         "<tool_call>write_file<arg_key>path</arg_key><arg_value>/a</arg_value><arg_key>content</arg_key><arg_value>one</arg_value>"
         "<tool_call>write_file<arg_key>path</arg_key><arg_value>/b</arg_value><arg_key>content</arg_key><arg_value>two</arg_value></tool_call>"),
        ("hy4", lambda: Hy4Parser(False, True, _WRITE_TOOL),
         f"<tool_calls{H}><tool_call{H}>write_file<arg_key{H}>path</arg_key{H}><arg_value{H}>/a</arg_value{H}><arg_key{H}>content</arg_key{H}><arg_value{H}>one</arg_value{H}>"
         f"<tool_call{H}>write_file<arg_key{H}>path</arg_key{H}><arg_value{H}>/b</arg_value{H}><arg_key{H}>content</arg_key{H}><arg_value{H}>two</arg_value{H}></tool_call{H}></tool_calls{H}>"),
        ("ds41", lambda: Ds41Parser(False, True, _WRITE_TOOL),
         f"<{DSML} calls><{DSML} invoke name=\"write_file\"><{DSML} parameter name=\"path\" string=\"true\">/a</{DSML} parameter>"
         f"<{DSML} parameter name=\"content\" string=\"true\">one</{DSML} parameter>"
         f"<{DSML} invoke name=\"write_file\"><{DSML} parameter name=\"path\" string=\"true\">/b</{DSML} parameter>"
         f"<{DSML} parameter name=\"content\" string=\"true\">two</{DSML} parameter></{DSML} invoke></{DSML} calls>"),
        ("muse", lambda: MuseParser(False, _WRITE_TOOL, True),
         ' to=write_file<|message|><atem:function_calls><atem:invoke name="write_file"><atem:parameter name="path">/a</atem:parameter><atem:parameter name="content">one</atem:parameter>'
         '<atem:invoke name="write_file"><atem:parameter name="path">/b</atem:parameter><atem:parameter name="content">two</atem:parameter></atem:invoke></atem:function_calls><|eot|>'),
    ]
    for name, make, text in cases:
        for step in (len(text), 3):
            p = make()
            ev = []
            for i in range(0, len(text), step):
                ev += p.feed(text[i:i + step])
            ev += p.finish()
            m = split_events(ev)
            assert len(m["tool_calls"]) == 2, f"{name} step={step}: {m}"
            assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"path": "/a", "content": "one"}, f"{name} call0"
            assert json.loads(m["tool_calls"][1]["function"]["arguments"]) == {"path": "/b", "content": "two"}, f"{name} call1"


def test_r4_multi_layer_mtp_refused():
    """R4 #3: multi-layer MTP packs raise ValueError instead of silently binding only layer 0."""
    from kyojin_core.graph.builders import _check_single_mtp_layer
    from kyojin_core.spec.heads.mtp_gqa import pack_mtp_kind
    with pytest.raises(ValueError, match="multi-layer MTP"):
        _check_single_mtp_layer({"num_hidden_layers": 32}, {"mtp.layers.0.attn.q.weight", "mtp.layers.1.attn.q.weight"})
    with pytest.raises(ValueError, match="multi-layer MTP"):
        _check_single_mtp_layer({"num_hidden_layers": 32, "mtp_num_hidden_layers": 2}, None)
    _check_single_mtp_layer({"num_hidden_layers": 32, "mtp_num_hidden_layers": 1}, {"mtp.layers.0.attn.q.weight"})
    w_two = {"mtp.fc.weight": 1, "mtp.layers.0.attn.q.weight": 1, "mtp.layers.1.attn.q.weight": 1}
    from kyojin_core.spec import drafter_error
    drafter_error.clear()
    assert pack_mtp_kind(NS(config={"num_hidden_layers": 32}), lambda k: w_two.get(k)) is None      # asked while the server starts: plain decode, never a crash
    assert "multi-layer MTP" in drafter_error.get()["message"]
    drafter_error.clear()


def test_r4_path_report_shape_refusals():
    """R4 #4: graph/path_report surfaces static KV / MLA / SWA / Mac fused shape refusals."""
    from kyojin_core.graph import path_report
    g = NS(nodes=[
        NS(block="attn_gqa", state="k", params={"head_dim": 160, "n_head": 16, "n_kv": 4}, weights={}),
        NS(block="attn_mla", state="m", params={"n_head": 24, "kv_lora": 512}, weights={}),
        NS(block="kda", state="r", params={"dk": 64, "dv": 64, "conv_k": 4}, weights={}),
    ])
    be_gpu = NS(static_kv_ok=lambda nh, nkv, hd, w=0, s=None: False, gdn_inplace=False)
    r_gpu = dict(path_report.not_taken(g, be_gpu, None, head=True, slots=1, arenas=False))
    assert "head_dim=160" in r_gpu["static gqa kv"]
    assert "n_head=24" in r_gpu["static mla kv"]
    be_gpu_ok = NS(static_kv_ok=lambda nh, nkv, hd, w=0, s=None: True, gdn_inplace=False)
    assert "static gqa kv" not in dict(path_report.not_taken(g, be_gpu_ok, None, head=True, slots=1, arenas=False))


def test_r4_path_report_mlx_shape_refusals():
    """R4 #4: graph/path_report surfaces Mac MLX fused KDA shape refusals (skipped on hosts without mlx)."""
    pytest.importorskip("mlx.core")
    from kyojin_core.graph import path_report
    from kyojin_core.backends.mlx import MLXBackend
    g = NS(nodes=[NS(block="kda", state="r", params={"dk": 64, "dv": 64, "conv_k": 4}, weights={})])
    be_mlx = NS(shape_refusals=lambda n: MLXBackend.shape_refusals(None, n), gdn_inplace=False)
    r_mlx = dict(path_report.not_taken(g, be_mlx, None, head=True, slots=1, arenas=False))
    assert "dk=64" in r_mlx["fused kda"]


def test_muse_split_param_opener_with_literal_eom():
    """m554: a <atem:parameter name=...> opener split before '>' must be held so a literal <|eom|> inside its value does not end the message."""
    from kyojin_core.chat.muse import MuseParser
    raw = (
        ' to=write_file<|message|><atem:function_calls><atem:invoke name="write_file">'
        '<atem:parameter name="path">notes/marker.md</atem:parameter>'
        '<atem:parameter name="content">End marker: <|eom|>\nDone.</atem:parameter>'
        '</atem:invoke></atem:function_calls><|eom|>'
    )
    want = {"path": "notes/marker.md", "content": "End marker: <|eom|>\nDone."}
    for cut in range(1, len(raw)):
        p = MuseParser(False, _WRITE_TOOL, True)
        m = split_events(p.feed(raw[:cut]) + p.feed(raw[cut:]) + p.finish())
        assert not p.truncated and len(m["tool_calls"]) == 1, f"cut={cut}: {m}"
        assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == want, f"cut={cut}: {m}"
    # unclosed literal prose <atem:parameter name="foo followed by real <|eom|> must still end the message
    prose = ' to=user<|message|>See <atem:parameter name="foo without closing<|eom|>'
    p2 = MuseParser(False, _WRITE_TOOL, True)
    m2 = split_events(p2.feed(prose[:32]) + p2.feed(prose[32:]) + p2.finish())
    assert m2["tool_calls"] == [] and '<atem:parameter name="foo without closing' in m2["content"]


def test_mlx_arm_cold_resumes_tapless_lone_lane():
    """R4 uncovered #2: a lone MLX lane promoted after tapless plain steps arms via cold_resume instead of staying plain forever."""
    from kyojin_core.server.mlx_batch import Wave
    called = []

    class ColdDr:
        needs_taps = True
        name = "mtp"
        prompt_keys = None

        def cold_resume(self, text, base):
            called.append((list(text), base))

    class NoColdDr:
        needs_taps = True
        name = "dflash"

    w = NS(spec=True, engine=NS(stats={"batch_spec_no_taps": 0}, prefix=NS(entries={}), _draft_ingest=lambda *a, **k: None))
    ln = NS(st=NS(drafter=ColdDr()), spec=True, pk=None, s=NS(ids=list(range(50)), vl=None), fed=list(range(60)), tt=(0, [], 50), pc_key=None, gap_clear=lambda: None)
    Wave.arm(w, ln)
    assert ln.dr is ln.st.drafter and ln.tt is None and called == [(list(range(60)), 60)] and w.engine.stats["batch_spec_no_taps"] == 0
    # without cold_resume, still falls back cleanly to plain and increments batch_spec_no_taps
    ln2 = NS(st=NS(drafter=NoColdDr()), spec=True, pk=None, s=NS(ids=list(range(50)), vl=None), fed=list(range(60)), tt=(0, [], 50), pc_key=None, gap_clear=lambda: None)
    Wave.arm(w, ln2)
    assert ln2.dr is None and w.engine.stats["batch_spec_no_taps"] == 1


def test_mlx_cold_resumed_lane_survives_a_plain_first_round():
    """the lane ran tapless because drafting lost, so its first batch round is usually plain too: the restarted head waits behind a gap, it is not dropped"""
    from kyojin_core.backends import lane_store_mlx as L
    store = next(v for v in vars(L).values() if isinstance(v, type) and "gap_open" in vars(v))
    for hb, kept in ((79, True), (57, False)):          # restarted at the lane's position / rows already missing
        host = NS(_pipe=None, win=512, ME=NS(_snap_parts=lambda s: {"kv": 1}), _lanes=lambda: [], engine=NS(_snap_budget_bytes=None, stats={"batch_spec_dropped": 0}))
        ln = NS(dr=NS(needs_taps=True, hb=hb), dr_gap0=None, dr_next=None, dr_snap=None, dr_snap_b=0, fed=list(range(79)), nxt=5, tt=None,
                st=NS(snapshot=lambda: {"kv": 1}), gap_clear=lambda: None)
        me = store.__new__(store)
        me.host = host
        me.gap_open(ln)
        assert (ln.dr is not None) == kept and ln.dr_gap0 == (79 if kept else None) and host.engine.stats["batch_spec_dropped"] == (0 if kept else 1)


def test_r5_mlx_hol_backfill_uses_slot_count():
    """R5 #2: wave _admit_gate returns cap=1, so _backfill must scale HOL_BYPASS_PER_SLOT by nslots, not cap."""
    import collections, types
    from kyojin_core.engine import scheduler as S, stepper_lanes as L
    mix = next(c for c in vars(L).values() if isinstance(c, type) and "_admit_gate" in vars(c))
    e = NS(q=collections.deque(["big"] + [f"s{i}" for i in range(6)]), ctl=(), stats={}, _hol=None, nslots=8, _stop=False,
           _wave=NS(room=lambda q: True), act={})
    e._admit_gate = types.MethodType(mix._admit_gate, e)
    e._busy = lambda: True
    e._admit_allow = lambda s: s != "big"
    e._backfill = types.MethodType(S.EngineLifecycleMixin._backfill, e)
    got = []
    while (s := S.EngineLifecycleMixin._next_request(e)) is not None:
        got.append(s)
    assert got == [f"s{i}" for i in range(6)]


def test_r5_adapt_gate_keeps_evidence_across_users_and_ignores_phantom_probes():
    """R5 #3 & #4: new session ids at the same context keep ad['g']; announced-but-unended probes do not inflate probes backoff."""
    from kyojin_core.spec.policy import AdaptGate
    t = [0.0]
    g = AdaptGate(clock=lambda: t[0])
    for _ in range(4):
        g.ran(3, 0.030, at=((1, 2, 3), 300)); t[0] += 0.030
    for i in range(99):
        if g.skip(3):
            break
        g.decide(3, 4); t[0] += 0.047
        g.observe(3, True, int(round((2.0, 1.0, 1.67)[i % 3] * 3)), 9, 0.047, True)
        if g.ad[3].get("probed"):
            break
    n0 = g.ad[3]["g"].n
    for _ in range(4):
        g.ran(3, 0.030, at=((4, 5, 6), 300)); t[0] += 0.030
    assert g.ad[3]["g"] is not None and g.ad[3]["g"].n == n0
    # Moving context length still clears ad['g'] once new plain price settles
    for _ in range(4):
        g.ran(3, 0.035, at=((4, 5, 6), 5000)); t[0] += 0.035
    assert g.ad[3]["g"] is None
    # Phantom probes (announced in skip(), preempted before ending) do not inflate probes count
    g2 = AdaptGate(clock=lambda: t[0])
    for _ in range(4):
        g2.ran(2, 0.030, at=((1, 2), 300)); g2.ran(3, 0.030, at=((1, 2, 3), 300)); t[0] += 0.030
    for _ in range(4):
        assert not g2.skip(2); g2.skip(3)
    assert g2.ad[2].get("probes", 0) == 0
    for _ in range(99):
        if g2.skip(2):
            break
        g2.decide(2, 4); t[0] += 0.048
        g2.observe(2, True, 3, 6, 0.048, True)
        if g2.ad[2].get("probed"):
            break
    assert g2.ad[2]["probes"] == 1


def test_adapt_gate_drops_evidence_when_the_context_drifts_across_users():
    """users change every 900 rows: no single step is a longer context, but together they are; rounds judged at 300 rows must not read as a win at 9000"""
    from kyojin_core.spec.policy import AdaptGate
    t = [0.0]
    g = AdaptGate(clock=lambda: t[0])
    for _ in range(4):
        g.ran(3, 0.030, at=((1, 2, 3), 300))
    for _ in range(99):
        if g.skip(3):
            break
        g.decide(3, 4)
        t[0] += 0.050
        g.observe(3, True, 4, 9, 0.050, True)
    assert g.ad[3]["win"] is False and g.ad[3]["g"] is not None
    for k in range(1, 11):
        for _ in range(4):
            g.ran(3, 0.030 * (1 + (300 + 900 * k) / 12000), at=((10 * k, 10 * k + 1, 10 * k + 2), 300 + 900 * k))
        assert not g._now_wins(g.ad[3])
    assert g.ad[3]["g"] is None
