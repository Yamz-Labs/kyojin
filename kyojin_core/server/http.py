# SPDX-License-Identifier: MIT
"""Framework-neutral OpenAI HTTP server (stdlib only) on top of an EngineAPI (see api.py): no mlx, no torch.

    POST /v1/chat/completions   streaming and not; tools, tool_choice, reasoning_content, usage (+ prompt_tokens_details.cached_tokens)
    POST /v1/responses          OpenAI Responses API (server/responses_routes.py), the wire of the Codex CLI
    POST /v1/completions        raw prompt (text or token ids)
    POST /v1/messages  /v1/messages/count_tokens    Anthropic Messages (server/anthropic_routes.py)
    POST /v1/tokenize
    POST /completion  /apply-template           llama.cpp native (server/llama_routes.py); GET|POST /admin/knobs (V1 face of /admin/flags)
    GET  /v1/models  /health  /v1/stats        (the unversioned spellings answer too)
    GET  /metrics                Prometheus text, llama.cpp metric names (server/metrics.py)
The HTTP threads never touch tensors: they tokenize, hand the ids to the engine thread and detokenize / parse the tokens it queues."""
from __future__ import annotations

import dataclasses
import errno
import json
import os
import queue
import re
import socket
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..chat import ChatError
from ..chat.base import think_close, think_tags
from ..chat.events import call_left_open, leave_cut_call_open, only_tags_missing
from . import loopguard as LG
from . import toolrepeat as TR
from . import anthropic_routes
from . import api_errors
from . import legacy_fn
from . import llama_routes
from . import responses_routes
from . import web_origin
from .api import CONSTRAINT_ERROR, ContextOverflow, MemoryBudgetExceeded, PromptTooLong, SessionRefused, VID_BASE
from .app import App, TIMINGS_PERIOD_S, live_timings, timings_of, usage_of
from .check import check_request
from .stream import Detok, HiddenThink, Reply  # noqa: F401

NODELAY = True                                            # TCP_NODELAY on accepted connections: Nagle + delayed ACK held SSE frames ~40 ms
PEND_MAX = 64                                             # SSE frames written together at most (the tokens of a round, or of a thread that ran late)
CLIENT_POLL_S = 1.0                                       # a waiting request looks this often whether its client left (and its engine thread is alive)
SKIP_BODY_MAX = 1 << 20                                   # an unread body up to this size is read off so that the connection serves on; else it ends
_dumps = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode      # one encoder: json.dumps builds a new one per call for these options
HALF_CHARACTER = re.compile("[\ud800-\udfff]")
HOLE = "\0text\0"                                         # stands for the text of a chunk while its frame is cut in two (http.say)
EVENT_POLL_S = 10.0                                       # a request waiting on its engine checks the engine thread is alive this often


class RawParser:
    """/v1/completions: the text as it comes."""

    def feed(self, text):
        return [("content", text)] if text else []

    def finish(self):
        return []


def is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "::1", "localhost") or host.startswith("127.") or host == "::ffff:127.0.0.1"


def whole_characters(body):
    """half an emoji (a client cut its string between the two halves) becomes U+FFFD: no tokenizer takes it, and it stays in the client's history"""
    text = json.dumps(body, ensure_ascii=False)
    fixed = HALF_CHARACTER.sub("\ufffd", text)                 # the JSON parser joined every pair: what is left stands alone
    return body if fixed == text else json.loads(fixed)


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "kyojin"
        _unread = False                                         # the request's body is still on the socket
        _pend = None                                            # SSE frames of a batch being written together; None = write each frame

        disable_nagle_algorithm = NODELAY                       # read by StreamRequestHandler.setup for every connection

        def log_message(self, fmt, *args):                      # request lines are logged by the endpoints
            pass

        _flags_applied = None                                   # set when the request carried X-Kyojin-Flags

        # ------------------------------------------------------------------------ plumbing
        def _skip_body(self):
            """a reply that did not read its request's body: the rest must not be taken for the next request of this connection"""
            self._unread = False
            try:
                n = -1 if "Transfer-Encoding" in self.headers else int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if 0 <= n <= SKIP_BODY_MAX:
                self.rfile.read(n)
            else:
                self.close_connection = True

        def _client_left(self) -> bool:
            """the client closed its end (nothing is read off the socket)"""
            if not hasattr(socket, "MSG_DONTWAIT"):
                return False
            try:
                return self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
            except (BlockingIOError, InterruptedError, TimeoutError):
                return False
            except OSError:
                return True

        def _send(self, code: int, obj, headers=None):
            data = json.dumps(obj, ensure_ascii=False).encode()
            if self._unread:
                self._skip_body()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if self.close_connection:
                self.send_header("Connection", "close")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self._echo_flags()
            self.end_headers()
            self.wfile.write(data)

        def _echo_flags(self):
            """X-Kyojin-Flags-Applied: the per-request flags this reply ran with (set only when the request carried X-Kyojin-Flags)"""
            if self._flags_applied:
                self.send_header("X-Kyojin-Flags-Applied", self._flags_applied)

        def _error(self, code: int, msg: str):
            self._send(code, api_errors.body(self.path, code, msg))

        def _sse_error(self, msg: str, anthropic: bool):
            """an error in an open stream: its last event"""
            if anthropic:
                return self._sse_event("error", api_errors.body(self.path, 500, msg))
            self._sse({"error": {"message": msg, "type": "server_error"}})
            self._sse("[DONE]")

        def _refuse_in_stream(self, asked, exc):
            """a streamed /v1/responses whose prompt is too long: every Codex takes the window as full on this code in a response.failed event, only a
            recent one (0.170) on an HTTP 400, none on a 413"""
            msg = api_errors.overflow(self.path, exc)["error"]["message"] if isinstance(exc, ContextOverflow) else str(exc)
            self._sse_start()
            asked.reply(self._sse_event, app.new_id("resp"), int(time.time()), lambda: False).fail(msg, "context_length_exceeded")

        def _needs_restart(self, exc):
            """409: a flag the running server cannot apply (admin_flags.NeedsRestart); nothing was changed"""
            obj = api_errors.body(self.path, 409, str(exc))
            obj["error"].update(type="needs_restart", needs_restart=exc.why)
            self._send(409, obj)

        def _body(self) -> dict:
            if "Transfer-Encoding" in self.headers:
                raise ChatError("a chunked body is not supported: send the JSON body with a Content-Length")
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 64 * 2 ** 20:
                raise ChatError("a JSON body of up to 64 MB is required")
            raw, self._unread = self.rfile.read(n), False
            try:
                body = json.loads(raw)
                if b"\\ud" in raw or b"\\uD" in raw:                # an escaped emoji, or half of one: only then is the text looked at
                    body = whole_characters(body)
            except RecursionError:
                raise ChatError("invalid JSON: nested too deep") from None
            except json.JSONDecodeError as exc:
                raise ChatError(f"invalid JSON: {exc}") from exc
            if not isinstance(body, dict):
                raise ChatError("the body must be a JSON object")
            return body

        def _sse_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._echo_flags()
            self.end_headers()
            self.close_connection = True

        def _sse_event(self, event: str, obj: dict):
            self._frame(f"event: {event}\ndata: {_dumps(obj)}\n\n".encode("utf-8"))

        def _frame(self, data: bytes):
            if self._pend is not None:
                self._pend.append(data)
                return
            self.wfile.write(data)
            self.wfile.flush()

        def _flush_frames(self):
            """the frames held in _pend go out in one write"""
            if self._pend:
                frames, self._pend = self._pend, []
                self.wfile.write(b"".join(frames))
                self.wfile.flush()

        def _sse(self, obj):
            self._frame(b"data: " + (_dumps(obj).encode() if obj != "[DONE]" else b"[DONE]") + b"\n\n")

        def _slots_ok(self) -> bool:
            """llama.cpp /slots exist only with --slot-save-path DIR (KYOJIN_SLOT_SAVE_PATH) on an engine that implements them (else: 404)"""
            from . import slot_files
            return slot_files.slot_dir() is not None and app.engine.has_slots

        def _slot(self, path: str):
            """POST /slots/{id}?action=save|restore|erase, body {"filename"} (llama.cpp / V1 serve.py): one slot, id 0"""
            from urllib.parse import parse_qs, urlsplit
            from . import slot_files
            sid = path[len("/slots/"):]
            if sid != "0":
                raise ValueError(f"no slot {sid!r}: this server has one slot, id 0")
            act = (parse_qs(urlsplit(self.path).query).get("action") or [""])[0]
            body = self._body() if int(self.headers.get("Content-Length") or 0) > 0 else {}
            try:
                self._send(200, slot_files.action(app.engine, act, body))
            except FileNotFoundError as exc:
                self._error(400, str(exc).strip("'\""))

        def _flags_ok(self) -> bool:
            """/admin/flags exists only with KYOJIN_ADMIN_FLAGS=1 and only for a loopback peer (anything else: the same 404 as an unknown path)"""
            from . import admin_flags
            return admin_flags.enabled() and is_loopback(self.client_address[0])

        # ------------------------------------------------------------------------ routes
        def do_GET(self):
            path = self.path.split("?")[0]
            if (why := web_origin.refusal(False, path, self.headers)):
                return self._error(403, why)
            if path in ("/", "/ui", "/ui/"):
                from .dashboard import DASHBOARD_HTML
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(DASHBOARD_HTML)))
                self.end_headers()
                self.wfile.write(DASHBOARD_HTML)
            elif path in ("/health", "/healthz"):
                from kyojin_core import identity
                gd = sys.modules.get("kyojin_core.engine.graph_decode_ops")             # capture / trace counters of every backend; imports no array library
                cap = {"graph_capture_fallbacks": gd.capture_fallbacks(), "graph_capture_warmups": gd.capture_warmups()} if gd is not None else {}
                qd = sys.modules.get("kyojin_core.ext.attn_fn.qdec")                      # quantized-KV decode kernel: ENABLED + built/failed/capture_miss (a miss = silent Triton split)
                if qd is not None:
                    cap["qdec"] = {"enabled": bool(qd.ENABLED), **qd.STATS}
                pol = sys.modules.get("kyojin_core.spec.policy")
                if pol is not None:                                                            # frozen spec cost table: where it came from (None = adaptive)
                    cap["spec_cost_source"] = sorted(set(map(str, pol.COST_SOURCE.values()))) or None
                de = sys.modules.get("kyojin_core.spec.drafter_error")
                cap["drafter_error"] = de.get() if de is not None else None                  # non-null = a drafter failed to bind (bench legs with spec ON are INVALID)
                self._send(200, {"status": "ok", "model": app.model_id, "family": app.family.name, **app.engine.status(), **cap,
                                 "sampling_defaults": app.sampling_effective(), "chat_defaults": app.chat_info,
                                 "vision": app.vision_info(), **identity.resolve(app.identity)})
            elif path == "/v1/stats":
                self._send(200, app.stats(memory=True) if "memory=1" in self.path else app.stats())
            elif path == "/metrics":
                from kyojin_core import identity
                from .metrics import CONTENT_TYPE
                data = app.metrics.render(app.engine, identity.resolve(app.identity))
                self.send_response(200)
                self.send_header("Content-Type", CONTENT_TYPE)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/admin/flags" and self._flags_ok():
                from . import admin_flags
                self._send(200, {
                    "flags": admin_flags.current(),
                    "bench_admin": admin_flags.bench_enabled(),
                    "light_flags": sorted(admin_flags.LIGHT_FLAGS),
                    "live_flags": sorted(app.engine.live_flags),
                })
            elif path == "/admin/knobs" and self._flags_ok():
                self._send(200, llama_routes.knobs_get())
            elif path.startswith("/admin/"):
                self._admin("GET", path, None)
            elif path == "/slots" and self._slots_ok():
                from . import slot_files
                self._send(200, slot_files.listing(app.engine))
            elif path in ("/v1/models", "/models"):
                self._send(200, {"object": "list", "data": [{"id": app.model_id, "object": "model", "created": int(app.t0),
                                                             "owned_by": app.owned_by, "max_model_len": app.engine.ctx}]})
            else:
                self._error(404, f"no such endpoint: {path}")

        def do_POST(self):
            path = self.path.split("?")[0]
            self._unread = True
            if (why := web_origin.refusal(True, path, self.headers)):
                return self._error(403, why)
            try:
                if path in ("/v1/chat/completions", "/chat/completions"):
                    self._completion(self._body(), chat=True)
                elif path in ("/v1/messages", "/messages"):
                    self._completion(anthropic_routes.chat_body(self._body(), app), chat=True, anthropic=True)
                elif path in ("/v1/messages/count_tokens", "/messages/count_tokens"):
                    self._send(200, anthropic_routes.count_tokens(app, self._body()))
                elif path in ("/v1/responses", "/responses"):
                    asked = responses_routes.Request(self._body(), app)
                    try:
                        self._completion(asked.chat, chat=True, responses=asked)
                    except (ContextOverflow, PromptTooLong) as exc:
                        if not asked.chat["stream"]:
                            raise
                        self._refuse_in_stream(asked, exc)
                elif path in ("/v1/completions", "/completions"):
                    self._completion(self._body(), chat=False)
                elif path == "/completion":                          # llama.cpp native (V1): same path, native reply fields
                    body = self._body()
                    self._completion(llama_routes.completion_body(body), chat=False, native=body)
                elif path == "/apply-template":
                    self._send(200, llama_routes.apply_template(app, self._body()))
                elif path == "/admin/knobs" and self._flags_ok():
                    from . import admin_flags
                    try:
                        self._send(200, llama_routes.knobs_post(app, self._body()))
                    except admin_flags.NeedsRestart as exc:
                        self._needs_restart(exc)
                    except ValueError as exc:
                        self._error(400, str(exc))
                elif path == "/admin/flags" and self._flags_ok():
                    from . import admin_flags
                    try:
                        body = self._body()                   # 409 before anything changes; light flags flip in <1 ms, heavy flags re-trace + drop cached prefixes
                        box = llama_routes.flags_change(app.engine, body)
                        self._send(200, {
                            **box["out"],
                            "prefix_cache_reset": bool(box["reset"]),
                            "rebuilt": bool(box.get("rebuilt")),
                            "rebuild_s": float(box.get("rebuild_s", 0.0)),
                        })
                    except admin_flags.NeedsRestart as exc:
                        self._needs_restart(exc)
                    except ValueError as exc:
                        self._error(400, str(exc))
                elif path == "/admin/reset-prefix-cache" and self._flags_ok():
                    from urllib.parse import parse_qs, urlsplit
                    disk = (parse_qs(urlsplit(self.path).query).get("disk") or ["0"])[0] not in ("0", "", "false")
                    try:
                        self._send(200, llama_routes.reset_post(app, disk))
                    except ValueError as exc:
                        self._error(400, str(exc))
                elif path.startswith("/admin/"):
                    self._admin("POST", path, self._body())
                elif path.startswith("/slots/") and self._slots_ok():
                    self._slot(path)
                elif path == "/v1/tokenize" or path == "/tokenize":
                    body = self._body()
                    if "prompt" in body:
                        if not isinstance(body["prompt"], str):
                            raise ChatError("prompt must be a string")
                        ids = app.encode(body.get("prompt"))
                    else:
                        ids, _, _, real = app.encode_chat(app.render(body))
                        ids = real if real is not None else ids
                    self._send(200, {"tokens": ids, "count": len(ids)})
                else:
                    self._error(404, f"no such endpoint: {path}")
            except SessionRefused as exc:                          # a one-session backend (Hy4 delivery A) with its session live
                self._error(503, str(exc))
            except PromptTooLong as exc:                           # memory budget: the prompt cannot fit, the server stays up
                self._error(413, str(exc))
            except MemoryBudgetExceeded as exc:                    # stopped in flight by the memory guard (before the reply started)
                self._error(503, str(exc))
            except ContextOverflow as exc:                         # in the words agent clients compact on
                self._send(400, api_errors.overflow(self.path, exc))
            except (ChatError, ValueError) as exc:
                self._error(400, str(exc))
            except (BrokenPipeError, ConnectionResetError): pass
            except Exception as exc:                                # noqa: BLE001
                app.log("request error:\n" + traceback.format_exc())
                try:
                    self._error(500, f"{type(exc).__name__}: {exc}")
                except Exception:                                    # noqa: BLE001
                    pass


        # ------------------------------------------------------------------------ owner admin (engine specific, loopback only)
        def _admin_ok(self) -> bool:
            """Owner-only: the loopback peer only (a server bound to 0.0.0.0 still refuses remote callers)."""
            if is_loopback(self.client_address[0]):
                return True
            self._error(403, "admin endpoints answer on localhost only")
            return False

        def _admin(self, method: str, path: str, body):
            """The engine decides what an admin path means: engine.admin(method, path, body) -> (code, obj), or None for an unknown path."""
            if not self._admin_ok():
                return
            res = app.engine.admin(method, path, body)
            if res is None:
                self._error(404, f"no such endpoint: {path}")
            else:
                self._send(res[0], res[1])

        # ------------------------------------------------------------------------ completions
        # ------------------------------------------------------------------------ completions
        def _completion(self, body: dict, chat: bool, native=None, anthropic: bool = False, responses=None):
            if app.draining:                      # server/graceful.py: stopping, the replies in flight finish, no new one
                self.close_connection = True
                self._error(503, "the server is stopping")
                return
            hdr_flags = self.headers.get("X-Kyojin-Flags")
            hdr_restore = None
            self._flags_applied = None
            if hdr_flags:
                from . import admin_flags
                if not (admin_flags.bench_enabled() and is_loopback(self.client_address[0])):
                    self._error(400, "X-Kyojin-Flags is refused: per-request flags need KYOJIN_BENCH_ADMIN=1 on the server and a loopback client")
                    return
                if True:
                    try:
                        req_f = admin_flags.parse_header(hdr_flags)
                        ch = admin_flags.check(req_f, app.engine)
                        if admin_flags.needs_rebuild(ch, app.engine):
                            heavy = {k: "not a per-request light flag (use POST /admin/flags)" for k in ch if admin_flags.needs_rebuild([k], app.engine)}
                            raise admin_flags.NeedsRestart(heavy)
                    except admin_flags.NeedsRestart as exc:
                        self._needs_restart(exc)
                        return
                    except ValueError as exc:
                        self._error(400, str(exc))
                        return
                    if ch:
                        box = {}
                        def _apply_hdr():
                            box["out"] = admin_flags.apply(req_f, app.engine)
                        app.engine.run_exclusive(_apply_hdr)
                        hdr_restore = {k: v["from"] for k, v in box["out"]["changed"].items()}
                    self._flags_applied = ",".join(f"{k}={os.environ.get(k, '')}" for k in sorted(req_f.get("set", {})))
                    self._flags_applied += ("," if self._flags_applied and req_f.get("unset") else "") + ",".join(f"{k}=" for k in sorted(req_f.get("unset", [])))
            self._mslot = None
            try:
                self._mslot = app.metrics.begin()                      # /metrics: running requests (oldest age, in-flight tokens)
                with app.engine.request_scope(body.get("kyojin_flags")):      # engine hook: per-request overrides held until the reply is fully sent
                    try:
                        self._completion_run(body, chat, native, anthropic, responses)
                    finally:                                           # what the reply still holds goes out, whatever ended it
                        self._flush_frames()
                        self._pend = None
            finally:
                if hdr_restore is not None:
                    import os as _os
                    def _restore_hdr():
                        for k, v in hdr_restore.items():
                            if v is None:
                                _os.environ.pop(k, None)
                            else:
                                _os.environ[k] = v
                    try:
                        app.engine.run_exclusive(_restore_hdr)
                    except Exception:                                  # noqa: BLE001
                        _restore_hdr()
                if self._mslot is not None:
                    app.metrics.end(self._mslot)

        def _completion_run(self, body: dict, chat: bool, native=None, anthropic: bool = False, responses=None):
            """native = the llama.cpp /completion body (server/llama_routes.py): same run, llama.cpp reply objects"""
            if (body.get("n") or 1) != 1:
                raise ChatError("n must be 1")
            body, legacy = legacy_fn.upgrade(body) if chat else (body, False)   # functions / function_call -> tools / tool_choice (server/legacy_fn.py)
            check_request(body, chat)                                # every shape check names its field: a 400, never a 500 or an empty 200
            stream = body.get("stream") is True
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            stages = {} if app.engine.wants_stages else None     # the stages this thread owns (render, tokenize)
            t_r = time.perf_counter()
            if chat:
                rendered = app.render(body, resume=True)
                parser = app.family.parser(rendered)
            else:
                cuts, spans, real_ids = [], None, None
                prompt = body.get("prompt")
                if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
                    prompt = prompt[0]
                if not isinstance(prompt, str) and not (isinstance(prompt, list) and prompt and all(type(t) is int and 0 <= t < VID_BASE for t in prompt)):
                    raise ChatError("prompt must be a string or an array of token ids")
                if isinstance(prompt, list) and (end := app.id_end()) is not None and max(prompt) >= end:      # the model has no row for it
                    raise ChatError(f"prompt: token id {max(prompt)} is outside the vocabulary (0..{end - 1})")
                parser = RawParser()
            t_k = time.perf_counter()
            if chat:
                ids, cuts, spans, real_ids = app.encode_chat(rendered)
            elif isinstance(prompt, str):
                ids = app.encode(prompt)
            else:
                ids = list(prompt)
            if stages is not None:
                stages["render_ms"] = round((t_k - t_r) * 1e3, 3)
                stages["tokenize_ms"] = round((time.perf_counter() - t_k) * 1e3, 3)
            ctx = app.engine.ctx
            if ctx and len(ids) >= ctx:                                # a prompt the session cannot hold is refused by name, never silently truncated
                raise ContextOverflow(len(ids), ctx)
            sampling = app.sampling(body)
            if chat:
                app.shape_reply(sampling, rendered)
            stops = app.stops(body)
            app.admit(len(ids))                                        # memory budget (--mem-budget-gib): 413 before the engine sees it
            limit = app.max_tokens(body)
            hidden = None                                              # thinking off and the model still thinks: the limit starts at the answer
            if limit is not None and getattr(parser, "hide_reasoning", False):
                hidden, limit = (think_tags(app.family), rendered.thinking_first, limit), None      # the engine stops at the context, Reply at the limit

            def new_reply(parser):
                return Reply(app, parser, stops, None if hidden is None else HiddenThink(*hidden))
            handle = app.engine.submit(ids, max_new=limit, sampling=sampling,
                                       stop_ids=() if body.get("ignore_eos") is True else app.stop_ids, cuts=cuts, vl=spans, real_ids=real_ids,
                                       stages=stages)
            if stream:
                handle.shown, handle.read = False, 0
            self._mslot["handle"] = handle
            reply = new_reply(parser)
            app.count += 1
            rid = app.new_id("msg" if anthropic else "resp" if responses else ("chatcmpl" if chat else "cmpl"))
            created = int(time.time())
            state = {"started": False, "tm_at": time.perf_counter()}
            ast = None

            def tick():
                """At most once per TIMINGS_PERIOD_S, queue the partial timings for the next chunk of a streamed reply."""
                now = time.perf_counter()
                if stream and ast is None and now - state["tm_at"] >= TIMINGS_PERIOD_S and (tm := live_timings(handle.session, now)) is not None:
                    state["tm"], state["tm_at"] = tm, now

            def carry():
                """No chunk took the queued timings (held text, tool-call XML): an empty delta carries them."""
                if ast is not None:                                # another API's stream: its own sign of life, never a chat chunk
                    ast.alive()
                elif "tm" in state:
                    self._sse(chunk(text="") if not chat else chunk())
            msg = {"content": [], "reasoning": [], "calls": []}
            obj_name = "chat.completion.chunk" if chat else "text_completion"

            def chunk(delta=None, finish=None, text=None, extra=None):
                if "tm" in state:                                  # a progressive timings is due: it rides on the next chunk
                    extra = {**(extra or {}), "timings": state.pop("tm")}
                if legacy:
                    delta, finish = legacy_fn.delta(delta), legacy_fn.finish(finish)
                if native is not None:
                    return {**llama_routes.stream_piece(text), **(extra or {})}
                if chat:
                    c = {"index": 0, "delta": delta if delta is not None else {}, "finish_reason": finish}
                else:
                    c = {"index": 0, "text": text or "", "finish_reason": finish}
                return {"id": rid, "object": obj_name, "created": created, "model": app.model_id, "choices": [c], **(extra or {})}

            around = {}                                              # delta key -> the frame before and after its text: only the text changes from token to token

            def say(key: str, text: str):
                """the chunk of one text piece: the same bytes as _sse(chunk(...))"""
                if "tm" in state or legacy or native is not None:
                    return self._sse(chunk({key: text}) if chat else chunk(text=text))
                at = around.get(key)
                if at is None:
                    head, tail = _dumps(chunk({key: HOLE}) if chat else chunk(text=HOLE)).split(_dumps(HOLE))
                    at = around[key] = (f"data: {head}", f"{tail}\n\n")
                self._frame(f"{at[0]}{_dumps(text)}{at[1]}".encode())

            hist = TR.history(body.get("messages")) if chat and TR.enabled() else None
            hold = [] if hist else None                              # flag tool_repeat_guard + a completed tool call in the history: hold the reply's tool calls
            watch = TR.Watch() if hold is not None else None
            retried = False

            def emit(events):
                for ev in events:
                    kind = ev[0]
                    if hold is not None and kind in ("tool_start", "tool_args"):
                        hold.append(ev)                                    # tool_repeat_guard: surfaced when the turn ends
                        continue
                    if kind == "content":
                        msg["content"].append(ev[1])
                        if stream and ast is None:
                            say("content", ev[1])
                    elif kind == "reasoning":
                        msg["reasoning"].append(ev[1])
                        if stream and ast is None:
                            say("reasoning_content", ev[1])
                    elif kind == "tool_start":
                        call = {"id": ev[2], "type": "function", "function": {"name": ev[3], "arguments": ""}}
                        if ev[4] is not None:
                            call["namespace"] = ev[4]
                        msg["calls"].append(call)
                        if stream and ast is None:
                            self._sse(chunk({"tool_calls": [{"index": ev[1], **call}]}))
                    elif kind == "tool_args":
                        msg["calls"][ev[1]]["function"]["arguments"] += ev[2]
                        if stream and ast is None:
                            self._sse(chunk({"tool_calls": [{"index": ev[1], "function": {"arguments": ev[2]}}]}))
                    if ast is not None:
                        ast.on_event(ev)

            stats, reason = None, "stop"
            lg = LG.ReplyGuard(parser) if chat else None             # flag loop_guard: thinking loops, EOS inside an open think block
            if lg is not None and not lg.on:
                lg = None                                            # (a prompt with images is guarded and resumed too: see resume())
            n_carry, cached = 0, None                                # tokens of earlier engine requests of this reply; what the first one found cached

            def resume(cause: str) -> bool:
                """Close the think block (the template's close tag), then let the model write its answer in a new engine request that continues
                the text so far. Once per reply; False = the caller ends the reply."""
                nonlocal handle, n_carry, cached
                close = app.encode(think_close(app.family))            # </think>, Hy4 </think:6124c78e>, Muse <|eom|> + the answer's header
                if limit is not None and len(lg.gen) + len(close) >= limit:
                    return False
                if not lg.closes():
                    return False
                if not handle.cancelled.is_set():
                    handle.cancel()
                app.log(f"{rid[-6:]} loop guard: {cause} after {len(lg.gen)} tokens ({lg.hit or 'eos in think'}): think block closed")      # no text of a reply in the log
                emit([ev for t in close for ev in reply.push(t)])
                if hasattr(sampling.constraint, "answering"):           # duck: a ReplyShape; the close tag is now in the prompt
                    sampling.constraint = sampling.constraint.answering()
                cached = getattr(handle.session, "cached", 0) if cached is None else cached
                n_carry = len(lg.gen) + len(close)
                # A prompt with images keeps its virtual ids and its image spans (they sit before the reply, so they still hold); the real ids
                # of the reply are the sampled ids themselves.
                try:
                    app.admit(len(ids) + n_carry)
                    handle = app.engine.submit(ids + lg.gen + close, max_new=None if limit is None else limit - n_carry, sampling=sampling,
                                               stop_ids=() if body.get("ignore_eos") is True else app.stop_ids, cuts=cuts, stages=stages,
                                               vl=spans, real_ids=None if real_ids is None else real_ids + lg.gen + close)
                    self._mslot["handle"] = handle
                except (PromptTooLong, ValueError) as exc:       # the stream is open: end the reply here, the budget or the context refuses the longer prompt
                    app.log(f"{rid[-6:]} loop guard resume refused: {exc}")
                    return False
                return True
            finished = False

            def closing() -> list:
                """the last events of the reply; a tool call it was cut inside is left open"""
                whole = reason == "stop" and not reply.stopped and not reply.buf and only_tags_missing(parser)
                cut = getattr(parser, "truncated", False)
                last = reply.finish()
                if whole:
                    parser.truncated = cut                             # finish() counts the missing tags as a cut: the finish reason and /v1/responses read it
                if not call_left_open(parser):
                    return last
                args = [c["function"]["arguments"] for c in msg["calls"]]
                for ev in hold or ():
                    if ev[0] == "tool_start":
                        args.append("")
                    else:
                        args[ev[1]] += ev[2]
                return leave_cut_call_open(last, args)

            def release():
                """the held tool-call events reach the client (and the message) in order"""
                nonlocal hold
                held, hold = hold, None
                emit(held)

            def resample() -> bool:
                """tool_repeat_guard: a held call equals a history call -> resubmit the turn from the end of its text with the repeat excluded, once"""
                nonlocal handle, reply, parser, lg, retried, n_carry, hold, cached
                calls, held = [], list(hold)
                for ev in held:
                    if ev[0] == "tool_start":
                        calls.append({"function": {"name": ev[3], "arguments": ""}})
                    elif calls:
                        calls[-1]["function"]["arguments"] += ev[2]
                if retried or not TR.repeated(calls, hist):
                    return False
                keep = watch.gen[:watch.start]
                if limit is not None and len(keep) + 1 >= limit:
                    return False
                retried = True
                try:
                    app.admit(len(ids) + len(keep))
                    new_sp = dataclasses.replace(sampling, seen=[], base=0, ban=watch.ban())
                    nh = app.engine.submit(ids + keep, max_new=None if limit is None else limit - len(keep), sampling=new_sp,
                                           stop_ids=() if body.get("ignore_eos") is True else app.stop_ids, cuts=cuts, stages=stages,
                                           vl=spans, real_ids=None if real_ids is None else real_ids + keep)
                except (PromptTooLong, ValueError) as exc:
                    app.log(f"{rid[-6:]} tool repeat guard refused: {exc}")
                    return False
                app.log(f"{rid[-6:]} tool repeat guard: {len(calls)} call(s) repeat the history ({calls[0]['function']['name']}): turn resampled from token {len(keep)}")
                if not handle.cancelled.is_set():
                    handle.cancel()
                cached = getattr(handle.session, "cached", 0) if cached is None else cached
                handle = nh
                self._mslot["handle"] = handle
                parser = app.family.parser(rendered)                 # the reply state of the kept tokens: rebuilt, their events were already sent
                reply = new_reply(parser)
                for t in keep:
                    reply.push(t)
                if lg is not None:
                    lg = LG.ReplyGuard(parser)
                    lg.gen = list(keep)
                watch.gen = list(keep)
                hold, n_carry = [], len(keep)
                return True
            try:
                if stream:
                    self._sse_start()
                    self._pend = []                          # from here on a frame waits while the next token is already there
                    state["started"] = True
                    if anthropic:
                        ast = anthropic_routes.AnthropicStream(self._sse_event, rid, app.model_id, len(ids))
                    elif chat and not responses:
                        self._sse(chunk({"role": "assistant", "content": ""}))
                if responses:                                # a plain reply is written by the same steps, unsent
                    ast = responses.reply(self._sse_event if stream else None, rid, created, lambda: call_left_open(parser))
                said_at = look_at = time.perf_counter()
                while True:
                    if self._pend and (len(self._pend) >= PEND_MAX or not handle.events.queue):      # nothing more to say yet: the client gets it now
                        self._flush_frames()
                    if (now := time.perf_counter()) - look_at >= CLIENT_POLL_S:
                        look_at = now
                        if self._client_left():                  # also when nothing is written to it: a plain reply, a wait for a slot
                            raise ConnectionResetError("the client left")
                    try:
                        ev = handle.events.get(timeout=min(EVENT_POLL_S, CLIENT_POLL_S))
                        said_at = now
                    except queue.Empty:                          # a long prefill or a wait for a slot: tell a stream client we are alive
                        if not app.engine.alive() and handle.events.empty():    # the engine thread died: this request will never get its "done"
                            app.log(f"{rid[-6:]} the engine thread is gone: the request ends with an error")
                            reason, stats = "error", {"error": "engine thread died"}
                            break
                        if responses:
                            ast.alive()
                        elif stream and time.perf_counter() - said_at >= EVENT_POLL_S:
                            said_at = time.perf_counter()
                            self.wfile.write(b": waiting\n\n")
                            self.wfile.flush()
                        continue
                    was_think = lg is not None and LG.in_think(parser)
                    if ev[0] == "tok":
                        tick()
                        thinking = watch is not None and LG.in_think(parser)
                        toks = [ev[1]]                        # with the tokens already queued (a round's): one detokenization, one frame
                        while watch is None and len(toks) < PEND_MAX and handle.events.queue and handle.events.queue[0][0] == "tok":
                            toks.append(handle.events.get_nowait()[1])          # (this thread is the only reader; the repeat guard reads token by token)
                        evs = reply.push_many(toks)
                        if watch is not None:
                            watch.observe(ev[1], evs, thinking, LG.in_think(parser))
                        had = len(self._pend or ())
                        emit(evs)
                        if getattr(handle, "shown", None) is False:      # (the engine reads `shown` once `read` has moved)
                            handle.shown = len(self._pend) > had
                            handle.read += len(toks)
                        carry()
                        if lg is not None and not reply.stopped:
                            lg_hit = lg.observe(toks, evs, was_think)
                            if lg_hit == "loop":
                                if resume("loop"):
                                    continue
                                reply.stopped = True
                            elif lg_hit == "content_loop":
                                app.log(f"{rid[-6:]} loop guard: content loop after {len(lg.gen)} tokens ({lg.hit}): reply stopped")
                                reply.stopped = True
                        if reply.stopped and not handle.cancelled.is_set():
                            handle.cancel()
                    else:
                        reason, stats = ev[1], ev[2]
                        if lg is not None and not reply.stopped and lg.eos_open(reason):
                            emit(reply.drain())                  # the close tag may still be held back for a stop string
                            if not reply.stopped and lg.eos_open(reason) and resume("eos"):
                                continue
                        if hold is not None and not reply.stopped and reason == "stop":
                            emit(closing())
                            finished = True
                            if resample():
                                finished = False
                                continue
                        break
                if hold is not None:
                    release()
                if not finished:
                    emit(closing())
            except (BrokenPipeError, ConnectionResetError):
                handle.cancel()
                app.metrics.cancelled()
                return
            except Exception as exc:                             # noqa: BLE001
                handle.cancel()
                if not state["started"]:
                    raise
                app.log("error in an open stream:\n" + traceback.format_exc())
                reason, stats = "error", {"error": f"{type(exc).__name__}: {exc}"}       # the status line is sent: the stream ends with an error event
            if reason in ("memory", "error"):
                app.note_error(rid, reason, reply.n_tokens, str((stats or {}).get("error", "")))
            if reason == "memory":
                msg_mem = f"request stopped: {(stats or {}).get('error') or 'device out of memory'}; shorten the prompt or retry"
                if stream and responses:
                    return ast.fail(msg_mem)
                if stream:
                    self._sse_error(msg_mem, anthropic)
                    return
                raise MemoryBudgetExceeded(msg_mem)
            if reason in ("error", "shutdown"):
                err_msg = "engine error"
                refused = str((stats or {}).get("error", "")).startswith(CONSTRAINT_ERROR)      # this request's own grammar: a 400
                if refused:
                    err_msg = str(stats["error"])
                elif "resource limit exceeded" in str((stats or {}).get("error", "")):
                    err_msg = "Metal buffer resource limit exceeded; retry"
                elif reason == "shutdown":
                    err_msg = "the server is stopping"
                if stream and responses:
                    return ast.fail(err_msg)
                if stream:
                    self._sse_error(err_msg, anthropic)
                    return
                if reason == "shutdown":
                    raise SessionRefused(err_msg)
                if refused:
                    raise ChatError(err_msg)
                raise RuntimeError("engine error")
            finish = "length" if reply.capped else "stop" if reply.stopped or reason == "cancelled" else reason
            if finish == "stop" and msg["calls"]:
                finish = "length" if getattr(parser, "truncated", False) else "tool_calls"   # a call cut short is not one to run
            if msg["calls"] and hasattr(app, "echo"):               # before the reply ends: the next turn sends them back
                app.echo.note(msg["calls"])
            if n_carry:                                          # a resumed reply: the usage covers the whole text, not the last engine request
                stats = {**stats, "prompt_tokens": len(ids), "completion_tokens": stats["completion_tokens"] + n_carry, "cached_tokens": cached}
            n_comp = reply.n_tokens if reply.stopped else stats["completion_tokens"]
            usage, timings = usage_of(stats, n_comp), timings_of(stats, n_comp)
            app.metrics.observe(stats, n_comp, finish, self._mslot)
            app.log(f"{rid[-6:]} {'chat' if chat else 'cmpl'} prompt={stats['prompt_tokens']} cached={stats['cached_tokens']} gen={n_comp} "
                    f"queue={stats['queue_s']:.2f}s ttft={stats['ttft_s']:.2f}s total={stats['total_s']:.2f}s "
                    f"prefill={timings['prompt_per_second']:.1f} tok/s decode={timings['predicted_per_second']:.1f} tok/s {finish}")
            if native is not None:
                out = llama_routes.final(app, rid, created, native, "".join(msg["content"]), stats, n_comp, timings, finish, reply.stop_word, stream)
                if stream:
                    self._sse(out)                               # llama.cpp ends a /completion stream with this object, no [DONE]
                else:
                    self._send(200, out)
                return
            if anthropic:
                if stream:
                    ast.finish(stats, n_comp, finish, reply.stop_word)
                else:
                    self._send(200, anthropic_routes.final_message(rid, app.model_id, msg, stats, n_comp, finish, reply.stop_word))
                return
            if responses:
                out = ast.finish(stats, n_comp, finish)
                if not stream:
                    self._send(200, out)
                return
            if stream:
                self._sse(chunk(finish=finish, extra={"timings": timings}))
                if include_usage:
                    self._sse({"id": rid, "object": obj_name, "created": created, "model": app.model_id, "choices": [], "usage": usage})
                self._sse("[DONE]")
                return
            if chat:
                message = {"role": "assistant", "content": "".join(msg["content"]) if msg["content"] or not msg["calls"] else None}
                if msg["reasoning"]:
                    message["reasoning_content"] = "".join(msg["reasoning"])
                if msg["calls"]:
                    message["tool_calls"] = msg["calls"]
                choice = {"index": 0, "message": legacy_fn.message(message) if legacy else message,
                          "finish_reason": legacy_fn.finish(finish) if legacy else finish}
            else:
                choice = {"index": 0, "text": "".join(msg["content"]), "finish_reason": finish}
            self._send(200, {"id": rid, "object": "chat.completion" if chat else "text_completion", "created": created,
                             "model": app.model_id, "choices": [choice], "usage": usage, "timings": timings})

    return Handler

class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        """a client that left is no server error: no traceback for it"""
        if not isinstance(sys.exception(), (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def listen_error(host: str, port: int) -> str | None:
    """why a server could not listen on host:port now, None when it can: asked before a download or a load that takes minutes"""
    try:
        socket.create_server((host, port)).close()
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            return f"port {port} is already used by another program, or by a server that is still stopping. Stop it, or choose another port: --port {port + 1 if port < 65535 else port - 1}"
        return f"cannot listen on {host}:{port}: {e.strerror or e}"
    return None


def make_server(app: App, host: str = "127.0.0.1", port: int = 8080) -> Server:
    """A bound, not yet serving Server (port 0 = a free port: srv.server_address[1]); call serve_forever() / shutdown() yourself."""
    return Server((host, port), make_handler(app))
