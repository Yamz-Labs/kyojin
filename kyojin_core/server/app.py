# SPDX-License-Identifier: MIT
"""Request-independent state of the server: tokenizer + chat family + engine, request field parsing, usage and timings. No mlx, no torch."""
from __future__ import annotations

import contextlib
import functools
import threading
import os
import sys
import time
import uuid

from ..chat import ChatError, token_cuts
from ..chat.base import fill_call_arguments
from ..chat.call_echo import CallEcho
from ..chat.reasoning import fit_request
from ..chat.system_turns import fold_system, late_system, system_anywhere
from .anthropic_routes import LateTools, without_images, without_unreadable
from .api import PromptTooLong, Sampling
from .resume import render_resume

TIMINGS_PERIOD_S = 1.0        # a streamed reply carries a partial `timings` at most this often


class App:
    """tokenizer: encode(text) -> list[int] (no special tokens added), decode(ids) -> str (special tokens kept). family: a kyojin_core.chat family."""

    def __init__(self, engine, tokenizer, family, model_id: str, defaults: dict | None = None, stop_ids: set | None = None, log=print, owned_by: str = "kyojin",
                 memguard=None):
        self.engine, self.tokenizer, self.family, self.model_id = engine, tokenizer, family, model_id
        self.defaults, self.stop_ids, self.log, self.owned_by = defaults or {}, set(stop_ids or ()), log, owned_by
        # a Rust tokenizers.Tokenizer (bare, or wrapped as `.tj` by server/tok.Tok) takes concurrent calls; any other tokenizer is called one at a time
        rust = type(getattr(tokenizer, "tj", tokenizer)).__module__.split(".")[0] == "tokenizers"
        self.tok_lock = contextlib.nullcontext() if rust else threading.Lock()
        self._build_lock = threading.Lock()                            # structured.Constraints is built once
        self.echo = CallEcho()                                         # emitted tool-call arguments, restored in later histories
        self._id_end = None
        self.count = 0
        self.request_errors = 0                                        # requests that ended on an engine error / memory stop (not client errors)
        self.err_lock = threading.Lock()
        self.t0 = time.time()
        from .metrics import Metrics
        self.metrics = Metrics(model_id)                               # GET /metrics (llama.cpp names), fed at the end of every request
        from .sampling_defaults import sources_of
        self.sampling_sources = sources_of(self.defaults)              # flag / pack / greedy per sampling key (__main__ sets the real ones)
        self.vision_off = None                                       # vision.wire: the refusal text of an image request (None: on, or a text model)
        self.memguard = memguard                                       # server/mem_admit.py: per-request memory admission (HTTP 413), None = off
        self.mem_refused = 0
        self.identity = None                                           # __main__ sets the callable giving /health's engine identity
        self.chat_info = None                                          # __main__ sets /health's chat_defaults
        self.draining = False                                          # server/graceful.py: stopping, the replies in flight finish, no new one
        self._piece = functools.lru_cache(maxsize=8192)(self._decode_one)      # text of one token alone
        self._marker_texts = None                                      # the vision marker ids as text (escape), built on first use
        self._constraints = None                                       # structured.Constraints of the tokenizer, built on first use

    def admit(self, n_tokens: int):
        """raises PromptTooLong (HTTP 413) when the request's projected memory is over the budget (memguard), or its KV cannot fit the device
        memory now (the engine's kv_admit: engine/ctx_plan.after_load, the start-up fit's rule); the engine never sees it"""
        try:
            if self.memguard is not None:
                self.memguard.admit(n_tokens)
            self.engine.kv_admit(n_tokens)
        except PromptTooLong:
            with self.err_lock:
                self.mem_refused += 1
            raise

    def note_error(self, rid: str, reason: str, n_tokens: int, detail: str = ""):
        """one failed request: counted in /v1/stats request_errors and logged on one line"""
        self.metrics.failed()
        with self.err_lock:
            self.request_errors += 1
        self.log(f"{rid[-6:]} request failed: {reason} after {n_tokens} tokens" + (f" ({detail[:200]})" if detail else ""))

    def encode(self, text: str) -> list:
        from kyojin_core.chat.ds41_render import _Prompt, tokenize_prompt
        with self.tok_lock:
            if isinstance(text, _Prompt):
                try:
                    return list(tokenize_prompt(text, self.tokenizer))
                except TypeError as exc:
                    if "fast tokenizer" not in str(exc):
                        raise
            return list(self.tokenizer.encode(text))

    def id_end(self) -> int | None:
        """one past the highest token id the tokenizer knows (None: it does not say); read once"""
        if self._id_end is None:
            tk = self.tokenizer
            with self.tok_lock:
                vocab = tk.get_vocab() if hasattr(tk, "get_vocab") else None       # duck: tokenizer of any library; ids may have gaps
                self._id_end = max(vocab.values()) + 1 if vocab else len(tk) if hasattr(tk, "__len__") else 0
        return self._id_end or None

    def render(self, body: dict, resume: bool = False):
        if self.vision_off and has_images(body):                      # the pack has vision_config but no usable tower here: refuse by name
            raise ChatError(self.vision_off)
        """The chat template of the request. A template failure on a tool / schema the model cannot take is the client's error (400), never a 500."""
        msgs = body.get("messages")
        if (full := fill_call_arguments(msgs)) is not msgs:           # "" / null arguments in the history: a 400 or a bogus parameter, by family
            body = {**body, "messages": full}
        body = self.echo.restore(self._escape_markers(body))          # the history's tool calls as the model wrote them: the prefix the engine holds
        try:
            body = fit_request(self.family, body)                     # an effort level the template lacks: the nearest it has, on every route
            if late_system(body.get("messages")) and not system_anywhere(self.family):
                body = {**body, "messages": fold_system(body["messages"])}
            if self.family.vision is None and has_images(body):       # a text model: a refusal would come back on every later turn of the conversation
                body = {**body, "messages": without_images(body["messages"])}
            elif has_images(body) and hasattr(self.family.vision, "plan"):
                body = {**body, "messages": without_unreadable(body["messages"], self.family.vision.plan, refuse_last=True)}
            r = render_resume(self.family, body) if resume else self.family.render(body)
            late = body.get("late_tools")
            if isinstance(late, LateTools) and r.parse_tools:             # tools described in a tool result: not in the template's tools block, but the parser types their calls
                r.tools = [*(r.tools or []), *late]
            return r
        except ChatError:
            raise
        except (TypeError, KeyError, AttributeError, IndexError, ValueError) as exc:
            raise ChatError(f"the request cannot be rendered: {type(exc).__name__}: {exc}") from exc
        except Exception as exc:                                # noqa: BLE001  (jinja2 TemplateError and friends)
            if type(exc).__module__.startswith("jinja2"):
                raise ChatError(f"the request cannot be rendered: {exc}") from exc
            raise

    def _escape_markers(self, body: dict) -> dict:
        """user text never encodes to the image placeholder / boundary ids (vision/markers.py); text models and no-tower servers: untouched"""
        v = self.family.vision
        ids = v.marker_ids if v is not None else None
        if self.family.literal_specials:          # the template marks its own control tokens (a _Prompt): user text is plain text already
            return body
        if not ids or not isinstance(body.get("messages"), list):
            return body
        if self._marker_texts is None:
            with self.tok_lock:
                self._marker_texts = [t for t in (self.tokenizer.decode([i]) for i in ids) if len(t) > 1]
        from kyojin_core.vision.markers import escape
        return {**body, "messages": escape(body["messages"], self._marker_texts)}

    def encode_chat(self, r) -> tuple:
        """A rendered chat -> (ids, cuts, spans, real ids). Without an image: spans and real ids are None, ids are what the model reads."""
        read = getattr(getattr(self, "tokenizer", None), "prompt_ids", None)      # server/tok.Tok (duck: a test or HF tokenizer has none): no lock, live streams go on
        p = read(r.prompt) if read is not None else None
        ids = p.ids if p is not None else self.encode(r.prompt)
        if not r.images:
            return ids, token_cuts(r.cut_texts, ids, self.encode, p.locate if p is not None else None), None, None

        def encode(t):
            c = p.prefix(t) if p is not None else None
            return self.encode(t) if c is None else c
        v = self.family.vision
        plans = [v.plan(rec) for rec in r.images]
        ids, spans = v.expand(ids, plans)
        cuts = token_cuts(r.cut_texts, ids, lambda t: v.expand(encode(t), plans, whole=False)[0])
        return ids, cuts, spans, v.real_ids(ids)

    def decode(self, ids: list) -> str:
        if len(ids) == 1:                                              # the token before the new one, asked again at every streamed token
            return self._piece(ids[0])
        with self.tok_lock:
            return self.tokenizer.decode(ids)

    def _decode_one(self, tok: int) -> str:
        with self.tok_lock:
            return self.tokenizer.decode([tok])

    def sampling_effective(self) -> dict:
        """/health: each sampling default's value and source (request > flag > pack > greedy; a request's own key is not shown here)"""
        from .sampling_defaults import effective
        return effective(self.defaults, self.sampling_sources)

    def vision_info(self) -> dict | None:
        """the served vision tower (/health and /v1/stats); None = the pack takes no image input"""
        v = self.family.vision
        return None if v is None else v.info()

    def telemetry(self, status: dict) -> dict:
        """/v1/stats `telemetry`: the read-only fields tools/agentic_sessions_bench.py --real-gate diffs around a run (next to native /
        engine_sha / engine_backend). Reads host-side counters only: nothing on the decode path, no device sync. None = not applicable or unknown.
          pid                server process (GPU-sharing check)
          replies, spec_steps, plain_steps, spec_drafted, spec_accepted   Metrics.totals()
          vision_encodes     encodes of the served tower
          spec_head_loaded   a draft head / drafter is bound
          gate_price         headline of gate_prices
          gate_prices        measured break-even price per lane count: pms = ms per plain token, sms = ms per speculative token,
                             state = on | off | probe
          arena_active       the slot arena serves the rounds (None where the engine has none, e.g. MLX)
          moe_split8         routed MoE calls over 8 rows are split (KYOJIN_MOE_SPLIT8); None = no MLX expert kernels in this process
          split_calls        cumulative calls split so far (a compiled program counts once, when traced); None likewise"""
        e = self.engine
        vi = self.vision_info()
        try:
            head = spec_head_loaded(e)
        except Exception:                                              # noqa: BLE001
            head = None
        prices = gate_prices(e)
        return {"pid": os.getpid(), **self.metrics.totals(), "vision_encodes": None if vi is None else vi.get("encodes"),
                "spec_head_loaded": head, "gate_price": gate_price(e, prices),
                "gate_prices": prices, "arena_active": arena_active(status.get("slot_arena")), **moe_split_stats()}

    def stats(self, memory: bool = False) -> dict:
        from kyojin_core import identity
        e = self.engine
        out = {**e.status(), "uptime_s": round(time.time() - self.t0, 1), "requests": self.count, "request_errors": self.request_errors, **identity.resolve(self.identity)}
        out.update(self.metrics.live())                                 # /ui and `kyojin top` read these names
        out["telemetry"] = self.telemetry(out)
        out["sampling_defaults"] = self.sampling_effective()
        if memory:                                                      # ?memory=1: device bytes by owner (walks the engine's objects)
            from kyojin_core.engine import mem_parts
            out["memory"] = mem_parts.report(e, self.family.vision)
        pc = getattr(e, "prefix", None)                                 # engine.PrefixCache: snapshots + kept sessions
        if pc is not None:
            out["prefix_cache_entries"] = len(pc.entries) + len(pc.resident)
        if self.memguard is not None:
            g = self.memguard
            out["mem_admit"] = {"budget_gb": round(g.budget / 2 ** 30, 1), "base_gb": round(g.base() / 2 ** 30, 2), "max_prompt_tokens": g.max_tokens(),
                                "refused": self.mem_refused}
        vi = self.vision_info()
        if vi is not None:                                              # F12: encodes / cache hits of the served tower (GET /v1/stats)
            out["vision"] = vi
        gap = e.max_step_gap
        if gap is not None:
            out["max_decode_tick_ms"] = round(gap * 1e3, 1)
        st = e.stats
        if isinstance(st, dict):
            out["timing"] = {k: round(v, 4) for k, v in st.items() if isinstance(v, (int, float)) and (k[:2] in ("t_", "n_") or k.startswith(("gpu_", "ps_")))}
        pol = e.spec_policy_last
        if isinstance(pol, dict) and pol:
            out["spec_policy"] = pol
        be = (getattr(e, "_batch_gates", None) or {}).get("be")          # break-even gate of the batched spec rounds, per lane count
        if be is not None and (snap := be.snapshot()):
            out["spec_gate"] = snap
        try:                                                            # row-table counters: row-cache hits/misses per request (delta)
            from kyojin_core.weights import rowtable as _rt
            if _rt.STATS.get("calls"):
                out["rowtable"] = _rt.rowtable_stats()
        except Exception: pass
        return out

    # ---------------------------------------------------------------------------- request fields
    def constraints(self):
        from .structured import Constraints
        with self._build_lock:                                        # not tok_lock: building a vocabulary takes seconds, other requests tokenize meanwhile
            if self._constraints is None:
                tk = self.tokenizer
                n = getattr(tk, "get_vocab_size", None)         # duck: tokenizer of any library (tokenizers.Tokenizer has it, HF fast / test tokenizers only len())
                n = n() if callable(n) else len(tk)
                eos = set(self.stop_ids)
                if getattr(tk, "eos_token_id", None) is not None:       # duck: tokenizer of any library
                    eos.add(int(tk.eos_token_id))
                self._constraints = Constraints(tk if isinstance(self.tok_lock, contextlib.nullcontext) else _Locked(tk, self.tok_lock), n, eos)
            return self._constraints

    def shape_reply(self, sp: Sampling, rendered) -> None:
        """the reply's constraint of a rendered chat: a response_format grammar starts after the thinking and lets a tool call open
        (Rendered.answer); a forced call is the whole reply, so the format does not apply to it; tool_choice none: block_calls"""
        marks, answer = tuple(getattr(rendered, "block", None) or ()), getattr(rendered, "answer", ())
        if sp.constraint is None:
            self.block_calls(sp, marks)
        elif (getattr(rendered, "opts", None) or {}).get("start"):
            sp.constraint = None
        elif answer:
            close, open_, opens, thinking = answer
            c, block = self.constraints(), None
            if marks:
                blocker = Sampling()
                self.block_calls(blocker, marks)
                block = blocker.constraint
            extra = {t: self.decode([t]) for m in (close, open_, *opens) if m for t in self.encode(m)
                     if t not in c.vocab().text and t not in c.vocab().eos}
            sp.constraint = c.shaped(sp.constraint, close, open_, opens, thinking, extra, block)

    def block_calls(self, sp: Sampling, marks: tuple) -> None:
        """tool_choice none: mask the call openers of Rendered.block. A response_format grammar already excludes a call."""
        if sp.constraint is not None or not marks:
            return
        ids, texts = [], []
        for m in marks:
            toks = self.encode(m)
            if len(toks) == 1:
                ids.append(toks[0])
            else:
                texts.append(str(m))
        sp.constraint = self.constraints().blocking(ids, texts)

    def sampling(self, body: dict) -> Sampling:
        sp = parse_sampling(body, self.defaults)
        rf = body.get("response_format")
        if rf is not None:
            from .structured import SchemaError
            if self.engine.supports_response_format is False:
                raise ChatError("response_format is not supported by this engine yet")
            try:
                sp.constraint = self.constraints().for_request(rf)
            except SchemaError as exc:
                raise ChatError(f"response_format: {exc}") from exc
        return sp

    def max_tokens(self, body: dict):
        """The client's cap, else the server's --default-max-tokens, else None: the engine then gives the room left (ctx - prompt - 1);
        a larger cap is cut to that room by the engine."""
        for key in ("max_completion_tokens", "max_tokens"):
            v = body.get(key)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ChatError(f"{key} must be a positive integer")
            return v
        return self.defaults.get("max_tokens")

    @staticmethod
    def stops(body: dict) -> list:
        s = body.get("stop")
        if s is None:
            return []
        s = [s] if isinstance(s, str) else s
        if not isinstance(s, list) or len(s) > 16 or not all(isinstance(x, str) for x in s):
            raise ChatError("stop must be a string or an array of up to 16 strings")
        return s

    def new_id(self, prefix: str) -> str:
        return f"{prefix}-{uuid.uuid4().hex[:24]}"


class _Locked:
    """a tokenizer that takes one call at a time, as structured.Vocab reads it: the lock is held for each decode, never for the whole build"""

    def __init__(self, tokenizer, lock):
        self._tk, self._lock = tokenizer, lock

    def decode(self, ids):
        with self._lock:
            return self._tk.decode(ids)

    def id_to_token(self, i):
        name = getattr(self._tk, "id_to_token", None) or self._tk.convert_ids_to_tokens     # duck: tokenizer of any library
        with self._lock:
            return name(i)

    def __getattr__(self, name):
        return getattr(self._tk, name)


def moe_split_stats() -> dict:
    """telemetry moe_split8 / split_calls, read from the MLX expert module only if it is already loaded (never imports it)"""
    m = sys.modules.get("kyojin_core.ext.mlx.moe")
    if m is None:
        return {"moe_split8": None, "split_calls": None}
    return {"moe_split8": bool(m.split8_on()), "split_calls": int(m.SPLIT8_CALLS)}


def spec_head_loaded(engine) -> bool:
    """Is a draft head bound, on any of the places an engine keeps one: the pool head of a Torch engine (MTP / shared-KV / DSpark / DFlash),
    the engine's drafter (MLX), or a session's own decoder (a one-slot Torch server binds the pack's MTP head per session, pool.spec_head
    stays None). A headless copy drafter is not a head."""
    def is_head(dr):
        return dr is not None and not getattr(dr, "copy_only", False)

    pool = getattr(engine, "pool", None)
    if getattr(engine, "_head_bound", False) or getattr(pool, "spec_head", None) is not None or is_head(getattr(engine, "drafter", None)):
        return True
    return any(is_head(dr) for s in list((getattr(pool, "sess", None) or {}).values())     # a copy: the engine thread opens sessions
               for dr in (s.get("dr"), getattr(s.get("gspec"), "dr", None)))


def arena_active(arena) -> bool | None:
    """engine status()["slot_arena"] -> does the slot arena serve the rounds; None = the engine reports none.
    "on" alone is only "not refused": it also holds with nothing allocated (a transient refusal lifted, no session adopted yet: "bytes" is there
    once the pool is) and while the steps are back on the per-set graphs ("plain_off")."""
    if arena is None:
        return None
    return bool(isinstance(arena, dict) and arena.get("on") and arena.get("bytes") and not arena.get("plain_off"))


def gate_prices(engine) -> dict:
    """The measured break-even price of the speculation gates per lane count, {"4": {width, source, pms, sms, state, obs}}: pms = ms per plain
    token, sms = ms per speculative token, state = on | off (refused) | probe (not judged), obs = a counter that grows while the gate sees
    rounds of that width (None = the source keeps none). Sources: the BreakEven gates (MLX lanes and the "be" rule), the AdaptGate records,
    the last lone request's policy stats. Of several sources for one width, one with both prices beats one without, then "on" beats "off":
    a width is refused only when nothing drafts there."""
    found: dict[int, list] = {}

    def add(width, source, pms, sms, state, obs=None):
        if pms or sms:
            found.setdefault(int(width), []).append({"width": int(width), "source": source, "pms": round(pms, 3) if pms else None,
                                                     "sms": round(sms, 3) if sms else None, "state": state, "obs": obs})

    try:                                                                # copies: the engine thread may add a gate while this thread reads
        gates = [g for g in (getattr(engine, "_bs_gates", None), getattr(engine, "_batch_gates", None)) if g]
        stores = [getattr(engine, "_batch_be", None)] + [getattr(g.get("be"), "store", None) for g in gates]
        for store in {id(x): x for x in stores if x}.values():
            for k, g in list(store.items()):
                n, greedy = (k[0], k[1]) if isinstance(k, tuple) else (k, True)
                st = g.stats()
                seen = [st[c] for c in ("be_off_rounds", "be_plain_measures", "be_probes") if c in st]
                add(n, f"break_even_{n}" + ("" if greedy else "_sampled"), st.get("be_plain_ms"), st.get("be_spec_ms_per_tok"),
                    st.get("be_state"), sum(seen) if seen else None)
        records = [(getattr(g.get("adapt"), "ad", None), "") for g in gates] \
            + [(getattr(g.get("adapt_sampled"), "ad", None), "_sampled") for g in gates] \
            + [(getattr(engine, "_bs_adapt", None), ""), (getattr(engine, "_bs_adapt_sampled", None), "_sampled")]
        seen_rec = set()
        for ad, suf in records:
            if not ad or id(ad) in seen_rec:
                continue
            seen_rec.add(id(ad))
            for n, a in list(ad.items()):
                tp, ts, rate, win = a.get("t_plain"), a.get("t_spec"), a.get("rate"), a.get("win")
                state = "off" if win is False else "on" if win else "probe"
                seen = a.get("bank", 0.0) + a.get("spent", 0.0)            # seconds of plain rounds and probes of this width
                add(n, f"batch_cost_{n}{suf}", tp * 1e3 / n if tp else None, ts * 1e3 / (n * rate) if ts and rate else None, state,
                    round(seen, 6))
        pol = getattr(engine, "spec_policy_last", None)
        if isinstance(pol, dict):
            add(1, "lone_policy", pol.get("be_plain_ms"), pol.get("be_spec_ms_per_tok"), pol.get("be_state"))
    except Exception:                                                  # noqa: BLE001  (telemetry never fails /v1/stats)
        pass
    order = {"on": 0, "off": 1}
    return {str(n): min(v, key=lambda f: (not (f["pms"] and f["sms"]), order.get(f["state"], 2))) for n, v in sorted(found.items())}


def gate_price(engine, prices: dict | None = None) -> dict | None:
    """One headline price of gate_prices(): the widest lane count with both prices, else the widest measured; None = nothing measured."""
    v = list((gate_prices(engine) if prices is None else prices).values())     # ordered by width
    priced = [f for f in v if f["pms"] and f["sms"]]
    return (priced or v or [None])[-1]


def usage_of(stats: dict, n_completion: int) -> dict:
    p = stats["prompt_tokens"]
    return {"prompt_tokens": p, "completion_tokens": n_completion, "total_tokens": p + n_completion,
            "prompt_tokens_details": {"cached_tokens": min(stats["cached_tokens"], stats["prompt_tokens"])}}


def timings_from(queue_s: float, ttft_s: float, total_s: float, cached: int, prompt: int, n_completion: int) -> dict:
    """One `timings` shape on every Kyojin server: the llama.cpp keys (prompt_n, prompt_ms, prompt_per_second, predicted_n, predicted_ms,
    predicted_per_second, cache_n) plus this server's queue_s, ttft_s and total_s."""
    cached = max(0, min(cached, prompt))              # a reused cache can hold more than this prompt (it also held the earlier generation)
    gen = max(total_s - ttft_s, 1e-9)
    pre = max(ttft_s - queue_s, 1e-9)
    return {"queue_s": round(queue_s, 4), "ttft_s": round(ttft_s, 4), "total_s": round(total_s, 4),
            "cache_n": cached, "prompt_n": prompt - cached, "prompt_ms": round(pre * 1000, 1),
            "prompt_per_second": round((prompt - cached) / pre, 2),
            "predicted_n": n_completion, "predicted_ms": round(gen * 1000, 1),
            "predicted_per_second": round(max(n_completion - 1, 0) / gen, 2)}


def timings_of(stats: dict, n_completion: int) -> dict:
    out = timings_from(stats["queue_s"], stats["ttft_s"], stats["total_s"], stats["cached_tokens"], stats["prompt_tokens"], n_completion)
    if stats.get("spec_rounds"):                         # speculative reply: llama.cpp's draft counters, tau = tokens per round
        out.update(draft_n=stats["draft_n"], draft_n_accepted=stats["draft_n_accepted"], spec_rounds=stats["spec_rounds"],
                   tau=round((stats["draft_n_accepted"] + stats["spec_rounds"]) / stats["spec_rounds"], 3),
                   accept_rate=round(stats["draft_n_accepted"] / max(1, stats["draft_n"]), 4),
                   accepted_per_round=round(stats["draft_n_accepted"] / stats["spec_rounds"], 3))
    if stats.get("gate"):                                # Inkling 2 DSpark gate-state statistics of the reply (ticks / ms / tokens per state, probes, depth histogram)
        out["gate"] = stats["gate"]
    if stats.get("spec"):                                # a backend with greedy-only speculation: the mode of this reply (Inkling 2 DSpark / plain for a sampled request)
        out["spec"] = stats["spec"]
    if stats.get("stages") is not None:                  # flag ttft_stages: the same ttft split into its stages (ms)
        out["ttft_stages"] = stats["stages"]
    return out


def live_timings(s, now: float):
    """The partial `timings` of a running session (None before its first token), same shape as timings_of, read from the engine's Session."""
    if s is None or not s.t_first:
        return None
    return timings_from((s.t_start or s.t_first) - s.t_submit, s.t_first - s.t_submit, now - s.t_submit, s.cached, s.n_prompt, s.n_gen)



# Sampling knobs this server does not implement, with the value that leaves the draw unchanged. A request that sets one of them to any
# other value is refused by name (HTTP 400): it would otherwise get a 200 whose tokens ignore the knob.
NEUTRAL_SAMPLING = {"typical_p": 1, "tfs_z": 1,
                    "mirostat": 0, "top_a": 0, "dry_multiplier": 0, "xtc_probability": 0, "logit_bias": {}}
SAMPLING_KNOBS = ("temperature, top_p, top_k, min_p, presence_penalty, frequency_penalty, repetition_penalty (alias repeat_penalty), seed (server defaults: "
                  "--default-temperature / --default-top-p / --default-top-k / --default-min-p / --default-presence-penalty / --default-frequency-penalty / "
                  "--default-repetition-penalty)")


def parse_sampling(body: dict, defaults: dict | None = None) -> Sampling:
    """The request's Sampling: each of temperature / top_p / top_k / min_p comes from the body, else from `defaults` (the server's --default-* flags),
    else the built-in value. A value of the wrong type or out of range, or an unsupported knob set to a non-neutral value, raises ChatError (HTTP 400)."""
    defaults = defaults or {}
    for key, neutral in NEUTRAL_SAMPLING.items():
        v = body.get(key)
        if v is None or (not isinstance(v, bool) and v == neutral):
            continue
        raise ChatError(f"{key}={v!r} is not supported by this server (the draw would ignore it); the sampling knobs are {SAMPLING_KNOBS}")

    def num(key, default, typ=float, lo=None, hi=None):
        v = body.get(key)
        if v is None:
            v = defaults.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
            raise ChatError(f"{key} must be a number")
        try:
            if typ is int and v != int(v):
                raise ChatError(f"{key} must be an integer, got {v!r}")
            v = typ(v)
        except OverflowError:                                          # an infinity, or an integer no float holds
            raise ChatError(f"{key} is out of range") from None
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise ChatError(f"{key} out of range ({lo}..{hi if hi is not None else 'any'}), got {v!r}")
        return v
    seed = body.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ChatError("seed must be an integer")
    if body.get("repeat_last_n") is None and body.get("penalty_last_n") is not None:
        body = {**body, "repeat_last_n": body["penalty_last_n"]}
    if body.get("repetition_penalty") is None and body.get("repeat_penalty") is not None:
        body = {**body, "repetition_penalty": body["repeat_penalty"]}          # the llama.cpp spelling
    rep = num("repetition_penalty", 1.0, lo=0.0, hi=10.0)
    if rep <= 0.0:
        raise ChatError("repetition_penalty must be > 0")
    return Sampling(temperature=num("temperature", 1.0, lo=0.0, hi=5.0), top_p=num("top_p", 1.0, lo=0.0, hi=1.0),
                    top_k=num("top_k", 0, int, lo=0), min_p=num("min_p", 0.0, lo=0.0, hi=1.0), seed=seed,
                    presence_penalty=num("presence_penalty", 0.0, lo=-2.0, hi=2.0), frequency_penalty=num("frequency_penalty", 0.0, lo=-2.0, hi=2.0),
                    repetition_penalty=rep, repeat_last_n=num("repeat_last_n", 256, int, lo=-1))


def has_images(body: dict) -> bool:
    """any image content part in the request's messages"""
    from ..chat.ds41_render import IMAGE_PART_TYPES
    for m in body.get("messages") or ():
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PART_TYPES for p in c):
            return True
    return False
