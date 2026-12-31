# SPDX-License-Identifier: MIT
"""The JSON of an error reply in the shape of the API the route speaks. Agent clients read these words: a coding agent whose prompt outgrew the window
compacts the conversation by itself when the refusal is the one its API gives, and stops for good on any other text."""
from __future__ import annotations

from .api import ContextOverflow

ANTHROPIC_TYPES = {403: "permission_error", 404: "not_found_error", 413: "request_too_large", 503: "overloaded_error"}


def is_anthropic(path: str) -> bool:
    p = path.split("?")[0]
    return any(p == r or p.startswith(r + "/") for r in ("/v1/messages", "/messages"))


def body(path: str, code: int, msg: str) -> dict:
    if is_anthropic(path):
        return {"type": "error", "error": {"type": ANTHROPIC_TYPES.get(code, "invalid_request_error" if code < 500 else "api_error"), "message": msg}}
    return {"error": {"message": msg, "type": "invalid_request_error" if code < 500 else "server_error"}}


def overflow(path: str, exc: ContextOverflow) -> dict:
    """the 400 of a prompt longer than the context window"""
    n, ctx, p = exc.n_tokens, exc.ctx, path.split("?")[0]
    if is_anthropic(path):
        return body(path, 400, f"prompt is too long: {n} tokens > {ctx} maximum")
    if p == "/completion":                                             # llama.cpp native
        return {"error": {"code": 400, "message": f"request ({n} tokens) exceeds the available context size ({ctx} tokens), try increasing it",
                          "type": "exceed_context_size_error", "n_prompt_tokens": n, "n_ctx": ctx}}
    what = "input" if p.endswith("/responses") else "prompt" if p.endswith("/completions") and not p.endswith("/chat/completions") else "messages"
    return {"error": {"message": f"This model's maximum context length is {ctx} tokens. However, your {what} resulted in {n} tokens. Please reduce the length of the {what}.",
                      "type": "invalid_request_error", "param": what, "code": "context_length_exceeded"}}
