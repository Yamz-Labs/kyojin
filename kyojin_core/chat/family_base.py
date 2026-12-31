# SPDX-License-Identifier: MIT
"""What the server reads off a chat family, with the default of a family that has none: every name always exists (server/app.py, __main__.py)."""
from __future__ import annotations

import weakref
from typing import Any

_SEEN: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()       # chat family -> {question: answer}


def ask(family, key: str, find) -> Any:
    """what the loaded model takes, asked of its template (never of its name) and remembered per family"""
    known = _SEEN.setdefault(family, {})
    if key not in known:
        known[key] = find()
    return known[key]


class FamilyBase:
    name = "?"
    vision: Any = None                                                 # vision.wire sets the served pack's Vision (None: text model)
    resume_close: str | None = None                                    # what ends a forced-shut think block, when the close tag alone does not open the answer
    literal_specials = False                                           # True: the prompt marks its own control tokens (a _Prompt), user text needs no marker escaping
    template: str | None = None                                        # the jinja template text when the family renders through one (None: it renders in code)
