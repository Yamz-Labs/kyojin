# SPDX-License-Identifier: MIT
"""Resume a reasoning block (body "continue_final_message": true). No mlx, no torch."""
from __future__ import annotations

from ..chat.base import render_resume, split_resume   # the one implementation lives with the chat families

__all__ = ["split_resume", "render_resume"]
