"""The shared Hugging Face vocabulary: the tensor names most checkpoints spell the same way, mapped once (vocab/hf.json).

A name table opts in with `"hf_vocab": true`. Its own "hf" rules (and conditions) are read first and win, so a family lists only what it spells or means
differently; `"hf_vocab_skip"` lists shared names the family must not inherit. Rules are written without the wrapper a multimodal checkpoint puts around
its language model (WRAPPERS); {L} / {E} are the layer and expert indices, as in the tables. Lookup is one dict access per name: packs that store every
expert on its own hold hundreds of thousands of names."""
from __future__ import annotations

import functools
import json
import os
import re
from typing import Dict, Optional

VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab", "hf.json")
WRAPPERS = ("model.language_model.", "language_model.model.", "language_model.", "model.")
_NUM = re.compile(r"(?<=\.)\d+(?=\.|$)")
_SLOTS = ("{L}", "{E}")


def strip_wrapper(native: str) -> str:
    for w in WRAPPERS:
        if native.startswith(w):
            return native[len(w):]
    return native


@functools.lru_cache(maxsize=None)
def rules() -> Dict[str, str]:
    with open(VOCAB) as f:
        rows = json.load(f)["rules"]
    out = {k: v for k, v in rows}
    if len(out) != len(rows):
        raise ValueError(f"{VOCAB}: a name is listed twice")
    return out


def lookup(native: str, skip=()) -> Optional[str]:
    """the canonical name of an ordinary HF tensor name, None when the vocabulary does not know it"""
    name = strip_wrapper(native)
    r = rules()
    if name in r:
        return None if name in skip else r[name]
    idx = _NUM.findall(name)
    if not idx or len(idx) > len(_SLOTS):
        return None
    slots = iter(_SLOTS)
    key = _NUM.sub(lambda m: next(slots), name)
    canon = r.get(key)
    if canon is None or key in skip:
        return None
    return canon.format(**{s[1:-1]: v for s, v in zip(_SLOTS, idx)})
