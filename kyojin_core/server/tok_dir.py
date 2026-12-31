"""The tokenizer directory of a pack: tokenizer.json beside the pack, else KYOJIN_TOKENIZER_DIR, else (a GGUF) one built from the file's own metadata.

V1 served a GGUF directory with no tokenizer.json: exllamav3/loader/gguf_tokenizer.write_tokenizer_files (CUDA / ROCm, byte-level BPE) and the Mac engine's
foreign_names.write_gguf_tokenizer (vendored here as kyojin_core/weights/ids/gguf_arch.py: byte-level BPE for every llama.cpp pre-tokenizer it can express, and
SentencePiece `llama` vocabularies) build tokenizer.json + tokenizer_config.json (bos / eos / pad, chat_template) + generation_config.json (eos + eot / eom stops)
from `tokenizer.ggml.*` and `tokenizer.chat_template`. This module runs the latter once per file and caches the result; the chat template is also written as
chat_template.jinja, as V1 loader/gguf_config.write_config_dir does. A vocabulary the builder cannot express is refused by name (it never guesses).

Cache: ~/.cache/kyojin/gguf_tok, one directory per (file, size, mtime, builder version), built in a temp dir and renamed."""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile

_VERSION = "tok1"
_CACHE = os.path.expanduser("~/.cache/kyojin/gguf_tok")
MARK = ".from_gguf"                     # in a directory this module built: its generation_config.json holds the file's stop ids (eos + eot / eom)


def gguf_of(pack: str) -> str | None:
    """the GGUF a pack is served from (pack layer: add.source.gguf_of), None for any other pack"""
    from kyojin_core.add import source
    return source.gguf_of(pack)


def gguf_tokenizer_dir(gguf: str, cache: str | None = None) -> str:
    """the cached directory with tokenizer.json, tokenizer_config.json, generation_config.json (and chat_template.jinja) built from the GGUF metadata"""
    from kyojin_core.ext.mlx import foreign_gguf as GF
    from kyojin_core.weights.ids import gguf_arch as FN
    src = os.path.realpath(gguf)
    st = os.stat(src)
    key = hashlib.sha1(f"{_VERSION}|{src}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    root = cache or _CACHE
    out = os.path.join(root, f"{os.path.basename(src)[:-5]}-{key}")
    if os.path.isfile(os.path.join(out, "tokenizer.json")):
        return out
    os.makedirs(root, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".build-", dir=root)
    try:
        g = GF.GgufFile(src)
        try:
            FN.write_gguf_tokenizer(g.kv, tmp)
            with open(os.path.join(tmp, MARK), "w") as fh:
                fh.write(src + "\n")
            tpl = g.kv.get("tokenizer.chat_template")
            if tpl:
                with open(os.path.join(tmp, "chat_template.jinja"), "w", encoding="utf-8") as fh:
                    fh.write(str(tpl))
        finally:
            g.close()
        try:
            os.rename(tmp, out)
        except OSError:
            if not os.path.isfile(os.path.join(out, "tokenizer.json")):       # another start built it first: theirs is the same build
                raise
            shutil.rmtree(tmp, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def tekken_tokenizer_dir(tekken: str, cache: str | None = None) -> str:
    """the cached directory with the tokenizer.json converted from a Mistral tekken.json (weights/tekken.py), same cache rules as the GGUF one"""
    from kyojin_core.weights import tekken as TK
    src = os.path.realpath(tekken)
    st = os.stat(src)
    key = hashlib.sha1(f"{_VERSION}|tekken2|{src}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    root = cache or _CACHE
    out = os.path.join(root, f"{os.path.basename(os.path.dirname(src))}-tekken-{key}")
    if os.path.isfile(os.path.join(out, "tokenizer.json")):
        return out
    os.makedirs(root, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".build-", dir=root)
    try:
        TK.write_tokenizer_dir(src, tmp)
        try:
            os.rename(tmp, out)
        except OSError:
            if not os.path.isfile(os.path.join(out, "tokenizer.json")):
                raise
            shutil.rmtree(tmp, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def built_from_gguf(d: str) -> bool:
    return bool(d) and os.path.isfile(os.path.join(d, MARK))


def tokenizer_dir(pack: str) -> str:
    """tokenizer.json beside the pack (the pack itself, or its parent for a single file), else KYOJIN_TOKENIZER_DIR, else the GGUF's own metadata"""
    base = os.path.dirname(pack) if os.path.isfile(pack) else pack
    for d in (base, os.environ.get("KYOJIN_TOKENIZER_DIR", "")):
        if d and os.path.isfile(os.path.join(d, "tokenizer.json")):
            return d
    tk = os.path.join(base, "tekken.json")
    if os.path.isfile(tk):                                                             # a Mistral-native pack: tokenizer.json converted from tekken.json
        return tekken_tokenizer_dir(tk)
    try:
        g = gguf_of(pack)
        if g is not None:
            return gguf_tokenizer_dir(g)
        why = "not a GGUF"
    except Exception as e:                                                             # unreadable file, a vocabulary the builder refuses by name ...
        raise FileNotFoundError(f"no tokenizer.json in {base} and none from the GGUF metadata ({e}): set KYOJIN_TOKENIZER_DIR=<dir with tokenizer.json>") from e
    raise FileNotFoundError(f"no tokenizer.json in {base} ({why}): set KYOJIN_TOKENIZER_DIR=<dir with tokenizer.json>")
