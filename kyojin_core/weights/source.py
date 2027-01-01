"""One interface for every model: open_weights(path) -> WeightSource, tensors by canonical block name."""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional

import numpy as np

from . import derive as D
from . import gguf as G
from . import gguf_foreign as GX
from . import safetensors as S
from .csf_scale import scale_tensors
from .formats import NGRAM_FMT
from .names import family_for_gguf_arch, load_table
from .tensor import Tensor
from ..ref.exl3_k import exl3_k_from_width, exl3_tile_layout

EXL3_PARTS = ("trellis", "suh", "svh", "su", "sv", "mcg", "mul1", "bias")


class WeightSource:
    """names() -> canonical names; get(name) -> Tensor (bytes as stored); unmapped() -> native names with no rule
    (still readable with get(native)); kv -> GGUF metadata / safetensors __metadata__; kind in gguf | safetensors | exl3."""

    def __init__(self, kind: str, family: Optional[str], kv: dict):
        self.kind, self.family, self.kv = kind, family, kv
        self._t: Dict[str, Tensor] = {}
        self._unmapped: List[str] = []
        self._closers = []
        self._tab = None

    def _add(self, canon: Optional[str], t: Tensor):
        if canon is None:
            self._unmapped.append(t.native)
            canon = t.native
        if canon in self._t:
            raise ValueError(f"two tensors map to {canon}: {self._t[canon].native}, {t.native}")
        t.name = canon
        if self._tab is not None and self._tab.is_ssd(canon):
            if t.loc is None:
                raise ValueError(f"{canon}: flagged ssd_rows but the tensor has no file location")
            t.meta["ssd"] = True
        self._t[canon] = t
        self.__dict__.pop("_by_native", None)          # a lookup made while the source was filling (GX.derived) memoised a partial map

    def ssd_tables(self) -> List[str]:
        """Canonical names of the tensors flagged as SSD-resident row tables."""
        return [n for n, t in self._t.items() if t.ssd]

    def names(self) -> List[str]:
        return list(self._t)

    def _native(self, n):
        """a graph builder written against the file's own tensor names (GGUF `blk.N.*`) still finds a tensor the name table renamed: canonical name first, native name as the fallback"""
        m = self.__dict__.get("_by_native")
        if m is None:
            m = self.__dict__["_by_native"] = {t.native: c for c, t in self._t.items() if t.native and t.native != c}
        return m.get(n)

    def __contains__(self, n):
        return n in self._t or self._native(n) is not None

    def get(self, name: str) -> Tensor:
        try:
            return self._t[name]
        except KeyError:
            c = self._native(name)
            if c is not None:
                return self._t[c]
            raise KeyError(f"no tensor {name!r} in this {self.kind} file ({len(self._t)} tensors)") from None

    def unmapped(self) -> List[str]:
        return list(self._unmapped)

    def formats(self) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for t in self._t.values():
            c[t.fmt] = c.get(t.fmt, 0) + 1
        return c

    def close(self):
        for c in self._closers:
            c.close()
        self._closers = []
        self._t.clear()
        self.__dict__.pop("_by_native", None)


# EXL3 trellis codebooks (exllamav3 codebook.cuh / exl3_dec.cu). A packed linear carries the marker tensor of its codebook:
# `<p>.mcg` (int32 scalar) = mcg, `<p>.mul1` = mul1, neither = 3inst (the default). Only the marker's presence selects it; the value is not read.
#   3inst: x -> x * 89226354 + 64248484 (mod 2^32), then the three-instruction fp16 decode
#   mcg:   x -> x * 0xCBAC1FED (mod 2^32), then the same decode (no additive constant)
#   mul1:  x -> byte-sum(x * 0x83DCD12D) as fp16(0x6400 + sum) * fp16(0x1eee) + fp16(0xc931)  (affine in the byte sum: int8 GEMV friendly)
EXL3_CODEBOOKS = {"3inst": {"id": 0, "mul": 89226354, "add": 64248484}, "mcg": {"id": 1, "mul": 0xCBAC1FED, "add": 0},
                  "mul1": {"id": 2, "mul": 0x83DCD12D, "add": 0}}


def _exl3_meta(pre, w, parts):
    if "mcg" in parts and "mul1" in parts:
        raise ValueError(f"{pre}: both mcg and mul1 present")
    cb = "mcg" if "mcg" in parts else "mul1" if "mul1" in parts else "3inst"
    k = exl3_k_from_width(w, pre)                       # int K, or HalfK -> plain float (2.5 for w = 40)
    return {"bits": k if isinstance(k, int) else float(k), "has_mcg": "mcg" in parts, "has_mul1": "mul1" in parts, "codebook": cb, "codebook_id": EXL3_CODEBOOKS[cb]["id"],
            "codebook_mul": EXL3_CODEBOOKS[cb]["mul"], "codebook_add": EXL3_CODEBOOKS[cb]["add"], "has_bias": "bias" in parts}


def _gguf_tensor(gf: G.GgufFile, gi) -> Tensor:
    return Tensor(gi.name, gi.name, gi.fmt, gi.shape, gi.nbytes, lambda n=gi.name: gf.raw(n), loc=(gi.file.path, gi.file.data_start + gi.offset))


def _st_tensor(info) -> Tensor:
    cnt = 1
    for s in info.shape:
        cnt *= s
    return Tensor(info.name, info.name, info.fmt, info.shape, info.end - info.start, lambda i=info: S.raw(i), loc=(info.file.path, info.file.base + info.start))


MTP_PREFIXES = ("mtp.", "model.mtp.")


def mtp_side_dir(path) -> Optional[str]:
    """the directory of side MTP tensors for the pack at `path`: KYOJIN_MTP_DIR (V1 --gguf-mtp / --mtp-head), else the `<pack>/mtp` sidecar
    (V1 Mac tools/mtp_sidecar.py) when it holds safetensors, else for a .gguf model the draft-head .gguf next to it (gguf.mtp_sibling); None = the body alone. KYOJIN_MTP_DIR=0 turns the sidecar lookup off."""
    v = os.environ.get("KYOJIN_MTP_DIR", "").strip()
    if v in ("0", "off", "none"):
        return None
    if v:
        if not os.path.isdir(v) and not v.endswith((".safetensors", ".gguf")):
            raise FileNotFoundError(f"KYOJIN_MTP_DIR={v}: no such directory or .safetensors file")
        return v
    d = os.path.join(path if os.path.isdir(path) else os.path.dirname(path), "mtp")
    try:
        if any(f.endswith(".safetensors") for f in os.listdir(d)):
            return d
    except OSError:
        pass
    return G.mtp_sibling(path)                                         # a .gguf model without nextn blocks: its draft-head file next to it


def overlay_mtp(ws: WeightSource, side, table_dir: Optional[str] = None) -> List[str]:
    """add the MTP tensors of `side` (safetensors, HF names mapped by the body's name table) that the body lacks; the body always wins.
    Returns the added canonical names. One path for every engine: torch (add/wire.open_ws) and MLX (weights/pack_bind) both open through open_weights."""
    sw = open_weights(side, family=ws.family, table_dir=table_dir, _side=True)
    added = []
    for name in sw.names():
        t = sw.get(name)
        if not (name.startswith(MTP_PREFIXES) or str(t.native).startswith(MTP_PREFIXES)) or name in ws:
            continue
        ws._t[name] = t
        added.append(name)
    ws.__dict__.pop("_by_native", None)
    if added:
        ws._closers.extend(sw._closers)
        ws.mtp_side = str(side)
    return added


def rows_side(path) -> Optional[str]:
    """a GGUF in a safetensors / EXL3 pack directory (a file or a link; a shard set by its first shard): the source of the row tables the pack
    does not ship (an n-gram table published only with another quantisation of the same model). None without one."""
    if not os.path.isdir(path):
        return None
    for f in sorted(os.listdir(path)):
        if f.endswith(".gguf") and not _LATER_SHARD.search(f):
            return os.path.realpath(os.path.join(path, f))            # the real path: the set's other shards sit next to the target
    return None


_LATER_SHARD = re.compile(r"-(?!0*1-of-)\d+-of-\d+\.gguf$")


def overlay_rows(ws: WeightSource, side, table_dir: Optional[str] = None) -> List[str]:
    """add the row tables of `side` (2-D, more rows than a matrix has: gguf_common.BIG_TABLE_ROWS) that the body lacks, with every tensor of their
    module (head offsets, vocab sizes, multipliers ...). A module the body has is never touched, nothing else is taken, and the two sources must
    name the same family. Returns the added canonical names."""
    from kyojin_core.weights.gguf_common import BIG_TABLE_ROWS
    sw = open_weights(side, table_dir=table_dir, _side=True)
    if ws.family and sw.family != ws.family:
        sw.close()
        return []
    have = {n.rsplit(".", 1)[0] for n in ws.names()}
    mods = {n.rsplit(".", 1)[0] for n in sw.names()
            if len(sw.get(n).shape) == 2 and int(sw.get(n).shape[0]) > BIG_TABLE_ROWS}
    mods = {m for m in mods if not any(h == m or h.startswith(m + ".") for h in have)}
    added = [n for n in sw.names() if n.rsplit(".", 1)[0] in mods and n not in ws]
    for n in added:
        ws._t[n] = sw.get(n)
    if added:
        ws.__dict__.pop("_by_native", None)
        ws._closers.extend(sw._closers)
        ws.rows_side = str(side)
    else:
        sw.close()
    return added


def count_indexed(ws, template: str, start: int = 0) -> int:
    """how many consecutive tensors `template.format(i)` (i = start, start+1 ...) the pack holds: the one count of per-expert / shard / slice tensors"""
    n = start
    while template.format(n) in ws:
        n += 1
    return n - start


def layout_of(ws, key: str, default=None):
    """A stored-layout flag of the source's name table (tables/<family>.json "layout"); `default` without a table (or for a non-WeightSource)."""
    tab = getattr(ws, "_tab", None)
    return tab.layout.get(key, default) if tab is not None else default


def open_weights(path, family: Optional[str] = None, table_dir: Optional[str] = None,
                 header_only: bool = False, _side: bool = False) -> WeightSource:
    """path: .gguf (first shard of a set ok) or a directory holding one, .safetensors file or a directory of them (HF or EXL3 layout).
    family: table name (tables/<family>.json); for GGUF it is picked from general.architecture when omitted.
    header_only: GGUF only, skip the offset-in-file check (head copy of a big shard).
    Side MTP tensors (mtp_side_dir) are overlaid on the body (overlay_mtp); a GGUF in a pack directory supplies the row tables the pack lacks
    (rows_side / overlay_rows)."""
    path = os.path.expanduser(str(path))
    if os.path.isdir(path) and not any(n.endswith(".safetensors") and n != S.VISION_SIDECAR for n in os.listdir(path)):
        from kyojin_core.ext.mlx.foreign_gguf import find_gguf          # a GGUF directory: its (first-shard) file
        path = find_gguf(path) or path
    ws = _open(path, family, table_dir, header_only)
    side = None if (_side or header_only) else mtp_side_dir(path)
    if side:
        overlay_mtp(ws, side, table_dir)
    rows = None if (_side or header_only) else rows_side(path)
    if rows:
        overlay_rows(ws, rows, table_dir)
    return ws


def _open(path, family, table_dir, header_only) -> WeightSource:
    if os.path.isfile(path) and path.endswith(".gguf"):
        gf = G.GgufFile(path, header_only=header_only)
        fam = family or family_for_gguf_arch(str(gf.kv.get("general.architecture", "")), table_dir)
        tab = load_table(fam, table_dir) if fam else None
        ws = WeightSource("gguf", fam, gf.kv)
        ws._closers.append(gf)
        ws._tab = tab
        arch = str(gf.kv.get("general.architecture", ""))
        if GX.opted_in(tab):                                              # the table names the GGUF through the vendored V1 map + converter transforms
            for name0, gi in gf.infos.items():
                for name, part in GX.unfuse(arch, gf.kv, name0, _gguf_tensor(gf, gi)):      # a fused file tensor (Arch.unfuse) as its parts
                    ws._add(GX.canon_name(tab, name, arch, gf.kv), GX.transform(part, arch, gf.kv))
            for c, t in GX.derived(tab, arch, gf.kv, ws):                    # fused parts / a PLE table on its layer + metadata arrays
                ws._add(c, t)
            return ws
        for name, gi in gf.infos.items():
            ws._add(tab.map("gguf", name) if tab else None, _gguf_tensor(gf, gi))
        return ws
    infos, opened = S.open_set(path)
    tab = load_table(family, table_dir) if family else None
    exl3 = any(k.endswith(".trellis") for k in infos)
    ws = WeightSource("exl3" if exl3 else "safetensors", family, opened[0].metadata)
    ws._closers.extend(opened)
    ws._tab = tab
    done = set()
    plain = []                                                                 # (name the table maps, Tensor): EXL3 linears first, then the stored tensors
    if exl3:
        for k in sorted(infos):
            pre = k[:-len(".trellis")]
            if not k.endswith(".trellis") or (len(infos[k].shape) == 2 and (".shard_" in k or pre + ".head_bias" in infos)):     # 2-D = rows of an out-of-line n-gram table, not a linear
                continue
            parts = {}
            for p in EXL3_PARTS:
                if pre + "." + p in infos:
                    parts[p] = _st_tensor(infos[pre + "." + p])
                    parts[p].name = p
                    done.add(pre + "." + p)
            tr = infos[k]
            if len(tr.shape) == 2 and pre + ".signs" in infos:                   # trellis rows (an EXL3 token embedding): rings read by rows (exl3_rows)
                sg = _st_tensor(infos[pre + ".signs"])
                done.add(pre + ".signs")
                t = _st_tensor(tr)
                plain.append((pre + ".weight", Tensor(pre, pre + ".weight", "exl3_rows", (int(tr.shape[0]), int(sg.shape[0]) * int(sg.shape[1])),
                                                      t.nbytes, t._view, parts={"signs": sg}, loc=t.loc)))
                continue
            if len(tr.shape) != 3 or "suh" not in parts and "su" not in parts:
                raise ValueError(f"{pre}: not an EXL3 linear (trellis shape {tr.shape}, parts {sorted(parts)})")
            kin, nout, w = exl3_tile_layout(tr.shape)
            t = Tensor(pre, pre + ".weight", "exl3", (nout, kin), sum(p.nbytes for p in parts.values()), None,
                       parts=parts, meta=_exl3_meta(pre, w, parts))
            plain.append((pre + ".weight", t))
    scales, streams = scale_tensors(infos, lambda n: _st_tensor(infos[n]))      # compressed NVFP4 block scales: one plain `<p>.weight_scale`, decoded on read
    plain.extend((t.native, t) for t in scales)
    done |= streams
    for t, used in _fq4_tensors(infos):                                        # packed INT4 linears with a scale and an offset per 256: one q4_k matrix
        plain.append((t.name, t))
        done |= used
    for k, info in infos.items():
        if k in done:
            continue
        hk = k
        if k.endswith(".weight_packed") and k[:-len("_packed")] not in infos:     # compressed-tensors NVFP4 linear: the payload of `<p>.weight` (its scales stay native names)
            hk = k[:-len("_packed")]
        t = _st_tensor(info)
        if k.endswith(".trellis") and len(info.shape) == 2:                     # n-gram table rows: K / row_dim / codebook are in that file's header
            t.meta["st_meta"] = info.file.metadata
        plain.append((hk, t))
    if tab is None:
        for hk, t in plain:
            ws._add(hk if hk != t.native else None, t)
        return ws
    natives = {hk: t for hk, t in plain}
    taken = set()
    if tab.derive:                                                             # tensors read in another layout than stored (weights/derive.py): they replace a rename of their sources
        for canon, t, srcs in D.derived(tab.derive, natives, _dir_config(path)):
            ws._add(canon, t)
            taken.update(srcs)
    for canon, t, srcs in _row_shards(tab, natives):
        ws._add(canon, t)
        taken.update(srcs)
    blocks = _blocks(path) if tab.block_rules else []
    renamed = []
    for hk, t in plain:
        by_block = tab.map_block(hk, blocks) if blocks and hk not in taken else None
        if by_block:
            renamed.append(by_block)
        ws._add(by_block or (None if hk in taken else tab.map("hf", hk, natives)), t)      # a derive source stays readable by its native name only
    _add_concats(ws, tab, renamed)
    return ws


def _fq4_tensors(infos):
    """(q4_k Tensor `<p>.weight`, the three names it replaces) per fractional_q4 triple of 256-value groups; rows are converted when read"""
    from kyojin_core.weights.fq4 import GROUP, has_fq4
    from kyojin_core.weights.pack_ops import fq4_q4k
    for k in list(infos):
        base = k[:-len(".weight_packed")]
        if not k.endswith(".weight_packed") or not has_fq4(infos, base):
            continue
        names = (k, base + ".weight_scale", base + ".weight_offset")
        q, sc, off = (_st_tensor(infos[n]) for n in names)
        if len(q.shape) != 2 or len(sc.shape) != 2 or tuple(sc.shape) != tuple(off.shape) or int(q.shape[1]) != int(sc.shape[1]) * GROUP // 2:
            continue                                                            # other group sizes stay as stored
        n, G = (int(v) for v in sc.shape)

        def view(q=q, sc=sc, off=off):
            s, z = (np.ascontiguousarray(t.view()).reshape(-1).view(np.float16 if t.fmt == "f16" else np.dtype("<f4")).reshape(t.shape) for t in (sc, off))
            return fq4_q4k(np.ascontiguousarray(q.view()).reshape(q.shape), s, z)

        yield Tensor(base + ".weight", base + ".weight", "q4_k", (n, G * GROUP), n * G * 144, view), set(names)


def _row_shards(tab, natives: Dict[str, Tensor]):
    """the table's `row_shards` rules: (canonical name, one row table over the parts in layer order, the parts' names). Nothing is read or copied: the
    tensor carries where each part's rows are (meta "row_shards": rows, file, offset), for SsdRowTable."""
    for canon, rx in tab.row_shards:
        parts = sorted((int(m.group("L")), k) for k in natives for m in [rx.match(k)] if m)
        ts = [natives[k] for _, k in parts]
        if not ts:
            continue
        if any(t.fmt != ts[0].fmt or len(t.shape) != 2 or t.shape[1] != ts[0].shape[1] or t.loc is None for t in ts):
            raise ValueError(f"{canon}: parts of one row table differ in format or width: {[(t.native, t.fmt, tuple(t.shape)) for t in ts]}")
        meta = {"row_shards": [(int(t.shape[0]), *t.loc) for t in ts]}
        fmt, dim, used = ts[0].fmt, int(ts[0].shape[1]), [k for _, k in parts]
        if ts[0].native.endswith(".trellis"):
            fmt, (meta["ngram"], dim, side) = NGRAM_FMT, _ngram_parts(natives, ts)
            used += side
        yield canon, Tensor(canon, "", fmt, (sum(int(t.shape[0]) for t in ts), dim), sum(int(t.nbytes) for t in ts), None, loc=ts[0].loc, meta=meta), used


def _ngram_parts(natives: Dict[str, Tensor], ts: List[Tensor]):
    """the parts of an `exl3_ngram_trellis` table (exllamav3 conversion/ngram.py: one trellis ring per row, decoded value + its hash head's bias), laid end
    to end in the order of `ts` -> ({"bias": fp32 [heads of all parts, dim], "starts": first row of each head in the joined table}, dim, side tensor names).
    A part's `head_offsets` count from its own first row. A table that does not describe its own rows is refused: it would decode to noise."""
    bias, starts, side, first, dim = [], [], [], 0, 0
    for t in ts:
        md, pre = t.meta.get("st_meta") or {}, t.native[:-len(".trellis")]
        if md.get("format") != "exl3_ngram_trellis" or md.get("codebook") != "mul1":
            raise ValueError(f"{t.native}: not an exl3_ngram_trellis mul1 table (header format {md.get('format')!r}, codebook {md.get('codebook')!r})")
        K, dim = int(md["K"]), int(md["row_dim"])
        names = [f"{pre}.{n}" for n in ("head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers")]
        if missing := [n for n in names if n not in natives]:
            raise ValueError(f"{t.native}: the table lacks {', '.join(missing)}")
        hb, off, size = (natives[n] for n in names[:3])
        off, size = (np.ascontiguousarray(a.view()).reshape(-1).view("<i8") for a in (off, size))
        if dim * K % 16 or int(t.shape[1]) != 1 + dim * K // 16 or tuple(hb.shape) != (len(off), dim):
            raise ValueError(f"{t.native}: rows of {t.shape[1]} words and head_bias {tuple(hb.shape)} do not fit K={K}, row_dim={dim}, {len(off)} heads")
        if not np.array_equal(off, np.cumsum(size) - size) or int(size.sum()) != int(t.shape[0]):
            raise ValueError(f"{t.native}: head_offsets / head_vocab_sizes do not cover its {t.shape[0]} rows head after head")
        bias.append(D._f32(hb))
        starts.append(off + first)
        side += names
        first += int(t.shape[0])
    return {"bias": np.concatenate(bias), "starts": np.concatenate(starts)}, dim, side


def _dir_config(path) -> dict:
    """config.json next to a safetensors set (its text_config merged on top): the sizes a table's derive ops name"""
    import json
    d = path if os.path.isdir(path) else os.path.dirname(path)
    if not os.path.isfile(os.path.join(d, "config.json")) and os.path.isfile(os.path.join(d, "params.json")):
        try:
            with open(os.path.join(d, "params.json")) as f:                      # a Mistral-native pack (weights/params_json.py)
                return json.load(f)
        except (OSError, ValueError):
            return {}
    try:
        with open(os.path.join(d, "config.json")) as f:
            c = json.load(f)
    except (OSError, ValueError):
        return {}
    return {**c, **(c.get("text_config") or {})}


def _blocks(path) -> list:
    """the (mixer, ffn) blocks of config.json's hybrid_layer_pattern, [] without one (weights/names block_rules)"""
    pattern = _dir_config(path).get("hybrid_layer_pattern")
    if not pattern:
        return []
    from kyojin_core.graph.builders.wide_stream_hybrid import blocks_of
    return blocks_of(str(pattern))


def _concat_tensor(canon: str, parts: List[Tensor]) -> Tensor:
    """one tensor over its parts' rows, in order (rows are independent in every stored format): stored bytes concatenated on demand, never re-encoded"""
    import numpy as np
    p0 = parts[0]
    bad = any(p.fmt != p0.fmt or tuple(p.shape[1:]) != tuple(p0.shape[1:]) or not p.shape for p in parts)

    def view():
        if bad:                                       # raised when the bytes are read, not at open: a binder may still merge the parts (mlx quantised)
            raise ValueError(f"{canon}: concat parts differ in format / trailing shape: {[(p.native, p.fmt, tuple(p.shape)) for p in parts]}")
        return np.concatenate([p.view() for p in parts], axis=0)
    shape = (sum(int(p.shape[0]) for p in parts),) + tuple(p0.shape[1:])
    return Tensor(canon, "", p0.fmt, shape, sum(p.nbytes for p in parts), view,
                  parts={str(i): p for i, p in enumerate(parts)}, meta={"concat": [p.native for p in parts]})


def _add_concats(ws: WeightSource, tab, renamed=()):
    """the table's `concat` rules: the fused canonical tensor from the file's parts (V1 Mac: mlx-vlm sanitize concatenates q / k / v and their scales the same way)"""
    if tab is None or not getattr(tab, "concat", None):
        return
    natives = {t.native: c for c, t in ws._t.items() if t.native}
    natives.update((c, c) for c in renamed)          # parts whose file name is another spelling (block_rules)
    for canon_pat, part_pats, rx0 in tab.concat:
        for nat in natives:
            m = rx0.match(nat)
            if not m:
                continue
            gd = m.groupdict()
            canon = canon_pat.format(**gd)
            names = [pp.format(**gd) for pp in part_pats]
            if canon in ws._t or not all(n in natives for n in names):
                continue
            ws._add(canon, _concat_tensor(canon, [ws._t[natives[n]] for n in names]))
    ws.__dict__.pop("_by_native", None)
