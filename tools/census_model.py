"""Per-model memory census behind `python tools/mem_census.py --pack DIR ...` (tools/mem_census.py keeps census(be) / report(be) for the backend
caches). One JSON line per run (--out appends it to a file too):

  weights_disk_bytes   the pack files (*.safetensors / *.gguf, side heads included)
  memory               host RSS (every runtime), torch memory_allocated / reserved / peak (cuda, rocm), MLX active / peak: before load, after
                       load + materialization of every graph weight, after the probe pass
  resident_bytes       after_probe - before on the basis (torch_allocated on a GPU, mlx_active on MLX, rss on CPU)
  kv                   analytic bytes at --ctx per kv slot (GQA k + v; MLA latent kv_lora + rope; windows honoured; under KYOJIN_KV_BITS the
                       kv/qc_static packed store: codes + fp16 group scales, 256-row pages, full-attention slots only) and, with --probe-tokens N,
                       the measured state bytes after an N-token prefill (the minimal KV)
  overhead_bytes       resident - (weights_disk + minimal KV): dequantised / widened copies, graph pools, allocator slack, runtime
  by_role / top        every tensor reachable from the weights cache, the backend and the spec head, one entry per storage
  lazy_experts         per-expert lazy stacks (gguf_torch.LazyStack): experts touched / total and the stored bytes never built
  unnamed / disk_other_examples   walked storages without a weight name (by attribute path) / the largest stored names no role regex matches
  flags                fp32_copy (embed / lm_head resident fp32, stored narrower); duplicate / dtype_copy / host_shadow (one weight name in several
                       memory regions holding the same element count: same device + dtype / same device, two dtypes / one copy per device;
                       a region = storage data_ptr + byte offset + nbytes, so aliases and the parts of a quantised weight are not copies;
                       from mem_census.census too), gdn_ba_halves_kept (the [b; a] joint weight while both
                       halves stay resident), dense_kv_with_packed (fp16 / bf16 / fp32 k / v state while KYOJIN_KV_BITS or KYOJIN_TQ is active),
                       mtp_unshared_embed_head (a spec head holding its own [vocab, hidden] tensor)
flag bytes overlap (a duplicate can also be an fp32 copy): read them as pointers, not as a sum to subtract."""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib
import json
import os
import platform
import re
import sys
import time

VERSION = 3                                                      # 2: copies by holder, canonical names, spec draft probe, MTP head KV; 3: pinned_by_base
KV_KEYS = {"k", "v", "kv", "ck", "cv", "K", "V", "kc", "vc", "kk", "vv", "latent"}
ROLES = [  # (role, regex on the canonical name): first match wins
    ("mtp", r"^(mtp|spec|draft|nextn)[._]"),
    ("embed", r"(^|\.)(embed|tok_embeddings|embed_tokens|token_embd)(\.|$)"),
    ("lm_head", r"(^|\.)(head|lm_head|output)\.weight$"),
    ("experts", r"\.(moe\.experts|experts)\.|_exps\."),
    ("moe_shared", r"\.moe\.(shared|router)|_shexp\.|\.ffn_gate_inp\."),
    ("gdn", r"\.(gdn|linear_attn|ssm)\."),
    ("attn", r"\.(attn|self_attn|attention|kda)\.|\.attn_(?!norm\.)"),
    ("mlp", r"\.(mlp|ffn)\.|\.ffn_(gate|up|down)\."),
    ("norm", r"norm"),
]


def role_of(name: str) -> str:
    for r, rx in ROLES:
        if re.search(rx, name or ""):
            return r
    return "other"


def pack_files(pack: str):
    if os.path.isfile(pack):
        return [pack]
    out = []
    for root, _, fs in os.walk(pack):
        out += [os.path.join(root, f) for f in fs if f.endswith((".safetensors", ".gguf"))]
    return sorted(out)


def rss_bytes() -> int:
    from kyojin_core.weights.residency import rss_bytes as r
    return int(r())


# ------------------------------------------------------------------ tensor walk
def _is_torch(o):
    return type(o).__module__.startswith("torch") and hasattr(o, "untyped_storage")


def _is_mx(o):
    return type(o).__module__.startswith("mlx") and hasattr(o, "nbytes") and hasattr(o, "dtype") and hasattr(o, "shape")


def _key_name(k):
    """a weight name out of a cache key: 'name', ('name', dtype), ('ba', 'name') -> (name, tag)"""
    if isinstance(k, str):
        return k, ""
    if isinstance(k, tuple):
        strs = [x for x in k if isinstance(x, str)]
        if len(strs) >= 2 and "." not in strs[0]:
            return strs[1], strs[0]
        if strs:
            return strs[0], ""
    return None, ""


OWN_MODULES = ("kyojin_core", "__main__", "tests")


def _attrs(o):
    """the attributes to walk of a project object (instance __dict__ and __slots__) or a types.SimpleNamespace; None for anything else"""
    if isinstance(o, type) or callable(o) and not hasattr(o, "__dict__"):
        return None
    mod = type(o).__module__.split(".")[0]
    if type(o).__name__ == "SimpleNamespace" and mod == "types":
        return dict(vars(o))
    if mod not in OWN_MODULES:
        return None
    d = dict(vars(o)) if hasattr(o, "__dict__") else {}
    for c in type(o).__mro__:
        for k in getattr(c, "__slots__", ()) or ():
            if isinstance(k, str) and k not in d and k not in ("__dict__", "__weakref__") and hasattr(o, k):
                d[k] = getattr(o, k)
    return d


class Ref(tuple):
    """one reference to a tensor: owner, name, tag, storage id, dtype, region (storage data_ptr, byte offset, nbytes), shape, device, holder
    (the path of the object / cache entry that holds the weight: the parts of one quantised weight share it)"""
    __slots__ = ()
    owner, name, tag, sid, dtype, region, shape, device, holder = (property(lambda s, i=i: s[i]) for i in range(9))


class Walk:
    def __init__(self):
        self.storages = {}                                       # storage id -> entry (first owner wins)
        self.refs = []                                           # Ref per reference (a storage seen through several names / views: several refs)
        self.names_by_id = {}                                    # id(weight object) -> canonical name: backend caches keyed by id(w) get a name
        self.lazy = []                                           # lazy per-expert stacks (n_experts + an expert cache): touched / total
        self.slabs = []                                          # whole expert stacks uploaded as slabs (foreign_quant_kernels._upload_moe_kq)
        self.canon = {}                                          # native name (GGUF blk.N.*, what a graph may ask for) -> canonical name
        self.pinned = {}                                         # storage id -> entry: the storage of a walked view's _base, when it is not the
                                                                 # view's own storage (`.data =` re-pointed the view): alive, unseen by the walk
        self._alive = []                                         # strong refs to every object walked or named by id: storages and ids are keys
                                                                 # here, so a temporary freed mid-walk must not lend its data_ptr / id() to a
                                                                 # live object (two holders merged, a live object skipped as already seen)

    def name_id(self, o, name: str):
        """name the backend cache keys that carry id(o); o is kept alive for the Walk's lifetime (its id cannot be reused)"""
        self._alive.append(o)
        self.names_by_id[id(o)] = name

    def add(self, owner, name, tag, t, role=None, path="", holder=None):
        name = self.canon.get(name, name)
        if _is_torch(t):
            st = t.untyped_storage()
            sid, nb = ("t", st.data_ptr(), str(t.device)), int(st.nbytes())
            dt, dev = str(t.dtype).replace("torch.", ""), str(t.device)
            region = (st.data_ptr(), int(t.storage_offset()) * t.element_size(), int(t.numel()) * t.element_size())
            self._pin(owner, name, t, st)
        elif _is_mx(t):
            sid, nb, dt, dev = ("m", id(t)), int(t.nbytes), str(t.dtype).replace("mlx.core.", ""), "mlx"
            region = (id(t), 0, nb)
        else:
            return
        if nb == 0:
            return
        if sid not in self.storages:
            self.storages[sid] = {"name": name, "owner": owner, "tag": tag, "dtype": dt, "shape": list(t.shape), "bytes": nb, "device": dev,
                                  "role": role or role_of(name or ""), "path": path[:160]}
        self.refs.append(Ref((owner, name, tag, sid, dt, region, tuple(t.shape), dev, holder or path or owner)))

    def _pin(self, owner, name, t, st):
        """a view keeps its _base, and the _base its storage: when that storage is not the view's own (a `.data =` re-point, e.g. a released
        MLA source that was a reshape view), its bytes are alive but reached by no walked tensor. Recorded once per storage."""
        b = getattr(t, "_base", None)
        if b is None:
            return
        bs = b.untyped_storage()
        if bs.data_ptr() == st.data_ptr() or int(bs.nbytes()) == 0:
            return
        sid = ("t", bs.data_ptr(), str(b.device))
        if sid not in self.pinned:
            self._alive.append(b)
            self.pinned[sid] = {"name": name, "owner": owner, "dtype": str(b.dtype).replace("torch.", ""), "view_dtype": str(t.dtype).replace("torch.", ""),
                                "base_shape": list(b.shape), "bytes": int(bs.nbytes()), "device": str(b.device)}

    def pinned_bytes(self) -> int:
        """bytes of base storages pinned by views and held by no walked tensor (not in total(): add them to compare with torch_allocated)"""
        return int(sum(e["bytes"] for sid, e in self.pinned.items() if sid not in self.storages))

    def _name_of_key(self, k):
        """(name, tag) of a cache key; an int key (or tuple member) that is id() of a known weight object gives that weight's name"""
        kn, kt = _key_name(k)
        if kn and "." in kn:
            return kn, _tag(kt)
        for x in (k if isinstance(k, tuple) else (k,)):
            if isinstance(x, int) and not isinstance(x, bool) and x in self.names_by_id:
                return self.names_by_id[x], _tag(kt or (kn or ""))
        return kn, _tag(kt)

    def walk(self, owner, o, name=None, tag="", depth=0, seen=None, role=None, path=None, holder=None):
        """role: inherited role override. A class attribute `_census_role` (exl3_kernels.ExpertStack, the lazy expert banks built at the
        first MoE call and kept under backend._k1, and the per-backend expert objects) gives the tensors below it that role (their keys carry
        ids, not names); `_census_skip` names attributes not walked (references the object does not own, e.g. the weight source).
        holder: a cache entry keyed by a weight name (or the id of a weight object) and an object carrying a weight name each start a holder;
        every tensor below shares it (the trellis / suh / svh / scales of one quantised weight, the slabs + pointer tables of one expert stack)"""
        seen = set() if seen is None else seen
        path = owner if path is None else path
        holder = owner if holder is None else holder
        if id(o) in seen or depth > 8:
            return
        seen.add(id(o))
        self._alive.append(o)
        if _is_torch(o) or _is_mx(o):
            self.add(owner, name, tag, o, role, path, holder)
            return
        if isinstance(o, dict):
            if {"g_buf", "u_buf", "d_buf"} <= set(o):              # foreign_quant_kernels._upload_moe_kq: one whole expert stack, uploaded as slabs
                self.slabs.append({"name": self.canon.get(name, name), "experts": o.get("E")})
            for k, v in list(o.items()):
                kn, kt = self._name_of_key(k)
                named = bool(kn and "." in kn)
                p = f"{path}[{str(k)[:40]}]"
                self.walk(owner, v, kn if named else name, kt or tag, depth + 1, seen, role, p, p if named else holder)
            return
        if isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                self.walk(owner, v, name, tag, depth + 1, seen, role, f"{path}[{i}]" if i < 2 else f"{path}[*]", holder)
            return
        if callable(o) and getattr(o, "__closure__", None) and str(getattr(o, "__module__", "") or "").split(".")[0] in OWN_MODULES:
            for i, cell in enumerate(o.__closure__):                 # lazy caches held by a closure (wire.torch_weights, the GGUF weight fns)
                try:
                    v = cell.cell_contents
                except ValueError:
                    continue
                self.walk(owner, v, name, tag, depth + 1, seen, role, f"{path}.<closure {o.__name__}>", holder)
            return
        d = _attrs(o)
        if d is not None:
            role = getattr(type(o), "_census_role", None) or role
            skip = getattr(type(o), "_census_skip", ())
            if isinstance(d.get("n_experts"), int) and isinstance(d.get("cache"), dict) and "t" in d:    # gguf_torch.LazyStack: experts dequantised on first use
                t = d["t"]
                self.lazy.append({"name": getattr(t, "name", None) or name, "touched": len(d["cache"]), "total": d["n_experts"],
                                  "lru_cap": d.get("cap"), "disk_bytes": int(getattr(t, "nbytes", 0) or 0)})
                role = role or "experts"
            own = d.get("name")
            own = own if isinstance(own, str) and "." in own else None   # a weight name; a class label ('rocm', 'torch_ref') is not one
            if own and own != name:
                holder = path
            for k, v in list(d.items()):
                if k in skip:
                    continue
                self.walk(owner, v, own or name, tag, depth + 1, seen, role, f"{path}.{type(o).__name__}.{k}", holder)

    def total(self, owners=None):
        return sum(e["bytes"] for e in self.storages.values() if owners is None or e["owner"] in owners)


def _tag(t: str) -> str:
    """cache-key tags: the MLA absorb entries (mla_absorb: 'mla_kvb' / 'mla_split_kvb') are named mla_derived"""
    return "mla_derived" if isinstance(t, str) and t.startswith("mla_") else t


def _numel(shape) -> int:
    n = 1
    for x in shape:
        n *= int(x)
    return n


def _holders(copies) -> dict:
    """region -> (numel, dtype, device, holder) of the distinct regions of one name. A 5th tuple member is the holder (Ref.holder); without
    it every region is its own holder (mem_census.census entries: one cache key each). All the regions of ONE storage (data_ptr) are one
    allocation, so one holder: a view, a slice of a packed buffer, the same tensor under two keys (an alias, never a copy)."""
    uniq, by_ptr = {}, {}
    for c in copies:
        region, shape, dt, dev = c[:4]
        h = c[4] if len(c) > 4 else region
        h = by_ptr.setdefault((region[0], dev), h)
        uniq.setdefault(region, (_numel(shape), dt, dev, h))
    return uniq


def copy_kind(copies) -> str | None:
    """copies: [(region, shape, dtype, device[, holder])] of ONE name. Regions are (storage data_ptr, byte offset, nbytes). Tensors held by ONE
    holder are components of one weight (trellis / suh / svh / mcg of an EXL3 weight, codes + index, the slabs + pointer tables of an expert
    stack), never copies; regions of one storage are aliases. Between DIFFERENT holders, of tensors with the same element count:
    'duplicate' = one device, one dtype; 'dtype_copy' = one device, different dtypes (a widened / narrowed copy); 'host_shadow' = different
    devices (a host tensor, e.g. the mapped file or a staging copy, next to the device copy: not device memory). None otherwise."""
    by_numel = {}
    for n, dt, dev, h in _holders(copies).values():
        by_numel.setdefault(n, []).append((h, dt, dev))
    kind = None
    rank = {"duplicate": 3, "dtype_copy": 2, "host_shadow": 1, None: 0}
    for grp in by_numel.values():
        for i, (h1, dt1, dev1) in enumerate(grp):
            for h2, dt2, dev2 in grp[i + 1:]:
                if h1 == h2:
                    continue
                k = ("duplicate" if dt1 == dt2 else "dtype_copy") if dev1 == dev2 else "host_shadow"
                kind = k if rank[k] > rank[kind] else kind
    return kind


def find_flags(w: Walk, disk_fmt: dict, packed_kv: bool, leaves, embed_shapes, be_census=None):
    flags = []
    pins = [(sid, e) for sid, e in w.pinned.items() if sid not in w.storages]
    if pins:
        flags.append({"flag": "pinned_by_base", "name": f"{len(pins)} view base storage(s)", "bytes": int(sum(e["bytes"] for _, e in pins)),
                      "storages": len(pins), "examples": sorted({e["name"] or "?" for _, e in pins})[:8],
                      "dtypes": sorted({f"{e['dtype']}->{e['view_dtype']}" for _, e in pins}),
                      "note": "a view's _base keeps a storage the view no longer uses (`.data =` re-point): alive, outside tensors_resident_bytes"})
    for e in w.storages.values():
        if e["role"] in ("embed", "lm_head") and e["dtype"] == "float32" and disk_fmt.get(e["name"], "f32") not in ("f32", "float32"):
            flags.append({"flag": "fp32_copy", "name": e["name"], "bytes": e["bytes"], "stored": disk_fmt.get(e["name"]),
                          "note": f"{e['role']} resident as fp32 ({e['owner']})"})
    by_name, copies = {}, {}
    for r in w.refs:
        if r.name and not r.tag:
            by_name.setdefault(r.name, {})[r.sid] = (r.owner, r.dtype)
            copies.setdefault(r.name, []).append((r.region, r.shape, r.dtype, r.device, r.holder))
    seen_dup = set()
    for name, sids in sorted(by_name.items()):
        kind = copy_kind(copies[name]) if len(sids) > 1 else None
        if kind:
            per_h, counted = {}, set()                            # bytes per holder (a storage counted once): everything but the largest holder
            for r in w.refs:
                if r.name == name and not r.tag and r.sid not in counted:
                    counted.add(r.sid)
                    per_h[r.holder] = per_h.get(r.holder, 0) + w.storages[r.sid]["bytes"]
            seen_dup.add(name)
            flags.append({"flag": kind, "name": name, "bytes": int(sum(per_h.values()) - max(per_h.values())), "copies": len(per_h),
                          "where": sorted({f"{o}:{d}" for o, d in sids.values()}), "holders": sorted(per_h)[:4]})
    for name, ents in sorted(((be_census or {}).get("dups") or {}).items()):  # mem_census.census(be): same name in _w / _t / _lin or two dtypes
        if name in seen_dup:
            continue
        regs = [x[3] for x in ents if len(x) > 3]
        kind = copy_kind([c for rs in regs for c in rs]) if len(regs) == len(ents) else "duplicate"   # no regions (old census): by name
        if kind:
            extra = sorted((x[2] for x in ents), reverse=True)[1:]
            flags.append({"flag": kind, "name": name, "bytes": int(sum(extra)), "copies": len(ents),
                          "where": sorted({f"{x[0]}:{x[1]}" for x in ents})})
    for owner, name, tag, sid, dt, *_ in w.refs:
        if tag == "ba" and name:
            a_name = re.sub(r"\.b(\.weight)?$", r".a\1", name)
            if a_name != name and name in by_name and a_name in by_name:
                halves = {s for n in (name, a_name) for s in by_name[n]} - {sid}     # halves that are views of [b; a] cost nothing
                if halves:
                        flags.append({"flag": "gdn_ba_halves_kept", "name": name, "bytes": int(sum(w.storages[s]["bytes"] for s in halves)),
                                  "note": "[b; a] joint weight built while the b and a copies stay resident"})
    if packed_kv:
        for slot, key, dt, nb in leaves:
            if key in KV_KEYS and dt in ("float16", "bfloat16", "float32"):
                flags.append({"flag": "dense_kv_with_packed", "name": f"{slot}.{key}", "bytes": nb, "dtype": dt,
                              "note": "dense KV kept while KYOJIN_KV_BITS / KYOJIN_TQ is active"})
    for e in w.storages.values():
        if e["owner"] == "spec_head" and tuple(e["shape"]) in embed_shapes:
            flags.append({"flag": "mtp_unshared_embed_head", "name": e["name"], "bytes": e["bytes"],
                          "note": "spec / MTP head holds its own [vocab, hidden] tensor instead of sharing embed / lm_head"})
    return flags


def fq_flags() -> list[dict]:
    """flag fq_ext_unavailable: on a CUDA / HIP host, the foreign-quant kernels of kyojin_ext did not load (foreign_quant_kernels.ext_status:
    no in-tree build, missing symbols or the load exception): GGUF K-quant / nvfp4 weights run the generic path."""
    try:
        from kyojin_core.backends import foreign_quant_kernels as FQ
        st = FQ.ext_status()
        if st["available"] or not FQ._gpu_host():
            return []
    except Exception:                                            # noqa: BLE001  (no torch backend)
        return []
    return [{"flag": "fq_ext_unavailable", "name": "kyojin_ext foreign-quant kernels", "bytes": 0, "reason": st["reason"]}]


def mla_flags(backend) -> list[dict]:
    """flag mla_source_and_derived: MLA layers whose absorb weights are a derived copy (dtype change / device move, backends/mla_absorb.py)
    next to their still-referenced source: 2 copies per layer until the loader frees the source. One flag for all such layers."""
    cache = getattr(backend, "_kvb_cache", None) if backend is not None else None
    if not cache:
        return []
    try:
        from kyojin_core.backends.mla_absorb import source_and_derived
    except Exception:                                            # noqa: BLE001  (no torch backend)
        return []
    ents = source_and_derived(cache)
    if not ents:
        return []
    return [{"flag": "mla_source_and_derived", "name": f"{len(ents)} MLA layer(s)", "bytes": int(sum(e["derived_bytes"] for e in ents)),
             "source_bytes": int(sum(e["source_bytes"] for e in ents)), "layers": len(ents),
             "why": sorted({e["why"] for e in ents}), "derived_dtype": sorted({e["derived_dtype"] for e in ents}),
             "source_dtype": sorted({d for e in ents for d in e["source_dtype"]}),
             "note": "absorb weights held as source + derived copy (the loader may free the source)"}]


# ------------------------------------------------------------------ KV
def kv_bits():
    """(k_bits, v_bits) of KYOJIN_KV_BITS parsed as kv/qc_static.bits does ('4' = 4,4; '4,8'; '4/8'), or None for the fp16 store"""
    s = os.environ.get("KYOJIN_KV_BITS", "").strip().lower()
    if s in ("", "0", "16", "off", "fp16", "none"):
        return None
    try:
        p = [int(x) for x in s.replace("/", ",").split(",") if x.strip()]
    except ValueError:
        return None
    kb, vb = p[0], (p[1] if len(p) > 1 else p[0])
    return (kb, vb) if 2 <= kb <= 8 and 2 <= vb <= 8 else None


def kv_elem_bytes():
    """(key bytes, value bytes, packed) per element without the scales: KYOJIN_KV_BITS, else fp16"""
    b = kv_bits()
    return (b[0] / 8.0, b[1] / 8.0, True) if b else (2.0, 2.0, False)


KV_PAGE, KV_GROUP = 256, 32                                      # kv/qc_static.PAGE (capacity rounded up), H32 group (one fp16 scale per 32 values)


def kv_at(states: dict, ctx: int):
    """analytic KV bytes at ctx per kv slot; other state kinds are listed as unmodeled (the probe measures them). Under KYOJIN_KV_BITS the
    packed store of kv/qc_static: full-attention GQA slots with head_dim % 32 == 0 and <= 512 hold, per row, n_kv * hd * (kb + vb) / 8 bytes of
    codes + one fp16 scale per 32-value group for k and for v, the capacity rounded up to 256-row pages; window / sink / MLA slots stay fp16."""
    b = kv_bits()
    per, unmodeled, packed_slots, dense_slots = {}, [], [], []
    for slot, sp in states.items():
        if sp.get("kind") != "kv":
            unmodeled.append(f"{slot}:{sp.get('kind')}")
            continue
        win = int(sp.get("window") or 0)
        n = min(ctx, win) if win > 0 else ctx
        if "kv_lora" in sp:
            row = (int(sp["kv_lora"]) + int(sp.get("rope_dim") or 0)) * 2.0
        elif "n_kv" in sp and "head_dim" in sp:
            nkv, hd = int(sp["n_kv"]), int(sp["head_dim"])
            if b and win <= 0 and not sp.get("sinks") and 0 < hd <= 512 and hd % KV_GROUP == 0:
                row = nkv * hd * (b[0] + b[1]) / 8.0 + 2 * (nkv * hd // KV_GROUP) * 2
                n = -(-n // KV_PAGE) * KV_PAGE
                packed_slots.append(slot)
            else:
                row = nkv * hd * 4.0
        else:
            unmodeled.append(f"{slot}:kv?")
            continue
        if b and slot not in packed_slots:
            dense_slots.append(slot)
        per[slot] = int(row * n)
    kb, vb, packed = kv_elem_bytes()
    return {"ctx": ctx, "bytes": int(sum(per.values())), "per_slot_max": max(per.values()) if per else 0, "slots": len(per),
            "modeled_slots": sorted(per), "mtp_bytes": int(sum(v for k, v in per.items() if "mtp" in k)),
            "elem_bytes": [kb, vb], "packed_env": packed, "bits": list(b) if b else None, "packed_slots": len(packed_slots),
            "fp16_slots_under_bits": dense_slots, "unmodeled": unmodeled}


CONST_STATE_KINDS = ("recurrent", "conv", "ngram", "ple")        # size independent of the context: the probe measures them exactly
GROWING_STATE_KINDS = ("kpool", "qsa", "swa_pool")               # grow with the context: a linear estimate from the probe


def states_by_kind(graph_states: dict, leaves, probe_tokens: int, ctx: int, kv_modeled_slots) -> dict:
    """per state kind of the graph: slots, probe-measured bytes and the bytes at ctx (exact for the constant kinds, bytes x ctx / probe tokens
    for the growing ones, labelled an estimate); the kv slots the formulas modeled are left out. MTP slots (name contains 'mtp') are split out."""
    by_slot = {}
    for slot, _k, _dt, nb in leaves:
        by_slot[slot] = by_slot.get(slot, 0) + nb
    out = {}
    for slot, sp in (graph_states or {}).items():
        kind = sp.get("kind")
        if kind == "kv" and slot in kv_modeled_slots:
            continue
        key = f"{kind}_mtp" if "mtp" in slot else str(kind)
        x = out.setdefault(key, {"slots": 0, "probe_bytes": 0, "at_ctx_bytes": 0, "basis": None})
        x["slots"] += 1
        m = by_slot.get(slot, 0)
        x["probe_bytes"] += m
        if kind in CONST_STATE_KINDS:
            x["at_ctx_bytes"] += m
            x["basis"] = "probe (constant in ctx)"
        elif probe_tokens > 0:
            x["at_ctx_bytes"] += int(m * ctx / probe_tokens)
            x["basis"] = "estimate: probe x ctx / probe tokens" if kind in GROWING_STATE_KINDS else "estimate (kind not classified)"
    return out


def state_leaves(states):
    out = []
    for slot, st in (states or {}).items():
        items = st.items() if isinstance(st, dict) else vars(st).items() if hasattr(st, "__dict__") else []
        for k, v in items:
            if _is_torch(v) and v.numel():
                out.append((slot, k, str(v.dtype).replace("torch.", ""), int(v.element_size() * v.numel())))
            elif _is_mx(v):
                out.append((slot, k, str(v.dtype).replace("mlx.core.", ""), int(v.nbytes)))
    return out


# ------------------------------------------------------------------ runtimes


def _stack_name(n: str) -> str:
    """layers.3.moe.experts.17.gate.weight -> layers.3.moe.experts.gate.weight (the stacked name a graph asks for)"""
    return re.sub(r"\.experts\.\d+\.", ".experts.", n)


def stored_index(pack, graph_names) -> dict:
    """the pack index against the graph: stored bytes per role of every tensor and of the tensors the graph loads (a name of the graph, or an
    expert of one of its stacked names), the largest stored names the graph never loads, the largest names no role regex matches.
    {} when the core source cannot open the pack."""
    try:
        from kyojin_core.add import source, wire
        ws = wire.open_ws(pack, source.read_config(pack, source.detect_format(pack)))
        names = list(ws.names())
    except Exception:                                            # noqa: BLE001
        return {}
    g = set()
    for x in graph_names or ():                                  # a graph may ask for the native GGUF name (blk.N.*): count its canonical tensor
        try:
            g.add(getattr(ws.get(x), "name", None) or x if x in ws else x)
        except Exception:                                        # noqa: BLE001
            g.add(x)
    roles, used, unused, other = {}, {}, [], []
    for n in names:
        r, nb = role_of(n), int(ws.get(n).nbytes)
        roles[r] = roles.get(r, 0) + nb
        if n in g or _stack_name(n) in g:
            used[r] = used.get(r, 0) + nb
        else:
            unused.append((nb, n))
        if r == "other":
            other.append((nb, n))
    return {"stored_bytes": int(sum(roles.values())), "used_bytes": int(sum(used.values())), "roles": roles, "roles_used": used,
            "unused_bytes": int(sum(nb for nb, _ in unused)), "unused_top": {n: nb for nb, n in sorted(unused, reverse=True)[:8]},
            "other_examples": {n: nb for nb, n in sorted(other, reverse=True)[:8]}}


UNMODELED_FRAC = 0.9
ROLE_GAP_HINT = {"mtp": "the MTP head is bound per session (spec/binder.bind_drafter), not by load_pack: rerun with --spec-head",
                 "mtp_bound": "the head was bound (kv.probe.spec_head) but no tensor with an mtp name was walked: see kv.probe.spec_draft (its "
                              "weights are uploaded at the first draft) and resident_other_examples (a key without the mtp name)",
                 "experts": "expert banks are built at the first MoE call (use --probe-tokens N) or per expert (see lazy_experts)"}


def weights_check(disk: int, resident: int, kv_probe: int, disk_roles: dict, by_role: dict, basis: str, spec_bound: bool = False) -> tuple[dict, list]:
    """weights resident vs on disk: in total on the allocator basis (resident - probe state) and per role from the walked tensors. Flag
    unmodeled_weights when the resident weights are under UNMODELED_FRAC x disk (lazy banks never built: run with --probe-tokens N; or
    allocations outside the basis), listing the roles under the same fraction."""
    w_res = int(resident - kv_probe)
    roles = {r: {"disk": int(d), "resident_walked": int(by_role.get(r, {}).get("bytes", 0))} for r, d in sorted(disk_roles.items(), key=lambda kv: -kv[1])}
    for r, x in by_role.items():
        roles.setdefault(r, {"disk": 0, "resident_walked": int(x["bytes"])})
    short = [r for r, x in roles.items() if x["disk"] and x["resident_walked"] < UNMODELED_FRAC * x["disk"]]
    for r, x in roles.items():
        if x["disk"] and not x["resident_walked"]:
            x["hint"] = ROLE_GAP_HINT.get("mtp_bound" if r == "mtp" and spec_bound else r, "no walked tensor has this role: the weight is held under a key without its name (see unnamed), "
                                             "or the role regex misses the name the backend uses")
    flags = []
    if disk and w_res < UNMODELED_FRAC * disk:
        flags.append({"flag": "unmodeled_weights", "name": f"{len(short)} role(s)", "bytes": int(disk - max(w_res, 0)), "resident": w_res, "disk": int(disk),
                      "basis": basis, "roles": short,
                      "note": f"resident weights < {UNMODELED_FRAC} x disk on {basis}: lazy weights never built (e.g. the expert banks, built at the first "
                              "MoE call: use --probe-tokens N) or allocations outside the basis; resident_bytes / overhead_bytes are not usable"})
    return {"weights_resident_bytes": w_res, "weights_by_role": roles}, flags


def stored_formats(pack, names) -> dict:
    """graph name and canonical name -> stored format (f32 / bf16 / q4_k / exl3 ...) from the pack index; {} when the core source cannot open it"""
    try:
        from kyojin_core.add import source, wire
        ws = wire.open_ws(pack, source.read_config(pack, source.detect_format(pack)))
        out = {}
        for n in names:
            if n in ws:
                t = ws.get(n)
                out[n] = out[getattr(t, "name", None) or n] = t.fmt
        return out
    except Exception:                                            # noqa: BLE001
        return {}


def canonical_names(pack, names) -> dict:
    """graph name -> canonical name, for the graph names that are not canonical (a GGUF graph asks for blk.N.*; weights.source resolves it
    to the canonical tensor, whose .name is canonical); {} when the core source cannot open the pack"""
    try:
        from kyojin_core.add import source, wire
        ws = wire.open_ws(pack, source.read_config(pack, source.detect_format(pack)))
        out = {}
        for n in names:
            if n in ws:
                c = getattr(ws.get(n), "name", None)
                if c and c != n:
                    out[n] = c
        return out
    except Exception:                                            # noqa: BLE001
        return {}


def mem_torch(device):
    m = {"rss": rss_bytes()}
    try:
        import torch
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
            m.update(torch_allocated=int(torch.cuda.memory_allocated()), torch_reserved=int(torch.cuda.memory_reserved()),
                     torch_peak=int(torch.cuda.max_memory_allocated()))
    except Exception:                                            # noqa: BLE001
        pass
    return m


def bind_spec_head(pk, device, probe: dict, ids=None, draft_tokens: int = 0):
    """--spec-head: bind the spec head the decode would bind per session (MTP / DSpark / EAGLE, spec/binder.bind_drafter on a fresh Executor),
    then decode `draft_tokens` tokens through it (GraphSpec, eager): a head whose weights the backend uploads at their first use (the EXL3
    linears of the Q27 MTP head, backend._lin) and its own KV are then resident and walked (role mtp). Records the kind or the error in
    probe["spec_head"], the draft rounds in probe["spec_draft"]."""
    try:
        from kyojin_core.graph.exec import Executor
        from kyojin_core.spec.binder import bind_drafter
        ex = Executor(pk.graph, pk.backend, pk.weights, pk.new_state)
        d = bind_drafter(None, None, pk.backend, getattr(pk.backend, "dev", None) or device, ex=ex, kinds=("mtp", "dspark", "eagle"))
        probe["spec_head"] = getattr(d, "bound_kind", None) if d is not None else "none bound"
    except Exception as e:                                       # noqa: BLE001
        probe["spec_head"] = f"error: {type(e).__name__}: {e}"[:300]
        return None
    if d is not None and ids and draft_tokens > 0:
        probe["spec_draft"] = draft_probe(ex, d, list(ids), draft_tokens)
    return d


def draft_probe(ex, d, ids, n: int) -> dict:
    """decode n tokens through drafter d (GraphSpec, eager, no CUDA graph): rounds / drafted / accepted, or the error"""
    try:
        import torch
        from kyojin_core.spec.graph_spec import GraphSpec
        gs = GraphSpec(ex, d, getattr(d, "tap_names", []) or [], graph=False)
        with torch.no_grad():
            gs.generate(list(ids), int(n))
        return {"tokens": int(n), "rounds": int(gs.rounds), "drafted": int(gs.drafted), "accepted": int(gs.acc)}
    except Exception as e:                                       # noqa: BLE001
        return {"tokens": int(n), "error": f"{type(e).__name__}: {e}"[:300]}


def head_kv_spec(drafter, config) -> dict | None:
    """the spec head's own attention KV: {n_kv, head_dim, layers, source}. From the bound drafter (PackMTPHead.state['kv']['spec']), else from the
    config of a Qwen-style MTP head (mtp_num_hidden_layers + num_key_value_heads / head_dim). None when neither says (GLM MTP is MLA: its
    KV is a graph slot)."""
    m = getattr(drafter, "mtp", None)
    st = getattr(m, "state", None)
    sp = st.get("kv", {}).get("spec") if isinstance(st, dict) and isinstance(st.get("kv"), dict) else None
    if isinstance(sp, dict) and sp.get("kind") == "kv" and "n_kv" in sp and "head_dim" in sp:
        return {"n_kv": int(sp["n_kv"]), "head_dim": int(sp["head_dim"]), "layers": 1, "source": "drafter"}
    c = (config or {}).get("text_config") or (config or {})
    nl = int(c.get("mtp_num_hidden_layers") or 0)
    if nl and c.get("num_key_value_heads") and c.get("head_dim"):
        return {"n_kv": int(c["num_key_value_heads"]), "head_dim": int(c["head_dim"]), "layers": nl, "source": "config"}
    return None


def head_kv_at(spec: dict | None, ctx: int) -> dict | None:
    """bytes of the spec head's static KV at ctx, per session (spec/heads/mtp_head.PackMTPHead.ensure: capacity max(2048, ctx rounded up to 1024)).
    The server pool binds it with fp16_kv=True (server/batch_engine: dense fp16 k + v even under KYOJIN_KV_BITS, the OOM path); a single
    session (auto_drafter) takes the packed store when KYOJIN_KV_BITS is on and the head_dim is supported."""
    if not spec:
        return None
    nkv, hd, nl = spec["n_kv"], spec["head_dim"], spec["layers"]
    cap = max(2048, -(-int(ctx) // 1024) * 1024)
    fp16 = 2 * nkv * cap * hd * 2 * nl
    b = kv_bits()
    packed = int(cap * (nkv * hd * (b[0] + b[1]) / 8.0 + 2 * (nkv * hd // KV_GROUP) * 2) * nl) if b and 0 < hd <= 512 and hd % KV_GROUP == 0 else None
    return {**spec, "cap_rows": cap, "pool_fp16_bytes": int(fp16), "session_bytes": packed if packed is not None else int(fp16),
            "session_packed": packed is not None, "per": "session"}


def run_torch(a, w: Walk):
    import torch
    from kyojin_core.server.graph_engine import load_pack
    m0 = mem_torch(a.device)
    t0 = time.perf_counter()
    pk = load_pack(a.pack, a.device)
    names = sorted(pk.graph.weight_names(optional=True))
    got = {n: pk.weights(n) for n in names}
    load_s = time.perf_counter() - t0
    w.canon.update(canonical_names(a.pack, names))
    m1 = mem_torch(a.device)
    probe, states, ids = {}, None, None
    if a.probe_tokens > 0:
        from kyojin_core.graph.exec import Executor
        ex = Executor(pk.graph, pk.backend, pk.weights, pk.new_state)
        dev = getattr(pk.backend, "dev", None) or a.device
        ids = (pk.tokenizer.encode("The quick brown fox jumps over the lazy dog. ") * (a.probe_tokens // 8 + 1))[:a.probe_tokens]
        t1 = time.perf_counter()
        with torch.no_grad():
            ex.run(tokens=torch.tensor(ids, device=dev), pos=torch.arange(len(ids), device=dev))
        probe = {"tokens": len(ids), "s": round(time.perf_counter() - t1, 4)}
        states = ex.state
    spec = None
    if getattr(a, "spec_head", False):
        if ids is None:
            ids = (pk.tokenizer.encode("The quick brown fox jumps over the lazy dog. ") * 2)[:16]
        spec = bind_spec_head(pk, a.device, probe, ids, int(getattr(a, "spec_draft_tokens", 0) or 0))
    m2 = mem_torch(a.device)
    for n, v in got.items():                                     # backend caches keyed by id(weight object / tensor) are named through this map
        if v is not None:                                        # (the MLA absorb entries are keyed by id(k_b) / id(kv_b), torch tensors)
            w.name_id(v, w.canon.get(n, n))
    bseen = {id(pk.backend)}                                     # a weight object holding the backend (PerExpertStack.backend) does not walk it as weights
    w.walk("weights", got, seen=set(bseen))
    for cell in (getattr(pk.weights, "__closure__", None) or ()):  # the lazy weights cache (wire.torch_weights / raw_weights closures)
        try:
            v = cell.cell_contents
        except ValueError:
            continue
        if isinstance(v, dict):
            w.walk("weights", v, seen=set(bseen))
    w.walk("backend", vars(pk.backend) if hasattr(pk.backend, "__dict__") else {}, seen={id(pk.backend)})   # a back-reference does not re-enter it
    if getattr(pk, "spec_head", None) is not None:
        w.walk("spec_head", pk.spec_head)
    if spec is not None:
        w.walk("spec_head", spec, role="mtp")
    fmt = stored_formats(a.pack, names)
    basis = "torch_allocated" if "torch_allocated" in m0 else "rss"
    meta = {"runtime": "torch", "device": a.device, "backend": type(pk.backend).__name__, "model_type": pk.model_type, "torch": torch.__version__}
    return {"graph": pk.graph, "meta": meta, "memory": {"before": m0, "after_load": m1, "after_probe": m2}, "basis": basis, "load_s": load_s,
            "probe": probe, "states": states, "fmt": fmt, "backend": pk.backend, "spec": spec}


def run_mlx(a, w: Walk):
    """MlxPackWeights as mlx_engine.generic_stepper_factory binds them (no probe pass in v1: the MLX state factories are engine-specific)"""
    import mlx.core as mx
    from kyojin_core.graph import builders
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.server import mlx_meta
    from kyojin_core.weights.mlx_pack import MlxPackWeights
    if a.device == "cpu":
        mx.set_default_device(mx.cpu)

    def mem():
        return {"rss": rss_bytes(), "mlx_active": int(mx.get_active_memory()), "mlx_peak": int(mx.get_peak_memory())}
    m0 = mem()
    t0 = time.perf_counter()
    cfg = json.load(open(os.path.join(a.pack, "config.json")))
    mt = cfg.get("model_type") or ""
    alias = getattr(mlx_meta, "_BUILDER_ALIAS", {})
    bcfg = dict(cfg, model_type=alias[mt]) if mt in alias else cfg
    from kyojin_core.weights.names import family_for
    W = MlxPackWeights(a.pack, family=family_for(mt))
    g = builders.build(bcfg, W.names())
    names = sorted(g.weight_names(optional=True))
    for nm in names:
        W(nm)
    W.release_source()
    mx.synchronize()
    load_s = time.perf_counter() - t0
    m1 = mem()
    w.walk("weights", dict(W.cache))
    meta = {"runtime": "mlx", "device": a.device, "backend": "MLXBackend", "model_type": mt, "mlx": getattr(mx, "__version__", None)}
    return {"graph": g, "meta": meta, "memory": {"before": m0, "after_load": m1, "after_probe": m1}, "basis": "mlx_active", "load_s": load_s,
            "probe": {"note": "no probe pass on mlx (v1)"}, "states": None, "fmt": stored_formats(a.pack, names), "backend": None}


def census_model(a, be_census=None) -> dict:
    for m in a.imports:
        mod = importlib.import_module(m)
        if hasattr(mod, "register"):
            mod.register()
    files = pack_files(a.pack)
    disk = sum(os.path.getsize(f) for f in files)
    w = Walk()
    r = (run_mlx if a.runtime == "mlx" else run_torch)(a, w)
    bc = None
    if be_census and r["backend"] is not None:
        try:                                                     # census(be) reads the _w / _t / _lin dict caches; a backend with a method of that name has none
            bc = be_census(r["backend"])
        except (AttributeError, TypeError) as e:
            bc = {"error": f"{type(e).__name__}: {e}"}
    leaves = state_leaves(r["states"])
    kv_probe = int(sum(nb for *_, nb in leaves))
    mem, basis = r["memory"], r["basis"]
    resident = int(mem["after_probe"].get(basis, 0) - mem["before"].get(basis, 0))
    packed = kv_elem_bytes()[2] or os.environ.get("KYOJIN_TQ", "").strip() not in ("", "0", "off")
    embed_shapes = {tuple(e["shape"]) for e in w.storages.values() if e["owner"] != "spec_head" and e["role"] in ("embed", "lm_head")}
    flags = find_flags(w, r["fmt"], packed, leaves, embed_shapes, bc) + mla_flags(r["backend"]) + fq_flags()
    ents = sorted(w.storages.values(), key=lambda e: -e["bytes"])
    by_role = {}
    for e in ents:
        x = by_role.setdefault(e["role"], {"bytes": 0, "tensors": 0, "by_device": {}})
        x["bytes"] += e["bytes"]
        x["tensors"] += 1
        x["by_device"][e["device"]] = x["by_device"].get(e["device"], 0) + e["bytes"]
    graph_names = set(r["graph"].weight_names(optional=True))
    idx = stored_index(a.pack, graph_names)
    disk_other = idx.get("other_examples", {})
    spec_bound = str(r["probe"].get("spec_head") or "") not in ("", "none bound") and not str(r["probe"].get("spec_head")).startswith("error")
    wchk, wflags = weights_check(disk, resident, kv_probe, idx.get("roles", {}), by_role, basis, spec_bound)
    flags += wflags
    for role, x in wchk["weights_by_role"].items():
        x["stored_used"] = int(idx.get("roles_used", {}).get(role, 0))
        x["overhead"] = x["resident_walked"] - x["stored_used"]
    used = int(idx.get("used_bytes", disk))
    kv = kv_at(r["graph"].states, a.ctx)
    hk = head_kv_at(head_kv_spec(r.get("spec"), getattr(r["graph"], "config", None)), a.ctx)
    kv["spec_head_kv"] = hk                                      # the MTP head's own static KV (not a graph slot), per session
    if hk and kv["bits"]:
        kv["fp16_slots_under_bits"] = kv["fp16_slots_under_bits"] + ["spec_head.kv (server pool: fp16_kv=True)"]
    kinds = states_by_kind(r["graph"].states, leaves, int(r["probe"].get("tokens") or 0), a.ctx, set(kv["modeled_slots"]))
    unnamed = {}
    for e in ents:
        if not e["name"]:
            k = re.sub(r"\[[^\]]*\]", "[]", e["path"])[:120]
            u = unnamed.setdefault(k, {"bytes": 0, "tensors": 0, "role": e["role"], "device": e["device"]})
            u["bytes"] += e["bytes"]
            u["tensors"] += 1
    lazy = {"lazy_stacks": 0, "whole_stacks": len(w.slabs), "mode": "foreign_quant slabs" if w.slabs else "none found",
            "note": ("no gguf_torch.LazyStack: the expert stacks are stored in a format the backend's foreign-quant kernel reads raw "
                     "(gguf_torch.weights raw_fmts), each uploaded WHOLE as slabs + per-expert pointer tables at its first MoE call "
                     "(foreign_quant_kernels._upload_moe_kq); resident experts < disk = stacks not built yet") if w.slabs else
                    "no lazy per-expert stack and no slab-uploaded stack walked"}
    if w.lazy:
        tot, tch = sum(x["total"] for x in w.lazy), sum(x["touched"] for x in w.lazy)
        lazy = {"stacks": len(w.lazy), "experts_touched": tch, "experts_total": tot, "lru_cap": sorted({x["lru_cap"] for x in w.lazy if x["lru_cap"]}),
                "untouched_disk_bytes": int(sum(x["disk_bytes"] * (x["total"] - x["touched"]) / max(x["total"], 1) for x in w.lazy)),
                "note": "experts dequantised on first use (gguf_torch.LazyStack): resident < disk by the experts the probe did not route to"}
    return {"tool": "mem_census", "version": VERSION, "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "host": platform.node(),
            "pack": os.path.abspath(a.pack), **r["meta"], "weights_disk_bytes": disk, "pack_files": len(files), "load_s": round(r["load_s"], 3),
            "memory": mem, "resident_basis": basis, "resident_bytes": resident,
            "tensors_resident_bytes": w.total(), "pinned_by_base_bytes": w.pinned_bytes(), "tensors_by_owner": {o: w.total({o}) for o in sorted({e["owner"] for e in ents})},
            "backend_cache_bytes": (bc or {}).get("total"), "backend_census_error": (bc or {}).get("error"),
            "pack_file_bytes": {os.path.relpath(f, a.pack) if os.path.isdir(a.pack) else os.path.basename(f): os.path.getsize(f) for f in files[:32]},
            "weights_stored_bytes": idx.get("stored_bytes"), "weights_used_bytes": idx.get("used_bytes"),
            "disk_not_used": {"files_minus_index": disk - int(idx.get("stored_bytes", disk)), "index_not_in_graph": idx.get("unused_bytes"),
                              "index_not_in_graph_top": idx.get("unused_top")},
            "kv": {**kv, "probe": r["probe"], "probe_state_bytes": kv_probe, "other_states": kinds},
            "overhead_bytes": resident - used - kv_probe,
            "overhead_formula": f"resident_bytes ({basis} after probe - before) - weights_used_bytes (stored bytes of the tensors the graph loads) "
                                "- probe_state_bytes (state allocated by the probe); kv at --ctx is a projection, not allocated here",
            **wchk,
            "by_role": dict(sorted(by_role.items(), key=lambda kv: -kv[1]["bytes"])),
            "lazy_experts": lazy, "disk_other_examples": disk_other,
            "unnamed": dict(sorted(unnamed.items(), key=lambda kv: -kv[1]["bytes"])[:10]),
            "resident_other_examples": [{k: e[k] for k in ("name", "tag", "dtype", "bytes", "path")} for e in ents if e["role"] == "other"][:8],
            "top": [{k: e[k] for k in ("name", "role", "owner", "tag", "dtype", "shape", "bytes", "device", "path")} for e in ents[:a.top]],
            "flags": flags}


def parser():
    ap = argparse.ArgumentParser(description="per-model memory census (one JSON line)")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--runtime", default="torch", choices=("torch", "mlx"))
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--probe-tokens", type=int, default=8, help="prefill N tokens once (builds the lazy weights, e.g. the expert banks of the first "
                    "MoE call) and measure the state bytes (the minimal KV); 0 = load only (lazy weights then show as unmodeled_weights)")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--spec-head", action="store_true", help="also bind the spec head the decode binds per session (MTP / DSpark / EAGLE) and walk it")
    ap.add_argument("--spec-draft-tokens", type=int, default=8, help="--spec-head: decode N tokens through the head first (its lazily uploaded "
                    "weights and its KV become resident); 0 = bind only")
    ap.add_argument("--import", dest="imports", action="append", default=[], help="module imported first; its register() is called")
    ap.add_argument("--out", default=None, help="also append the JSON line to this file")
    return ap


def main(argv=None, be_census=None) -> int:
    a = parser().parse_args(argv)
    line = census_model(a, be_census)
    s = json.dumps(line)
    print(s, flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(s + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
