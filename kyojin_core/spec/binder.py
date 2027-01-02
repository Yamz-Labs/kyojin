"""The ONE by-config speculative drafter binder (no model names): the server path (SessionPool.spec_head), the graph decode creation
(graph_spec.greedy_decoder) and the MLX stepper loaders all walk find_head. Kinds, from the config / pack:
  block  : external block drafter packs (DFlash / DFlash2 / speculators DSpark, KYOJIN_DRAFT_DIR; format, taps and depth in spec/block_draft.py): asked for, so first
  dspark : the pack's own block head (dspark_block_size stages or the rnn_hidden head file), fed by target taps; needs the pack = graph + weights
  mtp    : the pack's MTP layer (config mtp_num_hidden_layers / num_nextn_predict_layers is only a hint; the weights decide), needs the executor or a Target
  eagle  : an EAGLE-style head file in the pack dir (or config eagle_config); no head class exists yet -> unbound (register_head("eagle", fn) plugs one in)
  ngram  : prompt lookup when asked (KYOJIN_SPEC=ngram|lookup|1|on, or KYOJIN_SPEC_HEAD=ngram), else copies of earlier text under the measured controller
Env: KYOJIN_SPEC=0 kills everything; KYOJIN_SPEC_HEAD=block|mtp|dspark|eagle|ngram forces the kind (no fallback to another kind).
The heads themselves, their depth and taps: spec/heads/pack_heads (BoundHead)."""
from kyojin_core import settings
from kyojin_core.ext.mlx import flags as _flags
import importlib
import os
import re
import sys

from kyojin_core._env import env_on

KINDS = ("block", "mtp", "dspark", "eagle", "ngram")
_LOOKUP_NAMES = ("lookup", "ngram")
_NGRAM_FLAGS = ("1", "on", "true", "yes", *_LOOKUP_NAMES)
_EXTRA = {}                                           # kind -> fn(ctx) -> (factory, taps) | None  (heads added by other backends / head classes)


def register_head(kind, fn):
    _EXTRA[kind] = fn


def _flag():
    return _flags.value("spec").strip().lower()


def enabled():
    return env_on("KYOJIN_SPEC", "")


def forced_kind():
    k = os.environ.get("KYOJIN_SPEC_HEAD", "").strip().lower()
    return k if k in KINDS else None


def _lookup_asked(words=_NGRAM_FLAGS):
    return _flag() in words or forced_kind() == "ngram"


def _text(cfg):
    return cfg.get("text_config") or cfg


def mtp_hint(cfg) -> bool:
    t = _text(cfg or {})
    return bool(t.get("mtp_num_hidden_layers") or t.get("num_nextn_predict_layers") or (cfg or {}).get("num_nextn_predict_layers"))


def eagle_file(cfg, pack_dir):
    if "eagle_config" in (cfg or {}):
        return True
    try:
        return bool(pack_dir) and any("eagle" in f.lower() and f.endswith((".safetensors", ".bin", ".pt")) for f in os.listdir(pack_dir))
    except OSError:
        return False


def draft_sources(env=None, pack_dir=None, cfg=None) -> list:
    """Canonical external drafter sources in priority order (shared by MLX and torch engines):
    what the caller names (KYOJIN_DRAFT_PACK / --draft-pack, KYOJIN_DRAFT_DIR: DF2P `.pack` files, then safetensors + config.json directories),
    then what the pack declares or, with no declaration, a compatible drafter next to it."""
    from kyojin_core.spec import block_draft as BD
    named = BD.draft_pack_paths(env=env) + [os.path.expanduser(d) for d in BD.draft_dirs(env)]     # a wrong path too: the binding loop logs it
    return list(dict.fromkeys(named + BD.draft_pack_paths(env=env, pack_dir=pack_dir, cfg=cfg)))


def pack_dir_of(pack, pack_dir=None):
    """the model pack's directory: an explicit dir, a path-like pack, or the pack object's path / tok_dir"""
    if pack_dir:
        return pack_dir
    if isinstance(pack, (str, os.PathLike)):
        return str(pack)
    return getattr(pack, "path", None) or getattr(pack, "tok_dir", None)


def first_bound(sources, make, log=print):
    """the one binding loop of every engine: make(source) for each draft source in order -> the first result that binds (None when none; a failure is logged, the next source is tried)"""
    for d in sources:
        try:
            return make(d)
        except Exception as exc:  # noqa: BLE001  (visible: the next source / the pack's own head is tried)
            log(f"block drafter {d}: bind failed ({type(exc).__name__}: {exc})")
    return None


def head_kind(cfg, pack_dir=None):
    """the kind the pack's config / files point at (None = plain decode); env override first"""
    cfg = cfg or {}
    k = forced_kind()
    if k:
        return k
    from kyojin_core.spec.heads.rnn_head_cfg import mtp_cfg
    if cfg.get("dspark_block_size") or _text(cfg).get("dspark_block_size") or mtp_cfg(cfg) or cfg.get("draft.kv_layers"):
        return "dspark"                                # stages in the pack, or the head file mtp.safetensors
    if mtp_hint(cfg):
        return "mtp"
    if eagle_file(cfg, pack_dir):
        return "eagle"
    return None


def _target(c):
    """what the heads bind on: the stepper loader's Target, or the graph pack; None without either"""
    from kyojin_core.spec.heads.pack_heads import Target
    pack = c["pack"]
    if c["target"] is not None or pack is None:
        return c["target"]
    # mHC stages bind on a graph pack only when asked for: no served measurement of them on a graph engine yet
    return Target("torch", pack.graph, pack.backend, pack.weights, getattr(pack, "new_state", None), dirs=(getattr(pack, "path", None), getattr(pack, "tok_dir", None)),
                  streams=forced_kind() == "dspark")


def _bind_block(c):
    from kyojin_core.spec.heads.pack_heads import external_head
    sources = draft_sources(pack_dir=pack_dir_of(c["pack"], c["pack_dir"]), cfg=c["config"])
    t = _target(c) if sources else None
    return None if t is None or t.graph is None else external_head(t, sources, log=c["log"])


def _bind_dspark(c):
    from kyojin_core.spec.heads.pack_heads import own_head
    t = _target(c)
    return None if t is None else own_head(t, c["config"])


def _unread_mtp(W, log):
    """None, after one log line per weight source when it holds MTP tensors and no head took them: names or a layout no MTP builder knows"""
    from kyojin_core.spec import drafter_error
    d = getattr(W, "__dict__", {})
    if not hasattr(W, "names") or d.get("_mtp_told") or drafter_error.get():
        return None
    d["_mtp_told"] = True
    names = sorted(n for n in W.names() if re.match(r"(.*\.)?(mtp|nextn)[._]", n))
    if names:
        log(f"[kyojin] draft head not recognized: the pack has {len(names)} MTP tensors ({names[0]}, ...) but no MTP head binds them; decoding without it")
    return None


def _bind_mtp(c):
    if c["target"] is not None:
        from kyojin_core.spec.heads.pack_heads import mtp_layer_head
        h = mtp_layer_head(c["target"], c["config"], c["depth"])
        return h if h is not None else _unread_mtp(c["target"].weights, c["log"])
    ex = c["ex"]
    if ex is None:
        return None                                   # the pool path has no executor: greedy_decoder binds the MTP head per session
    from kyojin_core.spec.heads.mtp_gqa import auto_drafter
    d = auto_drafter(ex, c["depth"])
    return _unread_mtp(getattr(ex, "w", None), c["log"]) if d is None else ((lambda: d), list(getattr(d, "tap_names", []) or []))


def _bind_eagle(c):
    return None                                       # no EAGLE head class yet


def _bind_ngram(c):
    """asked (KYOJIN_SPEC=lookup|ngram|1, KYOJIN_SPEC_HEAD=ngram): the 3/2-gram CopyIndex drafters every round; else, the default of a pack
    without a head: the copy-only drafter (spec/drafters.CopyDrafter(copy_only=True)), only with the measured controller and its copy source on (plain decode
    otherwise: a copy without the controller's value check is the x1.01-on-prose lookup)"""
    # on a stepper KYOJIN_SPEC=1 is the live "on" of /admin/flags: only its names ask for the lookup
    if _lookup_asked(_NGRAM_FLAGS if c["target"] is None else _LOOKUP_NAMES):
        from kyojin_core.spec.drafters import CopyDrafter
        return CopyDrafter, []
    cls = copy_drafter_cls()
    return (cls, []) if cls is not None else None


def copy_drafter_cls():
    """the headless default of every engine (torch GraphSpec, MlxEngine): a CopyDrafter(copy_only=True) factory when the measured controller
    and its copy source are on (copy-first is the default: no env needed; KYOJIN_SPEC=0 = OFF), else None (plain decode)"""
    from kyojin_core.spec import policy as P
    if not enabled() or not P.policy_enabled() or int(P.policy_config()["ng_match"]) <= 0:
        return None
    from kyojin_core.spec.drafters import CopyDrafter
    return lambda: CopyDrafter(copy_only=True)


_BINDERS = {"block": _bind_block, "dspark": _bind_dspark, "mtp": _bind_mtp, "eagle": _bind_eagle, "ngram": _bind_ngram}


def _stderr(m):
    print(m, file=sys.stderr, flush=True)


def find_head(config, pack_dir=None, *, ex=None, pack=None, target=None, depth=None, kinds=KINDS, log=_stderr, done=lambda r: r):
    """the one walk over the draft head kinds, best first -> (done(what the kind's binder returned), kind) or None. target: the pack_heads.Target of a
    stepper engine. Never raises: a head that is there and does not bind is logged, and only copies of earlier text may still draft."""
    cfg = dict(config or {})
    c = dict(config=cfg, pack_dir=pack_dir, ex=ex, pack=pack, target=target, depth=depth, log=log)
    forced = forced_kind()
    if forced:
        order = [forced]
    else:
        k = head_kind(cfg, pack_dir)
        order = ["block"] + (["dspark"] if k == "dspark" else [])
        order += [] if _flag() in _LOOKUP_NAMES else ["mtp"]      # the weights decide
        order += (["eagle"] if k == "eagle" else []) + ["ngram"]
    failed = False
    for kind in order:
        if kind not in kinds or (failed and kind != "ngram"):
            continue
        try:
            r = (_EXTRA.get(kind) or _BINDERS[kind])(c)
            if r is not None:
                return done(r), kind
        except Exception as e:                        # noqa: BLE001  (visible fallback: never silently a different speed)
            from kyojin_core.spec import drafter_error
            drafter_error.record(f"binder.{kind}", e, log=log)
            log(f"speculation: {kind} head not bound ({type(e).__name__}: {e}); plain decode")
            failed = True
    return None


def bind_head(config, pack_dir=None, *, ex=None, pack=None, depth=None, kinds=KINDS, log=None):
    """a graph engine's bind -> (drafter_factory, tap names, kind) or None; the values a pack's head reads become outputs of the pack's graph"""
    if not enabled():
        return None

    def done(r):
        if isinstance(r, tuple):
            return r
        from kyojin_core.spec.heads.pack_heads import tap_outputs
        b = tap_outputs(pack, r)
        return b.new, list(b.taps)

    if not config and getattr(ex, "g", None) is not None:
        config = getattr(ex.g, "config", None)
    r = find_head(config, pack_dir, ex=ex, pack=pack, depth=depth, kinds=kinds, log=log or _stderr, done=done)
    return None if r is None else (*r[0], r[1])


MIN_FREE_GIB_DEFAULT = 2.0     # no size known (bind time, before the head exists): measured RTX 3090 full drafter footprint (weights + head KV + verify/draft graph pools) =
                               # Inkling2 dspark 1.38 GiB @ctx 12288 x1 slot, Q27 MTP 1.78 GiB @ctx 33280 x4 slots; was a flat 3.5 that turned spec off at 1.78 / 3.1-3.4 GiB free
POOL_MARGIN_GIB = 1.0          # head weights already resident: draft/verify graph pools + head scratch + the first prefill transient on top of the head KV (measured total <= 1.8 incl. weights)


def free_vram_bytes(device):
    from kyojin_core.backends import caps
    return caps.free_vram_bytes(device)


def size_need_gib(head_kv_bytes: int = 0) -> float:
    """size-based floor once the head is built (weights resident): its KV for the reserved capacity + the pool margin"""
    return POOL_MARGIN_GIB + max(0, int(head_kv_bytes)) / (1 << 30)


def vram_ok(device, log=None, free=None, head_kv_bytes=None) -> bool:
    """False (with one clear log line) when the free VRAM after the trunk + KV is below the margin: a drafter that does not fit turns long prompts into OOM,
    plain decode is the clean fallback. Unknown free memory (CPU / MLX / no torch) never blocks."""
    need = MIN_FREE_GIB_DEFAULT if head_kv_bytes is None else size_need_gib(head_kv_bytes)
    free = free_vram_bytes(device) if free is None else free
    if need <= 0 or free is None or free >= need * (1 << 30):
        return True
    (log or _stderr)(
        "[kyojin] spec auto-off: low free VRAM (%.2f GiB free after trunk + KV < %.2f GiB needed for the drafter weights + graph pools); plain decode." % (free / (1 << 30), need))
    return False


def bind_drafter(config, pack_dir=None, backend=None, device=None, *, ex=None, pack=None, depth=None, kinds=KINDS, log=None):
    """the drafter of this pack / executor, or None. Graph decode: pass ex; server: pass pack (bind_pool_head)."""
    r = bind_head(config, pack_dir, ex=ex, pack=pack, depth=depth, kinds=kinds, log=log)
    if r is None:
        return None
    if r[2] != "ngram" and not vram_ok(device if device is not None else getattr(ex, "dev", None), log):
        return None
    d = r[0]()
    for k, v in (("tap_names", list(r[1])), ("bound_kind", r[2])):
        if not hasattr(d, k):
            try:
                setattr(d, k, v)
            except AttributeError:
                pass
    return d


def bind_batch_mtp(pack, log=None):
    """served batch: (drafter_factory, tap names) of the trunk's own MTP layer graph when its drafter has the batch slot contract
    (paired_mtp.MtpDrafter / ConfMtpDrafter), else None. The caller adds the taps to the pack's graph outputs.
    Enabled by default (KYOJIN_SPEC_BATCH_MTP=0 disables); AdaptGate governs whether each batch width speculates or decodes plain."""
    if not enabled() or not settings.get("KYOJIN_SPEC_BATCH_MTP"):
        return None
    target = _target(dict(target=None, pack=pack))
    r = find_head(getattr(pack.graph, "config", None), pack=pack, target=target, kinds=("mtp",), log=log or _stderr)
    if r is None or r[0] is None or not getattr(getattr(r[0].drafter_cls, "func", r[0].drafter_cls), "slot_head", False):
        return None
    (log or _stderr)("speculation ON: pack %s, batched drafts" % r[0].what)
    return r[0].new, list(r[0].taps)


def bind_pool_head(pack, config, pack_dir=None, log=None):
    """server path: (drafter_factory, taps) for SessionPool.spec_head, or None (plain decode, or the MTP head bound per session by greedy_decoder)"""
    r = bind_head(config, pack_dir, pack=pack, kinds=("block", "dspark", "eagle"), log=log)
    if r is None:
        return None
    (log or _stderr)("speculation ON: pack %s head (%d taps)" % (r[2], len(r[1])))
    return r[0], r[1]
