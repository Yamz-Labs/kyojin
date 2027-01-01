"""`kyojin add` wired to the real pieces. Every piece is a hook of Pipeline; nothing here knows a model name.

  catalog     WiredCatalog   spec v2 blocks (+ per-device kernels) -> B1 builders (graph/builders) from the model config
  weights     weights.open_weights (B3 name tables)         -> GraphRunner weight provider
  model       GraphRunner    Executor over a Backend         -> the Runner contract (runner.py)
  reference   TorchRef through the SAME graph (backends/torch_ref.py, the oracle) on fp32 weights
  serve       the product server (python -m kyojin_core.server) as a child on a loopback port, started for FULL CHECK
  full check  fullcheck.command / launch (full_check_2311 harness)
Model-free fallback: pass `backend=` objects (see tests/add/test_wire.py) and no file is read."""
import json
import os

import numpy as np

from kyojin_core.engine.graph_runner import Cache, GraphRunner as _Runner
from kyojin_core.engine.runtime_iface import get_runtime

from . import fullcheck
from .catalog import Catalog
from .errors import AddError, MissingBlockError, Skip
from kyojin_core.weights.formats import EXL3_FMT, FLOAT_FORMATS, GGUF_FMT, NGRAM_FMT, Q8_0_FMT
from kyojin_core.weights.names import family_for

DEQUANT_FORMATS = frozenset((*FLOAT_FORMATS, Q8_0_FMT))  # kyojin_core.weights.array_bind.tensor_f32 (what any torch backend can read today)


# ---------------------------------------------------------------------------------------------------- config
def flatten_config(raw):
    """HF multimodal configs nest the language model in text_config: lift it, keep the root model_type."""
    c = dict(raw)
    t = c.pop("text_config", None)
    if isinstance(t, dict):
        for k, v in t.items():
            c.setdefault(k, v)
        c["text_model_type"] = t.get("model_type")
    return c


_HF2B = {"block_count": "num_hidden_layers", "embedding_length": "hidden_size", "attention.head_count": "num_attention_heads",
         "attention.layer_norm_rms_epsilon": "rms_norm_eps", "expert_count": "n_routed_experts", "expert_used_count": "num_experts_per_tok",
         "attention.kv_lora_rank": "kv_lora_rank", "attention.q_lora_rank": "q_lora_rank", "rope.dimension_count": "qk_rope_head_dim",
         "rope.freq_base": "rope_theta", "leading_dense_block_count": "first_k_dense_replace", "expert_weights_scale": "routed_scaling_factor",
         "expert_weights_norm": "norm_topk_prob", "vocab_size": "vocab_size", "attention.head_count_kv": "num_key_value_heads"}


def _safetensors_has_trellis(path: str) -> bool:
    """Fast header-only check of one safetensors file for EXL3 `.trellis` keys."""
    import struct
    try:
        with open(path, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            if hdr_len > (64 << 20):
                return False
            hdr = json.loads(fh.read(hdr_len))
        return any(k.endswith(".trellis") for k in hdr)
    except Exception:
        return False


def is_exl3_pack(config: dict, pack: str | None = None) -> bool:
    if config.get("format") != "safetensors":                  # the descriptor's own field; only a safetensors pack can carry EXL3 trellis tensors
        return False
    raw = config.get("raw") if isinstance(config.get("raw"), dict) else {}
    qc = raw.get("quantization_config") if isinstance(raw.get("quantization_config"), dict) else {}
    qm = qc.get("quant_method")
    if qm == EXL3_FMT:
        return True
    if qm is not None:
        return False
    p = pack or config.get("path")
    if not p:
        return False
    if os.path.isfile(p) and p.endswith(".safetensors"):
        return _safetensors_has_trellis(p)
    if os.path.isdir(p):
        qcp = os.path.join(p, "quantization_config.json")
        if os.path.isfile(qcp):
            try:
                with open(qcp, encoding="utf-8") as fh:
                    qcd = json.load(fh)
                if isinstance(qcd, dict):
                    qm2 = qcd.get("quant_method")
                    if qm2 == EXL3_FMT:
                        return True
                    if qm2 is not None:
                        return False
            except Exception:
                pass
        idxp = os.path.join(p, "model.safetensors.index.json")
        if os.path.isfile(idxp):
            try:
                with open(idxp, encoding="utf-8") as fh:
                    wm = json.load(fh).get("weight_map") or {}
                return any(k.endswith(".trellis") for k in wm)
            except Exception:
                return False
        st_files = sorted(f for f in os.listdir(p) if f.endswith(".safetensors"))
        if st_files:
            return _safetensors_has_trellis(os.path.join(p, st_files[0]))
    return False


def _is_gguf(config):
    """the descriptor is a GGUF pack (raw = file metadata, tensors keep file names)"""
    return config.get("format") == GGUF_FMT


def graph_config(config):
    """the flat config dict the graph builders read for this pack descriptor (GGUF: llama.cpp metadata keys, else the flattened HF config)"""
    if _is_gguf(config):
        return builder_config(config)
    return hf_graph_config(config)


def hf_graph_config(config):
    """the flattened config.json, with the small pack tensors its family's builder config reads (weights/hf_config.py)"""
    from kyojin_core.weights.hf_config import read_tensors
    return read_tensors(dict(flatten_config(config["raw"]), model_type=config["model_type"]), config.get("path"))


def graph_names(ws, config):
    """the tensor names a builder tests presence with: the canonical names plus, for a pack that keeps file names (GGUF blk.N.*), those too"""
    names = set(ws.names())
    if not _is_gguf(config):
        return names
    names |= {nt for nt in (getattr(ws.get(n), "native", None) for n in list(names)) if nt}
    return names


def stop_meta(config):
    """the raw file metadata that may carry stop-token ids (GGUF eos / eot / eom), None for a pack whose stops live in config.json"""
    return config["raw"] if _is_gguf(config) else None


def builder_config(config):
    """The flat dict the B1 builders read (llama.cpp key names). GGUF: metadata minus the arch prefix. HF: key map above."""
    raw = config["raw"]
    if _is_gguf(config):
        from kyojin_core.weights import gguf_foreign as GX
        from kyojin_core.weights.names import family_for_gguf_arch, load_table
        fam = family_for_gguf_arch(str(raw.get("general.architecture", "")))
        if fam and GX.opted_in(load_table(fam)) and config.get("path"):            # an HF graph builder: the V1 GGUF -> config.json map
            hf = GX.hf_config(config["path"])
            return dict(flatten_config(hf), model_type=hf["model_type"])
        from kyojin_core.graph.config import from_gguf_meta
        cfg = from_gguf_meta(raw)
        if not cfg.get("vocab_size") and config.get("path") and os.path.exists(config["path"]):     # many llama.cpp files carry no <arch>.vocab_size: V1 took it from token_embd
            v = _gguf_vocab(config["path"])
            if v:
                cfg["vocab_size"] = v
        return cfg
    from kyojin_core.weights.hf_config import table_for
    if table_for(config["model_type"]) is not None:          # builders.build translates it
        return hf_graph_config(config)
    c = flatten_config(raw)
    out = {"model_type": config["model_type"]}
    for k, hk in _HF2B.items():
        if c.get(hk) is not None:
            out[k] = c[hk]
    return out


def _gguf_vocab(path):
    """vocab size of a GGUF from its token_embd.weight rows (V1 loader/gguf_config: g.infos['token_embd.weight'] shape); 0 when the file has no such tensor"""
    from kyojin_core.add.source import gguf_of
    from kyojin_core.weights import gguf as G
    f = G.GgufFile(gguf_of(path), header_only=True)
    try:
        gi = f.infos.get("token_embd.weight")
        return int(gi.shape[0]) if gi is not None else 0
    finally:
        f.close()


def implemented_features(device):
    """Features whose every method is really implemented by the device backend class (not the base stub, not a `raise BlockUnsupported` stub).
    blocks.FEATURES[..].kernels only names the SPECIAL kernels; embed / rmsnorm / linear have none declared but exist. Needs torch (else: none)."""
    import inspect
    from kyojin_core import blocks as B
    from kyojin_core.backend import Backend, METHOD_FEATURE
    from kyojin_core.backends import registry
    try:
        C = registry.backend_class(device, "features")
    except Exception:
        return set()

    def real(m):
        f = getattr(C, m, None)
        if f is None or f is getattr(Backend, m, None):
            return False
        try:
            return "BlockUnsupported" not in inspect.getsource(f)
        except (OSError, TypeError):
            return True
    have = {m for m in METHOD_FEATURE if real(m)}
    return {f.id for f in B.FEATURES.values() if f.methods and set(f.methods) <= have}


class WiredCatalog(Catalog):
    """default_catalog (spec v2 FEATURES, kernels of `device`) + the real B1 builder. `tensors` = tensor names of the checkpoint."""

    def __init__(self, device=None, names=None):
        from kyojin_core import blocks as B
        ids = (B.features_with_kernel(device) | implemented_features(device)) if device else B.feature_ids()
        Catalog.__init__(self, ids)
        self.names, self.device = names, device

    def _graph(self, config):
        from kyojin_core.graph import builders
        if self.names is None and config.get("path"):
            self.names = open_ws(config["path"], config).names()
        return builders.build(builder_config(config), set(self.names) if self.names is not None else None)

    def required_blocks(self, config):
        from kyojin_core.config import ModelConfig
        try:
            return set(ModelConfig.from_hf(flatten_config(config["raw"])).features())
        except Exception as e:                                   # config parser has no row for this model_type
            try:
                return set(self._graph(config).required_blocks())
            except Exception as e2:
                raise MissingBlockError(["<%s: no config parser (%s: %s) and no B1 builder (%s)>" % (
                    config["model_type"], type(e).__name__, e, str(e2)[:160])], config["model_type"])

    def build(self, config):
        try:
            return self._graph(config)
        except AddError:
            raise
        except Exception as e:
            raise MissingBlockError(["<B1 builder for %s: %s>" % (config["model_type"], str(e)[:200])], config["model_type"])


# ---------------------------------------------------------------------------------------------------- runner
class GraphRunner(_Runner):
    """engine.graph_runner.GraphRunner built from (graph, backend, weights), with host (numpy) rows: the wiring / gate view."""

    def __init__(self, graph, backend, weights, new_state, to_dev, to_np=None, ablation=None):
        from kyojin_core.graph.exec import Executor
        self.g, self.be = graph, backend
        patches = None
        if ablation:                                         # refusal-direction ablation (kyojin_core/ablit.py): dense float writers are FOLDED at load (zero cost), the rest keeps the fused runtime hook
            from kyojin_core import ablit
            from kyojin_core.server.ablation import backend_device         # never backend.device: the Device seam raises before an engine installs one
            weights, patches, self.ablit_report = ablit.load_spec_fold(ablation, graph, backend_device(backend), weights)
        ex = Executor(graph, backend, weights, new_state)
        if patches:
            ex.patch = patches
        super().__init__(ex, to_dev=to_dev, output="logits")
        self.to_np = to_np or (lambda t: np.asarray(t.detach().float().cpu().numpy() if hasattr(t, "detach") else t, dtype=np.float32))
        self.name = getattr(backend, "name", "backend")

    def make_cache(self):
        """fresh states from the factory on every call (never a thaw of the construction-time snapshot): this view follows the graph's current state slots"""
        return Cache({s: self.ex.new_state(s, spec) for s, spec in self.ex.g.states.items()}, 0)

    def _rows(self, out, T):
        return self.to_np(out).reshape(T, -1)

    def all_logits(self, ids):
        return self._run(self.make_cache(), ids)


class RunnerCheck(object):
    """B2 view of a GraphRunner: logits of EVERY position (the gate is teacher-forced, so the whole row set, not the last one)."""

    def __init__(self, runner, tokenize=None):
        self.r, self.tokenize = runner, tokenize

    def logits(self, ids):
        return self.r.all_logits(list(ids))

    def generate(self, ids, n):
        c = self.r.make_cache()
        nxt = int(np.argmax(self.r.prefill_chunk(c, list(ids))[-1]))
        out = [nxt]
        for _ in range(n - 1):
            nxt = int(np.argmax(self.r._run(c, [nxt])[-1]))
            out.append(nxt)
        return out


# ---------------------------------------------------------------------------------------------------- backends / weights
def load_backend(kind, device):
    """-> (backend, new_state, to_dev). Lazy imports: a host without torch / CUDA only fails when asked for the device."""
    from kyojin_core.backends import registry
    from kyojin_core.backends import torch_ref as T
    try:
        be = registry.backend_class(kind, "wire")(device)
        return be, getattr(be, "new_state", T.new_state), (lambda ids: get_runtime("torch").int_array(ids, device))
    except KeyError:
        raise AddError("backend %r is not wired in `kyojin add` (%s)" % (kind, " | ".join(registry.kinds("wire")))) from None


def open_ws(path, config):
    from kyojin_core.weights import open_weights
    if _is_gguf(config):                           # a directory of shards: open_weights takes the first shard FILE and finds the others
        from kyojin_core.add.source import gguf_of
        return open_weights(gguf_of(path), family=None)
    return open_weights(path, family=family_for(config["model_type"]))


def refuse_in_perm(ws):
    """a binder that takes a weight as stored (raw_weights, torch_weights, dense_or_raw): a tensor that needs its input columns gathered (weights/gguf_foreign
    meta in_perm) would compute a wrong product there, so it is refused by name at load. gguf_common.weights (binds_in_perm) and the MLX binder apply it."""
    bad = [n for n in ws.names() if "in_perm" in getattr(ws.get(n), "meta", {})]
    if bad:
        raise AddError(f"{len(bad)} tensors need an input-column gather that this binder does not apply (e.g. {bad[0]}): serve this GGUF through gguf_common.weights (torch_ref / rocm / cuda) or the Mac engine")


def check_formats(ws, backend_name, supported=DEQUANT_FORMATS):
    bad = {f: n for f, n in ws.formats().items() if f not in supported}
    if bad:
        raise AddError("backend %s cannot read weight formats %s (tensor counts): dequant / kernel missing for them" % (
            backend_name, json.dumps(bad, sort_keys=True)))


def check_backend_blocks(graph, backend):
    from kyojin_core.graph.exec import missing_blocks
    miss = missing_blocks(graph, backend)
    if miss:
        raise MissingBlockError(miss, graph.model_type)


def torch_weights(ws, device, cache=None):
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.weights.array_bind import tensor_f32
    from kyojin_core.weights.pack_ops import per_expert_pattern
    o = get_ops("torch")
    cache = {} if cache is None else cache

    def load(name):
        t = ws.get(name)
        if getattr(t, "ssd", False) and t.fmt in (*FLOAT_FORMATS, NGRAM_FMT):      # a row table stays on the disk
            from kyojin_core.backends.torch_weights_backend import RowTable
            return RowTable(t)
        return tensor_f32(o, t, device)

    def w(name):
        if name not in cache:
            if name in ws:
                cache[name] = load(name)
            else:                                              # a stack the pack stores as one tensor per expert (every HF MoE checkpoint)
                pe = per_expert_pattern(ws, name) if ".moe.experts." in name else None
                if pe is None:
                    return None
                cache[name] = o.stack([tensor_f32(o, ws.get(pe[0].format(E=e)), device) for e in range(pe[1])], 0)
        return cache[name]

    def preload(names):
        """fill the cache for `names` with the core threaded reader (KYOJIN_LOAD_THREADS); same tensors as lazy w(name)"""
        from concurrent.futures import ThreadPoolExecutor
        from kyojin_core.weights.fastload import load_workers
        todo = [n for n in dict.fromkeys(names) if n in ws and n not in cache]
        if len(todo) > 1:
            with ThreadPoolExecutor(max_workers=load_workers()) as ex:
                for n, t in zip(todo, ex.map(load, todo)):
                    cache[n] = t
        else:
            for n in todo:
                w(n)
    w.preload = preload
    return w


class _RawExpertStack:
    """Indexable per-expert view over raw weights.Tensor entries (`layers.{L}.moe.experts.{E}.<role>.weight`)."""

    def __init__(self, ws, pre: str, suf: str, n_experts: int):
        self.ws, self.pre, self.suf, self.n_experts = ws, pre, suf, n_experts

    def __getitem__(self, e: int):
        ei = int(e)
        k = f"{self.pre}.moe.experts.{ei}.{self.suf}"
        if k not in self.ws:
            raise KeyError(f"expert weight {k!r} not found (n_experts={self.n_experts})")
        return self.ws.get(k)


def raw_weights(ws):
    stacks = {}

    def get(name):
        if name in ws:
            return ws.get(name)
        if name in stacks:
            return stacks[name]
        if ".moe.experts." in name:
            pre, suf = name.split(".moe.experts.", 1)
            if f"{pre}.moe.experts.0.{suf}" in ws:
                from kyojin_core.weights.source import count_indexed
                n = count_indexed(ws, f"{pre}.moe.experts.{{}}.{suf}", 1) + 1
                stacks[name] = _RawExpertStack(ws, pre, suf, n)
                return stacks[name]
        return None

    return get


# ---------------------------------------------------------------------------------------------------- hooks
def make_hooks(device="cpu", backend="cuda", ref_backend="torch_ref", out=None, ref_device=None, serve_port=0,
               sessions=2, ctx=4096, tokenizer=None):
    """Pipeline kwargs. `backend` = the engine under test (cuda | rocm | torch_ref), `ref_backend` = the oracle (torch_ref)."""
    ctxd = {}

    def _open(graph, path, config):
        if "ws" not in ctxd:
            ctxd["ws"] = open_ws(path, config)
        return ctxd["ws"]

    def model_factory(graph, path, config):
        ws = _open(graph, path, config)
        ctxd.update(graph=graph, config=config)
        be, ns, to_dev = load_backend(backend, device)
        check_backend_blocks(graph, be)
        check_formats(ws, backend)
        cache = {}
        from kyojin_core.backends import registry
        wf = (torch_weights(ws, device, cache) if backend == "torch_ref"                    # else the binding the server uses for this backend
              else registry.graph_backend(device).weights(backend, ws, device, graph, be, config.get("format")))
        from kyojin_core import ablit
        ctxd["runner"] = GraphRunner(graph, be, wf, ns, to_dev, ablation=ablit.resolve(path))
        return RunnerCheck(ctxd["runner"], _tok(path))

    def reference_factory(path, fmt):
        graph, config, ws = ctxd["graph"], ctxd["config"], ctxd["ws"]
        rd = ref_device or "cpu"
        be, ns, to_dev = load_backend(ref_backend, rd)
        check_backend_blocks(graph, be)
        check_formats(ws, ref_backend)
        r = GraphRunner(graph, be, torch_weights(ws, rd), ns, to_dev)
        return RunnerCheck(r, _tok(path))

    def _tok(path):
        if tokenizer is not None:
            return tokenizer.encode
        t = _hf_tokenizer(path)
        return lambda s: list(t.encode(s))

    def serve(graph, path, config):
        return start_lane(path, device=device, port=serve_port, sessions=sessions, ctx=ctx)

    def autotune(graph, config):
        be = ctxd["runner"].be
        if not hasattr(be, "autotune"):
            raise Skip("backend %s has no autotune(graph) (kernel cache per shape)" % getattr(be, "name", be))
        return be.autotune(graph)

    return {"model_factory": model_factory, "reference_factory": reference_factory, "serve": serve, "autotune": autotune}


def _hf_tokenizer(path):
    p = os.path.join(path, "tokenizer.json")
    if os.path.exists(p):
        try:
            from tokenizers import Tokenizer
            t = Tokenizer.from_file(p)

            class Tk(object):
                def encode(self, s):
                    return t.encode(s, add_special_tokens=False).ids

                def decode(self, ids):
                    return t.decode(list(ids), skip_special_tokens=False)
            return Tk()
        except ImportError:
            pass
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path)
    except Exception as e:
        raise AddError("no tokenizer for %s (tokenizers / transformers): %s" % (path, e))


def start_lane(path, device="cpu", port=0, sessions=2, ctx=4096, host="127.0.0.1", model_id=None, wait_s=900, log=None, server_cmd=None):
    """The FULL CHECK lane IS the product server: `python -m kyojin_core.server --model PATH` in a child process on loopback
    (one serving stack: batching, prefix reuse, spec, chat, tools). Never a family port (8200 8172 8175 8391 8392).
    -> (base_url, model_id, stop_fn)."""
    import socket
    import subprocess
    import sys
    import time
    import urllib.request
    if port in (8200, 8172, 8175, 8391, 8392):
        raise AddError("port %d belongs to a family lane" % port)
    if not port:
        with socket.socket() as so:
            so.bind((host, 0))
            port = so.getsockname()[1]
    cmd = list(server_cmd or [sys.executable, "-u", "-m", "kyojin_core.server"]) + [
        "--model", path, "--device", device, "--host", host, "--port", str(port), "--slots", str(sessions), "-c", str(ctx)]
    mid = model_id or os.path.basename(os.path.normpath(path))
    cmd += ["--model-id", mid]
    proc = subprocess.Popen(cmd, stdout=log or subprocess.DEVNULL, stderr=subprocess.STDOUT)
    base = "http://%s:%d" % (host, port)

    def stop():
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if proc.poll() is not None:
            raise AddError("server exited rc=%s before /health (cmd: %s)" % (proc.returncode, " ".join(cmd)))
        try:
            urllib.request.urlopen(base + "/health", timeout=2).read()
            return base, mid, stop
        except OSError:
            time.sleep(1)
    stop()
    raise AddError("server not ready after %ds" % wait_s)
