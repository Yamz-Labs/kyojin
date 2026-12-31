"""Model adapters for recipe.py. An adapter is any object with: graph, n_layers, hidden, device, eos (set of ids), new_state, backend, weights,
chat_ids(messages, think, tools=None) -> list[int], decode(ids) -> str. Add a model = add one function here (or pass --adapter module:function).
Everything else (sites, directions, sweep, judge, guard, speed) is model-agnostic."""
import json, os


class Adapter:
    pass


def ernie55(pack, device="cuda", dtype="f32"):
    from tokenizers import Tokenizer
    from kyojin_core.backends.torch_ref import new_state
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.graph.builders import build
    from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
    from kyojin_core.chat.ernie_encoding import encode_messages
    cfg = json.load(open(os.path.join(pack, "config.json"))); a = Adapter()
    a.graph = build(cfg); a.n_layers = int(cfg["num_hidden_layers"]); a.hidden = int(cfg["hidden_size"]); a.device = device
    a.weights = HcHybridExl3Weights(pack, cfg=cfg, dtype=dtype, device=device, linear="k1"); a.backend = TorchRocmBackend(device); a.new_state = new_state
    tok = Tokenizer.from_file(os.path.join(pack, "tokenizer.json")); a.eos = {tok.token_to_id("<|ernie:im_end|>")}
    a.chat_ids = lambda msgs, think, tools=None: tok.encode(encode_messages(msgs, tools=tools, enable_thinking=think), add_special_tokens=False).ids
    from kyojin_core.chat.ernie_decoding import parse_completion
    def parse(prompt_ids, text, tools):
        tail = tok.decode(prompt_ids, skip_special_tokens=False).rsplit("<|ernie:im_start|>assistant\n", 1)[-1]
        try:
            return parse_completion(tail + text, tools=tools, allow_incomplete=True)
        except Exception:
            return {"tool_calls": [], "content": text}
    a.parse_completion = parse
    a.decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
    return a


def qwen38(pack, device="cuda"):
    """Qwen3.5 / 3.8 family (EXL3 pack) on the CUDA core backend (served exllamav3 kernels: set KYOJIN_SERVED_TREE). Chat = the pack's jinja template; tool calls = Qwen XML / JSON."""
    import re
    from tokenizers import Tokenizer
    from kyojin_core.add import wire, source
    from kyojin_core.graph import builders
    config = source.read_config(pack, source.detect_format(pack)); a = Adapter()
    ws = wire.open_ws(pack, config); bc = dict(wire.flatten_config(config["raw"]), model_type=config["model_type"])
    a.graph = builders.build(bc, set(ws.names())); a.n_layers = int(bc["num_hidden_layers"]); a.hidden = int(bc["hidden_size"]); a.device = device
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda; blocks_exl3_gdn_kda.register()      # EXL3 linear + gated delta net on the served exllamav3 kernels (restored CudaGraphBackend base)
    from kyojin_core.backend import get_backend; from kyojin_core.backends import torch_ref as T
    a.backend, a.new_state = get_backend("cuda-glm-qwen"), T.new_state; a.backend.norm_bias = 1.0; a.weights = wire.raw_weights(ws)
    tok = Tokenizer.from_file(os.path.join(pack, "tokenizer.json")); a.eos = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")} - {None}
    import jinja2
    env = jinja2.Environment(loader=jinja2.BaseLoader(), trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m)); env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)
    tpl = env.from_string(open(os.path.join(pack, "chat_template.jinja")).read())
    a.chat_ids = lambda msgs, think, tools=None: tok.encode(tpl.render(messages=msgs, tools=tools, add_generation_prompt=True, enable_thinking=bool(think)), add_special_tokens=False).ids
    from kyojin_core.chat.qwen import parse_tool_calls
    def parse(prompt_ids, text, tools):
        calls = parse_tool_calls(text, tools)
        content = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text.split("</think>")[-1], flags=re.S).strip()
        return {"tool_calls": calls, "content": content}
    a.parse_completion = parse
    a.decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
    return a


ADAPTERS = {"ernie55": ernie55, "qwen38": qwen38}


def load(name, pack, device):
    if name in ADAPTERS:
        return ADAPTERS[name](pack, device)
    mod, fn = name.split(":")
    import importlib
    return getattr(importlib.import_module(mod), fn)(pack, device)
