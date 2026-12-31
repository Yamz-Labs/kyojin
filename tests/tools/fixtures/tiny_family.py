"""A tiny model family + pack on disk for CPU dry runs of tools/mem_census.py and tools/profile_load.py (no network, a few KiB).

register() adds the graph builder and the chat family (idempotent); write_pack(path) writes config.json, tokenizer.json, generation_config.json and
model.safetensors with canonical names: a 2-layer dense GQA decoder (catalog blocks only), embed / head stored as bf16 so an fp32 resident copy is
visible to the census. The tools import this module with `--import tests.tools.fixtures.tiny_family` (they call register())."""
from __future__ import annotations

import json
import os
import string

from kyojin_core.chat.events import ParserBase
from kyojin_core.chat.family_base import FamilyBase

FAMILY = "tinycensus"
END = "<|tiny_end|>"
CHARS = string.ascii_letters + string.digits + " :.,-!?\n"
NL, NH, NKV, HD, D, FF = 2, 2, 1, 8, 16, 32


def build(c: dict, tensors=None):
    from kyojin_core.graph.spec import Graph, Node
    eps, n = float(c["rms_norm_eps"]), int(c["num_hidden_layers"])
    nodes, states = [], {}

    def add(id_, block, ins, outs, params=None, weights=None, state=""):
        nodes.append(Node(id_, block, tuple(ins), tuple(outs), params or {}, weights or {}, state, {}))
        return outs[0]
    h = add("embed", "embed", ["tokens"], ["h"], {"norm_eps": 0.0}, {"table": "embed.weight"})
    for i in range(n):
        L, t = f"layers.{i}", f"l{i}"
        states[f"kv{i}"] = {"kind": "kv", "n_kv": NKV, "head_dim": HD}
        x = add(f"{t}.an", "rmsnorm", [h], [f"{t}.x"], {"eps": eps}, {"weight": f"{L}.attn_norm.weight"})
        q = add(f"{t}.q", "linear", [x], [f"{t}.q"], {}, {"weight": f"{L}.attn.q.weight"})
        k = add(f"{t}.k", "linear", [x], [f"{t}.k"], {}, {"weight": f"{L}.attn.k.weight"})
        v = add(f"{t}.v", "linear", [x], [f"{t}.v"], {}, {"weight": f"{L}.attn.v.weight"})
        rp = {"dims": HD, "base": 10000.0, "head_dim": HD, "mode": "neox"}
        q = add(f"{t}.qr", "rope_heads", [q, "pos"], [f"{t}.qr"], rp)
        k = add(f"{t}.kr", "rope_heads", [k, "pos"], [f"{t}.kr"], rp)
        a = add(f"{t}.attn", "attn_gqa", [q, k, v, "pos"], [f"{t}.a"], {"n_head": NH, "n_kv": NKV, "head_dim": HD, "window": 0}, state=f"kv{i}")
        o = add(f"{t}.o", "linear", [a], [f"{t}.op"], {}, {"weight": f"{L}.attn.o.weight"})
        r1 = add(f"{t}.res1", "add", [h, o], [f"{t}.r1"])
        x2 = add(f"{t}.fn", "rmsnorm", [r1], [f"{t}.x2"], {"eps": eps}, {"weight": f"{L}.ffn_norm.weight"})
        f = add(f"{t}.mlp", "dense_mlp", [x2], [f"{t}.mlp"], {"act": "swiglu"}, {r: f"{L}.mlp.{r}.weight" for r in ("gate", "up", "down")})
        h = add(f"{t}.res2", "add", [r1, f], [f"{t}.out"])
    h = add("final_norm", "rmsnorm", [h], ["hn"], {"eps": eps}, {"weight": "final_norm.weight"})
    add("head", "lm_head", [h], ["logits"], {"vocab": int(c["vocab_size"]), "softcap": 0.0}, {"weight": "head.weight"})
    return Graph(c["model_type"], dict(c), ("tokens", "pos"), ("logits",), nodes, states)


class _Text(ParserBase):
    def feed(self, text):
        return [("content", text)] if text else []

    def finish(self):
        return []


class TinyChat(FamilyBase):
    name = FAMILY
    vision = None

    def __init__(self, tokenizer=None, model_dir="", template=None, defaults=None, **extra):
        pass

    def render(self, body):
        from kyojin_core.chat import Rendered
        return Rendered("".join(f"{m['role']}:{m['content']}{END}" for m in body["messages"]) + "assistant:")

    def parser(self, rendered):
        return _Text()


def register():
    from kyojin_core.chat import registry
    from kyojin_core.graph import builders
    builders.register(FAMILY)(build)
    registry.register_family(FAMILY, TinyChat, (FAMILY,), (), (END,), replace=True)


def unregister():
    from kyojin_core.chat import registry
    from kyojin_core.graph import builders
    builders._BUILDERS.pop(FAMILY, None)
    registry._MODEL_TYPES.pop(FAMILY, None)
    registry._FACTORIES.pop(FAMILY, None)
    registry._STOPS.pop(FAMILY, None)


def write_pack(path: str, seed: int = 7) -> str:
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, decoders, models
    os.makedirs(path, exist_ok=True)
    tk = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(CHARS)}, merges=[]))
    tk.decoder = decoders.Fuse()
    tk.add_special_tokens([END])
    tk.save(os.path.join(path, "tokenizer.json"))
    V = tk.get_vocab_size()
    cfg = {"model_type": FAMILY, "vocab_size": V, "num_hidden_layers": NL, "hidden_size": D, "rms_norm_eps": 1e-6, "max_position_embeddings": 512}
    json.dump(cfg, open(os.path.join(path, "config.json"), "w"))
    json.dump({"eos_token_id": [tk.token_to_id(END)]}, open(os.path.join(path, "generation_config.json"), "w"))
    g = torch.Generator().manual_seed(seed)

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s
    w = {"embed.weight": r(V, D, s=1.0).bfloat16(), "head.weight": r(V, D, s=1.0).bfloat16(), "final_norm.weight": torch.ones(D)}
    for i in range(NL):
        L = f"layers.{i}"
        w.update({f"{L}.attn_norm.weight": torch.ones(D), f"{L}.ffn_norm.weight": torch.ones(D),
                  f"{L}.attn.q.weight": r(NH * HD, D), f"{L}.attn.k.weight": r(NKV * HD, D), f"{L}.attn.v.weight": r(NKV * HD, D),
                  f"{L}.attn.o.weight": r(D, NH * HD), f"{L}.mlp.gate.weight": r(FF, D), f"{L}.mlp.up.weight": r(FF, D), f"{L}.mlp.down.weight": r(D, FF)})
    save_file(w, os.path.join(path, "model.safetensors"))
    return path
