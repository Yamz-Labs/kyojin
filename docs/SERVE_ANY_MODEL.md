# Serve any model with `kyojin_core.server`

A new model family reaches the OpenAI-compatible server with **three additions and no change in the server**:

1. a **graph builder** (`config.json` → `Graph` of catalog blocks),
2. a **weights adapter** (tensor names → the canonical names the builder reads; `load_pack` opens them),
3. a **chat family registration** (prompt template, reply parser, stop strings).

Everything else (HTTP, sampling, streaming, cancel, continuous batching, prefix reuse, speculative decode when a drafter exists) is model-agnostic and comes with the
graph. `tests/server/test_serve_generic.py` is the executable version of this page: it registers a new family `toyfam` (builder + chat family), writes a tiny random pack to disk
and runs the real CLI on it (single request, 3 concurrent batched requests, a cancelled stream, a second turn with `cached_tokens`), every output equal to a one-session greedy oracle.

```
python -m kyojin_core.server --model PACK_DIR [--device cuda|rocm|cpu] [--slots N] [-c CTX] [--arch FAMILY_ID]
```

## 0. What `load_pack` does with a pack

`kyojin_core/server/graph_engine.py: load_pack(pack, device, arch)`:

| step | where | what |
| --- | --- | --- |
| config | `add.source.read_config` | `config.json` → `model_type` (+ raw dict). GGUF: `general.architecture`. |
| graph | `graph.builders.build(config, tensor_names)` | builder picked by `model_type` (also `-`→`_`, `_text` suffix, `.`→`_`). |
| weights | `add.wire.open_ws` → `raw_weights` / `torch_weights` | lazy open; the backend caches tensors by canonical name, one copy for every session. |
| backend | `add.wire.load_backend(kind, device)` | the generic backend of the device: `cuda` → `CudaBackend`, ROCm → `TorchRocmBackend`, anything else → `TorchRef`, the CPU reference (table: `backends/registry.py`). A few model ids take a hand-written kernel set instead (§2). |
| tokenizer | `Tok` | `tokenizer.json` (HF `tokenizers`). |
| chat family | `chat.registry.family_of(model_type)` | `--arch` overrides. Unknown `model_type` → the pack's own jinja template (`jinja` family) unless `KYOJIN_CHAT_FALLBACK=0`. |
| stop ids | registry stop strings + `generation_config.json: eos_token_id` | union, as token ids → `pk.eos`. |

## 1. Graph builder — `kyojin_core/graph/builders/<family>.py`

```python
from . import register
from ..spec import Graph, Node

@register("myfam")                       # the config's model_type (several allowed)
def build_myfam(c: dict, tensors=None) -> Graph:   # c = flattened config (text_config keys lifted); tensors = set of canonical names in the pack
    ...
    return Graph("myfam", dict(c), ("tokens", "pos"), ("logits",), nodes, states)
```

Add the module to the import line in `builders/__init__.py` (`build` and `known`). Rules:

- Nodes only use blocks of the catalog (`graph/spec.py`, `_b(...)`). A node = `Node(id, block, ins, outs, params, weights, state, tags)`; `weights` maps a block role to a **canonical tensor name**.
  Use `tensors` (not the config alone) to decide optional pieces (`has("layers.3.moe.shared.gate.weight")`).
- Graph inputs are `tokens`, `pos`, and `head_rows` only if the graph has a `row_select` node (see §4). The output is `logits`.
- Every stateful block names a state slot (`state="kv3"`) and the graph declares it: `states["kv3"] = {"kind": "kv", ...}` (see §5).
- Name the last normed hidden `hn` if you want a drafter head to tap it (§6).
- Every block must exist on the backend you serve with: `wire.check_backend_blocks(graph, backend)` / `graph.exec.missing_blocks` list the gaps. A missing block is a **backend** job
  (`kyojin_core/backends/...`), not a server job.
- Test it on CPU first: `TorchRef` runs every catalog block, and `tests/graph/test_torch_ref.py` shows the parity pattern against the reference implementation.

## 2. Weights adapter

The graph reads canonical names (`embed.weight`, `layers.{i}.attn.q.weight`, ...). Two ways to get them:

- **Name table** (data, preferred for a HF / GGUF checkpoint): `kyojin_core/weights/tables/<family>.json` with `hf` and/or `gguf` rules `[native pattern, canonical]`
  (`{L}` layer, `{E}` expert, first match wins, `{L+1}` shifts). `add.wire.family_for(model_type)` picks the table by name: **equal or prefix in either direction**
  (`model_type.startswith(f)` or `f.startswith(model_type)`), so give the table the exact `model_type` and avoid a table name that is a prefix of an unrelated one.
- **A pack already in canonical names** (what the test writes: `model.safetensors` with the builder's own names): no table, tensors keep their names.

Formats: safetensors / GGUF / EXL3 are read as stored bytes (`weights.open_weights`); the backend dequantizes or runs the packed kernel. `wire.check_formats` tells which formats a backend can read.

### The ROCm ERNIE special case

`load_pack` hands a pack to a full loader when the ids table names one for it (`weights/ids/traits.SERVING`, trait `loader`) and the device's runtime registers that
mechanism (`backends/torch_serve.Runtime.loaders`). ERNIE-5.5 on a HIP build of torch takes `hc_hybrid_exl3`: `_load_hc_hybrid_exl3` builds
the graph with `builders.build(cfg)`, opens the pack with `weights.hc_hybrid_exl3.HcHybridExl3Weights(..., linear="k1")` (trellis kernels) and uses `TorchRocmBackend` + `torch_ref.new_state`.
That function is the template for a family whose **weights object is not a plain name → tensor lookup**: the contract
is only `weights(name) -> tensor | None` (a callable, or an object with `__call__`), `backend`, `new_state(slot, spec)`, `graph`, then the tokenizer / family / stop-id block shared with the generic path.
A second family of that kind gets its own loader, registered in `Runtime.loaders` and named by its `loader` trait.

The case "known kernel set, new arch" is data: the `kernel_row` trait of the model id in `weights/ids/traits.SERVING` names a row of `backends/torch_serve.KERNEL_ROWS`
(`(name, backend name, env defaults, module that registers the backend)`).

## 3. Chat family — `kyojin_core/chat/registry.py`

A family is any object with `name`, `render(body) -> Rendered(prompt, ...)`, `parser(rendered) -> ReplyParser` (`feed(text)` / `finish()` → events `("content", text)`, `("reasoning", text)`, tool events;
see `chat/events.py`). Factories are called as `factory(tokenizer, model_dir, template=None, defaults=None, **extra)`.

- **Known format** (ChatML-like, GLM, ...): add the `model_type` to an existing row of `_ROWS` (or a `prefixes` entry).
- **New format**: one module in `kyojin_core/chat/` + one `_ROWS` row `(id, module, class, model_types, prefixes, stops)`; or at run time `registry.register_family(id, factory, model_types, prefixes, stops)`.
- **No row at all**: the `jinja` family renders the pack's own `chat_template` and parses `<tool_call>`; fine for a first bring-up.

### Stop tokens

The stop strings of the row (`stops`) are looked up in the tokenizer (`token_to_id`) and merged with `generation_config.json: eos_token_id` (int or list) into `pk.eos`;
`__main__` hands that set to the `App`, which gives it to every request. A stop id ends the request with `finish_reason: "stop"`, the stop token itself is never emitted.
Put the template's end-of-turn token in `stops`; a family without a row uses `GENERIC_STOPS` (`<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, ...).

## 4. Sessions, slots, batching

`--slots N`: up to N requests decode together. The default is automatic (`server/slots.py: auto_slots` sizes it from free memory on CUDA / ROCm); `--slots 1` serves one request at a time.
On CUDA / ROCm, `BatchGraphEngine` serves every N (with +1 spare `SessionPool` session for the single-session path when N > 1). A lone request runs on the single-session decoder (speculative when a drafter exists, §6); from 3 requests alive it batches,
a running solo request hands off into the batch.

### What a graph must satisfy to batch (`graph/batch.py: run_batch`)

One step = one pass over the graph with the rows of every session stacked on axis 0.

- **Row-wise blocks** (`embed`, `linear`, `rmsnorm`, `rope_heads`, `dense_mlp`, `moe_*`, `add`, `lm_head`, `hc_*`, ...): no `state`; they run **once** on all rows; row *i* must only depend on row *i*.
  Anything that mixes rows (across tokens of one sequence) is stateful by definition.
- **Stateful blocks** (those with `state=`: attention, recurrent / linear attention, indexers, n-gram tables): run **once per session** on that session's rows with `state=executor.state[slot]`, outputs concatenated back.
  A backend may expose `<block>_batch` (one call for all sessions, equal segments, e.g. `gdn_batch`); optional, the per-session fallback is always correct.
- **Mixed steps (write while reading, default 512 rows)**: `run_batch(..., seg_lens, head_idx)`. `seg_lens[i]` = rows of session *i* (1 = a decode row, T > 1 = a slice of its prompt, rows in position
  order); `tokens` / `pos` are the concatenation, so a **stateful block must accept T > 1 rows appended at `pos`** (chunked prefill = same code path). `head_idx` = the rows whose logits are needed
  (every decode row, the last row of a prompt slice that ends the prompt).
- **Head rows**: the head must see only those rows (never a `S × vocab` logits tensor). Two ways, the engine supports both:
  - a **`row_select` node** before the final norm / head, with the graph input `head_rows` (`"last"` → `x[-1:]`, `"all"` → `x`); `run_batch` replaces it by `x[head_idx]`;
  - **no `row_select`** (Qwen3.5 style): `run_batch` finds the node producing `logits` and slices the rows of **its inputs** (`x[head_idx]`), and the single-session path wraps the pass in `head_last_row()`
    so a backend can run `lm_head` on the last row alone. Then `lm_head` must be the **first** node that outputs `logits`, fed by row-aligned tensors.
  Use `row_select` when something between the trunk and the head (a collapse of streams, a final norm that mixes streams) needs the selected rows before it; the test covers both shapes (`toyfam`, `toyfam_rs`).
- `SessionPool._check_rows` rejects a token id outside `config["vocab_size"]` and a position past the context before any kernel launch, so keep `vocab_size` in the graph config.

CUDA graph capture (`BatchGraphDecode`, the T = 1 decode graph) additionally needs `backend.capture_safe()` (static KV, no host sync inside blocks); without it everything runs eagerly and correctly.

## 5. Prefix reuse and state kinds

`BatchGraphEngine` keeps the last `KYOJIN_PC_KEEP` (2) finished sessions with the tokens they hold. A request whose prompt shares at least `KYOJIN_PC_MIN` (256) leading tokens with a kept one resumes
that session (`SessionPool.reuse_prefix`) and prefills only the rest; the answer reports `usage.prompt_tokens_details.cached_tokens`. Cases:

| shared prefix | result |
| --- | --- |
| exactly the end of the kept tokens (the normal next turn of a chat) | continue in place, **any** state kind, `cached = len(kept)` |
| shorter than the kept tokens | `spec.state_iface.rewind_states`: every state slot must have a **kind** with `rewind` returning `True`; otherwise the session is reset and `cached = 0` (correct, only slower) |

A state slot is a dict; its **kind** (`kyojin_core/spec/state_iface.py`) is found by `matches(state)`: `AppendKV` (`{"k": buffer, "n": rows}`, rewind = move `n` back), `Recurrent` (`rec` / `conv` / `ssm` / `h`,
cannot rewind → reset). Backends add their own (`CatKV`, `StaticKV`, `GdnRecurrent`, ring / pool kinds). For a new state layout register a kind:

```python
from kyojin_core.spec.state_iface import StateKind, register
class MyKind(StateKind):
    def matches(self, st): return isinstance(st, dict) and "my_cache" in st
    def rewind(self, st, snap, keep): ...; return True      # False = cannot, the engine resets
    def reset(self, st): ...; return True                   # in place, buffers kept (captured graphs point at them)
register(MyKind())
```

The `states` of the graph (`{"kind": "kv", "n_kv": .., "head_dim": ..}`) are the **spec** the backend's `new_state(slot, spec)` turns into a state dict; `max_ctx` is added by the pool.
The CPU reference `TorchRef` keeps plain `k` / `v` / `pos` tensors (no kind): exact continuation reuses, a shorter prefix resets. The toy test uses `KYOJIN_PC_MIN=4` so a short chat reaches this path.
Sessions that finish on `cancelled` / `error` / `memory` are closed, never kept.

## 6. Speculative decode

The single-session decoder is `spec.graph_spec.greedy_decoder`. A draft head is found from the pack's own files and tensors, not from the model's name (`spec/binder.py: find_head`, in this order):

- an **external block drafter** pack (`--draft-pack`, `KYOJIN_DRAFT_DIR`, the pack's declaration, or a compatible drafter next to it);
- the pack's own **block head** (DSpark), when its config describes one (`spec/heads/pack_heads.py: own_head`);
- the pack's own **MTP head**. `spec/heads/mtp_gqa.py: pack_mtp_kind(graph, weights)` reads the head's tensors: `gqa` (`mtp.fc` + `mtp.layers.0`), `hc_qsa_moe` (`mtp.fc_embedding` + `mtp.fc_hidden`)
  or `mla_moe` (an extra layer after the trunk with `mtp.eh_proj` and an MLA `attn.kv_a`). When none matches, `spec/heads/pack_heads.py: mtp_layer_head` binds a registered MTP layer graph (GGUF nextn, Mistral-native);
- otherwise **copies of earlier text**, used when the measured controller expects a gain. `KYOJIN_SPEC=lookup` skips the MTP head and drafts by n-gram lookup every round; `KYOJIN_SPEC=0` turns all drafting off.

A head reads values of the trunk graph, which become extra graph outputs: for MTP, `hn` (`gqa`), `xr` (`hc_qsa_moe`) or `xc` (`mla_moe`), so a new builder must use those names. With several slots, the engine binds
one MTP head for the whole pool (`server/batch_engine.py: BatchGraphEngine.from_pack`). A head that is there and does not bind is logged and reported in `/health` as `drafter_error`.

## 7. Checklist for a new family

1. Builder in `graph/builders/` + import line in `builders/__init__.py`; unit test the graph on `TorchRef` (CPU).
2. Name table `weights/tables/<family>.json` (or write the pack with canonical names).
3. Chat row in `chat/registry.py` `_ROWS` (+ module if the format is new), stop strings of the end-of-turn token.
4. Backend: nothing for a generic device backend; a `kernel_row` trait (`weights/ids/traits.SERVING`) only when the family needs a hand-written kernel set.
5. `python -m kyojin_core.server --model PACK --device cpu --slots 4 -c 512` and replay the four checks of `tests/server/test_serve_generic.py` (single, 3 concurrent, cancel, second turn) against your pack:
   greedy output of the batched run must equal the solo run token for token.

## Known gaps (places that still name a family)

- `weights/ids/traits.SERVING` still names model ids for the hand-written kernel set (`kernel_row`) and for the ERNIE-5.5 full loader on HIP (§2); a new device-specific family needs a row, a generic device does not.
- `add/wire.py: family_for`: table choice by name prefix in both directions.
- `Tok` (`graph_engine.py`) needs a `tokenizer.json`; a SentencePiece-only pack is not served by this path.
- `chat/registry.py`: a family is a code change in `_ROWS` (or a `register_family` call before `load_pack`); `__main__` has no flag to load a plugin module, so an out-of-tree family must be imported by a launcher script (the test does this).
