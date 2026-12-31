# How Kyojin is built

This page is for developers who want to add a model, a block or a kernel. All paths start at the root of the repository.

## The idea

To Kyojin, a model is a **graph of blocks**: attention, experts, norms, short convolutions and so on. A *builder* reads the model's config and
says which blocks it uses, in what order, with which weights. After that, nobody needs to know the model's name: the executor asks the machine's
backend for each block. Make a block faster, and every model that uses it gets faster.

You can look at a graph without any weights or GPU:

```bash
python - <<'EOF'
from kyojin_core.graph import builders
g = builders.build(dict(model_type="lfm2", num_hidden_layers=2, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
                        intermediate_size=128, vocab_size=100, layer_types=["conv", "full_attention"]))
for n in g.nodes:
    print(n.id, n.block, n.state or "")
EOF
```

## The path of a request

1. **Server.** `kyojin_core/server/http.py` speaks the OpenAI API, `anthropic_routes.py` and `responses_routes.py` next to it speak the two others.
   `kyojin_core/server/app.py` checks the fields, writes the prompt in the model's chat format (`kyojin_core/chat/registry.py`) and turns it into tokens.
2. **Engine.** `kyojin_core/server/batch_engine.py` serves NVIDIA, AMD and the CPU reference; `mlx_engine.py` and `mlx_batch.py` serve the Mac.
   They hold the sessions and the memory of their machine.
3. **Scheduler.** Which request joins, how much of a prompt is read per step, what is kept: these rules are written once, in
   `kyojin_core/engine/sched.py`, `scheduler.py` and `tick.py`. No array library is imported there.
4. **State and prefix cache.** Each session owns the state of its blocks (keys and values, convolution history, recurrent state).
   `kyojin_core/engine/prefix_cache.py` finds the longest prompt start already read; `kv_disk.py` keeps states on the SSD.
   `kyojin_core/spec/state_iface.py` says how each kind of state goes back in time.
5. **Drafting.** `kyojin_core/spec/drafters.py` proposes tokens (from text already seen, or from a small head in `kyojin_core/spec/heads/`),
   `policy.py` chooses how many, and `round.py` lets the big model check them and removes the wrong ones.
6. **Graph and backend.** `kyojin_core/graph/exec.py` runs the graph block by block, `batch.py` runs one pass for several sessions, and `program.py`
   joins neighbouring blocks when the backend has one kernel for them. Each block is a method of the backend.

## Where things live

| Folder | What is in it |
|---|---|
| `kyojin_core/graph/` | the block list (`spec.py`), the block maths (`block_math.py`), the executor |
| `kyojin_core/graph/builders/` | config to graph; a model's name is allowed here |
| `kyojin_core/weights/` | EXL3, GGUF, FP8, NVFP4 and MXFP4 readers; `tables/` gives each file's tensors our names |
| `kyojin_core/engine/`, `kyojin_core/kv/`, `kyojin_core/spec/` | scheduling, caches, drafting |
| `kyojin_core/backends/` | the blocks on each machine, listed in `registry.py`; `torch_ref.py` is the slow, simple reference |
| `kyojin_core/ext/csrc/` | C++ kernels for NVIDIA and AMD, and the cores shared with Metal |
| `kyojin_core/ext/mlx/` | Metal kernels |
| `kyojin_core/chat/` | chat formats and tool calls |
| `kyojin_core/ux/` | `kyojin launch` and `connect`; the model catalog is `models.json` |

## Add a model

Example: LFM2, a model that mixes short convolutions and attention.

1. **Check first.** `python -m kyojin_core check REPO_OR_FOLDER` reads the file headers and says whether the model loads, and what is missing.
2. **Builder.** `build_lfm2` in `kyojin_core/graph/builders/hf_hybrid.py`, under `@register("lfm2", "lfm2_moe")`. It reads the config and adds blocks,
   nothing else. If an existing builder describes your model, add your `model_type` to it. A new file also goes in `_load()` of `builders/__init__.py`.
3. **Names.** `kyojin_core/weights/tables/lfm2.json` maps the file's tensor names to ours: `model.layers.{L}.conv.in_proj.weight` becomes
   `layers.{L}.conv.in_proj.weight`.
4. **Chat format.** With no row in `kyojin_core/chat/registry.py`, the template shipped with the model is used. Add a row only for a format we cannot read.
5. **Test.** `tests/core/test_lfm2_builder.py` builds the graph from a small config. `tests/server/test_serve_generic.py` invents a model, serves it
   on the CPU and compares every answer with a plain run: copy it for yours.
6. **Catalog, optional.** `kyojin_core/ux/models.json` takes a fixed revision, the real download size and the memory the model needs.

More detail in [Serve any model](docs/SERVE_ANY_MODEL.md).

## Add a block

Do this only when no existing block can say it with a parameter. Example: `gated_short_conv`, the convolution of LFM2.

1. **Declare it** in `kyojin_core/graph/spec.py`: parameters, weights, outputs, and the state it keeps, if any.
2. **Add the method** to `Backend` in `kyojin_core/backend.py`, and its line in `METHOD_FEATURE`.
3. **Write the maths once** in `kyojin_core/graph/block_math.py`. It uses the small set of operations of `kyojin_core/graph/ops.py`, so the same body
   runs on PyTorch and MLX. `kyojin_core/graph/shared_blocks.py` connects it to the backends.
4. **State?** Several sessions run in one pass (`gated_short_conv_batch`), and drafting must be able to undo tokens
   (`kyojin_core/spec/state_iface.py`).
5. **Test** that reading a prompt at once and token by token gives the same result, as in `tests/core/test_lfm2_builder.py`, and that every block
   is declared everywhere, with `tests/core/test_spec_v2.py`.

The block now works on every machine, slowly. A kernel makes it fast.

## Add a kernel

Example: `project_out`, which removes a few directions from the hidden state. One C++ core is compiled for the three kinds of chips.

1. **Core:** `portable_project_out_core` in `kyojin_core/ext/csrc/portable_glue.h`, written with the macros of `gpu_port.h`.
2. **NVIDIA and AMD:** the launch in `kyojin_core/ext/csrc/portable_glue.cu`, its Python name in `kyojin_bindings.cpp`, its row in
   `kyojin_core/ext/portable_glue.py`.
3. **Metal:** its row and its launch in `kyojin_core/ext/mlx/gpu_port_glue.py`.
4. **Contract:** `project_out` in `kyojin_core/graph/glue_ops.py` says which shapes and number types the kernel takes. Outside them it returns `None`,
   and the plain maths runs instead.
5. **Test:** `tests/backends/test_portable_project_out.py` compares each chip with the maths, on several shapes.

A kernel that needs a chip's own instructions can live on one side only: `kyojin_core/ext/csrc/quant/` for EXL3 on NVIDIA and AMD,
`kyojin_core/ext/mlx/` for Metal. After a change in `csrc`, build again with `python -m kyojin_core.ext.build`.

## Rules a change must keep

- **One block for everyone.** If two models need the same thing, they use the same block and the same kernel.
- **No branch on a model's name** outside the builders, `kyojin_core/weights/ids/`, the weight tables and the chat formats. Choose by format, shape or what
  the device can do. A size of one model written in a kernel is a model name in disguise.
- **Alone or in a group, same answer.** A request served with others gives the same tokens as alone, except when two tokens have almost the same score.
- **A draft never changes the answer.** The big model checks every guess, with the same exception.
- **The reference decides.** A fast kernel is compared with `kyojin_core/backends/torch_ref.py` or with the plain maths.
- **Measure through the server**, before and after, on a machine doing nothing else: `bash benchmarks/repro.sh --base http://localhost:8080/v1`.

## Tests and audit

```bash
pip install -e ".[test,torch]" tokenizers
python -m pytest -q tests/kv tests/core
python -m pytest -q tests/graph
python -m pytest -q tests/server/test_serve_generic.py
```

They need no GPU. Tests that need a GPU, MLX or a real model skip when it is missing; on a Mac with MLX, some of them use the GPU.

```bash
python tools/common_audit.py .            # counts per folder: model names, machine names, fixed sizes
python tools/common_audit.py . --sizes    # where the fixed sizes are
python -m pytest -q tests/test_common_audit_zero.py tests/test_generic_guard.py
```

The first two only show the counts. The last one is the gate: it fails when a count goes up. When you bring one down, it asks you to lower the limit
in `tests/data/generic_debt_ratchet.json`, so it cannot come back.
