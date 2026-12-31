# tools/conv: conversion CLI

`convert.py` is the one entry point to convert an HF model to EXL3 (MLX / Metal, `tools/conv_generic.py`). It adds model detection, bit presets, a bit plan,
split / reuse passthrough, automatic resume and a per-stage / per-block timing report. Everything else in this directory (planner, sensitivity sweep) feeds it.

```
python tools/conv/convert.py detect  SRC                       # family, adapter, layers, experts (no MLX needed)
python tools/conv/convert.py convert SRC OUT --cal CAL.safetensors [options] [-- conv_generic args]
python tools/conv/convert.py report  OUT                       # (re)print the timing table of a finished or interrupted run
```

## Requirements
`mlx`, `mlx-lm` (Python >= 3.10) and the `kyojin_mlx` converter package (`conv_arch`, `conv_capture`, `conv_shards`, `conv_viterbi`). That package is not part
of `core/trunk`: put it next to `tools/`, or pass `--mlx-root DIR` / set `KYOJIN_MLX_ROOT`. A missing package is reported by name, not as a traceback.

## Model detection and adapters
`config.json` decides (`text_config` is looked at too):

| config | adapter | note |
|---|---|---|
| `qwen3_5*`, `num_experts` = 0 | `qwen3_5` | dense |
| `qwen3_5*`, `num_experts` > 0 | `qwen3_5` | MoE (fused or per-expert checkpoint layout) |
| `ernie*` | `ernie5_5_moe` | MoE, mHC streams, latent MoE |
| anything else (Llama, Qwen3, ...) | none | refused with an explanation: a new adapter goes in `kyojin_mlx/conv_arch.py` |

Linears whose sizes are not multiples of 128 stay as stored (the quantiser tiles by 128); the CLI warns.

## Options
- `--preset small|balanced|high` (default balanced): K of attention / FFN / experts / head = 3,2,2,6 / 4,3,3,6 / 5,4,4,6. A fraction = that share gets the next K.
- `--bits attn=4,mlp=3,expert=2.5,shared=4,head=6`: overrides on top of the preset (`expert` is dropped for a dense model).
- `--plan PLAN.json`: output of `plan_bits.py`; passes `PLAN.strategy.json` (`--strategy`) and, for a MoE model, `PLAN.expert_bits.json` (`--expert-bits`) if present.
- `--routed`: MoE expert Hessians from the routed tokens (`--expert-mode routed`).
- `--split HOST` / `--split-config FILE`: experts shared with remote workers (`--split-host` / `--split-config`).
- `--reuse OLD_PACK`: MoE, copy the experts whose K did not change from a finished pack (`--reuse-experts-from`, adds `--fp-prefix`).
- Resume: if `OUT/ckpt/last.json` exists and `OUT/conv_done.json` does not, the run **resumes** after the last verified block (`--resume`). `--fresh` restarts.
- `--cal-random ROWS,COLS`: random token ids as calibration, smoke tests only. `--cpu`: MLX CPU device + numpy Viterbi (tiny models only, ~0.25 s per tile).
- `--rows --cols --layers --dtype --keep-ckpt`: as in `conv_generic`. `--dry-run` prints the `conv_generic` command. Anything after `--` goes to `conv_generic` unchanged.

## Timing report
`conv_generic` now writes `OUT/timing_blocks.jsonl` (one line per block: wall seconds + the `STAGE` delta since the block was opened) and `OUT/timing_total.json`
(whole run). `convert.py` turns them into `OUT/timing_report.json` and a table (seconds). Columns:

| column | contents |
|---|---|
| load | source weights -> layer build, per-block reload |
| capture | FP block forward over the calibration rows |
| hessian | H accumulation + finalize (damping, sign flips, Hadamard, Cholesky, LDL) |
| search | global scale search + LDLQ with the Viterbi (`regular` + `ldlq`, minus the packing inside it) |
| pack | trellis bit packing |
| io | shard, state and head writes |
| other | advance (quantised forward for the next state), proxy metrics, cache hits |

The head quantiser and assembly are outside the blocks and shown on one extra line. With `--split` or the overlap pipeline, remote / overlapped work lands in the block that was open.

### Measured: tiny random Qwen3.5-style dense model, CPU only
2 blocks, hidden 256, 4 calibration rows x 128, K2 everywhere, MLX CPU + numpy Viterbi (`make_tiny.py --experts 0 --layers 2 --vocab 256`), seconds:

```
block     wall     load  capture  hessian   search     pack       io    other
    0   368.74     0.00     3.34     0.01   365.35     0.00     0.00     0.02
    1   357.97     0.00     0.02     0.00   357.90     0.00     0.01     0.02
 total   726.71     0.00     3.36     0.01   723.24     0.00     0.01     0.03
outside the blocks (head + assembly): search=16.09; head quantiser 32.85s      run total 760.1s
```
The CPU numpy Viterbi is 99 % of the time here; on Metal the search share is what `SEARCH_WIDTH.md` and the overlap pipeline attack. (Packing was not timed separately in this run; the later one-block test run shows it at the ms level.)

## Test
`tests/conv/test_convert_cli.py`: detect / presets / plan / resume flags / report grouping (pure Python, instant) and an end-to-end CPU conversion of a tiny dense model
(`make_tiny.py`, 1 block; needs `KYOJIN_MLX_ROOT`, a few minutes, < 1 GB, skipped otherwise).
`make_tiny.py OUT --experts N --layers L --cal CAL` writes a random Qwen3.5 checkpoint (`--experts 0` = dense) plus a calibration file.
