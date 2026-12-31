# Conversion bit planner (tools/conv)

One model-agnostic pipeline: **measured sensitivity -> bit plan -> incremental convert -> KL check**.

```
sens_sweep.py units/jobs/run/collect  ->  sens.json  ->  plan_bits.py  ->  plan.json + plan.strategy.json + plan.md + conv commands
                                                                    conv_generic.py --strategy ...  ->  new pack  ->  check_plan.py
```

## Units
A unit is `L<k>.<cls>` (cls = `exp`, `attn`, `shared`, `dense`) or `head`. Classes come from tensor-name regexes (`unit_sizes.CLASS_PATTERNS`,
override with `--class-patterns`); the same regex is the `SWAP_KEEP` of eval_stream.py, so a job swaps exactly the tensors of one class.
Strategy keys for `conv_generic.py --strategy`: `exp -> L<k>.exp`, `attn -> L<k>.attn`, `shared/dense -> L<k>.mlp`; the head is `--head-bits`.
Size of a unit at b bits = `params*b/8 + sum((rows+cols)*2)` per tensor (trellis payload + su/sv vectors). Packed storage (two fp4 per byte) undercounts params:
use `units --scale exp=2` or a calibrated `per_bit`. ERNIE: 0.805 GB per layer per bit computed, 0.82 measured on the pack.
Everything not in a unit (MTP head, embeddings, kept-fp tensors, norms) is `fixed_gb`.

## 1. Sensitivity (`sens_sweep.py`)
- `units MODEL_DIR|shapes.json -o units.json` builds the catalog from safetensors headers.
- `jobs units.json --bits 2,3 --group 2 --classes exp,attn,shared --ckpt 'PROBE_B{bits}'` lists jobs (layer group x class x width), in depth-spread order
  (bit-reversed), so any prefix of the sweep covers the whole depth. `--spec exp:35-36:3,exp:12-13:2` lists explicit follow-up jobs.
  A job = `eval_stream.py student ... --swap 'LAYERS:CKPT' --pin-route` with `SWAP_KEEP=<class regex>`, 16 rows, pinned routing (KL against the reference).
  CKPT is a *probe pack*: the model converted with the layers of interest at the job's width (`conv_generic.py --start/--end`; a pack that already has that width, e.g. the current pack, can serve).
- `run jobs.json --results RESULTS.jsonl [--runner TEMPLATE|FILE] [--eval-style] [--exec]`: default prints one line per unfinished job; `--eval-style` prints the
  mac_heavy + eval_stream line; `--runner` is any template over `{id} {layers} {ckpt} {keep_q} {cls}`; `--exec` runs them (resumable: ids already in RESULTS.jsonl are skipped).
- `collect jobs.json --results RESULTS.jsonl --units units.json [--groups legacy.json] --baseline-kl K -o sens.json` -> `{unit: {bits: {kl, top1, bytes, src, unc}}}` plus the raw groups and the fit.

### Interpolation (units/widths nobody measured)
A measurement is one KL for a *group* (several units, possibly different widths), not one per unit. Model, shared by all classes except the scale:

    kl(class c, layer l, b bits) = A_c * (l+1)^g * exp(-lam*(b-3))

`g` and `lam` and `A_c` are fitted on log(group KL) = log(sum of the model over the group's units). `lam` has a ridge towards ln 3 (about the MSE/KL drop per bit),
strong by default: while no layer is measured at two widths, depth and width are confounded. Then:
1. every measured group is calibrated: its units are scaled so their sum equals the measurement, split by the model (`src=measured`, unc 1);
2. other widths of a measured unit = its measurement x the model's bit factor (`src=interp`, `local`, small unc);
3. units far from any measurement = the model x `A_c` (`src=interp`);
4. optional **full-pack calibration** (group with `"full": true`, e.g. the whole current pack): the interpolated entries are multiplied by kappa so that the additive sum
   at the baseline bits equals the measured whole (`fit.kappa`).
`unc` = multiplicative 1-sigma: `exp(sqrt(sigma_fit^2 + (0.3*dbits)^2 + (0.5*dlayers/nl)^2))`. top-1 loss per unit follows KL (global ratio).

## 2. Plan (`plan_bits.py`)
`plan_bits.py sens.json --budget-gb 109 --baseline baseline_bits.json [--bits 2,3] [--base-strategy old_strategy.json] [--pessimism 0.5] -o plan`
(baseline json: `{"L5.exp": 3, ...}` or the old strategy file.) Greedy marginal analysis on the lower convex hull of each unit's (GB, KL) options (best KL gain per GB),
then pair swaps (upgrade one unit, downgrade another when the budget holds and KL falls) until no move helps; an exact DP (0.01 GB grid, sizes rounded up) reports the gap
(`gap_vs_exact`). `--pessimism p` multiplies interpolated KL by `unc^p` (prefer measured units). Outputs: `plan.json` (all rows, band, commands), `plan.strategy.json`
(only units with a choice are written, plus the base strategy keys), `plan.md` (table + commands).
**Additive assumption**: `expected KL = baseline KL + sum over changed units (KL_new - KL_base)`; the band scales each delta by +-unc. It is stated in plan.json, and
`additive_baseline_sum / baseline_kl` shows how much of the measured whole the unit table explains (100 % after full-pack calibration; check it without calibration to see the raw coverage).
Incremental rebuild: one `conv_generic.py --fp-prefix --strategy plan.strategy.json --start A --end B+1 --reuse-pack OLD` per run of changed blocks (blocks are independent under
`--fp-prefix`), then clone (`cp -c`) the shards of unchanged blocks from the old pack and splice the new block shards / index (`--merge-gap N` merges runs closer than N).

## 3. Check (`check_plan.py`)
`check_plan.py plan.json RESULTS.jsonl --id <pack eval id>`: measured vs expected KL, band, ratio; PASS / PASS(in band) / WARN / BAD (exit 1 on WARN/BAD). When the combined plan
is measured, add it to the next `collect` (`--groups`) so additivity errors feed back into the fit.

## Limits
Pair-level KL is not additive for large changes (errors compound over depth); the plan is a first-order estimate, always verified by step 3. The depth law is a
power law fitted on a handful of groups: the unc factor is large until the missing follow-up jobs are measured. Attention / shared classes are only planned when they have >= 2 measured/filled widths.

## 4. Per-expert bit allocation (`plan_bits.py --mass-dir`, `tools/expert_bits_from_census.py`)
Why: the per-layer plan gives all 512 experts of a layer the same K, but routing is skewed (hot experts carry most of the gate mass). Same bytes, spent per expert:
hot experts 3-4 bit, cold experts 2 bit.
**Model.** Each `L<k>.exp` unit is split into E units `L<k>.exp#<e>` (bytes = unit bytes / E, equal-shape experts). KL of expert e at b bits =
`share_e x KL_layer(b)` (the measured / interpolated table), `share_e = (1-floor) x mass_e / sum(mass) + floor / E`, mass = `gate_sum` from `--route-mass-dir`
(`--mass-kind count|gate|gate2`, default gate; floor default 0.1). Uniform bits reproduce the layer table exactly (test), so per-layer plans are a special case and the
per-expert plan can never be predicted worse. Solver: hull greedy on KL per byte over all units (22 k expert units + the other classes) then `fill` (best single upgrade that
fits, lands exactly on the budget because experts are equal size). Budget = the bytes of the per-layer plan (`--no-equal-size`: `--budget-gb`).
**Assumptions (all unmeasured, the slice experiment below tests them):** (1) additivity over experts and layers (as in section 2); (2) route mass is the proxy of an expert's
share of the layer KL: output error of an expert enters the layer output weighted by its gate, so rarely-routed experts matter little; the true weight is closer to
`sum gate^2 x ||err||^2` (`gate2` is its Jensen lower bound), and the per-expert noise (weight norm, outliers) is taken equal for all experts of a layer; (3) the 4x-per-bit law of
the layer table holds per expert; (4) the `floor` hedges (2): that part of the KL is spread evenly. Risks: routing census from the calibration set may differ from the
eval distribution; a 2-bit expert that is cold on calibration but hot on some task is hurt (the floor and a `kmin` of 2 limit the damage); pinned-routing KL may
understate the router-flip effect of the extra noise on cold experts.
**Outputs.** `<o>.compare.md/.json` (both plans: total GB, expected KL, band, per-layer K histograms), `<o>.expert_bits.json` (`{"<layer>": {"<expert>": K}}` for experts off their
layer's mode K), `<o>.pe.strategy.json` (mode K per layer in `L<k>.exp`, other classes as the per-layer plan). `conv_generic.py --strategy <o>.pe.strategy.json --expert-bits <o>.expert_bits.json`:
precedence `--expert-bits` > `--strategy L<k>.exp` > `--k-expert`. Pack: one `experts.E.w{1,2,3}.trellis` per expert, size ~ K (`[kt, nt, 16K]` int16), so a layer with mixed K has the same total shard bytes as
any layer with the same sum of K (equal-bytes check = sum K equal); the shard layout is otherwise unchanged.
**Loaders.** Mac: `kyojin_mlx.qwen_moe.stack_experts` builds a ragged stack with a K byte per expert (ragged-u32-v1, offsets per expert), `Exl3MlxExperts` / `MoeGather` / `MoePrefill`
read `st.k[e]`; tests/test_moe_gpf, test_moe_group_compact, test_moe_grouped_half run "mixed K" stacks (needs Metal; not run here). The eval tool `eval_stream.py` dequantises per expert from the
trellis shape, so mixed K works there. Strix/CUDA core: `Exl3ExpertMat.mm(e, x)` takes K per expert, but only the CPU dequant oracle runs today (no ROCm/CUDA trellis kernel yet; exllamav3 binding in core/k1-exl3 is per tensor, so
mixed K is natural there but unverified).

### Validation experiment (2-layer slice, same bytes, GPU in minutes of eval)
`plan_bits.py ... --mass-dir M --slice auto` ranks all adjacent layer pairs by predicted gain (A per-layer plan vs B per-expert plan on the pair's experts, at the baseline bytes of the pair), picks the best pair
whose per-layer plan keeps the shipped bits (then variant A is the shipped pack: no rebuild), writes `B_<lo>_<hi>.strategy.json` / `.expert_bits.json` and the job list with exact commands
(`.slice_<lo>_<hi>.md/.json`). Builds: `conv_generic.py --fp-prefix --start lo --end hi+1` (blocks are independent). Evals: `eval_stream.py student ... --swap 'lo-hi:CKPT' --pin-route` with `SWAP_KEEP='\.experts\.[0-9]+\.'` (experts only, so the
measured number is directly the slice KL of the model above), 16-row TEST38. Optional control A0 = shipped bits rebuilt in the same slice run (rebuild noise). Decision: B beats A if the paired per-row KL difference
is negative with CI95 < 0; the prediction (KL_B/KL_A) is then compared with the measured ratio and `--mass-kind/--mass-floor` are refit before a full run.

Tests: `pytest tests/conv` (CPU toy, no model).

## Search kernel selection (G11)
`tools/conv/qt_kernel.py: patch()` picks the exllamav3 `opt` trellis kernel for K=3 on sm_86 (RTX 3090) without rebuilding the extension (env EXL3_QT_KERNEL per call).
Measured on the 3090: K3 33.6k -> 39.3k tiles/s (+16 %), quantised tile indices and MSE identical to base (16384 tiles, K2 + K3); K2 already opt (37.5k). Call `patch()` before the first quantize_tiles in any CUDA worker/converter.

### K=2/3 packed-key minimum (patch `tools/conv/patches/exllamav3_qt_k23.patch`)
The `opt` kernel's K<=3 branch did a branchy half-precision min per candidate; K=4/5 used an integer packed key `(half_bits<<16)|pred`. The patch drops the K<=3 branch so K=2..5 share the packed-key path (same register-cached values, same traceback packing, same tie-break: pred grows with the candidate index). It also lets sm_86 use the dense kernel for K=3 by default.
Measured on the RTX 3090 (16384 tiles, median of 3): K2 37.6k -> 43.3k tiles/s (+15 %), K3 39.4k -> 50.2k (+27 %); K1/K4/K5 unchanged (31k / 56.7k / 59.2k).
Tile indices and reconstructed tiles bit-identical to the old opt kernel for K=1..5 (6 runs each: 4 seeds, scaled and heavy-tailed tiles, codebooks 0/1/2); real ERNIE weight tiles not tested.
Tried and dropped (all measured): 512 threads (K2 42.8k, K3 46.7k), 512 threads with 2 resident blocks (K2 26k, K3 37.8k), 1024 threads with a 2-block launch bound (no change).
Apply to an exllamav3 checkout: `git am tools/conv/patches/exllamav3_qt_k23.patch`. Build only the quantize units as a small extension named `qtfinal` (quant/quantize.cu, exl3_devctx.cu, comp_units/quantize_tiles_inst_k*.cu, binding of quantize_tiles + quantize_tiles_scratch; C++20, sm_86), then `KYO_QT_EXT_DIR=<build dir> ` before `qt_kernel.patch()`.


## 5. Model-agnostic input (any MoE or dense HF config)
The planner core never knew a model name; only its inputs were ERNIE-shaped (a hand-made units list, `L<k>.exp` ids from a census). `model_catalog.py` builds the inputs
from `config.json` alone, `plan_from_config.py` runs the whole plan from it.

**Input schema** (`kyojin.plan_bits.catalog/1`, json; a superset of the `sens_sweep.py units` file, so jobs/collect/plan_bits take it unchanged):
- `units`: `L<k>.<cls>` -> `{layer, cls, params, ntensors, per_bit, const}`; bytes(b) = `const + per_bit*b`. `cls`: `exp` (routed experts of a MoE layer, also `n_experts`, `expert_params`),
  `shared` (shared experts), `attn`, `dense` (MLP of a non-MoE layer). A dense model has only `attn` + `dense`.
- `model`: layer count, hidden, expert count, `moe_layers`, `dense_layers`, shared, tie.
- `fixed_bytes/fixed_gb`: embeddings, head, norms, routers (fp16) plus the classes held at a fixed width (`--attn-bits`, `--shared-bits`).
- `choice_classes` (`{"exp": [2,3,4], "dense": [2,3,4]}`) and `baseline_bits` (the current pack, uniform per class unless given).
- group measurements (sens): `{id, units, bits, kl, top1}` as before; per-expert mass: the route census `L<k>.json {layer, count[E], gate_sum[E]}`.

**Adapter** (`model_catalog.py catalog CONFIG -o units.json`) reads only config keys, with aliases: layers (`num_hidden_layers`), `hidden_size`, heads / kv heads / `head_dim`,
`intermediate_size`, `moe_intermediate_size` (falls back to `intermediate_size`, Mixtral), experts (`num_experts | num_local_experts | n_routed_experts | moe_num_experts`),
shared experts (`n_shared_experts | moe_num_shared_experts`, `shared_expert_intermediate_size`), vocab, tie. MoE layer rule from the keys present: start (`first_k_dense_replace |
moe_layer_start_index`), end (`moe_layer_end_index`), step (`decoder_sparse_step | moe_layer_interval`), `mlp_only_layers`. `text_config` is merged. Experts are SwiGLU (3 linears).
Not covered (stops with a message, use the safetensors headers via `sens_sweep.py units`): MLA attention (`kv_lora_rank`), fused/packed expert storage with a non-config size.
`model_catalog.py check CONFIG MODEL_DIR` compares the adapter to the real headers (tests do it on tiny random checkpoints, 8 layers x 16 experts, Qwen3-MoE and Mixtral tensor names, and a dense stack).
`model_catalog.py synth` makes synthetic group measurements (every other layer pair at 2/3 bits, rest interpolated by `sens_model`) and a Zipf route census for CPU proofs; real runs pass the real `sens.json` and census instead (`plan_from_config.py CONFIG --sens sens.json --mass-dir DIR`).

**Plan from a config**: `plan_from_config.py CONFIG -o OUT [--budget-gb G]` (default budget = size of the baseline pack). MoE: per-layer plan, then per-expert plan at the per-layer plan's bytes.
Dense: per-layer plan only. The planner now also starts the local search from the shipped bits (when they fit), so a plan is never worse than the baseline at the same budget.

**Proof (synthetic sens, CPU, additive KL sum, equal bytes; baseline = uniform 3 bit)** — configs in `tests/conv/configs`, 8 layers, 16 experts:

| config (layout from keys) | GB (budget) | baseline | per-layer | per-expert |
|---|---|---|---|---|
| Qwen3-MoE-like (1 dense layer via `mlp_only_layers`, 7 MoE) | 1.502 | 0.0729 | 0.0693 | 0.0511 |
| Mixtral-like (8 MoE, `num_local_experts`) | 1.375 | 0.0684 | 0.0607 | 0.0446 |
| ERNIE-like (dense L0, 2 shared experts, tied embeddings) | 0.791 | 0.0729 | 0.0693 | 0.0515 |
| dense Qwen3-like (dense path) | 0.787 | 0.0957 | 0.0850 | n/a |

Synthetic numbers prove mechanics and budget handling, not real KL gains; the real gain needs a measured sweep + census on the target model (PORT items: real sweeps for the second family need its pack + eval on the Mac GPU).
Tests: `tests/conv/test_plan_general.py` (layout rules, hand-computed unit sizes, adapter vs real tiny headers, budget respected at 4 budgets, equal-size per-expert, hot experts get more bits, CLI).
