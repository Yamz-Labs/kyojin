# conv_generic --reuse-experts-from (any MoE the converter supports)

`--reuse-experts-from OLD_PACK` copies a routed-expert unit byte for byte from an earlier pack when its target K equals the K stored there; the others are quantised as from scratch (so the result equals a full run).

Nothing is tied to a model family:
- **Unit** = what the converter's own descriptors give: `meta["egroups"]` (which leaves form a unit: ERNIE up+gate / down, Qwen-MoE gate+up / down, Mixtral w1+w3 / w2, ...), `adapter.expert_pack_name(layer, leaf, expert)` for the tensor names, `UNIT_TENSORS` (`trellis`, `suh`, `svh`; `.mul1` is re-added by `finish_tensors`) for what a matrix writes. Expert count and shared experts need no config: only routed units are reused (shared experts are dense units and are re-quantised).
- **K per unit** = header of `<name>.trellis` (`last dim / 16`) in the old pack, compared with the converter's target K (`--expert-bits` table, strategy, `split_bits(--k-expert)`), and the row in the old `conv_report.json`. A missing tensor or row means re-quantise.
- **Modes**: `--expert-mode routed` (one unit per expert and group) and `all` (batched LDLQ, `--expert-batch`): in batched mode the seeds depend on the batch, so a batch is reused only when every expert of it keeps its K.
- Needs `--fp-prefix`, no `--cache`, no split workers.

`tools/conv/reuse_report.py PLAN OLD_PACK` is a dry run (headers only). It finds experts with `layers.L.<...>.experts.E.<leaf>` (ERNIE, Qwen-MoE, Mixtral, any prefix); other naming: `--expert-pattern '^(key)\.trellis$'` with groups (key without suffix, layer, expert). It counts an expert as reused only if all its matrices keep K (a per-key strategy that splits an expert's units is counted conservatively).

Tests: `tests/test_conv_reuse.py` (ERNIE), `tests/test_conv_reuse_general.py` (Qwen3.5-MoE end to end, routed and batched, byte identity; ReusePack and the report on ERNIE / Qwen / Mixtral naming).
