# op_profile JSON, schema v1

One file = one measurement: one machine, one model, one goal, one context. `tools/optable_gen.py` merges several files
(same machine + model) into the per-model OP TABLE. Every backend (hip, cuda, metal) emits the same shape.

```
{ "schema": 1, "machine": "...", "backend": "hip|cuda|metal", "model": "...", "pack": "...", "date": "YYYY-MM-DD",
  "tool": "op_profile@<rev>", "ctx": 2048,
  "goal": "decode_t1 | decode_rows | prefill | ...", "rows_per_pass": 1,
  "wall_ms": 0.0, "device_ms": 0.0, "bandwidth_gbs": 0.0, "flops_peak_tflops": 0.0,
  "kernels": [ {"name": "...", "count": 0, "total_ms": 0.0} ],
  "ops": [ {"class": "...", "node": "...", "ms": 0.0, "count": 0, "bytes": 0, "flops": 0, "exact_rows": true} ],
  "host_sync_count": 0, "gpu_idle_ms": 0.0 }
```

Required: `schema` (=1), `machine`, `model`, `goal`, `wall_ms`. Everything else is optional; a missing value becomes `?`
in the table (never 0).

- **Units / scope**: all numbers are per pass (one forward step), summed over layers. `wall_ms` = median end-to-end
  time of a pass. `device_ms` = summed device kernel time. `bandwidth_gbs` = measured read bandwidth (GB/s);
  `flops_peak_tflops` = sustained peak (TFLOPS).
- **goal / rows_per_pass**: `decode_t1` (1 token), `decode_rows` (R rows per pass, spec or users; R in `rows_per_pass`,
  the table prints ms/row), `prefill` (`rows_per_pass` = chunk tokens; the table normalises to a 2K chunk).
- **ops[].class** is one of: `dense_linear`, `moe_router`, `moe_experts`, `attention`, `norm`, `rope`, `mhc`,
  `lm_head`, `glue`, `launch_gaps`, `host_syncs`. Other values count as unclassified. Several entries per class are summed.
  `bytes` = bytes read per pass (decode floor = bytes / bandwidth), `flops` (prefill floor = flops / peak),
  `exact_rows` = rows give the same result as T=1 (`null` = unknown). `node` is informational. Optional `extra_bytes`
  (extra resident memory of the op) feeds the "extra memory" column.
- **kernels**: raw kernel list (torch profiler shape). Used for the table only when `ops` is absent: names are classified
  by the ordered regex rules in `tools/optable_rules.json`; unmatched ones are reported as `unclassified`
  (`optable_gen.py FILE --check-rules` lists them).
- **launch_gaps / host_syncs**: `gpu_idle_ms` and `host_sync_count` fill those rows when `ops` has no entry for them.
- **Table columns**: decode T=1 @2K = `decode_t1` file nearest ctx 2048; @max ctx = `decode_t1` file with the largest ctx;
  R=4 / R=8 = `decode_rows` files with that `rows_per_pass`. If several files fit a column, the newest `date` wins.
- **Floor / lost**: floor = bytes / bandwidth (decode) or flops / peak (prefill); lost = ms - floor.
