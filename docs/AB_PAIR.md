# A/B pair job (`tools/ab_pair_job.py`)

One runner driver that turns a single-arm speed job into an interleaved A/B pair, using
`tools/ab_harness.py`: ABBA/BAAB order, a fresh cell process per arm-run (the cell starts
its own server/model), optional pre-warm, GPU temperature gate, mean +- spread, ship/kill verdict.

## Cells
`--cell decode|prefill|serve_bench|mu` wrap the existing single-arm drivers and read their
output lines (`MEASURE_RULE ...`, `RESULT ...`, `MU ...`). `--cell cmd` is model-agnostic:
`--cell-args` is the whole command, `--regex` reads the number (group 1), plus
`--higher-is-better` (default: lower is better) and `--unit`. `decode`/`prefill` live in
model-specific trees; `serve_bench` needs a `serve.py`; `mu` needs `--cell-script`.

## Usage
```
python tools/ab_pair_job.py --cell decode --tree-a TREE_A --tree-b TREE_B \
    --cell-args '--gguf M.gguf --depths 1024' --reps 12 --port 8417 --out DIR
python tools/ab_pair_job.py --cell serve_bench --env-a '' --env-b 'FLAG=0' --cell-args '...'   # same tree
python tools/ab_pair_job.py --cell cmd --regex 'LAT=([0-9.]+)' --cell-args 'python bench.py' ...
```
`--null` runs A vs A to measure the cell's noise. `--reps` < 12 is labelled SCAN
("SCAN, not a ship/kill decision"). `--warm N` adds N untimed full cell runs per arm-run;
`--temp-target`, `--temp-cmd`, `--sysfs-glob` configure the gate. Protected ports
(8200, 8172, 8175, 8176, 8391, 8392) are refused. Each cell runs in its own process
group; stop kills only that group.

## Output
`DIR/ab_pair.json` (harness JSON + meta), `DIR/ab_pair.txt`, and on stdout: one
`MEASURE_RULE <key> arm X try 1: reps [...] spread S %` line per arm, a `VERDICT` line and
`GAINS_LOG before -> after (unit, ctx) +x.x % +- y.y % (n=k, noise z.z %) VERDICT`.

## From a single-arm job file to a pair job
Only `DRV` and `DARGS` change: `DRV=tools/ab_pair_job.py`, and
`DARGS="--cell decode --tree-a ... --tree-b ... --cell-args '<old DARGS>' --reps 12"`.
NAME, TREE, TMAX (raise it ~ 2 x reps x one run), MEMMAX and PORT stay.

Self-test: `python tools/ab_pair_job.py --self-test`; tests: `pytest tests/tools/test_ab_pair_job.py`.
