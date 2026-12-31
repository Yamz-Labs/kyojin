# A/B harness (`tools/ab_harness.py`)

Measurement hygiene for kill/ship decisions: the 2 % rule only works if
measurement noise is below 1 %. Stdlib only; importable and a CLI.

## What it does per experiment
1. **Order**: counterbalanced blocks (2 arms: `ABBA`, `BAAB`, `ABBA`...; N arms: rotated
   Latin-square blocks followed by their reverse). Never `AAAA BBBB`.
2. **Per arm-run**: fresh `start` command, optional ready check (callable or URL poll),
   N untimed warm-up runs, one timed run, `stop` always (in `finally`).
3. **Temperature gate** before each timed run: wait until temp <= `--temp-target` and the
   last-60 s spread <= `--band` (default 2 C). On `--temp-timeout` it runs anyway and the
   sample is flagged `hot`. Probe: `nvidia-smi` by default, `--temp-cmd CMD`, or
   `--sysfs-glob` (hwmon millidegrees, e.g. iGPU). No sensor: gate passes, temp is null.
4. **Stats**: per arm mean, sample std, min/max, relative spread, 95 % CI (t table);
   paired delta of B vs A per block with 95 % CI.
5. **Verdict** (`--threshold-pct`, default 2; `--lower-is-better` for latency):
   - CI half-width of the delta >= 1 % -> `INCONCLUSIVE` (+ estimated extra reps, ~ reps*(noise/1)^2)
   - else |delta| >= threshold and CI excludes 0 -> `SHIP-WIN` (or `KILL-LOSS`)
   - else `KILLED-NO-GAIN`

## CLI
```
python tools/ab_harness.py run --a CMD --b CMD [--start-a CMD --start-b CMD --stop CMD] \
    --regex 'tok/s: ([\d.]+)' --reps 4 --warm 2 --temp-target 70 --unit tok/s --out r.json
python tools/ab_harness.py null --a CMD ...   # A/A: both arms = A, gives the noise floor
python tools/ab_harness.py report r.json
```
`--a/--b` print a number (last line, or the regex match; group 1 if present).
`null` verdicts: `NULL-OK` (noise < 1 %, delta CI contains 0) or `NULL-NOISY`.

## Output
One JSON per experiment: every sample (arm, order, block, value, temp before/after, hot,
timestamps), stats, delta, verdict, and a paste-ready line:
`before -> after (unit) +x.x % +- y.y % (n=k, noise z.z %) VERDICT`.

Note: the paired CI uses blocks as the unit, so `--reps 4` gives only 2 blocks
(t = 12.7); expect `INCONCLUSIVE` unless the effect is large and the rig is quiet.
Use `--reps 12` or more for real decisions.

## Tests
`pytest tests/tools/test_ab_harness.py` (CPU only, fake probes/servers/commands).
