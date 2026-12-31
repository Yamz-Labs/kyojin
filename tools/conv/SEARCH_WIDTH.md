# Trellis search width (beam) - measurements

`tools/conv/vendor/conv_viterbi.py` (vendored copy of kyojin_mlx.conv_viterbi; a repo-root kyojin_mlx/ dir would shadow the real package) `CFG["width"]` (default 1.0 = the dense kernels, outputs byte-identical to before; checked K=2,3,4).
`width < 1` runs `_source_beam`: per step only the cheapest `width * 2^(16-K)` edges are expanded (fp16-bit histogram threshold,
compacted live list, atomic-min scatter of the 2^K successors). Same codebook, same tail-biting two-pass structure.

Measured on an Apple GPU (Metal), 1024 N(0,1) tiles (= a Hadamard-rotated expert tile), identity Hessian (proxy = MSE), `tools/conv/bench_search_width.py`:

| K | width | tiles/s | speedup vs dense | error ratio (MSE vs full) |
|---|-------|---------|------------------|---------------------------|
| 2 | 1 (dense) | 31500 | 1.00x | 1.0000 |
| 2 | 1/2 | 1930 | 0.06x | 1.0002 |
| 2 | 1/4 | 2800 | 0.09x | 1.0018 |
| 2 | 1/8 | 4130 | 0.13x | 1.0060 |
| 3 | 1 (dense) | 44800 | 1.00x | 1.0000 |
| 3 | 1/2 | 2470 | 0.06x | 1.0006 |
| 3 | 1/4 | 3900 | 0.09x | 1.0039 |
| 3 | 1/8 | 5000 | 0.11x | 1.0160 |

(1/16: ratio 1.02 at K=2, 1.06 at K=3.)

* Quality: 8x fewer transitions costs +0.6 % (2 bit) / +1.6 % (3 bit) error: well under 5 %. 1/8 is the best setting; 1/16 passes 5 % only at 2 bit.
* Speed: **no wall-clock win on Metal**. The dense impl-2 kernel keeps all 2^K codebook values in registers and does no memory traffic;
  the beam needs a histogram, compaction and device atomics per step and only breaks even far below 1/16. The width is a work/quality knob
  that a kernel without that register-resident structure (or a sparse GPU kernel written for it) can cash in; here it is opt-in and slower.
* Not measured: CUDA/ROCm (no such GPU reachable), a real Hessian / real ERNIE expert (Gaussian tiles of the same tile shape were used).

Wiring in `tools/conv_generic.py`: `--search-width` (global, default 1.0), `--search-width-cold` + `--cold-experts cold.json` (per-expert,
local quantisation path; not forwarded to split workers). `tools/conv/cold_experts.py <route-mass-dir> cold.json --frac 0.10` writes the cold list
(experts whose routed count adds up to <= frac of a layer's mass). `plan_bits.py` is not on this branch, so it does not emit the list yet.
