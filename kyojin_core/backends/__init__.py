"""Per-block kernel libraries. One module per device family; every function is one catalog block (docs/catalog), never one model.
`reference` = eager torch semantics of each block (any device, the parity oracle); `rocm` = gfx1151 kernels (wrap the served Strix kernels).
The Backend interface itself comes from spec v2 (the owning lane); these are the block functions it will dispatch to."""

from kyojin_core.weights.fastload import ensure_triton_cache

ensure_triton_cache()    # before any Triton kernel module compiles: one persistent per-user cache dir (explicit TRITON_CACHE_DIR wins)
