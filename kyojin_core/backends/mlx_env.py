# SPDX-License-Identifier: MIT
"""Environment variables read only by the MLX serving engine (server/mlx_engine.py). On a torch backend they change nothing:
server/env_scope names the set ones in one load line instead of a silent no-op (e.g. KYOJIN_MLX_CACHE_GB on ROCm). tests/server/test_env_scope.py keeps ONLY equal to the KYOJIN_* names
mlx_engine.py reads that no other kyojin_core module reads. Registered in backends/registry.ENGINE_ENV."""

ENGINE = "MLX"
ONLY = {
    "KYOJIN_MLX_CACHE_GB": "MLX buffer cache limit",
    "KYOJIN_MLX_CED_CHUNK": "MLX CED prompt piece size",
    "KYOJIN_WIDE_BATCH": "0 = keep the K lanes of a wide-stream model serial (default 1: batched, 2.1x at 8 users; rows can differ from solo on near ties)",
}

# read once at load by the MLX serving engine (server/admin_flags refuses a live change of them: needs a restart)
LOAD_TIME = {
    "KYOJIN_MAC_SPEC": "the MLX engine picks its drafter at load",
}

PACKAGE = "mlx"           # the framework package whose version keys the disk tier namespace (engine/kv_disk.namespace)

# disk tier defaults of the MLX serving engine (engine/kv_disk.disk_defaults; V1 Mac parity: on by default under default_root(),
# 100 GiB cap, a snapshot from the first token). A long chat's checkpoint is GiBs: the floor keeps the volume from filling up (KYOJIN_KV_DISK_FLOOR_GIB)
KV_DISK = dict(on_by_default=True, gib=100.0, floor_gib=10.0, min_tokens=1)
