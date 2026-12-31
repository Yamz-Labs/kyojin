"""DFlash2 pack config (the numpy reference forward is tests/spec/dflash2_ref)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from ..dflash2_pack import DFlash2Pack, DFlash2PackError


@dataclass
class DFlash2Config:
    hidden: int
    heads: int
    kv_heads: int
    inter: int
    layers: int
    block: int
    conv_kernel: int
    conv_group: int
    rank: int
    top_k: int
    window: int
    mask_token: int
    rope_theta: float
    eps: float
    head_dim: int
    vocab: int
    taps: Tuple[int, ...]
    causal: bool = True
    softcap: float = 0.0

    @property
    def target_layers(self) -> Tuple[int, ...]:
        return tuple(t + 1 for t in self.taps)

    @property
    def max_draft(self) -> int:
        return self.block - 1

    @classmethod
    def from_pack(cls, pack: DFlash2Pack) -> "DFlash2Config":
        def get(key: str) -> str:
            if key not in pack.config:
                raise DFlash2PackError(f"missing DFlash2 pack config {key}")
            return pack.config[key]

        def integer(key: str) -> int:
            try:
                return int(get(key))
            except ValueError as exc:
                raise DFlash2PackError(f"bad DFlash2 pack config {key}") from exc

        def real(key: str) -> float:
            try:
                return float(get(key))
            except ValueError as exc:
                raise DFlash2PackError(f"bad DFlash2 pack config {key}") from exc

        try:
            taps = tuple(int(x.strip()) for x in get("taps").split(",") if x.strip() != "")
        except ValueError as exc:
            raise DFlash2PackError("bad DFlash2 pack config taps") from exc
        if not taps or any(t < 0 for t in taps) or any(b <= a for a, b in zip(taps, taps[1:])):
            raise DFlash2PackError("unsupported DFlash2 target layers")
        cfg = cls(
            hidden=integer("hidden"), heads=integer("heads"), kv_heads=integer("kv_heads"),
            inter=integer("inter"), layers=integer("layers"), block=integer("block"),
            conv_kernel=integer("conv_kernel"), conv_group=integer("conv_group"),
            rank=integer("rank"), top_k=integer("top_k"), window=integer("window"),
            mask_token=integer("mask_token"), rope_theta=real("rope_theta"),
            eps=real("eps"), head_dim=integer("head_dim"), vocab=integer("vocab"),
            taps=taps, causal=True, softcap=0.0,
        )
        if cfg.head_dim < 2 or cfg.head_dim % 2:
            raise DFlash2PackError("unsupported DFlash2 head dimension")
        if cfg.layers < 1 or cfg.block < 2 or cfg.conv_kernel < 1 or cfg.conv_group < 1:
            raise DFlash2PackError("unsupported DFlash2 hyperparameters")
        if cfg.hidden < 1 or cfg.heads < 1 or cfg.kv_heads < 1 or cfg.heads % cfg.kv_heads:
            raise DFlash2PackError("unsupported DFlash2 hyperparameters")
        if cfg.hidden % cfg.conv_group:
            raise DFlash2PackError("unsupported DFlash2 conv_group")
        if cfg.inter < 1 or cfg.rank < 1 or cfg.window < 1:
            raise DFlash2PackError("unsupported DFlash2 hyperparameters")
        if cfg.vocab < 1 or not (0 <= cfg.mask_token < cfg.vocab):
            raise DFlash2PackError("DFlash2 mask token outside the vocabulary")
        if not (0 < cfg.top_k <= cfg.vocab):
            raise DFlash2PackError("unsupported DFlash2 selector top_k")
        if cfg.rope_theta <= 0 or cfg.eps <= 0:
            raise DFlash2PackError("unsupported DFlash2 numeric config")
        return cfg
