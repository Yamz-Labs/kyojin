# SPDX-License-Identifier: MIT
"""Model catalog and memory-fit selection for `kyojin launch`."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

from .hardware import Hardware


class UxError(RuntimeError):
    """A user-facing UX error (configuration, no fitting model, missing tool)."""


@dataclass(frozen=True)
class Source:
    """One Hugging Face repository at a fixed commit; `files` limits it, `dir` is a folder inside the model directory."""
    repo: str
    revision: str | None = None
    files: tuple[str, ...] = ()
    dir: str = ""


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    repo: str
    quant: str
    backends: tuple[str, ...]
    min_ram_gb: float
    min_vram_gb: float
    rank: int
    notes: str = ""
    revision: str | None = None
    size_gb: float = 0.0          # whole download, in 1e9 bytes
    min_host_gb: float = 0.0      # RAM next to a discrete GPU (0 = as much as min_vram_gb)
    files: tuple[str, ...] = ()   # only these files of `repo` (one quantization of a GGUF repository)
    extra: tuple[Source, ...] = ()
    drafter: str = ""             # folder or .gguf file (inside the model directory) of the external drafter
    drafter_gb: float = 0.0       # its part of size_gb
    drafter_min_vram_gb: float = 0.0  # set: the drafter is fetched and used only on a discrete card with this much memory

    @property
    def sources(self) -> tuple[Source, ...]:
        return (Source(self.repo, self.revision, self.files), *self.extra)

    def on(self, hw: Hardware) -> "ModelSpec":
        """this entry as `hw` gets it: without its drafter where that does not fit beside the model"""
        if not self.drafter_min_vram_gb or (not hw.unified and hw.vram_gb >= self.drafter_min_vram_gb):
            return self
        folder = self.drafter.split("/")[0]
        return replace(self, drafter="", extra=tuple(s for s in self.extra if s.dir != folder), size_gb=round(self.size_gb - self.drafter_gb, 1))

    @classmethod
    def from_dict(cls, data: dict) -> "ModelSpec":
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            repo=str(data["repo"]),
            quant=str(data.get("quant", "")),
            backends=tuple(str(b) for b in data.get("backends", ())),
            min_ram_gb=float(data.get("min_ram_gb", 0)),
            min_vram_gb=float(data.get("min_vram_gb", 0)),
            rank=int(data.get("rank", 0)),
            notes=str(data.get("notes", "")),
            revision=data.get("revision"),
            size_gb=float(data.get("size_gb", 0)),
            min_host_gb=float(data.get("min_host_gb", 0)),
            files=tuple(data.get("files", ())),
            extra=tuple(Source(str(x["repo"]), x.get("revision"), tuple(x.get("files", ())), str(x.get("dir", ""))) for x in data.get("extra", ())),
            drafter=str(data.get("drafter", "")),
            drafter_gb=float(data.get("drafter_gb", 0)),
            drafter_min_vram_gb=float(data.get("drafter_min_vram_gb", 0)),
        )


def catalog_path() -> Path:
    return Path(__file__).with_name("models.json")


def load_catalog(path: str | os.PathLike | None = None) -> list[ModelSpec]:
    target = Path(path) if path else catalog_path()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UxError(f"cannot read model catalog {target}: {exc}") from exc
    return [ModelSpec.from_dict(item) for item in raw]


_NEEDS = {"mlx": "a Mac with {ram:g} GB of memory", "cuda": "an NVIDIA or AMD GPU with {vram:g} GB of memory"}


def misfit(hw: Hardware, model: ModelSpec) -> str:
    """Why this catalog entry does not fit `hw`, as "needs ...; this machine has ..."; empty when it fits."""
    host = model.min_host_gb or model.min_vram_gb
    has = f"{hw.accelerator}, {hw.ram_gb:.1f} GB of memory"
    if hw.backend not in model.backends:
        need = " or ".join(_NEEDS.get(b, b).format(ram=model.min_ram_gb, vram=model.min_vram_gb) for b in model.backends)
    elif hw.unified or hw.vram_gb <= 0:
        if hw.ram_gb >= model.min_ram_gb:
            return ""
        need = f"{model.min_ram_gb:g} GB of memory"
    else:
        if hw.vram_gb >= model.min_vram_gb and hw.ram_gb >= host:
            return ""
        need = f"{model.min_vram_gb:g} GB on the graphics card and {host:g} GB of RAM"
    if hw.vram_gb > 0 and not hw.unified:
        has = f"{hw.accelerator}, {hw.vram_gb:.1f} GB on the card and {hw.ram_gb:.1f} GB of RAM"
    return f"needs {need}; this machine has {has}"


def _eligible(hw: Hardware, model: ModelSpec) -> bool:
    return not misfit(hw, model)


def select_model(hw: Hardware, models: list[ModelSpec] | None = None) -> ModelSpec:
    """Pick the highest-ranked catalog model that fits the detected memory."""
    candidates = [m for m in (models if models is not None else load_catalog()) if _eligible(hw, m)]
    if not candidates:
        if hw.backend == "cpu":
            raise UxError(
                "no supported GPU found: check that `nvidia-smi` (NVIDIA) or the amdgpu driver (AMD) works. "
                "Pass --model PATH --device cpu to run on CPU."
            )
        smallest = sorted(models if models is not None else load_catalog(), key=lambda m: m.min_ram_gb)
        hint = f"; smallest catalog entry: {smallest[0].name}" if smallest else ""
        raise UxError(
            f"no catalog model fits {hw.accelerator} with {hw.memory_gb:.1f} GB usable memory"
            f" ({hw.ram_gb:.1f} GB RAM, {hw.vram_gb:.1f} GB VRAM){hint}. Pass --model PATH to use a local pack."
        )
    return max(candidates, key=lambda m: (m.rank, m.name))


def find_model(model_id: str, models: list[ModelSpec] | None = None) -> ModelSpec:
    wanted = model_id.strip().lower()
    for model in models if models is not None else load_catalog():
        if model.id.lower() == wanted or model.name.lower() == wanted:
            return model
    raise UxError(f"unknown catalog model id {model_id!r}; run `kyojin launch --list-models`")
