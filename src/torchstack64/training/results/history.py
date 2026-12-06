from __future__ import annotations

import csv
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from torchstack64.training.results.predictions import Predictions


@dataclass(slots=True, frozen=True)
class OptimizationStepRecord:
    optimization_step: int
    epoch: int
    batch_index: int
    loss: torch.Tensor
    lr: float
    grad_norm: torch.Tensor | None = None
    skipped: bool = False  # the fp16 scaler found inf/NaN gradients and skipped the update
    logs: Mapping[str, torch.Tensor | float] = field(default_factory=dict)


@dataclass(slots=True)
class BestCheckpoint:
    epoch: int
    score: float
    state: dict[str, Any]
    predictions: Predictions | None = None


@dataclass(slots=True, frozen=True)
class EpochResult:
    epoch: int
    metrics: dict[str, float]
    improved: bool
    patience: int
    best: BestCheckpoint | None
    seconds: float


@dataclass(slots=True)
class TrainingHistory:
    entries: list[dict[str, float]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[dict[str, float]]:
        return iter(self.entries)

    @property
    def columns(self) -> list[str]:
        names: dict[str, None] = {}
        for entry in self.entries:
            names.update(dict.fromkeys(entry))
        return list(names)

    def column(self, name: str) -> list[float]:
        """The values of one column, epoch by epoch (NaN where an epoch did not record it)."""
        if self.entries and not any(name in entry for entry in self.entries):
            raise KeyError(f"no column {name!r} in the history; columns: {self.columns}")
        return [float(entry.get(name, math.nan)) for entry in self.entries]

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.columns)
            writer.writeheader()
            writer.writerows(self.entries)
        return path
