"""What the trainer and a task trade: two values the trainer tells a task (`FitPlan`, `StepContext`) and
two a task hands back (`Optimization`, `Step`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch


@dataclass(frozen=True, slots=True)
class FitPlan:
    """What the loop knows before the first batch: everything a learning-rate schedule needs."""

    epochs: int
    batches_per_epoch: int | None  # None when the loader has no len()
    accumulate: int = 1

    @property
    def optimization_steps_per_epoch(self) -> int | None:
        """Optimization steps per epoch: batches over `accumulate`, rounded up."""
        if self.batches_per_epoch is None:
            return None
        return math.ceil(self.batches_per_epoch / self.accumulate)

    @property
    def total_optimization_steps(self) -> int | None:
        steps = self.optimization_steps_per_epoch
        return None if steps is None else steps * self.epochs


@dataclass(frozen=True, slots=True)
class StepContext:
    """Where a batch is processed: the epoch, the optimization steps taken so far, the batch
    within the epoch, whether it is training, the device, and the plan.

    With gradient accumulation several batches share the same `optimization_step`; `batch_index` tells
    them apart.
    """

    epoch: int
    optimization_step: int
    batch_index: int
    training: bool
    device: torch.device
    plan: FitPlan | None = None


@dataclass(frozen=True, slots=True)
class Optimization:
    """The optimizer, an optional scheduler, and whether the scheduler steps per optimization step
    (`"step"`) or per epoch."""

    optimizer: torch.optim.Optimizer
    scheduler: Any = None  # an LRScheduler, or ReduceLROnPlateau (stepped with the monitored value)
    interval: Literal["step", "epoch"] = "step"

    def __post_init__(self) -> None:
        if self.interval not in ("step", "epoch"):
            raise ValueError(f"interval must be 'step' or 'epoch'; got {self.interval!r}")


@dataclass(slots=True)
class Step:
    """What a task hands back for one batch (not for an optimization step). While training only `loss` is
    needed; while validating, `preds` and `targets` feed the monitor, and `ids` keep each prediction tied
    to its example.

    `preds` may be one tensor or a dict of named outputs. `logs` are extra values (each part of a
    composite loss, say) that the trainer averages per epoch and writes in the history.
    """

    loss: torch.Tensor | None = None
    preds: torch.Tensor | Mapping[str, torch.Tensor] | None = None
    targets: torch.Tensor | None = None
    ids: torch.Tensor | Sequence[Any] | None = None
    logs: Mapping[str, torch.Tensor | float] = field(default_factory=dict)
