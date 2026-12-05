"""A task with scripted results, to test callbacks and the trainer's control flow without data."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from typing import Any

import torch
from torch import nn

from torchstack64.training.trainer import Optimization, Step, StepContext


@dataclass
class ScriptedTask:
    """Each optimization step adds `lr` to every parameter (plain SGD on `-sum(parameters)`), and each
    validation returns the next of `val_losses`, with `preds` and `targets` for a metric.

    So after epoch `e` with one batch per epoch and the default `lr=1.0`, a parameter that started at 0 is
    worth `e`: which weights the model ends with tells which epoch was restored.
    """

    val_losses: Sequence[float]
    _: KW_ONLY
    preds: Sequence[Any] = (0, 1)
    targets: Sequence[Any] = (0, 1)
    lr: float = 1.0

    def __post_init__(self) -> None:
        self.val_losses = list(self.val_losses)
        self.preds = list(self.preds)
        self.targets = list(self.targets)
        self.validations = 0  # how many validation batches it saw; not a setting

    def configure_optimization(self, model: nn.Module, plan: Any) -> Optimization:
        return Optimization(torch.optim.SGD(model.parameters(), lr=self.lr))

    def training_step(self, model: nn.Module, batch: Any, ctx: StepContext) -> torch.Tensor:
        return -sum(parameter.sum() for parameter in model.parameters())  # type: ignore[return-value]

    def validation_step(self, model: nn.Module, batch: Any, ctx: StepContext) -> Step:
        index = min(max(ctx.epoch - 1, 0), len(self.val_losses) - 1)
        self.validations += 1
        return Step(
            loss=torch.tensor(float(self.val_losses[index])),
            preds=torch.tensor(self.preds),
            targets=torch.tensor(self.targets),
        )
