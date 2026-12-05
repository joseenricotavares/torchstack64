"""The two shapes a task can have: `Task`, whose steps the trainer drives one batch at a time, and
`EpochTask`, which runs the whole training epoch itself.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch
from torch import nn

if TYPE_CHECKING:
    from torchstack64.training.trainer import FitPlan, Optimization, Step, StepContext, Trainer


@runtime_checkable
class Task[BatchT](Protocol):
    """The three things that differ between models. Any object with these methods is a task.

    Write it as a dataclass whose fields are its hyperparameters (an `OptimConfig` for the optimizer,
    the weights of a loss, the rates), with no numeric constant in its methods: the trainer records those
    fields in `FitResult.params`, a tracker logs them, and `dataclasses.replace` makes an arm of an
    experiment. A task that is not a dataclass still runs, with a warning that its settings go unrecorded.
    """

    def configure_optimization(self, model: nn.Module, plan: FitPlan) -> Optimization | torch.optim.Optimizer:
        """Builds the optimizer (and scheduler) for `model`. Called at the start of every fit."""
        ...

    def training_step(self, model: nn.Module, batch: BatchT, ctx: StepContext) -> Step | torch.Tensor:
        """The loss of one batch (the trainer does the backward pass and the optimization step)."""
        ...

    def validation_step(self, model: nn.Module, batch: BatchT, ctx: StepContext) -> Step:
        """The loss and predictions of one validation batch (gradients are off)."""
        ...


@runtime_checkable
class EpochTask[BatchT](Protocol):
    """A task that runs the whole training epoch itself, as a hand-written loop would.

    The trainer still validates, keeps the best epoch, stops early and calls the callbacks. Inside
    `train_epoch`, `trainer.runtime` has `autocast()`, `backward()` and `to_device()`, and
    `trainer.optimization_step(loss)` clips, steps, schedules and calls
    `on_optimization_step_end`.
    """

    def configure_optimization(
        self, model: nn.Module, plan: FitPlan
    ) -> Optimization | torch.optim.Optimizer: ...

    def train_epoch(self, trainer: Trainer[BatchT], loader: Iterable[BatchT]) -> float:
        """Runs one training epoch and returns its mean training loss."""
        ...

    def validation_step(self, model: nn.Module, batch: BatchT, ctx: StepContext) -> Step: ...
