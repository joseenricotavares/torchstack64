"""The callback hooks. Override only the ones you need; the trainer is handed whole, to read anything.

A callback changes the fit only through the trainer's own methods (`request_stop`), never by raising.
Callbacks run in the order of the list. If one fails in `on_train_end`, the others still run, and its
error is raised after them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torchstack64.training.results import EpochResult, Evaluation, FitResult, OptimizationStepRecord
    from torchstack64.training.trainer import StepContext, Trainer


class Callback:
    """No-op hooks: subclass it and override what you need. Any object with these methods works too."""

    def on_train_begin(self, trainer: Trainer[Any]) -> None:
        """Before the first epoch (after a resumed state is loaded)."""

    def on_epoch_begin(self, trainer: Trainer[Any], epoch: int) -> None:
        """Before each training epoch."""

    def on_train_batch_begin(self, trainer: Trainer[Any], batch: Any, ctx: StepContext) -> None:
        """Before each training batch's step, with the batch already on the fit's device. Read the batch;
        never change it. A task that runs its own epoch (`train_epoch`) passes no batch through here."""

    def on_optimization_step_end(self, trainer: Trainer[Any], record: OptimizationStepRecord) -> None:
        """After each optimization step."""

    def on_validation_begin(self, trainer: Trainer[Any]) -> None:
        """Before each validation pass of a fit."""

    def on_validation_end(self, trainer: Trainer[Any], evaluation: Evaluation) -> None:
        """After each validation pass of a fit, with its loss, predictions and monitored value."""

    def on_epoch_end(self, trainer: Trainer[Any], result: EpochResult) -> None:
        """After each epoch, with its metrics, whether it was the best, and the patience."""

    def on_train_end(self, trainer: Trainer[Any], result: FitResult) -> None:
        """After the fit, however it ended: `result.status` says how."""
