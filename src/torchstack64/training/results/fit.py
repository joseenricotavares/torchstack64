from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from torchstack64.training.results.history import TrainingHistory
from torchstack64.training.results.predictions import Predictions


class FitStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"  # every epoch ran
    STOPPED_EARLY = "stopped_early"  # the patience ran out
    STOPPED = "stopped"  # a callback asked, or the monitored value stopped being a number
    PRUNED = "pruned"  # a hyperparameter search abandoned the trial
    INTERRUPTED = "interrupted"  # KeyboardInterrupt
    FAILED = "failed"  # an exception


@dataclass(slots=True, frozen=True)
class FitResult:
    """How a fit ended, its history and best epoch, and `params`: how it was set up (the `FitConfig`, the
    task's fields, the device, the model's size), flat, recorded whether or not a tracker runs."""

    history: TrainingHistory
    status: FitStatus
    monitor: str
    best_epoch: int | None
    best_score: float | None
    best_predictions: Predictions | None
    stop_reason: str | None
    epochs_run: int
    optimization_steps: int
    seconds: float
    error: str | None = None
    params: Mapping[str, str | int | float | bool] = field(default_factory=dict)
