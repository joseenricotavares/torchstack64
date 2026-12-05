"""Where a fit is: what callbacks read, and what is saved to resume it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from torchstack64.training.config import ParamValue
from torchstack64.training.results import BestCheckpoint, FitResult, FitStatus, Predictions, TrainingHistory


@dataclass(slots=True)
class FitState:
    """Where the fit is: what callbacks read, and what `Trainer.save_state` writes to resume it."""

    epoch: int = 0
    optimization_step: int = 0
    history: TrainingHistory = field(default_factory=TrainingHistory)
    best: BestCheckpoint | None = None
    patience: int = 0
    should_stop: bool = False
    stop_reason: str | None = None
    status: FitStatus = FitStatus.RUNNING
    error: BaseException | None = None
    seconds: float = 0.0  # spent in earlier sessions of a resumed fit

    def request_stop(self, reason: str, status: FitStatus = FitStatus.STOPPED) -> None:
        if not self.should_stop:
            self.should_stop = True
            self.stop_reason = reason
            self.status = status

    def fail(self, error: BaseException) -> None:
        self.error = error
        if isinstance(error, KeyboardInterrupt):
            self.status = FitStatus.INTERRUPTED
            self.stop_reason = self.stop_reason or "interrupted"
        else:
            self.status = FitStatus.FAILED
            self.stop_reason = f"{type(error).__name__}: {error}"

    def result(self, monitor: str, seconds: float, params: Mapping[str, ParamValue]) -> FitResult:
        return FitResult(
            history=self.history,
            status=self.status,
            monitor=monitor,
            best_epoch=self.best.epoch if self.best else None,
            best_score=self.best.score if self.best else None,
            best_predictions=self.best.predictions if self.best else None,
            stop_reason=self.stop_reason,
            epochs_run=len(self.history),
            optimization_steps=self.optimization_step,
            seconds=seconds,
            error=None if self.error is None else f"{type(self.error).__name__}: {self.error}",
            params=dict(params),
        )

    def state_dict(self, elapsed: float = 0.0) -> dict[str, Any]:
        """Where the fit is, its history and the best epoch so far: what a resumed fit needs from here.

        `elapsed` is the running session's time, added to what the earlier sessions spent. A stop request
        and an error are not kept: a resumed fit starts running.
        """
        best = self.best
        best_state = None
        if best is not None:
            predictions = best.predictions
            best_state = {
                "epoch": best.epoch,
                "score": best.score,
                "state": {
                    k: v.to("cpu") if isinstance(v, torch.Tensor) else v for k, v in best.state.items()
                },
                "predictions": None
                if predictions is None
                else {
                    "outputs": dict(predictions.outputs),
                    "targets": predictions.targets,
                    "ids": predictions.ids,
                },
            }
        return {
            "epoch": self.epoch,
            "optimization_step": self.optimization_step,
            "patience": self.patience,
            "seconds": self.seconds + elapsed,
            "history": [dict(entry) for entry in self.history.entries],
            "best": best_state,
        }

    def load_state_dict(self, state: Mapping[str, Any], *, device: torch.device | str | None = None) -> None:
        """Restores what `state_dict` wrote."""
        self.epoch = int(state["epoch"])
        self.optimization_step = int(state["optimization_step"])
        self.patience = int(state["patience"])
        self.seconds = float(state["seconds"])
        self.history = TrainingHistory([dict(entry) for entry in state["history"]])
        self.status = FitStatus.RUNNING
        best = state["best"]
        if best is not None:
            weights = best["state"]
            if device is not None:
                weights = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in weights.items()}
            payload = best["predictions"]
            self.best = BestCheckpoint(
                epoch=int(best["epoch"]),
                score=float(best["score"]),
                state=weights,
                predictions=None
                if payload is None
                else Predictions(
                    outputs=dict(payload["outputs"]), targets=payload["targets"], ids=payload["ids"]
                ),
            )
