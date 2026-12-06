"""One trial, heard from inside its fit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchstack64.training.config import flatten_params
from torchstack64.training.results import EpochResult, FitStatus

if TYPE_CHECKING:
    import optuna

    from torchstack64.training.trainer import Trainer


class TrialCallback:
    """Says in the fit's parameters which trial it is, reports each epoch's score to the study, and stops
    the fit when the study gives the trial up.

    It stops it as any callback does, with a request: the epoch ends, the other callbacks hear it, and the
    fit returns with the status `pruned`. The tuner tells Optuna afterwards.
    """

    def __init__(self, trial: optuna.Trial) -> None:
        self.trial = trial

    def on_train_begin(self, trainer: Trainer[Any]) -> None:
        # The task's and the loop's values are in the parameters already; the network's arguments are not.
        arguments = {name: value for name, value in self.trial.params.items() if name.startswith("model.")}
        trainer.params.update({"trial.number": self.trial.number, **flatten_params(arguments)})

    def on_epoch_end(self, trainer: Trainer[Any], result: EpochResult) -> None:
        name = trainer.monitor.name
        score = result.metrics[name]
        self.trial.report(score, step=result.epoch)
        if self.trial.should_prune():
            reason = f"pruned by Optuna at epoch {result.epoch} ({name}={score:.4g})"
            trainer.state.request_stop(reason, FitStatus.PRUNED)
