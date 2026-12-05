from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from torch import nn

from torchstack64.core import require
from torchstack64.training.config import FitConfig, SearchConfig
from torchstack64.training.results import FitStatus
from torchstack64.training.runtime import seed_everything
from torchstack64.training.trainer import Trainer
from torchstack64.training.tuner.callback import TrialCallback
from torchstack64.training.tuner.space import check_space, distributions, place, suggest

if TYPE_CHECKING:
    import optuna


class Tuner:
    """Searches for the values that train best: each trial is one fit of a new network, with the values
    the study proposed.

    It takes what `Trainer` takes, with two differences: `model` is the network's class, or a function
    that builds one, since each trial needs new weights, and `search` says what varies: the arguments of
    that class or function are `model.<argument>` in the space. `callbacks` are given to every trial's
    fit. The names in the space, and the ends of each range, are checked here, before anything trains.

    After `search(train, val)`, or when it is interrupted, `study` is Optuna's study and `best_trainer` the
    trainer of its best trial. That one is a finished fit: its network has the weights of its best epoch,
    ready to evaluate and to save.
    """

    def __init__(
        self,
        model: Callable[..., nn.Module],
        task: Any,
        config: FitConfig,
        search: SearchConfig,
        callbacks: Sequence[Any] = (),
    ) -> None:
        if isinstance(model, nn.Module):
            raise TypeError(
                "Tuner takes the network's class, or a function that builds one, not a network: each trial "
                f"needs new weights. Pass the class, `{type(model).__name__}`, and the search varies its "
                "arguments as `model.<argument>`"
            )
        self.model = model
        self.task = task
        self.config = config
        self.search_config = search
        self.callbacks = list(callbacks)
        self.study: optuna.Study | None = None
        self.best_trainer: Trainer[Any] | None = None
        self._running: Trainer[Any] | None = None  # the trial's whose score the study has not seen yet
        self._space = distributions(search)
        check_space(self._space, model, task, config)

    def build_trainer(self, values: Mapping[str, Any], callbacks: Sequence[Any] = ()) -> Trainer[Any]:
        """A trainer that has not run, with `values` in place: what each trial trains, and how to train
        `study.best_params` again. Any name works, varied or not:
        `build_trainer({**study.best_params, "fit.epochs": 50})`."""
        arguments, task, config = place(values, self.task, self.config)
        if config.seed is not None:
            seed_everything(config.seed)  # the weights a network starts with are drawn when it is built
        return Trainer(self.model(**arguments), task, config, callbacks)

    def search(
        self, train: Iterable[Any], val: Iterable[Any], *, study: optuna.Study | None = None
    ) -> optuna.Study:
        """Runs the trials and returns the study, which stays in `self.study` too. `study` runs them in one
        there is already: an earlier search's, or one of your own (kept on disk, say, or with another
        sampler)."""
        study = self._new_study() if study is None else self._checked(study)
        if study is not self.study:
            self.study, self.best_trainer = study, None
        try:
            study.optimize(
                lambda trial: self._fit(trial, train, val),
                n_trials=self.search_config.n_trials,
                callbacks=[self._keep_the_best],
            )
        finally:
            self._running = None
        return study

    @property
    def _direction(self) -> str:
        return "maximize" if self.config.monitor.mode == "max" else "minimize"

    def _new_study(self) -> optuna.Study:
        optuna = require("optuna", extra="optuna", purpose="Tuner")
        sampler = optuna.samplers.TPESampler(seed=self.config.seed)
        return optuna.create_study(
            direction=self._direction, sampler=sampler, pruner=self.search_config.pruner
        )

    def _checked(self, study: optuna.Study) -> optuna.Study:
        if [direction.name.lower() for direction in study.directions] != [self._direction]:
            raise ValueError(
                f"{self.config.monitor.name} asks for a study with direction={self._direction!r} alone; this "
                f"one has {', '.join(direction.name.lower() for direction in study.directions)}"
            )
        return study

    def _fit(self, trial: optuna.Trial, train: Iterable[Any], val: Iterable[Any]) -> float:
        """One trial: one fit, whose best score is what the study compares."""
        optuna = require("optuna", extra="optuna", purpose="Tuner")
        values = {name: suggest(trial, name, where) for name, where in self._space.items()}
        self._running = trainer = self.build_trainer(values, [TrialCallback(trial), *self.callbacks])
        try:
            result = trainer.fit(train, val)
        finally:
            trainer.callbacks = list(self.callbacks)  # the trial is over: another fit of it is not a trial
            for name, value in _outcome(trainer).items():
                trial.set_user_attr(name, value)
        if result.status is FitStatus.PRUNED:
            raise optuna.TrialPruned(result.stop_reason)
        return result.best_score if result.best_score is not None else math.nan  # Optuna's failed trial

    def _keep_the_best(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        assert self._running is not None
        self._running.model.to("cpu")  # off the GPU before the next network; the best one waits there
        if trial.state.name == "COMPLETE" and study.best_trial.number == trial.number:
            self.best_trainer = self._running


def _outcome(trainer: Trainer[Any]) -> dict[str, Any]:
    """How a trial's fit ended, which `study.trials_dataframe()` shows next to its values."""
    state = trainer.state
    return {
        "status": state.status.value,
        "best_epoch": state.best.epoch if state.best is not None else None,
        "epochs_run": len(state.history),
        "stop_reason": state.stop_reason,
    }
