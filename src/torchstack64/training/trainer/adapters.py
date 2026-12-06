"""How the loop reads what the user hands it (a task, and callbacks), and what it records of it.

A task may return less than the full form: a training step can hand back the loss tensor alone, and
`configure_optimization` can hand back just an optimizer. The loop turns those into the full `Step` and
`Optimization` it works with, and says what was wrong when it is given something else.

A callback is any object that may keep a state, which is saved with the fit and handed back when the fit
resumes. The hooks it defines are called from `hooks.py`.

The run's parameters say how a fit was set up, flat: what `FitResult.params` keeps and a tracker logs.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from torchstack64.core import warn_once
from torchstack64.training.config import ParamValue, flatten_params
from torchstack64.training.runtime import Weights
from torchstack64.training.trainer.contracts import FitPlan, Optimization, Step

if TYPE_CHECKING:
    from torchstack64.training.trainer.trainer import Trainer

logger = logging.getLogger(__name__)


# -- the task ------------------------------------------------------------------------------------------


def plan_for(loader: Iterable[Any], epochs: int, accumulate: int = 1) -> FitPlan:
    """The `FitPlan` of a fit over `loader`: its length is unknown when it has no `len()`."""
    try:
        batches: int | None = len(loader)  # type: ignore[arg-type]
    except TypeError:
        batches = None
    return FitPlan(epochs=epochs, batches_per_epoch=batches, accumulate=accumulate)


def as_optimization(value: Optimization | torch.optim.Optimizer) -> Optimization:
    """An `Optimization`, as it is or built around a bare optimizer."""
    if isinstance(value, Optimization):
        return value
    if isinstance(value, torch.optim.Optimizer):
        return Optimization(value)
    raise TypeError(
        f"configure_optimization must return an Optimization or an optimizer; got {type(value).__name__}"
    )


def as_step(value: Step | torch.Tensor) -> Step:
    """A `Step`, as it is or built around a bare loss tensor."""
    if isinstance(value, Step):
        return value
    if isinstance(value, torch.Tensor):
        return Step(loss=value)
    raise TypeError(f"a step must return a Step or a loss tensor; got {type(value).__name__}")


# -- the callbacks' state ------------------------------------------------------------------------------


def capture_callback_states(trainer: Trainer[Any]) -> dict[str, Any]:
    """The state of each callback that has a `state_dict`, under its key, for `restore_callback_states`."""
    return {
        key: callback.state_dict()
        for key, callback in callback_keys(trainer.callbacks)
        if callable(getattr(callback, "state_dict", None))
    }


def restore_callback_states(trainer: Trainer[Any], states: Mapping[str, Any]) -> None:
    """Hands each callback that has a `load_state_dict` the state it saved."""
    for key, callback in callback_keys(trainer.callbacks):
        if key in states and callable(getattr(callback, "load_state_dict", None)):
            callback.load_state_dict(states[key])


def callback_keys(callbacks: Sequence[Any]) -> list[tuple[str, Any]]:
    """A stable key per callback, to save and restore their state: its place and its class."""
    return [(f"{index}:{type(callback).__qualname__}", callback) for index, callback in enumerate(callbacks)]


# -- the run's parameters ------------------------------------------------------------------------------


def run_params(trainer: Trainer[Any]) -> dict[str, ParamValue]:
    """How the fit that is starting was set up: the `FitConfig` under `fit.`, the task's fields under
    `task.`, the device and precision in use, the plan, the model's class and parameter counts, and the
    callbacks. They describe the setup, not the model's weights.

    A task that is not a dataclass is recorded by its class name alone, with a warning (once per process
    and class): its settings cannot be read.
    """
    task = trainer.task
    params = flatten_params(trainer.config, "fit")
    params["task"] = type(task).__qualname__
    if dataclasses.is_dataclass(task) and not isinstance(task, type):
        params.update(flatten_params(task, "task"))
    else:
        warn_once(
            logger,
            "%s is not a dataclass, so its hyperparameters are not recorded in FitResult.params nor logged "
            "by a tracker; write it as a dataclass whose fields are its settings",
            type(task).__name__,
        )
    if trainer.runtime is not None:
        params["runtime.device"] = str(trainer.runtime.device)
        params["runtime.precision"] = trainer.runtime.precision
    if trainer.plan is not None:
        params["plan.steps_per_epoch"] = str(trainer.plan.optimization_steps_per_epoch)
    total, trainable = Weights(trainer.model).count()
    params["model.class"] = type(trainer.model).__qualname__
    params["model.parameters"] = total
    params["model.trainable_parameters"] = trainable
    params["callbacks"] = ",".join(type(callback).__name__ for callback in trainer.callbacks)
    return params
