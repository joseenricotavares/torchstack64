"""The names of a search's space: what each one points at, and how a value gets there."""

from __future__ import annotations

import copy
import dataclasses
import inspect
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from torchstack64.core import require
from torchstack64.training.config import FitConfig, SearchConfig, flatten_params

if TYPE_CHECKING:
    import optuna
    from optuna.distributions import BaseDistribution


def distributions(search: SearchConfig) -> dict[str, BaseDistribution]:
    """The space as Optuna takes it: a list becomes a categorical distribution."""
    categorical = require("optuna", extra="optuna", purpose="Tuner").distributions.CategoricalDistribution
    return {n: categorical(v) if isinstance(v, list) else v for n, v in search.space.items()}


def suggest(trial: optuna.Trial, name: str, values: BaseDistribution) -> Any:
    """What the study proposes for `name` in this trial."""
    kinds = require("optuna", extra="optuna", purpose="Tuner").distributions
    if isinstance(values, kinds.FloatDistribution):
        return trial.suggest_float(name, values.low, values.high, step=values.step, log=values.log)
    if isinstance(values, kinds.IntDistribution):
        return trial.suggest_int(name, values.low, values.high, step=values.step, log=values.log)
    return trial.suggest_categorical(name, values.choices)  # type: ignore[attr-defined]


def place(values: Mapping[str, Any], task: Any, config: FitConfig) -> tuple[dict[str, Any], Any, FitConfig]:
    """The network's arguments, the task and the config with `values` in place. The ones given stay as
    they are: the task is copied, so one that keeps something between epochs starts each fit without it."""
    arguments: dict[str, Any] = {}
    task = copy.deepcopy(task)
    for name, value in values.items():
        part, _, path = name.partition(".")
        if part == "model":
            arguments[path] = value
        elif part == "task":
            task = _replace(task, path, value)
        elif part == "fit":
            config = _replace(config, path, value)
        else:
            raise ValueError(f"{name!r}: a name starts with 'model.', 'task.' or 'fit.'")
    return arguments, task, config


def check_space(
    space: Mapping[str, BaseDistribution], model: Callable[..., Any], task: Any, config: FitConfig
) -> None:
    """Refuses a name that points at nothing, and a range whose ends the configuration refuses."""
    arguments = inspect.signature(model).parameters.values()
    any_argument = any(p.kind is p.VAR_KEYWORD for p in arguments)
    known = [f"model.{p.name}" for p in arguments if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]
    known += [*flatten_params(task, "task"), *flatten_params(config, "fit")]
    for name, values in space.items():
        part = name.partition(".")[0]
        if name.startswith("fit.monitor"):
            raise ValueError("the monitor scores the trials, so it cannot change between them")
        if name not in known and not (part == "model" and any_argument):
            here = [n for n in known if n.startswith(f"{part}.") and not n.startswith("fit.monitor")]
            raise ValueError(
                f"nothing is called {name!r}; the names under {part!r} are {', '.join(here) or 'none'}"
            )
        if part != "model":
            choices = getattr(values, "choices", None)
            for value in choices if choices is not None else (values.low, values.high):  # type: ignore[attr-defined]
                place({name: value}, task, config)


def _replace(obj: Any, path: str, value: Any) -> Any:
    """A copy of `obj` with the value at `path` changed, through the dataclasses and the mappings on the way:
    the same steps `flatten_params` takes to name it."""
    name, _, rest = path.partition(".")
    if isinstance(obj, Mapping):
        return {**obj, name: _replace(obj[name], rest, value) if rest else value}
    return dataclasses.replace(obj, **{name: _replace(getattr(obj, name), rest, value) if rest else value})
