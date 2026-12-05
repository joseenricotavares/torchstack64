import enum
import math
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from torchstack64.metrics import AccuracyMetric
from torchstack64.training import FitConfig, Monitor, OptimConfig, OptimizerType, flatten_params


class Color(enum.Enum):
    RED = "red"


@dataclass
class Inner:
    rate: float = 0.1
    path: Path = Path("data")


@dataclass
class Outer:
    epochs: int = 3
    inner: Inner = field(default_factory=Inner)
    color: Color = Color.RED
    sizes: tuple[int, ...] = (1, 2)
    fn: object = len
    nothing: object = None
    blob: object = field(default_factory=object)
    long: str = "x" * 600


def test_flatten_params_turns_configuration_into_flat_parameters() -> None:
    flat = flatten_params(Outer(), "cfg")
    assert flat["cfg.epochs"] == 3
    assert flat["cfg.inner.rate"] == 0.1
    assert flat["cfg.inner.path"] == "data"
    assert flat["cfg.color"] == "red"
    assert flat["cfg.sizes"] == "(1, 2)"
    assert flat["cfg.fn"] == "builtins.len"
    assert flat["cfg.nothing"] == "None"
    assert flat["cfg.blob"] == "object"
    assert flat["cfg.long"] == "x" * 600  # no tracker's limit here: a tracker cuts what it must
    assert flatten_params({"a": {"b": 1}}) == {"a.b": 1}
    assert flatten_params(5) == {"value": 5}


def test_an_optim_config_checks_its_values_and_flattens_by_name() -> None:
    assert OptimConfig().optimizer is OptimizerType.ADAMW and OptimConfig().warmup is None
    with pytest.raises(ValueError, match="lr must be positive"):
        OptimConfig(lr=0)
    with pytest.raises(ValueError, match="warmup"):
        OptimConfig(warmup=2.0)
    flat = flatten_params(OptimConfig(lr=3e-4, warmup=0.1), "optim")
    expected = {"optim.lr": 3e-4, "optim.optimizer": "adamw", "optim.weight_decay": 0.0, "optim.warmup": 0.1}
    assert flat == expected


def test_the_default_monitor_watches_the_validation_loss() -> None:
    monitor = FitConfig().monitor
    assert monitor == Monitor.val_loss()
    assert monitor.name == "val_loss" and monitor.watches_loss
    assert monitor.score(0.42, [1], [0]) == 0.42
    assert monitor.improved(0.3, 0.5) and not monitor.improved(0.6, 0.5)


def test_a_metric_monitor_computes_and_names_from_it() -> None:
    monitor = Monitor(AccuracyMetric(), "max")
    assert monitor.name == "val_accuracy"
    assert monitor.score(1.0, [1, 0, 1, 1], [1, 0, 0, 1]) == 0.75
    assert monitor.improved(0.8, 0.7) and not monitor.improved(0.6, 0.7)


def test_min_delta_ignores_gains_below_it() -> None:
    monitor = Monitor(AccuracyMetric(), "max", min_delta=0.01)
    assert not monitor.improved(0.705, 0.70)
    assert monitor.improved(0.72, 0.70)
    assert not Monitor.val_loss(min_delta=0.1).improved(0.45, 0.5)


def test_a_value_that_is_not_a_number_is_never_an_improvement() -> None:
    monitor = Monitor.val_loss()
    assert monitor.improved(0.5, None)
    for value in (math.nan, math.inf, None):
        assert not monitor.improved(value, None)
        assert not monitor.improved(value, 0.5)


def test_monitors_are_checked() -> None:
    with pytest.raises(ValueError):
        Monitor(None, "max")
    with pytest.raises(ValueError):
        Monitor(AccuracyMetric(), "up")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Monitor.val_loss(min_delta=-1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"accumulate": 0},
        {"early_stopping_patience": 0},
        {"precision": "fp8"},
        {"clip_grad_norm": 0.0},
        {"clip_grad_norm": math.inf},
        {"keep_best": "disk"},
        {"device": "gpu"},
        {"monitor": "val_loss"},
    ],
)
def test_the_configuration_refuses_what_cannot_work(kwargs) -> None:
    with pytest.raises(ValueError):
        FitConfig(**kwargs)


def test_the_configuration_is_a_frozen_value() -> None:
    config = FitConfig(epochs=4, precision="bf16", accumulate=4, seed=13, early_stopping_patience=None)
    with pytest.raises(AttributeError):
        config.epochs = 5  # type: ignore[misc]
    assert config == FitConfig(
        epochs=4, precision="bf16", accumulate=4, seed=13, early_stopping_patience=None
    )
