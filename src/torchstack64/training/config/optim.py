"""How the weights learn: the optimizer's settings a task holds, and the optimizers known by name."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class OptimizerType(StrEnum):
    """Currently supported optimizers"""

    ADAM = "adam"
    ADAMW = "adamw"
    SGD = "sgd"


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimConfig:
    """How the weights learn, for a task with one optimizer: what `build_optimization` turns into the
    `Optimization` that `configure_optimization` returns.

    - `lr`: the learning rate; with param groups, the rate of a group that sets none.
    - `optimizer`: `"adamw"`, `"adam"`, `"sgd"`, an `OptimizerType`, or any optimizer class or factory,
      called as `factory(params, lr=..., weight_decay=...)`. `"sgd"` is SGD with momentum 0.9; for
      another momentum, `functools.partial(torch.optim.SGD, momentum=0.5)`.
    - `weight_decay`: the weight decay of a group that sets none.
    - `warmup`: the share of all optimization steps spent rising linearly to `lr`, after which the rate
      falls linearly to zero; `None` keeps the rate constant.

    A task holds it as a field, so these settings are recorded with the task's other fields. A task whose
    optimization does not fit here (another schedule, another optimizer per head) writes its own
    `configure_optimization`, from fields of its own.
    """

    lr: float = 1e-3
    optimizer: OptimizerType | str | Callable[..., torch.optim.Optimizer] = OptimizerType.ADAMW
    weight_decay: float = 0.0
    warmup: float | None = None

    def __post_init__(self) -> None:
        if self.lr <= 0:
            raise ValueError(f"lr must be positive; got {self.lr}")
        if self.warmup is not None and not 0 <= self.warmup <= 1:
            raise ValueError(f"warmup is a share of all optimization steps, in [0, 1]; got {self.warmup}")
