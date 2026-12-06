"""The common case: an `OptimConfig` made into the `Optimization` a task returns, the optimizer named
in it included."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, assert_never

import torch

from torchstack64.core import warn_once
from torchstack64.training.config import OptimizerType
from torchstack64.training.task.optim.schedules import linear_warmup
from torchstack64.training.trainer import Optimization

if TYPE_CHECKING:
    from torchstack64.training.config import OptimConfig
    from torchstack64.training.trainer import FitPlan

logger = logging.getLogger(__name__)


def build_optimization(optim: OptimConfig, params: Iterable[Any], plan: FitPlan) -> Optimization:
    """The optimizer that `optim` names over `params`, with its warm-up when it has one.

    `params` is the model's parameters, or param groups (dicts with `params` and any settings of their
    own, such as a different `lr` for the head); a group's own `lr` and `weight_decay` win over `optim`'s.
    The warm-up needs the fit's total of optimization steps: when the training loader has no `len()`, the
    rate stays constant, with a warning (once per process).
    """
    optimizer = _optimizer(optim.optimizer, params, lr=optim.lr, weight_decay=optim.weight_decay)
    if optim.warmup is None:
        return Optimization(optimizer)
    total = plan.total_optimization_steps
    if total is None:
        warn_once(
            logger,
            "the training loader has no len(), so the warm-up has no total number of steps; "
            "the learning rate stays constant",
        )
        return Optimization(optimizer)
    warmup_steps = round(optim.warmup * total)
    return Optimization(optimizer, linear_warmup(optimizer, warmup_steps=warmup_steps, total_steps=total))


def _optimizer(
    kind: OptimizerType | str | Callable[..., torch.optim.Optimizer],
    params: Iterable[Any],
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """The optimizer `kind` names, or the one a class or factory of yours builds, over `params`."""
    if not isinstance(kind, str):
        return kind(params, lr=lr, weight_decay=weight_decay)
    try:
        name = OptimizerType(kind)
    except ValueError:
        known = [member.value for member in OptimizerType]
        raise ValueError(f"unknown optimizer {kind!r}; known: {known}, or pass an optimizer class") from None
    match name:
        case OptimizerType.ADAM:
            return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        case OptimizerType.ADAMW:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        case OptimizerType.SGD:
            return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay, momentum=0.9)
        case _:
            assert_never(name)
