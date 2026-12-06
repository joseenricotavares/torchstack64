import functools

import pytest
import torch
from torch import nn

from torchstack64.training import (
    FitPlan,
    OptimConfig,
    OptimizerType,
    build_optimization,
    linear_warmup,
)


def params():
    return [nn.Parameter(torch.zeros(2))]


def built(**optim) -> torch.optim.Optimizer:
    return build_optimization(OptimConfig(**optim), params(), FitPlan(1, 1)).optimizer


def test_optimizers_by_name_receive_the_rate_and_decay() -> None:
    for kind, expected in [(OptimizerType.ADAM, torch.optim.Adam), ("adamw", torch.optim.AdamW)]:
        optimizer = built(optimizer=kind, lr=1e-3, weight_decay=1e-2)
        assert isinstance(optimizer, expected)
        assert optimizer.defaults["lr"] == 1e-3 and optimizer.defaults["weight_decay"] == 1e-2
    sgd = built(optimizer="sgd", lr=0.1)
    assert isinstance(sgd, torch.optim.SGD) and sgd.defaults["momentum"] == 0.9
    slower = built(optimizer=functools.partial(torch.optim.SGD, momentum=0.5), lr=0.1)
    assert slower.defaults["momentum"] == 0.5
    with pytest.raises(ValueError, match=r"unknown optimizer 'lion'; known: \['adam', 'adamw', 'sgd'\]"):
        built(optimizer="lion")


def test_linear_warmup_matches_the_usual_curve() -> None:
    optimizer = torch.optim.SGD(params(), lr=1.0)
    scheduler = linear_warmup(optimizer, warmup_steps=2, total_steps=6)
    rates = []
    for _ in range(7):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates == pytest.approx([0.0, 0.5, 1.0, 0.75, 0.5, 0.25, 0.0])
    with pytest.raises(ValueError):
        linear_warmup(optimizer, warmup_steps=7, total_steps=6)
    with pytest.raises(ValueError):
        linear_warmup(optimizer, warmup_steps=0, total_steps=0)
