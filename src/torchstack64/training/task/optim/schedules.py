"""Schedules: how the learning rate moves over the course of a fit."""

from __future__ import annotations

import torch
from torch.optim.lr_scheduler import LambdaLR


def linear_warmup(optimizer: torch.optim.Optimizer, *, warmup_steps: int, total_steps: int) -> LambdaLR:
    """The rate rises linearly from 0 over `warmup_steps`, then falls linearly to 0 at `total_steps`.

    The same curve as `transformers.get_linear_schedule_with_warmup`, for any model and without the
    dependency. Step it after every optimization step (the trainer does, with `interval="step"`).
    """
    if total_steps < 1:
        raise ValueError(f"total_steps must be at least 1; got {total_steps}")
    if not 0 <= warmup_steps <= total_steps:
        raise ValueError(
            f"warmup_steps must be between 0 and total_steps ({total_steps}); got {warmup_steps}"
        )

    def factor(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return LambdaLR(optimizer, factor)
