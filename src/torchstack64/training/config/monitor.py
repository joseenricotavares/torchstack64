from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from torchstack64.core import Metric

Mode = Literal["min", "max"]


@dataclass(frozen=True, slots=True)
class Monitor:
    """The value watched at the end of each validation: the validation loss (`metric=None`) or a metric.

    `output` picks which prediction feeds the metric when the model has several (a main score and an
    auxiliary head). `min_delta` is the smallest gain that counts as an improvement: on a small
    validation set, a gain below the noise should not reset the patience.
    """

    metric: Metric | None = None
    mode: Mode = "min"
    output: str | None = None
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max'; got {self.mode!r}")
        if self.metric is None and self.mode == "max":
            raise ValueError("the validation loss is minimized: use mode='min', or give a metric to maximize")
        if not (self.min_delta >= 0 and math.isfinite(self.min_delta)):
            raise ValueError(f"min_delta must be a finite number >= 0; got {self.min_delta}")

    @classmethod
    def val_loss(cls, *, min_delta: float = 0.0) -> Monitor:
        """Watches the validation loss, lower is better."""
        return cls(metric=None, mode="min", min_delta=min_delta)

    @property
    def name(self) -> str:
        """The column it writes in the history: `"val_loss"` or `"val_<metric name>"`."""
        return "val_loss" if self.metric is None else f"val_{self.metric.name}"

    @property
    def watches_loss(self) -> bool:
        return self.metric is None

    def score(self, val_loss: float | None, y_true: Sequence, y_pred: Sequence) -> float | None:
        if self.metric is None:
            return val_loss
        return float(self.metric.compute(y_true, y_pred))

    def improved(self, current: float | None, best: float | None) -> bool:
        """Whether `current` beats `best` by more than `min_delta`. A value that is not a finite number
        never counts as an improvement, not even the first one."""
        if current is None or not math.isfinite(current):
            return False
        if best is None:
            return True
        if self.mode == "max":
            return current > best + self.min_delta
        return current < best - self.min_delta
