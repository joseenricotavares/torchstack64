"""The evaluation seam: a `Metric` is anything with a name and a `compute(y_true, y_pred)`.

Nothing here does I/O or talks to a tracking server: compose metrics, compute them, get numbers back
(`mlflow.log_metrics(result.values)` records them).
A project's own metric (a domain-specific average precision, say) needs no base class; it only has to
look like this protocol.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@runtime_checkable
class Metric(Protocol):
    """A named, scalar evaluation metric."""

    name: str

    def compute(self, y_true: Sequence, y_pred: Sequence) -> float:
        """One number for `y_true` against `y_pred`."""
        ...


@dataclass(slots=True)
class EvaluationResult:
    """A flat bag of named metric values produced by an `Evaluator`."""

    values: dict[str, float] = field(default_factory=dict)

    def __getitem__(self, key: str) -> float:
        return self.values[key]

    def __contains__(self, key: str) -> bool:
        return key in self.values

    def get(self, key: str, default: float | None = None) -> float | None:
        return self.values.get(key, default)


class Evaluator:
    """Runs a fixed list of metrics over the same `(y_true, y_pred)` pair."""

    def __init__(self, metrics: Sequence[Metric]) -> None:
        self.metrics = list(metrics)

    def evaluate(self, y_true: Sequence, y_pred: Sequence) -> EvaluationResult:
        return EvaluationResult(
            values={metric.name: metric.compute(y_true, y_pred) for metric in self.metrics}
        )
