"""Generic classification metrics on top of scikit-learn, imported only when a metric is computed."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from torchstack64.core import Metric, require

Average = Literal["macro", "micro", "weighted", "binary"]


def _sklearn_metrics() -> Any:
    return require("sklearn.metrics", extra="metrics", purpose="The classification metrics")


@dataclass(slots=True)
class AccuracyMetric:
    """The share of predictions that match: works for binary and multiclass alike."""

    name: str = "accuracy"

    def compute(self, y_true: Sequence, y_pred: Sequence) -> float:
        return float(_sklearn_metrics().accuracy_score(y_true, y_pred))


@dataclass(slots=True)
class F1Metric:
    """The harmonic mean of precision and recall, averaged over classes as `average` says."""

    average: Average = "macro"
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"f1_{self.average}"

    def compute(self, y_true: Sequence, y_pred: Sequence) -> float:
        return float(_sklearn_metrics().f1_score(y_true, y_pred, average=self.average, zero_division=0))


@dataclass(slots=True)
class PrecisionMetric:
    """Of what was predicted positive, the share that was."""

    average: Average = "macro"
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"precision_{self.average}"

    def compute(self, y_true: Sequence, y_pred: Sequence) -> float:
        return float(
            _sklearn_metrics().precision_score(y_true, y_pred, average=self.average, zero_division=0)
        )


@dataclass(slots=True)
class RecallMetric:
    """Of what was positive, the share that was found."""

    average: Average = "macro"
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"recall_{self.average}"

    def compute(self, y_true: Sequence, y_pred: Sequence) -> float:
        return float(_sklearn_metrics().recall_score(y_true, y_pred, average=self.average, zero_division=0))


@dataclass(slots=True)
class Thresholded:
    """Applies a label metric to scores: a score at or above `threshold` counts as the positive class.

    `Thresholded(F1Metric("binary"))` measures the F1 of a model that outputs probabilities. The name
    says the threshold (`"f1_binary_at_0.5"`), so two thresholds can be logged side by side.
    """

    metric: Metric
    threshold: float = 0.5
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"{self.metric.name}_at_{self.threshold:g}"

    def compute(self, y_true: Sequence, y_pred: Sequence) -> float:
        labels = [int(float(score) >= self.threshold) for score in y_pred]
        return self.metric.compute(y_true, labels)
