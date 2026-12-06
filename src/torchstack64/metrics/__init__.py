"""Generic metrics, each one a `Metric` like a project's own.

Importing this package costs only the standard library; scikit-learn is imported when a metric that
uses it is computed. The `Metric` protocol and the `Evaluator` are in `torchstack64.core`.
"""

from torchstack64.metrics.classification import (
    AccuracyMetric,
    F1Metric,
    PrecisionMetric,
    RecallMetric,
    Thresholded,
)

__all__ = [
    "AccuracyMetric",
    "F1Metric",
    "PrecisionMetric",
    "RecallMetric",
    "Thresholded",
]
