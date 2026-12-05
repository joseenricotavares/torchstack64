import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from torchstack64.core import EvaluationResult, Evaluator, Metric
from torchstack64.metrics import AccuracyMetric, F1Metric, PrecisionMetric, RecallMetric, Thresholded

Y_TRUE = [0, 1, 1, 0, 2, 2, 1, 0]
Y_PRED = [0, 1, 0, 0, 2, 1, 1, 1]


def test_the_metrics_match_scikit_learn() -> None:
    assert AccuracyMetric().compute(Y_TRUE, Y_PRED) == accuracy_score(Y_TRUE, Y_PRED)
    for average in ("macro", "micro", "weighted"):
        assert F1Metric(average).name == f"f1_{average}"
        assert F1Metric(average).compute(Y_TRUE, Y_PRED) == f1_score(Y_TRUE, Y_PRED, average=average)
        expected_p = precision_score(Y_TRUE, Y_PRED, average=average, zero_division=0)
        expected_r = recall_score(Y_TRUE, Y_PRED, average=average, zero_division=0)
        assert PrecisionMetric(average).compute(Y_TRUE, Y_PRED) == expected_p
        assert RecallMetric(average).compute(Y_TRUE, Y_PRED) == expected_r
    assert F1Metric(name="mine").name == "mine"
    assert PrecisionMetric(name="p").name == "p" and RecallMetric(name="r").name == "r"


def test_any_object_with_a_name_and_compute_is_a_metric() -> None:
    class Custom:
        name = "custom"

        def compute(self, y_true, y_pred) -> float:
            return 1.0

    assert isinstance(Custom(), Metric)
    assert Evaluator([Custom(), AccuracyMetric()]).evaluate([0], [0]).values == {
        "custom": 1.0,
        "accuracy": 1.0,
    }


def test_thresholded_applies_a_label_metric_to_scores() -> None:
    metric = Thresholded(F1Metric("binary"), threshold=0.5)
    assert metric.name == "f1_binary_at_0.5"
    scores = [0.9, 0.2, 0.7, 0.4]
    assert metric.compute([1, 0, 1, 1], scores) == f1_score([1, 0, 1, 1], [1, 0, 1, 0])
    assert Thresholded(AccuracyMetric(), 0.25).name == "accuracy_at_0.25"


def test_the_evaluator_is_pure(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = Evaluator([AccuracyMetric(), F1Metric("macro")]).evaluate(Y_TRUE, Y_PRED)
    assert isinstance(result, EvaluationResult)
    assert "accuracy" in result and result.get("missing") is None
    assert result["f1_macro"] == f1_score(Y_TRUE, Y_PRED, average="macro")
    assert list(tmp_path.iterdir()) == []


def test_metrics_without_scikit_learn_explain(monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "sklearn.metrics", None)
    monkeypatch.setitem(sys.modules, "sklearn", None)
    with pytest.raises(ImportError, match=r"torchstack64\[metrics\]"):
        F1Metric().compute([0], [0])
