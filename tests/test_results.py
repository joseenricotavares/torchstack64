"""The tables a fit's results turn into."""

import csv

import pytest
import torch

from torchstack64.training import Predictions


def test_a_predictions_table_has_a_column_per_field_and_per_class() -> None:
    scores = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    predictions = Predictions(
        outputs={"score": scores, "label": torch.tensor([1, 0, 1])},
        targets=torch.tensor([1, 0, 0]),
        ids=["a", "b", "c"],
    )
    table = predictions.columns()
    # a 2-D output has one column per class
    assert list(table) == ["id", "target", "score_0", "score_1", "label"]
    assert table["id"] == ["a", "b", "c"] and table["target"] == [1, 0, 0] and table["label"] == [1, 0, 1]
    assert table["score_1"] == pytest.approx([0.9, 0.2, 0.7])


def test_an_output_with_more_dimensions_is_a_column_of_lists() -> None:
    tokens = torch.arange(12.0).reshape(2, 3, 2)
    table = Predictions(outputs={"tokens": tokens}).columns()
    assert list(table) == ["tokens"] and len(table["tokens"]) == 2
    assert table["tokens"][0] == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]


def test_predictions_are_written_to_a_csv_with_the_same_columns(tmp_path) -> None:
    predictions = Predictions(
        outputs={"preds": torch.tensor([1, 0])}, targets=torch.tensor([1, 1]), ids=["x", "y"]
    )
    path = predictions.to_csv(tmp_path / "predictions.csv")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows == [["id", "target", "preds"], ["x", "1", "1"], ["y", "1", "0"]]
