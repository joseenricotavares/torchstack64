"""The shortcuts for MLflow, against the real one (a SQLite store in a temporary folder): what they save a
notebook is getting MLflow's own calls right, which a stand-in would only repeat back.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

from torchstack64.metrics import AccuracyMetric
from torchstack64.training import Monitor
from torchstack64.utils import best_run, child_runs, local_experiment

LOSS = Monitor()  # the validation loss, lower is better
ACCURACY = Monitor(AccuracyMetric(), "max")


def test_a_local_experiment_keeps_everything_in_its_folder(mlflow_store, tmp_path, monkeypatch) -> None:
    mlflow = sys.modules["mlflow"]
    elsewhere = tmp_path / "current-directory"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    first = local_experiment("kept-in-one-folder", mlflow_store)
    again = local_experiment("kept-in-one-folder", mlflow_store)
    assert first.experiment_id == again.experiment_id
    assert mlflow.get_tracking_uri() == "sqlite:///" + (Path(mlflow_store).resolve() / "mlflow.db").as_posix()
    with mlflow.start_run():
        mlflow.log_text("hello", "note.txt")
    assert list(Path(mlflow_store, "mlartifacts").rglob("note.txt"))
    assert list(elsewhere.iterdir()) == []  # MLflow's default would have been ./mlruns here


def test_a_local_experiment_says_when_its_artifacts_are_kept_elsewhere(
    mlflow_store, tmp_path, caplog
) -> None:
    mlflow = sys.modules["mlflow"]
    local_experiment("in-place", mlflow_store)
    local_experiment("in-place", mlflow_store)
    assert caplog.records == []  # created here, and found here again

    elsewhere = tmp_path / "José's old folder"  # as after moving the folder the store was created in
    mlflow.create_experiment("moved", artifact_location=(elsewhere / "mlartifacts").as_uri())
    mlflow.create_experiment("by-hand")  # MLflow's own default, in the current directory
    for name in ("moved", "by-hand"):
        caplog.clear()
        assert local_experiment(name, mlflow_store).name == name
        (record,) = caplog.records
        assert record.levelname == "WARNING" and repr(name) in record.getMessage()
        assert str(Path(mlflow_store).resolve() / "mlartifacts") in record.getMessage()


def test_an_artifact_location_is_compared_as_a_folder_however_it_is_written(tmp_path) -> None:
    from torchstack64.utils.mlflow import _is_folder

    folder = tmp_path / "José's artifacts"
    assert _is_folder(folder.as_uri(), folder)
    assert _is_folder(str(folder), folder) and _is_folder(folder.as_posix(), folder)
    assert _is_folder(folder.as_uri().replace("%27", "'"), folder)  # another program's way to quote it
    assert not _is_folder((tmp_path / "other").as_uri(), folder)
    assert not _is_folder("s3://bucket/artifacts", folder)


def test_the_best_nested_run_follows_the_monitors_mode(mlflow) -> None:
    rows = [  # (best_val_loss, best_val_accuracy, the fit's status)
        (0.30, 0.70, "completed"),
        (0.20, 0.90, "stopped_early"),
        (0.10, 0.99, "failed"),  # the best numbers, but a failed fit has no bundle
        (0.15, 0.95, "pruned"),  # better too, but a search keeps only the trials it finished
    ]
    with mlflow.start_run(run_name="arms") as parent:
        ids = []
        for loss, accuracy, status in rows:
            with mlflow.start_run(nested=True) as child:
                mlflow.log_metrics({"best_val_loss": loss, "best_val_accuracy": accuracy})
                mlflow.set_tag("torchstack64.status", status)
                ids.append(child.info.run_id)
        with mlflow.start_run(nested=True):
            mlflow.log_metric("other", 1.0)  # a nested run without the monitor's metric
    with mlflow.start_run(run_name="not nested"):
        mlflow.log_metric("best_val_loss", 0.0)

    assert len(child_runs(parent)) == 5
    assert best_run(parent, LOSS).info.run_id == ids[1]
    assert best_run(parent.info.run_id, ACCURACY).info.run_id == ids[1]


def test_best_run_says_when_no_nested_run_has_the_metric(mlflow) -> None:
    with mlflow.start_run() as parent:
        with mlflow.start_run(nested=True):
            mlflow.log_metric("best_val_loss", math.nan)
    with pytest.raises(LookupError, match="best_val_accuracy"):
        best_run(parent, ACCURACY)
    with pytest.raises(LookupError, match="best_val_loss"):
        best_run(parent, LOSS)
    with pytest.raises(TypeError, match="run id"):
        best_run(42, LOSS)
