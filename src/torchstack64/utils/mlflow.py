from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit
from urllib.request import url2pathname

from torchstack64.core import require

if TYPE_CHECKING:
    import pandas as pd
    from mlflow.entities import Experiment, Run

    from torchstack64.training import Monitor

logger = logging.getLogger(__name__)

STORE_FILE = "mlflow.db"
ARTIFACTS_FOLDER = "mlartifacts"
# Fits a best run is never picked from: they log no bundle, and a search keeps only the trials it finished,
# as Optuna's `best_trial` does.
_LEFT_OUT = ("failed", "interrupted", "pruned")


def local_experiment(name: str, folder: str | Path) -> Experiment:
    """Points MLflow at a store kept in `folder` and makes `name` the active experiment, creating both if
    they are missing. Returns the experiment, as `mlflow.set_experiment` does.

    The store is a SQLite file, `folder/mlflow.db`, with the artifacts beside it in `folder/mlartifacts`,
    so the whole history of a project is one folder. `mlflow ui --backend-store-uri sqlite:///<folder>/mlflow.db`
    opens it. Like `mlflow.set_tracking_uri`, this sets the tracking URI of the whole process: call it once,
    at the top of a notebook. For a tracking server, MLflow's own `set_tracking_uri` and `set_experiment`
    are all it takes.

    An experiment keeps its artifacts where it was created, for good. When that is not this folder (the folder
    was moved, or the experiment was made by hand before), a warning says where they go.
    """
    mlflow = require("mlflow", extra="mlflow", purpose="local_experiment")
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    artifacts = folder / ARTIFACTS_FOLDER
    mlflow.set_tracking_uri("sqlite:///" + (folder / STORE_FILE).as_posix())
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        # Without an artifact location MLflow would put the artifacts in the current directory.
        mlflow.create_experiment(name, artifact_location=artifacts.as_uri())
    elif not _is_folder(experiment.artifact_location, artifacts):
        logger.warning(
            "experiment %r keeps its artifacts in %s, not in %s, and MLflow cannot change that: new runs "
            "write theirs there, and earlier ones look for theirs there. Use another experiment name to keep "
            "everything in one folder",
            name,
            experiment.artifact_location,
            artifacts,
        )
    return mlflow.set_experiment(name)


def _is_folder(location: str, folder: Path) -> bool:
    """Whether an artifact location, a `file:` URI or a path as MLflow writes them, is `folder`."""
    if location == folder.as_uri():
        return True
    parts = urlsplit(location)
    if parts.scheme == "file":
        return Path(url2pathname(parts.path)) == folder
    return len(parts.scheme) < 2 and Path(location) == folder  # one letter is a Windows drive, not a scheme


def child_runs(parent: Any) -> pd.DataFrame:
    """The runs nested under `parent`, one row each, as `mlflow.search_runs` returns them: columns such as
    `params.task.optim.lr`, `metrics.best_val_loss` and `tags.torchstack64.status`.

    `parent` is a run id, a `Run`, or what `with mlflow.start_run() as parent:` gives.
    """
    mlflow = require("mlflow", extra="mlflow", purpose="child_runs")
    return _nested_under(_run_id(parent), mlflow, "pandas")


def best_run(parent: Any, monitor: Monitor) -> Run:
    """The run nested under `parent` with the best score for `monitor`: the `best_<monitor name>` metric
    that `MLflowLogger` logs when a fit ends, the highest or the lowest as the monitor's mode says.

    Runs whose fit failed, was interrupted or was pruned are left out: they carry no bundle, and a search
    keeps only the trials it finished, so the pick agrees with Optuna's `study.best_trial`. When the logger
    was given a `bundle`, the one of the run that comes back loads with `MLflowRunSource(run.info.run_id)`.
    Raises `LookupError` when no nested run has that metric.
    """
    mlflow = require("mlflow", extra="mlflow", purpose="best_run")
    run_id = _run_id(parent)
    metric = f"best_{monitor.name}"
    runs = _nested_under(run_id, mlflow, "list")
    scored = [
        (run.data.metrics[metric], run)
        for run in runs
        if math.isfinite(run.data.metrics.get(metric, math.nan))
        and run.data.tags.get("torchstack64.status") not in _LEFT_OUT
    ]
    if not scored:
        raise LookupError(
            f"none of the {len(runs)} runs nested under {run_id} has the metric {metric!r} from a fit "
            "that was not failed, interrupted or pruned; MLflowLogger logs it when a fit validates "
            "with that monitor"
        )
    pick = max if monitor.mode == "max" else min
    return pick(scored, key=lambda pair: pair[0])[1]


def _nested_under(run_id: str, mlflow: Any, output_format: Literal["pandas", "list"]) -> Any:
    """The runs nested under `run_id`, looked for in its own experiment, whichever one is active."""
    return mlflow.search_runs(
        experiment_ids=[mlflow.get_run(run_id).info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{run_id}'",
        output_format=output_format,
    )


def _run_id(run: Any) -> str:
    """The id of a run given as an id, a `Run` or an `ActiveRun`."""
    if isinstance(run, str):
        return run
    info = getattr(run, "info", None)
    run_id = getattr(info, "run_id", None)
    if not isinstance(run_id, str):
        raise TypeError(f"expected a run id, a Run or an ActiveRun; got {type(run).__name__}")
    return run_id
