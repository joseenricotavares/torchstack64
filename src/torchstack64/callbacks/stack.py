"""The usual set of callbacks, from a few switches."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from torchstack64.callbacks.base import Callback
from torchstack64.callbacks.checkpointing import Checkpointing
from torchstack64.callbacks.history_plot import HistoryPlot
from torchstack64.callbacks.mlflow_logger import MLflowLogger
from torchstack64.callbacks.model_checks import ModelChecks
from torchstack64.callbacks.progress import RichProgress
from torchstack64.core import is_installed


def default_stack(
    *,
    mlflow: bool | Literal["auto"] | MLflowLogger = "auto",
    progress: bool = True,
    plot: bool = True,
    checkpointing: str | Path | Checkpointing | None = None,
    plot_dir: str | Path | None = None,
    mlflow_params: Mapping[str, Any] | Any = None,
    mlflow_tags: Mapping[str, str] | None = None,
    checks: bool | ModelChecks = False,
) -> list[Callback]:
    """The usual callbacks of a fit, in the order they run.

    On unless switched off are the ones that only watch the fit: a progress panel, the training curves and
    MLflow logging. Off unless asked for is the one that writes files: `checkpointing` writes the training
    state in a folder every epoch.

    `mlflow` takes `True` for the callback with its defaults, or the callback itself, configured:
    `mlflow=MLflowLogger(bundle=...)`. `checkpointing` takes a folder or a `Checkpointing`, never `True`:
    nothing is written where it was not asked.

    `mlflow="auto"` (the default) adds the logger only when MLflow is installed, and the logger itself
    stays silent unless a run is active when the fit begins: the same notebook runs with or without a
    tracking server. `mlflow=True` insists on a run; `mlflow=False` leaves MLflow out. `mlflow_params` and
    `mlflow_tags` configure the logger built here; a logger given whole brings its own.

    `checks=True` adds `ModelChecks` with its defaults; give it configured for more:
    `checks=ModelChecks(stop=True)`. It needs the `checks` extra, and runs torchtest2 on the first batch of
    every fit; off unless asked for.

    The model checks come first, so what they find is said before the progress panel starts. The MLflow
    logger comes last: in a search it closes the trial's run when the fit ends, and the curves are logged
    before that.
    """
    if isinstance(mlflow, MLflowLogger) and (mlflow_params is not None or mlflow_tags is not None):
        raise TypeError(
            "mlflow_params and mlflow_tags configure the logger default_stack builds; "
            "give params= and tags= to your MLflowLogger instead"
        )
    if isinstance(checkpointing, bool):
        raise TypeError("checkpointing takes the folder to write in, or a Checkpointing; None leaves it out")
    if not isinstance(checks, bool | ModelChecks):
        raise TypeError(f"checks is True, False or a ModelChecks; got {checks!r}")
    callbacks: list[Callback] = []
    if isinstance(checks, ModelChecks):
        callbacks.append(checks)
    elif checks:
        callbacks.append(ModelChecks())
    if progress:
        callbacks.append(RichProgress())
    if plot:
        callbacks.append(HistoryPlot(save_dir=plot_dir, log_to_mlflow=_plot_to_mlflow(mlflow)))
    if isinstance(checkpointing, Checkpointing):
        callbacks.append(checkpointing)
    elif checkpointing is not None:
        callbacks.append(Checkpointing(checkpointing))
    if isinstance(mlflow, MLflowLogger):
        callbacks.append(mlflow)
    elif mlflow is True or (mlflow == "auto" and is_installed("mlflow")):
        callbacks.append(MLflowLogger(params=mlflow_params, tags=mlflow_tags, required=mlflow is True))
    return callbacks


def _plot_to_mlflow(mlflow: bool | Literal["auto"] | MLflowLogger) -> bool | Literal["auto"]:
    """The curves go to MLflow when the logger does: always with a logger that insists on a run."""
    if isinstance(mlflow, MLflowLogger):
        return True if mlflow.required else "auto"
    return mlflow
