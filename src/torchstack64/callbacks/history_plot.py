"""The training curves of a fit: `training_curves` draws them as a matplotlib `Figure` without `pyplot`,
and `HistoryPlot` draws them when a fit ends."""

from __future__ import annotations

import io
import logging
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from torchstack64.callbacks.base import Callback
from torchstack64.core import require, warn_once

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from torchstack64.training.results import FitResult
    from torchstack64.training.trainer import Trainer

logger = logging.getLogger(__name__)


class HistoryPlot(Callback):
    """Draws the training and validation losses and the monitored metric, epoch by epoch.

    In a notebook the curves show in the cell when the fit ends (`display="auto"`); `display=True` shows
    them wherever IPython can, and `False` never. The figure is also kept in `.figure`.
    """

    def __init__(
        self,
        *,
        save_dir: str | Path | None = None,
        metrics: Sequence[str] | None = None,
        log_to_mlflow: bool | Literal["auto"] = "auto",
        on_figure: Callable[[Figure], None] | None = None,
        display: bool | Literal["auto"] = "auto",
        title: str = "Training History",
        dpi: int = 150,
    ) -> None:
        require("matplotlib", extra="plots", purpose="HistoryPlot")
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self.metrics = list(metrics) if metrics is not None else None
        self.log_to_mlflow = log_to_mlflow
        self.on_figure = on_figure
        self.display = display
        self.title = title
        self.dpi = dpi
        self.figure: Figure | None = None

    def on_train_end(self, trainer: Trainer[Any], result: FitResult) -> None:
        history = result.history
        if not len(history):
            return
        metrics = self.metrics
        if metrics is None:
            name = trainer.config.monitor.name
            metrics = [name] if name != "val_loss" and name in history.columns else []
        figure = training_curves(history, metrics, title=self.title)
        self.figure = figure
        if self.on_figure is not None:
            self.on_figure(figure)
        if self.display is True or (self.display == "auto" and _in_a_notebook()):
            _show(figure)
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            figure.savefig(self.save_dir / "training_curves.png", dpi=self.dpi, bbox_inches="tight")
            history.to_csv(self.save_dir / "history.csv")
        if self._should_log():
            self._log(figure, result)

    def _should_log(self) -> bool:
        if self.log_to_mlflow is False:
            return False
        if self.log_to_mlflow == "auto":
            mlflow = sys.modules.get("mlflow")
            if mlflow is None:
                return False
        else:
            mlflow = require("mlflow", extra="mlflow", purpose="HistoryPlot(log_to_mlflow=True)")
        try:
            active = mlflow.active_run() is not None
        except Exception:
            active = False
        if not active and self.log_to_mlflow is True:
            warn_once(logger, "HistoryPlot was asked to log to MLflow, but no run is active")
        return active

    def _log(self, figure: Figure, result: FitResult) -> None:
        mlflow = sys.modules["mlflow"]
        with tempfile.TemporaryDirectory(prefix="torchstack64-plot-", ignore_cleanup_errors=True) as folder:
            figure.savefig(Path(folder) / "training_curves.png", dpi=self.dpi, bbox_inches="tight")
            result.history.to_csv(Path(folder) / "history.csv")
            mlflow.log_artifacts(folder, artifact_path="plots")


def _in_a_notebook() -> bool:
    """Whether this runs in a notebook's kernel (Jupyter, VS Code), where a cell can show an image."""
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython is not None else None
    return getattr(shell, "kernel", None) is not None


def _show(figure: Figure) -> None:
    """The figure as a PNG image in the cell. IPython has no image of its own for a figure drawn without
    `pyplot`, unless the notebook turned matplotlib's inline backend on."""
    try:
        from IPython.display import Image, display
    except ImportError:
        warn_once(logger, "HistoryPlot(display=True) needs IPython (a notebook); the figure is in .figure")
        return
    image = io.BytesIO()
    figure.savefig(image, format="png", bbox_inches="tight")
    display(Image(image.getvalue()))


def training_curves(
    history: Any,
    metrics: Sequence[str] | None = None,
    *,
    title: str = "Training History",
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """The training and validation loss per epoch on the left axis, and each of `metrics` on the right.

    `history` is a `TrainingHistory` (or a list of per-epoch dicts). Without `metrics`, every validation
    column other than the loss is drawn. The figure is built with `matplotlib.figure.Figure`, so it never
    changes pyplot's backend or list of open figures; `HistoryPlot` shows it in a notebook as an image.
    """
    require("matplotlib", extra="plots", purpose="training_curves")
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    entries: list[Mapping[str, float]] = list(getattr(history, "entries", history))
    columns: dict[str, None] = {}
    for entry in entries:
        columns.update(dict.fromkeys(entry))
    if metrics is None:
        metrics = [name for name in columns if name.startswith("val_") and name != "val_loss"]
    epochs = [int(entry.get("epoch", index + 1)) for index, entry in enumerate(entries)]

    width = min(max(8.0, len(entries) * 0.25), 20.0)
    figure = Figure(figsize=figsize or (width, 4.0), layout="tight")
    loss_axis = figure.add_subplot()
    style: dict[str, Any] = {"linewidth": 2, "marker": "o", "markersize": 3}
    for name, label, color in (
        ("train_loss", "Train loss", "tab:blue"),
        ("val_loss", "Validation loss", "tab:cyan"),
    ):
        if name in columns:
            loss_axis.plot(
                epochs,
                [entry.get(name, float("nan")) for entry in entries],
                label=label,
                color=color,
                **style,
            )
    loss_axis.set(title=title, xlabel="Epoch", ylabel="Loss")
    loss_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    loss_axis.grid(True, alpha=0.4)
    lines = list(loss_axis.get_lines())
    present = [name for name in metrics if name in columns]
    if present:
        metric_axis = loss_axis.twinx()
        palette = ["tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
        for index, name in enumerate(present):
            values = [entry.get(name, float("nan")) for entry in entries]
            metric_axis.plot(epochs, values, label=name, color=palette[index % len(palette)], **style)
        metric_axis.set_ylabel(present[0] if len(present) == 1 else "Metric")
        lines += list(metric_axis.get_lines())
    if lines:
        loss_axis.legend(lines, [str(line.get_label()) for line in lines], loc="best")
    return figure
