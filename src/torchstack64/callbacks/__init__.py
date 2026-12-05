"""Callbacks: what runs around a fit without being part of the loop. Each optional dependency is
imported by the constructor of the callback that needs it. `training_curves` draws the figure
`HistoryPlot` draws, for any history; `ModelChecks` checks the training set-up on the first batch."""

from torchstack64.callbacks.base import Callback
from torchstack64.callbacks.checkpointing import Checkpointing
from torchstack64.callbacks.history_plot import HistoryPlot, training_curves
from torchstack64.callbacks.mlflow_logger import MLflowLogger
from torchstack64.callbacks.model_checks import ModelChecks
from torchstack64.callbacks.progress import RichProgress
from torchstack64.callbacks.stack import default_stack

__all__ = [
    "Callback",
    "Checkpointing",
    "HistoryPlot",
    "MLflowLogger",
    "ModelChecks",
    "RichProgress",
    "default_stack",
    "training_curves",
]
