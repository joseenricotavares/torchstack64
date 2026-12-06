"""Shortcuts for the setup around a fit: the library's log shown in a notebook, an MLflow store, and the runs
a series of fits leaves in it.

Each helper does what a notebook would otherwise write by hand, and returns the outside library's own
objects (a `logging.Handler`, an MLflow `Experiment` or `Run`), so the code after it is plain `logging` or
MLflow. None of them is the only way: the callbacks work the same without them. MLflow is imported when a
helper is called, not when this package is.
"""

from torchstack64.utils.logging import disable_console, enable_console, quiet, set_verbosity
from torchstack64.utils.mlflow import best_run, child_runs, local_experiment

__all__ = [
    "best_run",
    "child_runs",
    "disable_console",
    "enable_console",
    "local_experiment",
    "quiet",
    "set_verbosity",
]
