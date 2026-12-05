"""The trainer, which saves and resumes a fit, what it keeps while it runs (the state of the fit, the
callbacks it calls, the meters of an epoch), and the contracts it trades with a task."""

from torchstack64.training.trainer.contracts import FitPlan, Optimization, Step, StepContext
from torchstack64.training.trainer.state import FitState
from torchstack64.training.trainer.trainer import Trainer

__all__ = ["FitPlan", "FitState", "Optimization", "Step", "StepContext", "Trainer"]
