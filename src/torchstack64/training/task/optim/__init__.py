"""Everything a task needs to set up learning, one question per module."""

from torchstack64.training.task.optim.optimization import build_optimization
from torchstack64.training.task.optim.schedules import linear_warmup

__all__ = [
    "build_optimization",
    "linear_warmup",
]
