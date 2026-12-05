from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from torchstack64.core import require

if TYPE_CHECKING:
    from optuna.distributions import BaseDistribution
    from optuna.pruners import BasePruner

PARTS = ("model", "task", "fit")  # what a name of the space starts with


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchConfig:
    """What a search varies, and in how many fits.

    - `space`: the name of each value to vary, and where it may go: a list of options, or an Optuna
      distribution for a range (`FloatDistribution(1e-4, 1e-2, log=True)`). The names are the ones a fit
      records, `task.optim.lr` or `fit.clip_grad_norm`, and `model.<argument>` for an argument of the
      network's class, or of the function that builds it.
    - `n_trials`: how many fits a search runs.
    - `pruner`: what gives a trial up early; `None` is Optuna's default, the median rule.

    Score the trials by a metric, not by the loss, when the search varies the loss itself: the scores of
    two losses are not comparable.
    """

    space: Mapping[str, list[Any] | BaseDistribution]
    n_trials: int = 20
    pruner: BasePruner | None = None

    def __post_init__(self) -> None:
        distributions = require("optuna.distributions", extra="optuna", purpose="SearchConfig")
        if not self.space:
            raise ValueError("space is empty: name at least one value to vary")
        if self.n_trials < 1:
            raise ValueError(f"n_trials must be at least 1; got {self.n_trials}")
        for name, values in self.space.items():
            part, _, path = name.partition(".")
            if part not in PARTS or not path:
                raise ValueError(f"{name!r}: a name starts with 'model.', 'task.' or 'fit.'")
            if not isinstance(values, list | distributions.BaseDistribution):
                raise ValueError(
                    f"{name}: give a list of options, or a distribution for a range, such as "
                    f"FloatDistribution(1e-4, 1e-2, log=True); got {values!r}"
                )
