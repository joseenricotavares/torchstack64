"""What the loop gathers while it runs: the means of the logged values, the predictions of a
validation pass, and how many examples a batch had.

An epoch is hundreds of batches, and the task returns only a little for each: a loss, some predictions,
some targets (a `Step`). The rest of the system (the history plot, the progress bar, the monitor that
picks the best checkpoint, the metrics) wants one result per epoch. These pieces turn what each batch
returns into it:

- `RunningMeans`: the mean of each logged number over the epoch (the loss, a learning rate, ...).
- `PredictionCollector`: every prediction and target of a validation pass, kept together so a metric
  can be computed over the whole set.
- `batch_size_of`: how many examples a batch had, so that a smaller last batch does not weigh as much
  as a full one.

Everything here counts batches, not optimization steps: with gradient accumulation several batches make
one optimization step, and these pieces still see each of them. They only do the bookkeeping (add, join,
count). What to gather, and when, is up to the trainer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from torchstack64.training.results import Predictions


class RunningMeans:
    """Means of named values over an epoch, summed on the device: one GPU wait per name, at the end.

    Each call to `add` is one batch, and every batch counts the same: this is the plain mean of the
    per-batch values, not weighted by the number of examples in each. (The validation loss is weighted,
    by the trainer, with `batch_size_of`.)

    The sums stay on the device because calling `.item()` after every batch would make the CPU wait for
    the GPU each time. Here that wait happens once per name, in `means`, when the epoch is over.
    """

    def __init__(self) -> None:
        self._sums: dict[str, torch.Tensor | float] = {}
        self._counts: dict[str, int] = {}

    def add(self, values: Mapping[str, torch.Tensor | float]) -> None:
        """Count one batch: fold each value into the running sum of its name.

        A tensor becomes a scalar mean first and stays on the device; a number is added as it is.
        """
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().float().mean()
            current = self._sums.get(name)
            self._sums[name] = value if current is None else current + value
            self._counts[name] = self._counts.get(name, 0) + 1

    def means(self) -> dict[str, float]:
        """The mean of every name so far, as plain floats. This is where the GPU wait happens."""
        result: dict[str, float] = {}
        for name, total in self._sums.items():
            value = total.item() if isinstance(total, torch.Tensor) else float(total)
            result[name] = value / self._counts[name]
        return result


class PredictionCollector:
    """Gathers the `Step`s of a validation or prediction pass into one `Predictions`, on the CPU.

    Metrics such as accuracy, F1 or AUC cannot be computed batch by batch and then averaged: they need
    the whole set of predictions and targets. So the outputs of each batch are kept as they come, and
    `result` joins them at the end.

    Floating outputs are kept as float32: a bf16 tensor cannot become a NumPy array, and the metrics
    downstream (scikit-learn, a project's own) expect ordinary floats.

    Every batch must return the same named outputs. Otherwise there would be nothing to join, and `add`
    says so at once instead of letting `torch.cat` fail later.
    """

    def __init__(self) -> None:
        self._outputs: dict[str, list[torch.Tensor]] = {}
        self._targets: list[torch.Tensor] = []
        self._ids: list[Any] = []
        self._has_ids = False

    def add(
        self,
        preds: torch.Tensor | Mapping[str, torch.Tensor] | None,
        targets: torch.Tensor | None,
        ids: torch.Tensor | Sequence[Any] | None,
    ) -> None:
        """Keep the outputs of one batch.

        A single tensor is stored under `Predictions.SINGLE`; a mapping keeps its names. Targets and ids
        are optional: a batch that has none adds nothing.
        """
        if preds is not None:
            named = {Predictions.SINGLE: preds} if isinstance(preds, torch.Tensor) else dict(preds)
            if self._outputs and set(named) != set(self._outputs):
                raise ValueError(
                    f"every batch must return the same outputs:{sorted(self._outputs)} vs {sorted(named)}"
                )
            for name, tensor in named.items():
                self._outputs.setdefault(name, []).append(self._to_cpu(tensor))
        if targets is not None:
            self._targets.append(self._to_cpu(targets))
        if ids is not None:
            self._has_ids = True
            self._ids.extend(ids.tolist() if isinstance(ids, torch.Tensor) else list(ids))

    def result(self) -> Predictions:
        """Join every batch into one `Predictions`. `targets` and `ids` are None if no batch gave any."""
        return Predictions(
            outputs={name: torch.cat(parts) for name, parts in self._outputs.items()},
            targets=torch.cat(self._targets) if self._targets else None,
            ids=self._ids if self._has_ids else None,
        )

    @staticmethod
    def _to_cpu(tensor: torch.Tensor) -> torch.Tensor:
        """Detached, at least 1-d (so a scalar can be joined with `torch.cat`), floats as float32, and on
        the CPU."""
        tensor = torch.atleast_1d(tensor.detach())
        if tensor.is_floating_point():
            tensor = tensor.float()
        return tensor.to("cpu")


def batch_size_of(
    targets: torch.Tensor | None, preds: torch.Tensor | Mapping[str, torch.Tensor] | None
) -> int:
    """How many examples a batch had, to weight its loss in the epoch's mean.

    The last batch of a loader is often smaller than the rest: 1000 examples in batches of 64 leave one
    of 40. The loss of a batch is a mean over its own examples, so a plain mean of the losses would count
    that small batch as much as a full one. Weighting each loss by this count gives the mean over the
    examples.

    The size is the first dimension of the targets, else of the predictions (a tensor, or the first
    tensor of a mapping) that the task returned for the batch. With neither, the batch counts as one.
    """
    if isinstance(targets, torch.Tensor) and targets.dim() > 0:
        return int(targets.shape[0])
    if isinstance(preds, torch.Tensor) and preds.dim() > 0:
        return int(preds.shape[0])
    if isinstance(preds, Mapping):
        for tensor in preds.values():
            if isinstance(tensor, torch.Tensor) and tensor.dim() > 0:
                return int(tensor.shape[0])
    return 1
