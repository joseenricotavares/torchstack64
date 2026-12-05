"""`SupervisedTask`: the common case in one line, and the way it reads a batch."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from torchstack64.training.config import OptimConfig
from torchstack64.training.task.optim import build_optimization
from torchstack64.training.trainer import FitPlan, Optimization, Step, StepContext


@dataclass(slots=True)
class SupervisedTask:
    """A common case in one line: batches of `(inputs, targets)` (or `(inputs, targets, ids)`), a model
    that returns what `loss_fn` expects, and one optimizer, which `optim` describes: the learning rate,
    the optimizer, the weight decay and the warm-up.

    `inputs` is passed to the model as is, or as keyword arguments when it is a dict (a tokenizer's
    output). `to_preds` turns the model's output into what the monitor's metric reads: for a classifier
    and a label metric, `lambda logits: logits.argmax(dim=1)`; for a binary scorer,
    `lambda logits: logits.sigmoid()`. Without it the raw output is kept.

    A batch is read by position, as a tuple, a list or a named tuple: `(inputs,)`, `(inputs, targets)`
    or `(inputs, targets, ids)`. Two elements are always inputs and targets. Any other shape (a dict
    that carries its labels, ids without targets, extra elements) is described by `unpack`, a function
    from the batch to `(inputs, targets, ids)` with `None` for what the batch lacks. For batches of
    `(inputs, ids)` with no labels: `unpack=lambda batch: (batch[0], None, batch[1])`.
    """

    loss_fn: Callable[[Any, Any], torch.Tensor]
    optim: OptimConfig = OptimConfig()
    to_preds: Callable[[Any], torch.Tensor] | None = None
    unpack: Callable[[Any], tuple[Any, Any, Any]] | None = None

    def configure_optimization(self, model: nn.Module, plan: FitPlan) -> Optimization:
        return build_optimization(self.optim, model.parameters(), plan)

    def training_step(self, model: nn.Module, batch: Any, ctx: StepContext) -> torch.Tensor:
        inputs, targets, _ = self._parts(batch)
        if targets is None:
            raise ValueError(self._no_targets(batch))
        return self.loss_fn(forward(model, inputs), targets)

    def validation_step(self, model: nn.Module, batch: Any, ctx: StepContext) -> Step:
        inputs, targets, ids = self._parts(batch)
        outputs = forward(model, inputs)
        loss = self.loss_fn(outputs, targets) if targets is not None else None
        return Step(loss=loss, preds=self._preds(outputs), targets=targets, ids=ids)

    def predict_step(self, model: nn.Module, batch: Any, ctx: StepContext) -> Step:
        inputs, targets, ids = self._parts(batch)
        return Step(preds=self._preds(forward(model, inputs)), targets=targets, ids=ids)

    def _preds(self, outputs: Any) -> Any:
        return self.to_preds(outputs) if self.to_preds is not None else outputs

    def _parts(self, batch: Any) -> tuple[Any, Any, Any]:
        if self.unpack is None:
            return split_batch(batch)
        parts = self.unpack(batch)
        if not isinstance(parts, tuple) or len(parts) != 3:
            raise TypeError(
                "unpack must return (inputs, targets, ids), with None for what the batch does not have; "
                f"it returned {describe_batch(parts)}"
            )
        return parts

    def _no_targets(self, batch: Any) -> str:
        if self.unpack is not None:
            return (
                f"unpack found no targets in this batch ({describe_batch(batch)}); training needs "
                "(inputs, targets, ids) with the targets set"
            )
        return (
            f"SupervisedTask trains on batches with targets, but this batch is {describe_batch(batch)}. "
            "It reads a tuple, list or named tuple of (inputs, targets) or (inputs, targets, ids) by "
            "position; for any other shape, pass unpack= a function from the batch to "
            "(inputs, targets, ids)"
        )


def split_batch(batch: Any) -> tuple[Any, Any, Any]:
    """`(inputs,)`, `(inputs, targets)` or `(inputs, targets, ids)`, as a tuple, a list or a named tuple,
    by position; anything else is the inputs alone."""
    if isinstance(batch, tuple | list):
        if len(batch) == 1:
            return batch[0], None, None
        if len(batch) == 2:
            return batch[0], batch[1], None
        if len(batch) == 3:
            return batch[0], batch[1], batch[2]
    return batch, None, None


def describe_batch(batch: Any) -> str:
    """A batch in a few words, for an error message: its type, and its length or keys."""
    name = type(batch).__name__
    if isinstance(batch, Mapping):
        keys = [str(key) for key in batch]
        shown = ", ".join(repr(key) for key in keys[:8]) + (", ..." if len(keys) > 8 else "")
        return f"a {name} with keys [{shown}]"
    if isinstance(batch, tuple | list):
        return f"a {name} of length {len(batch)}"
    return f"a {name}"


def forward(model: nn.Module, inputs: Any) -> Any:
    return model(**inputs) if isinstance(inputs, Mapping) else model(inputs)
