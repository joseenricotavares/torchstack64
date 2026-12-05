"""The hooks of a fit: the moments a callback can hear about, and how the trainer calls them.

A callback is any object. For each hook it defines, a method of that name is called with the trainer
(and what the moment produced), in the order the callbacks were given; a hook it does not define is
skipped. The trainer knows the hooks by name only and imports no callback.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torchstack64.training.trainer.trainer import Trainer


class Hook(StrEnum):
    TRAIN_BEGIN = "on_train_begin"
    EPOCH_BEGIN = "on_epoch_begin"
    TRAIN_BATCH_BEGIN = "on_train_batch_begin"
    OPTIMIZATION_STEP_END = "on_optimization_step_end"
    VALIDATION_BEGIN = "on_validation_begin"
    VALIDATION_END = "on_validation_end"
    EPOCH_END = "on_epoch_end"
    TRAIN_END = "on_train_end"


def emit(trainer: Trainer[Any], hook: Hook, *args: Any) -> None:
    """Calls `hook` on every callback that defines it. The first one to raise ends the fit."""
    for callback in trainer.callbacks:
        method = getattr(callback, hook, None)
        if method is not None:
            method(trainer, *args)


def emit_all(trainer: Trainer[Any], hook: Hook, *args: Any) -> list[BaseException]:
    """Calls every callback even when one fails, and returns the errors."""
    errors: list[BaseException] = []
    for callback in trainer.callbacks:
        method = getattr(callback, hook, None)
        if method is None:
            continue
        try:
            method(trainer, *args)
        except Exception as error:
            errors.append(error)
    return errors
