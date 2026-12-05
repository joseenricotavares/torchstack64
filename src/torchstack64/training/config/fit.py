from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from torchstack64.devices import validate_device_name
from torchstack64.training.config.monitor import Monitor

Precision = Literal["fp32", "bf16", "fp16"]
PRECISIONS: tuple[str, ...] = ("fp32", "bf16", "fp16")
KeepBest = Literal["cpu", "device"]


@dataclass(frozen=True, slots=True, kw_only=True)
class FitConfig:
    """How to run the loop.

    - `epochs`: how many passes over the training data, at most.
    - `monitor`: what picks the best epoch and decides early stopping (the validation loss by default).
    - `early_stopping_patience`: epochs without improvement before stopping; `None` runs every epoch.
    - `precision`: `"fp32"`, or mixed precision with `"bf16"` (no scaler needed) or `"fp16"` (with a
      gradient scaler).
    - `accumulate`: micro-batches whose gradients add up before each optimization step.
    - `clip_grad_norm`: the largest gradient norm allowed before each optimization step; `None` does not clip.
    - `device`: `None` uses the library's default device (`torchstack64.set_device`, `"auto"`).
    - `seed`: seeds Python, NumPy and PyTorch at the start of the fit; `None` leaves them alone.
    - `keep_best`: where the best epoch's weights wait for the end of the fit. `"cpu"` costs no GPU
      memory; `"device"` keeps a second copy of the model on the GPU.
    """

    epochs: int = 30
    monitor: Monitor = field(default_factory=Monitor.val_loss)
    early_stopping_patience: int | None = 5
    precision: Precision = "fp32"
    accumulate: int = 1
    clip_grad_norm: float | None = None
    device: str | None = None
    seed: int | None = None
    keep_best: KeepBest = "cpu"

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be at least 1; got {self.epochs}")
        if not isinstance(self.monitor, Monitor):
            raise ValueError(f"monitor must be a Monitor; got {type(self.monitor).__name__}")
        if self.early_stopping_patience is not None and self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be at least 1, or None to never stop early")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}; got {self.precision!r}")
        if self.accumulate < 1:
            raise ValueError(f"accumulate must be at least 1; got {self.accumulate}")
        if self.clip_grad_norm is not None and not (
            self.clip_grad_norm > 0 and math.isfinite(self.clip_grad_norm)
        ):
            raise ValueError(f"clip_grad_norm must be a positive number, or None; got {self.clip_grad_norm}")
        if self.device is not None:
            validate_device_name(self.device)
        if self.keep_best not in ("cpu", "device"):
            raise ValueError(f"keep_best must be 'cpu' or 'device'; got {self.keep_best!r}")
