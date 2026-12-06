"""How a fit trades numeric precision for speed: one small class per precision.

`Fp32` is full precision and does nothing special. `Bf16` runs the forward pass in bfloat16. `Fp16` does
the same in float16 and adds a gradient scaler, because float16 gradients can be too small to exist and
underflow to zero. A `Runtime` holds one of these and never asks which it is.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Protocol

import torch

from torchstack64.training.config import PRECISIONS, Precision


class PrecisionPolicy(Protocol):
    """What a `Runtime` asks of a precision."""

    @property
    def scaler(self) -> torch.amp.GradScaler | None:
        """The gradient scaler, for the precisions that have one."""
        ...

    def autocast(self) -> AbstractContextManager[Any]:
        """Runs the forward pass in this precision."""
        ...

    def backward(self, loss: torch.Tensor) -> None:
        """Back-propagates `loss`, scaled first when the precision needs it."""
        ...

    def unscale(self, optimizer: torch.optim.Optimizer) -> None:
        """Brings the gradients back to their true size, which clipping needs and a scaled gradient is not."""
        ...

    def step(self, optimizer: torch.optim.Optimizer) -> bool:
        """Applies the gradients. Returns False when the update was skipped."""
        ...

    def state_dict(self) -> dict[str, Any] | None:
        """What a resumed fit needs from this precision, or `None` when it needs nothing."""
        ...

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None: ...


class Fp32:
    """Full precision: the forward pass runs as written, and there is nothing to scale."""

    @property
    def scaler(self) -> torch.amp.GradScaler | None:
        return None

    def autocast(self) -> AbstractContextManager[Any]:
        return nullcontext()

    def backward(self, loss: torch.Tensor) -> None:
        loss.backward()

    def unscale(self, optimizer: torch.optim.Optimizer) -> None:
        pass

    def step(self, optimizer: torch.optim.Optimizer) -> bool:
        optimizer.step()
        return True

    def state_dict(self) -> dict[str, Any] | None:
        return None

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None:
        pass


class Bf16(Fp32):
    """The forward pass in bfloat16. It has float32's range, so gradients do not underflow and no scaler
    is needed."""

    def __init__(self, device: torch.device) -> None:
        if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("this GPU has no native bf16; use precision='fp16' (with its gradient scaler)")
        self._device_type = device.type

    def autocast(self) -> AbstractContextManager[Any]:
        return torch.autocast(self._device_type, dtype=torch.bfloat16)


class Fp16(Fp32):
    """The forward pass in float16, with a gradient scaler.

    The loss is scaled up before the backward pass, so small gradients survive, and the gradients are
    scaled back down before they are clipped or applied. A gradient that overflows to inf or NaN makes
    the scaler skip that update and lower its scale.
    """

    def __init__(self, device: torch.device) -> None:
        self._device_type = device.type
        self._scaler = torch.amp.GradScaler(device.type)

    @property
    def scaler(self) -> torch.amp.GradScaler:
        return self._scaler

    def autocast(self) -> AbstractContextManager[Any]:
        return torch.autocast(self._device_type, dtype=torch.float16)

    def backward(self, loss: torch.Tensor) -> None:
        self._scaler.scale(loss).backward()

    def unscale(self, optimizer: torch.optim.Optimizer) -> None:
        self._scaler.unscale_(optimizer)

    def step(self, optimizer: torch.optim.Optimizer) -> bool:
        """Returns False when the scaler skipped the update because a gradient was inf or NaN (it then
        lowers the scale and tries again on the next step)."""
        scale_before = self._scaler.get_scale()
        self._scaler.step(optimizer)
        self._scaler.update()
        return self._scaler.get_scale() >= scale_before

    def state_dict(self) -> dict[str, Any] | None:
        return self._scaler.state_dict()

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None:
        if state:
            self._scaler.load_state_dict(dict(state))


def policy_for(precision: Precision, device: torch.device) -> PrecisionPolicy:
    """The policy of `precision` on `device`; `ValueError` for a name that is not one of the three."""
    if precision == "fp32":
        return Fp32()
    if precision == "bf16":
        return Bf16(device)
    if precision == "fp16":
        return Fp16(device)
    raise ValueError(f"precision must be one of {PRECISIONS}; got {precision!r}")
