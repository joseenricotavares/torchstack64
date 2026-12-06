"""The device and the precision of a loop, behind one object.

The trainer runs on a `Runtime`, and a hand-written loop can use one directly. It is the one place that
knows where tensors go and in which precision the passes run; a distributed backend would plug in here,
without touching any task.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager
from typing import Any

import torch

from torchstack64.devices import resolve_torch_device
from torchstack64.training.config import Precision
from torchstack64.training.runtime.precision import policy_for
from torchstack64.training.runtime.transfer import to_device

logger = logging.getLogger(__name__)


class Runtime:
    """The device and the precision of a loop."""

    def __init__(self, device: str | torch.device | None = None, precision: Precision = "fp32") -> None:
        self.device = resolve_torch_device(device)
        self.precision = precision
        self._policy = policy_for(precision, self.device)
        logger.debug("runtime on %s with %s", self.device, precision)

    def __repr__(self) -> str:
        return f"Runtime(device={str(self.device)!r}, precision={self.precision!r})"

    @property
    def scaler(self) -> torch.amp.GradScaler | None:
        """The gradient scaler: only fp16 has one."""
        return self._policy.scaler

    def autocast(self) -> AbstractContextManager[Any]:
        """Runs the forward pass in the chosen precision; a no-op in fp32."""
        return self._policy.autocast()

    def to_device(self, obj: Any) -> Any:
        return to_device(obj, self.device)

    def backward(self, loss: torch.Tensor) -> None:
        """Back-propagates `loss`, scaled first in fp16 so small gradients do not underflow to zero."""
        self._policy.backward(loss)

    def clip(
        self, parameters: Iterable[torch.Tensor], max_norm: float | None, optimizer: torch.optim.Optimizer
    ) -> torch.Tensor | None:
        """Clips the gradients to `max_norm` and returns their norm before clipping (`None` when not
        clipping). In fp16 the gradients are unscaled first, so the true gradients are clipped."""
        if max_norm is None:
            return None
        self._policy.unscale(optimizer)
        return torch.nn.utils.clip_grad_norm_(list(parameters), max_norm)

    def step(self, optimizer: torch.optim.Optimizer) -> bool:
        """Applies the gradients. Returns False when fp16's scaler skipped the update because a gradient
        was inf or NaN."""
        return self._policy.step(optimizer)

    def state_dict(self) -> dict[str, Any]:
        return {"precision": self.precision, "scaler": self._policy.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        saved = state.get("precision")
        if saved is not None and saved != self.precision:
            logger.warning("resuming a fit saved with precision %r under precision %r", saved, self.precision)
        self._policy.load_state_dict(state.get("scaler"))
