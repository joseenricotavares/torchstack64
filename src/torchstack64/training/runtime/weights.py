"""A model's weights: independent copies of them, and the size of the model."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class Weights:
    """The weights of `model`.

    A copy is independent of the model: training on does not change it. `model.state_dict()` alone is not
    a copy, it holds the very tensors the model trains.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    def cpu_copy(self) -> dict[str, Any]:
        """A copy in CPU memory: it costs no GPU memory while it waits."""
        return {
            # `copy=True` matters: a tensor already on the CPU comes back from `.to("cpu")` as itself
            name: value.detach().to("cpu", copy=True) if isinstance(value, torch.Tensor) else value
            for name, value in self.model.state_dict().items()
        }

    def device_copy(self) -> dict[str, Any]:
        """A copy where the weights are (the GPU, usually)."""
        return {
            name: value.detach().clone() if isinstance(value, torch.Tensor) else value
            for name, value in self.model.state_dict().items()
        }

    def count(self) -> tuple[int, int]:
        """(all parameters, trainable parameters)."""
        total = trainable = 0
        for parameter in self.model.parameters():
            total += parameter.numel()
            if parameter.requires_grad:
                trainable += parameter.numel()
        return total, trainable
