"""What a loop runs on and with: the device and precision (`Runtime`), moving a batch to the device, the
random generators, and copies of a model's weights.

The trainer runs on these, and a hand-written loop can use them directly.
"""

from torchstack64.training.runtime.randomness import Randomness, seed_everything
from torchstack64.training.runtime.runtime import Runtime
from torchstack64.training.runtime.transfer import to_device
from torchstack64.training.runtime.weights import Weights

__all__ = [
    "Randomness",
    "Runtime",
    "Weights",
    "seed_everything",
    "to_device",
]
