"""The random generators a run depends on, in one place: seeding them, and saving and restoring them.

They are Python's `random`, NumPy's (when it is installed) and PyTorch's, on the CPU and on every
accelerator the machine has (CUDA, XPU, MPS), plus the generator a data loader was given of its own
(`DataLoader(generator=...)`)
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from functools import partial
from types import ModuleType
from typing import Any

import torch

from torchstack64.core import is_installed

_Generator = tuple[
    Callable[[], Any], Callable[[Any], object]
]  # how to read a generator's state, and put it back


def _numpy() -> ModuleType | None:
    if not is_installed("numpy"):
        return None
    import numpy

    return numpy


def seed_everything(seed: int) -> torch.Generator:
    """Seeds Python's `random`, NumPy (if installed) and PyTorch on every device, and returns a
    `torch.Generator` seeded the same way, for `DataLoader(generator=...)`.
    """
    random.seed(seed)
    if (numpy := _numpy()) is not None:
        numpy.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


class Randomness:
    """The random generators of a fit, saved and put back together.

    `loaders` are the fit's data loaders by name. Those that were given a generator of their own
    (`DataLoader(generator=...)`) have it saved too; one without draws from PyTorch's global generator,
    which is saved anyway.

    The state is made of tensors and plain Python values, so it survives `torch.save` and loading with
    `weights_only=True`.
    """

    def __init__(self, loaders: Mapping[str, object] | None = None) -> None:
        self.loaders = dict(loaders or {})

    def state_dict(self) -> dict[str, Any]:
        """Every random generator the next epoch reads, by name."""
        return {name: read() for name, (read, _) in self._sources().items()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Puts back what `state_dict` took. A generator in the state that this machine or this fit does
        not have (an accelerator, a loader's) is skipped, so a fit can resume on another machine."""
        for name, (_, put) in self._sources().items():
            if name in state:
                put(state[name])

    def _sources(self) -> dict[str, _Generator]:
        """How to read and put back each generator that this machine and this fit have, by name."""
        sources: dict[str, _Generator] = {
            "python": (random.getstate, self._set_python_state),
            "torch": (torch.get_rng_state, torch.set_rng_state),
        }
        sources.update(self._accelerator_generators())
        if (numpy := _numpy()) is not None:
            sources["numpy"] = (partial(self._numpy_state, numpy), partial(self._set_numpy_state, numpy))
        for name, loader in self.loaders.items():
            if (generator := self._own_generator(loader)) is not None:
                sources[f"loader:{name}"] = (generator.get_state, generator.set_state)
        return sources

    @staticmethod
    def _accelerator_generators() -> dict[str, _Generator]:
        """The generator of each accelerator this machine has, by name.

        `torch.manual_seed` already seeds every accelerator; it is saving and restoring that has to ask
        each one, because each has its own functions for it.
        """
        found: dict[str, _Generator] = {}
        if torch.cuda.is_available():
            found["cuda"] = (torch.cuda.get_rng_state_all, torch.cuda.set_rng_state_all)
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            found["xpu"] = (torch.xpu.get_rng_state_all, torch.xpu.set_rng_state_all)
        if torch.backends.mps.is_available():
            found["mps"] = (torch.mps.get_rng_state, torch.mps.set_rng_state)
        return found

    @staticmethod
    def _own_generator(loader: object) -> torch.Generator | None:
        """The generator a data loader was given (`DataLoader(generator=...)`), if any.

        A loader without one draws from PyTorch's global generator, which is saved already.
        """
        generator = getattr(loader, "generator", None)
        return generator if isinstance(generator, torch.Generator) else None

    @staticmethod
    def _set_python_state(state: Any) -> None:
        random.setstate(Randomness._as_tuple(state))

    @staticmethod
    def _as_tuple(value: Any) -> Any:
        """`random.setstate` wants tuples, and a saved state comes back from disk as lists."""
        if isinstance(value, list | tuple):
            return tuple(Randomness._as_tuple(item) for item in value)
        return value

    @staticmethod
    def _numpy_state(numpy: ModuleType) -> dict[str, Any]:
        kind, keys, position, has_gauss, cached = numpy.random.get_state()
        return {
            "kind": str(kind),
            "keys": torch.from_numpy(numpy.asarray(keys, dtype=numpy.int64)),
            "position": int(position),
            "has_gauss": int(has_gauss),
            "cached": float(cached),
        }

    @staticmethod
    def _set_numpy_state(numpy: ModuleType, saved: Mapping[str, Any]) -> None:
        numpy.random.set_state(
            (
                saved["kind"],
                saved["keys"].numpy().astype(numpy.uint32),
                saved["position"],
                saved["has_gauss"],
                saved["cached"],
            )
        )
