from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from torchstack64.core import configure_logging as _configure_logging
from torchstack64.devices import current_device, set_device, use_device

try:
    __version__ = version("torchstack64")
except PackageNotFoundError:  # a source tree that was never installed
    __version__ = "0.0.0"

# Python runs this file before any submodule, so the policy is in place before any record is made.
_configure_logging()

_LAZY_NAMES = {
    "Trainer": "torchstack64.training",
    "FitConfig": "torchstack64.training",
    "SupervisedTask": "torchstack64.training",
    "OptimConfig": "torchstack64.training",
    "Monitor": "torchstack64.training",
    "SearchConfig": "torchstack64.training",
    "Tuner": "torchstack64.training",
    "BundlePredictor": "torchstack64.artifacts",
    "LabelSchema": "torchstack64.core",
    "LabeledData": "torchstack64.data",
    "PreparedData": "torchstack64.data",
    "TorchClassifier": "torchstack64.artifacts",
    "TorchPredictor": "torchstack64.artifacts",
    "load_trusted_predictor": "torchstack64.artifacts",
    "save_bundle": "torchstack64.artifacts",
    "default_stack": "torchstack64.callbacks",
}
_SUBMODULES = {
    "artifacts",
    "callbacks",
    "core",
    "data",
    "devices",
    "metrics",
    "training",
    "utils",
}

__all__ = [
    "BundlePredictor",
    "FitConfig",
    "LabelSchema",
    "LabeledData",
    "Monitor",
    "OptimConfig",
    "PreparedData",
    "SearchConfig",
    "SupervisedTask",
    "TorchClassifier",
    "TorchPredictor",
    "Trainer",
    "Tuner",
    "__version__",
    "current_device",
    "default_stack",
    "load_trusted_predictor",
    "save_bundle",
    "set_device",
    "use_device",
]

if TYPE_CHECKING:  # what type checkers and editors see; at runtime these arrive through __getattr__
    from torchstack64.artifacts import (
        BundlePredictor,
        TorchClassifier,
        TorchPredictor,
        load_trusted_predictor,
        save_bundle,
    )
    from torchstack64.callbacks import default_stack
    from torchstack64.core import LabelSchema
    from torchstack64.data import LabeledData, PreparedData
    from torchstack64.training import (
        FitConfig,
        Monitor,
        OptimConfig,
        SearchConfig,
        SupervisedTask,
        Trainer,
        Tuner,
    )


def __getattr__(name: str) -> object:
    if name in _LAZY_NAMES:
        return getattr(importlib.import_module(_LAZY_NAMES[name]), name)
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_NAMES, *_SUBMODULES})
