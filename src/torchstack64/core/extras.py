"""Optional dependencies, imported where they are used and explained when they are missing."""

from __future__ import annotations

import importlib
from types import ModuleType

from torchstack64.core.errors import MissingExtraError


def require(module: str, *, extra: str, purpose: str | None = None) -> ModuleType:
    """Imports `module`, or raises `MissingExtraError` naming the extra that installs it.

    A missing module *inside* an installed package (a broken install) is a different problem, and
    keeps its own `ModuleNotFoundError`.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        missing_root = (error.name or "").split(".")[0]
        if missing_root and missing_root != module.split(".")[0]:
            raise
        raise MissingExtraError(module.split(".")[0], extra=extra, purpose=purpose) from error


def is_installed(module: str) -> bool:
    """Whether `module` can be imported, without importing it."""
    import importlib.util
    import sys

    if module in sys.modules:
        return sys.modules[module] is not None
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False
