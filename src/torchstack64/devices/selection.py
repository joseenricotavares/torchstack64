from __future__ import annotations

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from torchstack64.core import DeviceUnavailableError, require
from torchstack64.devices.hardware import best_available, why_unavailable

if TYPE_CHECKING:
    import torch

ENV_VAR = "TORCHSTACK64_DEVICE"
AUTO = "auto"

_DEVICE_NAME = re.compile(r"^(?:auto|cpu|mps|(?:cuda|xpu)(?::\d+)?)$")

_process_default: str | None = None
_scoped: ContextVar[str | None] = ContextVar("torchstack64_device", default=None)


def validate_device_name(device: str, *, source: str = "device") -> str:
    """Returns `device` if it is a name this library understands; raises `ValueError` otherwise."""
    name = str(device).strip().lower()
    if not _DEVICE_NAME.match(name):
        raise ValueError(
            f"{source} must be 'auto', 'cpu', 'mps', 'cuda', 'cuda:<index>', 'xpu' or 'xpu:<index>'; "
            f"got {device!r}"
        )
    return name


def set_device(device: str | None) -> None:
    """Sets the device the whole process uses when a call is not given one. `None` goes back to the
    environment variable, or to `"auto"`."""
    global _process_default
    _process_default = None if device is None else validate_device_name(device)


@contextmanager
def use_device(device: str) -> Iterator[str]:
    """Uses `device` for everything inside the `with` block, then goes back to what was there."""
    token = _scoped.set(validate_device_name(device))
    try:
        yield current_device()
    finally:
        _scoped.reset(token)


def current_device(device: str | None = None) -> str:
    """The concrete device name to use now, with `"auto"` replaced by what this machine has (`"cuda:0"`,
    `"mps"` or `"cpu"`). It comes from the first of these that is set: `device`, the innermost
    `use_device` block, `set_device`, the environment variable, `"auto"`."""
    if device is not None:
        name = validate_device_name(device)
    elif (scoped := _scoped.get()) is not None:
        name = scoped
    elif _process_default is not None:
        name = _process_default
    elif from_env := os.environ.get(ENV_VAR, "").strip():
        name = validate_device_name(from_env, source=f"the environment variable {ENV_VAR}")
    else:
        name = AUTO
    return best_available() if name == AUTO else name


def resolve_torch_device(device: str | torch.device | None = None) -> torch.device:
    """The `torch.device` to use: `device`, or the library's default; and a clear error if this machine
    does not have it."""
    require("torch", extra="training", purpose="Resolving a torch device")
    import torch

    resolved = device if isinstance(device, torch.device) else torch.device(current_device(device))
    problem = why_unavailable(resolved)
    if problem is not None:
        raise DeviceUnavailableError(
            f"device {str(resolved)!r} was asked for, but {problem}", device=str(resolved)
        )
    return resolved
