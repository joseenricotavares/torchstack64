"""Moving a batch to the device, whatever shape the batch has."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import torch


def to_device(obj: Any, device: torch.device | str, *, non_blocking: bool | None = None) -> Any:
    """Moves every tensor inside `obj` to `device`, and leaves everything else as it is.

    It walks dicts, lists, tuples (named ones too) and dataclasses, and calls `.to(device)` on any other
    object that has it (a tokenizer's `BatchEncoding`). Identifiers, strings and numbers pass through.
    """
    device = torch.device(device)
    if non_blocking is None:
        non_blocking = device.type in ("cuda", "xpu")
    return _move(obj, device, non_blocking)


def _move(obj: Any, device: torch.device, non_blocking: bool) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        changes = {
            f.name: _move(getattr(obj, f.name), device, non_blocking)
            for f in dataclasses.fields(obj)
            if f.init
        }
        return dataclasses.replace(obj, **changes)
    if isinstance(obj, tuple):
        moved = [_move(item, device, non_blocking) for item in obj]
        return type(obj)(*moved) if hasattr(obj, "_fields") else tuple(moved)
    if isinstance(obj, list):
        return [_move(item, device, non_blocking) for item in obj]
    # An object that moves itself is moved by its own `.to`, so this comes before the plain mappings:
    # a tokenizer's BatchEncoding is a mapping too.
    if not isinstance(obj, dict | str | bytes) and callable(getattr(obj, "to", None)):
        return obj.to(device)
    if isinstance(obj, Mapping):
        moved_items = {key: _move(value, device, non_blocking) for key, value in obj.items()}
        try:
            return type(obj)(moved_items)  # type: ignore[call-arg]  # a dict subclass keeps its type
        except TypeError:
            return moved_items
    return obj
