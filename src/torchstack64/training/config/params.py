"""A configuration as flat parameters: what a fit records of the dataclasses that set it up."""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Mapping
from pathlib import PurePath
from typing import Any

ParamValue = str | int | float | bool


def flatten_params(obj: Any, prefix: str = "") -> dict[str, ParamValue]:
    """Turns a configuration (dataclasses, mappings, enums, plain values) into flat parameters.

    `FitConfig(monitor=Monitor(F1Metric("macro"), "max"))` becomes `{"epochs": 30, "monitor.mode":
    "max", "monitor.metric.average": "macro", ...}`. The dataclass is the only description of the
    configuration: there is no second list of parameters to keep in sync by hand.
    """
    flat: dict[str, ParamValue] = {}
    _flatten(obj, prefix, flat)
    return flat


def _flatten(obj: Any, key: str, flat: dict[str, ParamValue]) -> None:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            _flatten(getattr(obj, field.name), _join(key, field.name), flat)
        return
    if isinstance(obj, Mapping):
        for name, value in obj.items():
            _flatten(value, _join(key, str(name)), flat)
        return
    flat[key or "value"] = _scalar(obj)


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _scalar(value: Any) -> ParamValue:
    if isinstance(value, enum.Enum):
        value = value.value
    if isinstance(value, bool | int | float | str):
        return value
    if value is None:
        return "None"
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, type) or callable(value) and hasattr(value, "__qualname__"):
        return f"{getattr(value, '__module__', '')}.{value.__qualname__}".lstrip(".")
    if isinstance(value, list | tuple | set | frozenset):
        return repr(list(value) if isinstance(value, set | frozenset) else value)
    return type(value).__name__
