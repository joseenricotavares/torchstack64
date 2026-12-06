"""Tensors on disk in safetensors: a flat table of arrays and a JSON header, and nothing to execute.

A network's weights are kept this way, apart from its structure: reading them never runs code, so they can
be read from a bundle nobody trusted yet, by a service that builds the network with its own code, and
without PyTorch at all (NumPy), by one that runs the model elsewhere (ONNX). What does run code, the
structure and the preparation written with pickle, is read only from a trusted bundle.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from torchstack64.core import require


def save_tensors(
    path: str | Path, tensors: Mapping[str, Any], *, metadata: Mapping[str, str] | None = None
) -> None:
    """Writes PyTorch tensors (or NumPy arrays) to `path`.

    Tensors that share memory, like tied input and output embeddings, are written as separate copies:
    safetensors refuses shared storage, and `load_state_dict` fills both names from the copies. Every
    array is written in C order: safetensors writes an array's memory as it is, and an array in Fortran
    order (scikit-learn keeps `coef_` so) would come back with its values in the wrong places, and no
    error.
    """
    require("safetensors", extra="safetensors", purpose="Writing tensors in safetensors")
    header = {str(k): str(v) for k, v in (metadata or {}).items()} or None
    values = list(tensors.values())
    if values and type(values[0]).__module__.split(".")[0] == "numpy":
        import numpy
        from safetensors.numpy import save_file as save_numpy

        arrays = {str(name): numpy.ascontiguousarray(value) for name, value in tensors.items()}
        save_numpy(arrays, str(path), metadata=header)
        return
    from safetensors.torch import save_file as save_torch

    prepared: dict[str, Any] = {}
    seen: set[int] = set()
    for name, tensor in tensors.items():
        value = tensor.detach().to("cpu").contiguous()
        pointer = value.untyped_storage().data_ptr()
        if pointer in seen:
            value = value.clone()
        seen.add(pointer)
        prepared[str(name)] = value
    save_torch(prepared, str(path), metadata=header)


def load_tensors(
    path: str | Path, *, device: str = "cpu", framework: Literal["pt", "np"] = "pt"
) -> dict[str, Any]:
    """Reads a safetensors file as PyTorch tensors on `device`, or as NumPy arrays (`framework="np"`)."""
    require("safetensors", extra="safetensors", purpose="Reading tensors in safetensors")
    if framework == "np":
        from safetensors.numpy import load_file as load_numpy

        return dict(load_numpy(str(path)))
    from safetensors.torch import load_file as load_torch

    return dict(load_torch(str(path), device=device))


def read_tensor_metadata(path: str | Path) -> dict[str, str]:
    """The metadata a safetensors file keeps beside its tensors (texts by name), read from its header alone:
    eight bytes that give the header's length, then the header, JSON, whose `__metadata__` it is."""
    with Path(path).open("rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(size).decode("utf-8"))
    found = header.get("__metadata__") or {}
    return {str(key): str(value) for key, value in found.items()}
