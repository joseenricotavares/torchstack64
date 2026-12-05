"""The files a bundle is written from: where each one goes, and a function that writes it there."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

from torchstack64.core import BundleError

TENSORS_SUFFIX = ".safetensors"


class BundleFile(NamedTuple):
    """One file, or folder, to put in a bundle: where it goes, and a function that writes it there.

    Any `write(path)` works; the constructors below cover the usual cases.
    """

    relative_path: str
    write: Callable[[Path], object]  # what it returns is ignored: `lambda p: p.write_bytes(data)` works

    @classmethod
    def json(cls, relative_path: str, obj: Any, *, indent: int = 2) -> BundleFile:
        text = json.dumps(obj, indent=indent, ensure_ascii=False)
        return cls(relative_path, lambda path: path.write_text(text + "\n", encoding="utf-8"))

    @classmethod
    def text(cls, relative_path: str, text: str) -> BundleFile:
        return cls(relative_path, lambda path: path.write_text(text, encoding="utf-8"))

    @classmethod
    def copy(cls, relative_path: str, source: str | Path) -> BundleFile:
        """A file or a whole folder already on disk."""
        source = Path(source)

        def write(path: Path) -> None:
            if source.is_dir():
                shutil.copytree(source, path)
            elif source.is_file():
                shutil.copy2(source, path)
            else:
                raise BundleError(f"nothing to copy at {source}", source=str(source))

        return cls(relative_path, write)

    @classmethod
    def tensors(
        cls, relative_path: str, tensors: Mapping[str, Any], *, metadata: Mapping[str, str] | None = None
    ) -> BundleFile:
        """A state dict (or any name-to-tensor mapping) in safetensors: loading it never runs code."""
        from torchstack64.artifacts.bundle.tensors import save_tensors

        return cls(relative_path, lambda path: save_tensors(path, tensors, metadata=metadata))


def as_bundle_file(name: str, value: Any) -> BundleFile:
    """The file a value becomes in a bundle, chosen by its type, under its logical name:

    - a mapping whose values are all tensors or NumPy arrays (a state dict): `<name>.safetensors`;
    - a `str`: text, `<name>.txt`;
    - a `Path`: that file, or folder, copied, `<name>` with the file's suffix;
    - a `BundleFile`: itself, for a format none of these covers;
    - anything JSON can hold (a dict of sizes, a list of classes, a number): `<name>.json`.
    """
    if isinstance(value, BundleFile):
        return value
    if isinstance(value, Path):
        return BundleFile.copy(name + (value.suffix if value.is_file() else ""), value)
    if isinstance(value, str):
        return BundleFile.text(f"{name}.txt", value)
    if isinstance(value, Mapping) and value:
        arrays = {key for key, item in value.items() if _is_array(item)}
        if len(arrays) == len(value):
            return BundleFile.tensors(name + TENSORS_SUFFIX, value)
        if arrays:
            others = sorted(str(key) for key in value if key not in arrays)
            raise BundleError(
                f"{name!r} mixes tensors with other values ({', '.join(others[:5])}): return the tensors "
                "under one name and the rest under another",
                artifact=name,
            )
    if _is_array(value):
        raise BundleError(
            f"{name!r} is a single {type(value).__name__}: put it in a mapping, {{{name!r}: value}}, and it "
            "is written in safetensors",
            artifact=name,
        )
    try:
        return BundleFile.json(f"{name}.json", value)
    except (TypeError, ValueError) as error:
        raise BundleError(
            f"{name!r} is a {type(value).__name__}, which is not tensors, text, a path or JSON ({error}); "
            "return a BundleFile for another format",
            artifact=name,
        ) from error


def _is_array(value: Any) -> bool:
    """A PyTorch tensor (a parameter included) or a NumPy array, told apart without importing either."""
    module = type(value).__module__.split(".")[0]
    return (module == "torch" and hasattr(value, "shape")) or (
        module == "numpy" and type(value).__name__ == "ndarray"
    )
