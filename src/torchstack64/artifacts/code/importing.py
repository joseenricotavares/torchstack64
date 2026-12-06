"""Importing a bundle's own code, to read the objects it keeps and to build its predictor, and refusing what
would run the wrong code or fail halfway: a package the code needs that is not installed, a module of the
same name already in memory."""

from __future__ import annotations

import hashlib
import importlib
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from torchstack64.artifacts.code.copy import LIBRARY, code_names, skipped
from torchstack64.artifacts.code.inspection import edited_after_import
from torchstack64.artifacts.manifest import split_predictor_path
from torchstack64.core import BundleError, CodeConflictError, MissingDependencyError

PYTORCH_INDEX = "https://pytorch.org/get-started/locally/"

if TYPE_CHECKING:
    from torchstack64.artifacts.bundle import ArtifactBundle

logger = logging.getLogger(__name__)


def import_bundle_code(bundle: ArtifactBundle) -> Path | None:
    """Makes the bundle's own code importable, and returns its folder (`None` for a bundle without code).

    This lets the bundle's code run: call it only on a bundle from a source you trust, verified first (the
    loader does both). Before anything is importable, the packages the bundle needs are looked for here
    (`MissingDependencyError`, with the `pip` line, when one is missing). The code's folder goes on the
    import path and stays there, so what the predictor and the bundle's objects import later is found. A
    module of the same name that this process already imported from elsewhere is reused when its Python
    files are the same and were not edited after that import, and refused with `CodeConflictError`
    otherwise.
    """
    return _import_code(bundle)[0]


def _import_code(bundle: ArtifactBundle) -> tuple[Path | None, set[str]]:
    """`import_bundle_code`, and the names of the bundle's code this process had already imported from
    elsewhere with the very same files."""
    check_requirements(bundle.manifest.requires)
    if bundle.manifest.code is None:
        return None, set()
    root = (bundle.root / bundle.manifest.code).resolve()
    shared = _already_imported(root, code_names(root))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
        importlib.invalidate_caches()
    return root, shared


def import_predictor_factory(bundle: ArtifactBundle) -> Callable[[ArtifactBundle, str], Any]:
    """Makes the bundle's code importable and returns the predictor loader its manifest names: a class of
    the library itself (the `TorchClassifier` that reads a classifier's network and its preparation), or a
    class in the bundle's own code. Like `import_bundle_code`, this lets the bundle's code run."""
    predictor = bundle.manifest.predictor
    if predictor is None:
        raise BundleError(
            f"the bundle at {bundle.root} names no predictor; load it with the class that wrote it, "
            "MyClass.load(folder)",
            root=str(bundle.root),
        )
    root, shared = _import_code(bundle)
    module_name, attribute = split_predictor_path(predictor)
    top = module_name.split(".")[0]
    module = importlib.import_module(module_name)
    if top != LIBRARY and top not in shared and (root is None or not _inside(module, root)):
        raise CodeConflictError(
            f"{module_name!r} was imported from {_location(module)}, not from the bundle's code"
            + (f" at {root}" if root is not None else ""),
            name=module_name,
            bundle=str(root),
        )
    factory: Any = module
    for part in attribute.split("."):
        try:
            factory = getattr(factory, part)
        except AttributeError:
            raise BundleError(f"the bundle's code has no {predictor!r}", predictor=predictor) from None
    if not callable(factory):
        raise BundleError(f"{predictor!r} in the bundle's code is not callable", predictor=predictor)
    logger.debug("imported the predictor %s for the bundle at %s", predictor, bundle.root)
    return factory


def _already_imported(root: Path, names: Sequence[str]) -> set[str]:
    """The names this process already imported from elsewhere with the very same Python files.

    Any other name already imported from elsewhere is a conflict: importing the bundle's code would
    silently run the module already in memory instead.
    """
    shared: set[str] = set()
    for name in names:
        loaded = sys.modules.get(name)
        if loaded is None or _inside(loaded, root):
            continue
        where = _location(loaded)
        own = root / name if (root / name).is_dir() else root / f"{name}.py"
        found = _python_files(where)
        if found is not None and found == _python_files(own):
            edited = edited_after_import(where) if where is not None else []
            if edited:
                files = ", ".join(str(path) for path in edited)
                raise CodeConflictError(
                    f"this process imported {name!r} before {files} changed on disk: the files match the "
                    "bundle's, but the code in memory is the old one; load this bundle in a process of its "
                    "own, or restart the kernel",
                    name=name,
                    bundle=str(root),
                    edited=[str(path) for path in edited],
                )
            logger.debug("%r is already imported from %s with the same files as the bundle's", name, loaded)
            shared.add(name)
            continue
        raise CodeConflictError(
            f"the bundle's code carries {name!r}, and this process already imported a different {name!r} "
            f"from {where}; load this bundle in a process of its own, or before that import",
            name=name,
            bundle=str(root),
        )
    return shared


def check_requirements(requires: Mapping[str, str]) -> None:
    """Refuses, before any of the bundle's code runs, a bundle whose code needs what this environment lacks.

    Each distribution `requires` names (what the code imports, as installed where the bundle was written)
    must be installed here; otherwise `MissingDependencyError` lists them, with the `pip` line pinned to the
    versions that wrote the bundle. A name the code imports that no distribution provided when it was
    written (an optional `try: import ...`) is not asked for. An installed distribution of another version
    is only logged: the code may still run, and the service decides.
    """
    missing: list[tuple[str, str]] = []
    differing: list[str] = []
    for distribution, wanted in requires.items():
        try:
            here = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            missing.append((distribution, wanted))
            continue
        if _base(here) != _base(wanted):
            differing.append(f"{distribution} {wanted} (here {here})")
    if differing:
        logger.warning("the bundle's code was written with %s", ", ".join(differing))
    if missing:
        listed = ", ".join(f"{name} {version}" for name, version in missing)
        raise MissingDependencyError(
            f"the bundle's code needs packages that are not installed here: {listed}; {_pip_line(missing)}",
            missing=[name for name, _ in missing],
        )


def _pip_line(missing: Sequence[tuple[str, str]]) -> str:
    pins = " ".join(f'"{name}=={_base(version)}"' for name, version in missing)
    line = f"install them with: pip install {pins}"
    builds = [f"{name} {version}" for name, version in missing if "+" in version]
    if builds:
        line += (
            f" ({', '.join(builds)} came from a package index of its own, not from PyPI; for PyTorch, "
            f"{PYTORCH_INDEX} gives the index for this machine)"
        )
    return line


def _base(version: str) -> str:
    """A version without its local part: `2.15.0+cpu` is `2.15.0`, the part PyPI knows."""
    return version.split("+", 1)[0]


def _location(module: ModuleType) -> Path | None:
    """A package's folder, or a module's file."""
    path = getattr(module, "__path__", None)
    if path:
        return Path(next(iter(path)))
    file = getattr(module, "__file__", None)
    return Path(file) if file else None


def _inside(module: ModuleType, root: Path) -> bool:
    where = _location(module)
    return where is not None and where.resolve().is_relative_to(root)


def _python_files(where: Path | None) -> dict[str, str] | None:
    """The SHA-256 of each Python file of a package folder or a module file, by name."""
    if where is None or not where.exists():
        return None
    if where.is_file():
        return {"": _sha256(where)}
    return {
        path.relative_to(where).as_posix(): _sha256(path)
        for path in sorted(where.rglob("*.py"))
        if not any(skipped(part) for part in path.relative_to(where).parts)
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
