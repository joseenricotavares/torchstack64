"""Writing the project's own code into a bundle: what is copied, under which name, and what is refused.

Nothing here imports the code it copies: importing would run it in the training process, which is the
one process where a missing module would still be found and prove nothing.
"""

from __future__ import annotations

import ast
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from torchstack64.artifacts.manifest import split_predictor_path
from torchstack64.core import BundleError

CODE_ROOT = "code"
BYTECODE_FOLDER = "__pycache__"
LIBRARY = "torchstack64"  # a predictor of the library itself is imported from the installed library


def skipped(name: str) -> bool:
    """What the copy leaves out: bytecode, which Python writes again on import, and hidden files (tool
    caches, a notebook's checkpoints, a `.env` that must not travel to wherever the bundle goes)."""
    return name == BYTECODE_FOLDER or name.startswith(".") or name.endswith((".pyc", ".pyo"))


@dataclass(frozen=True, slots=True, init=False)
class BundleCode:
    """The project's own code to put in a bundle.

    Each path is a package (a folder) or a module (a `.py` file), copied under `code/` with its own name:
    `BundleCode("src/my_project")` is imported back as `my_project`. `modules` adds modules written from
    text, by name: the one a save writes from the notebook cells that define a class or a function.
    Third-party packages are not copied: the service installs them, and the manifest's `requires` says
    which.
    """

    paths: tuple[Path, ...]
    modules: dict[str, str]

    def __init__(
        self, paths: str | Path | Sequence[str | Path] = (), *, modules: Mapping[str, str] | None = None
    ) -> None:
        listed = [paths] if isinstance(paths, str | Path) else list(paths)
        written = dict(modules or {})
        if not listed and not written:
            raise ValueError("BundleCode needs at least one package or module to copy")
        object.__setattr__(self, "paths", tuple(Path(path) for path in listed))
        object.__setattr__(self, "modules", written)


def write_code(code: BundleCode, folder: Path) -> str:
    """Copies `code` into `folder/code/`, without importing anything. Returns the folder's relative path,
    what the manifest records."""
    target = folder / CODE_ROOT
    target.mkdir()
    names: list[str] = []
    for source in code.paths:
        name = _import_name(source)
        if name in names:
            raise BundleError(f"two paths of the bundle's code are both imported as {name!r}", name=name)
        names.append(name)
        if source.is_dir():
            shutil.copytree(
                source, target / name, ignore=lambda _, entries: [e for e in entries if skipped(e)]
            )
        else:
            shutil.copy2(source, target / f"{name}.py")
    for name, text in code.modules.items():
        _check_name(name, origin=f"the module {name!r}")
        if name in names:
            raise BundleError(f"two parts of the bundle's code are both imported as {name!r}", name=name)
        try:
            ast.parse(text, filename=f"{name}.py")
        except SyntaxError as error:
            raise BundleError(f"the module {name!r} is not valid Python: {error}", name=name) from error
        names.append(name)
        (target / f"{name}.py").write_text(text, encoding="utf-8")
    return CODE_ROOT


def check_predictor(predictor: str, folder: Path, code: str | None) -> None:
    """Refuses, without importing anything, a predictor a service could not import: `"module:attribute"`,
    from the library itself (`torchstack64...`), or from a module the bundle's code folder holds."""
    module, _ = split_predictor_path(predictor)
    if module.split(".")[0] == LIBRARY:
        return
    names = code_names(folder / code) if code is not None else []
    if code is None or module.split(".")[0] not in names or _module_file(folder / code, module) is None:
        raise BundleError(
            f"the predictor {predictor!r} is not in the bundle's code, which holds {sorted(names)}",
            predictor=predictor,
        )


def _import_name(source: Path) -> str:
    """The name `source` is imported by, once checked that it can be copied and imported safely."""
    if source.is_dir():
        name = source.name
    elif source.is_file() and source.suffix == ".py":
        name = source.stem
    elif source.exists():
        raise BundleError(
            f"the bundle's code is packages (folders) and modules (.py files); got {source}",
            source=str(source),
        )
    else:
        raise BundleError(f"nothing to copy at {source}", source=str(source))
    _check_name(name, origin=str(source))
    return name


def _check_name(name: str, *, origin: str) -> None:
    """Refuses a name the bundle's code could not be imported by, or would hide another module with."""
    if not name.isidentifier():
        raise BundleError(f"{origin} cannot be imported: {name!r} is not a module name", source=origin)
    if name in sys.stdlib_module_names or name == "torchstack64":
        raise BundleError(
            f"{origin} would be imported as {name!r}, which is already a module of Python or of "
            "torchstack64; rename it: the bundle's code comes first on the import path, and would hide that "
            "module",
            source=origin,
        )


def _module_file(root: Path, module: str) -> Path | None:
    """The file that defines `module` under `root` (a module, or a package's `__init__.py`), found
    without importing it."""
    base = root.joinpath(*module.split("."))
    for candidate in (base.with_name(base.name + ".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def code_names(root: Path) -> list[str]:
    """The top-level modules a bundle's code folder makes importable."""
    names = []
    for entry in sorted(root.iterdir()):
        if skipped(entry.name):
            continue
        if entry.is_dir() and entry.name.isidentifier():
            names.append(entry.name)
        elif entry.is_file() and entry.suffix == ".py" and entry.stem.isidentifier():
            names.append(entry.stem)
    return names
