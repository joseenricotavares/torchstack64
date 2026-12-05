"""What a project's code needs, read without running it.

- The modules the code imports, from its syntax tree: an `import` inside a function counts too.
- Where each of them comes from: Python itself, the bundle's own code, an installed distribution, the
  interpreter's folders, the project's folders on disk (code that must travel), or nowhere.
- The distributions that install them, with the versions installed here: what a service has to install.
- Whether a module already imported still matches its file on disk. Python keeps what it imported; a file
  edited afterwards is not what this process runs, and a bundle copied from the disk would carry code that
  never ran here.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import os
import site
import struct
import sys
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from importlib import metadata
from pathlib import Path

from torchstack64.artifacts.code.copy import BundleCode, code_names, skipped
from torchstack64.artifacts.code.notebook import export_module, module_name_for
from torchstack64.core import BundleError

logger = logging.getLogger(__name__)

Distributions = Mapping[str, Sequence[str]]
"""Top-level import name to the installed distributions that provide it, as
`importlib.metadata.packages_distributions()` returns it."""


class Origin(StrEnum):
    """Where a top-level module comes from, as seen from the process that asks."""

    STDLIB = "stdlib"
    OWN = "own"  # a module of the code being inspected
    INSTALLED = "installed"  # an installed distribution provides it
    INTERPRETER = "interpreter"  # inside the interpreter's own folders, with no distribution
    LOCAL = "local"  # on disk outside the interpreter's folders, with no distribution: the project's code
    MISSING = "missing"


class _Installed:
    """The map of installed distributions, read once and kept while nothing was installed or removed.

    Reading it takes most of a second on some machines, and every save reads it. It is kept while the import
    path stays the same and no folder of it where Python installs packages changes: installing or removing a
    package adds or removes an entry in one, which changes the folder's time.
    """

    def __init__(self) -> None:
        self._state: tuple[object, ...] | None = None
        self._found: Distributions = {}

    def read(self) -> Distributions:
        state = self._install_state()
        if state != self._state:
            self._found, self._state = metadata.packages_distributions(), state
        return self._found

    @staticmethod
    def _install_state() -> tuple[object, ...]:
        inside = interpreter_folders()
        times = []
        for entry in sys.path:
            try:
                where = Path(entry or ".").resolve()
                if any(where.is_relative_to(folder) for folder in inside):
                    times.append(os.stat(where).st_mtime_ns)
            except OSError:
                times.append(-1)
        # the reader itself is part of the state: a test that replaces it gets its own answer
        return (metadata.packages_distributions, tuple(sys.path), tuple(times))


_installed = _Installed()


def distributions() -> Distributions:
    """Which installed distributions provide each top-level import name, as installed now."""
    return _installed.read()


def python_files(root: Path) -> list[Path]:
    """The Python files of a package folder or of a single module, bytecode and hidden files left out."""
    if root.is_file():
        return [root] if root.suffix == ".py" else []
    return sorted(
        path for path in root.rglob("*.py") if not any(skipped(part) for part in path.relative_to(root).parts)
    )


def imports_in_source(text: str, *, filename: str = "<source>") -> set[str]:
    """The top-level names of every absolute import in `text`: `import a.b`, `from a import b`, and
    `importlib.import_module("a")` or `__import__("a")` with a literal name. Relative imports are the
    code's own and are left out."""
    try:
        tree = ast.parse(text, filename=filename)
    except SyntaxError as error:
        raise BundleError(f"{filename} is not valid Python: {error}", file=filename) from error
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and _imports_by_name(node):
            names.add(node.args[0].value.split(".")[0])  # type: ignore[attr-defined]
    return names


def _imports_by_name(node: ast.Call) -> bool:
    """`importlib.import_module("literal")` or `__import__("literal")`."""
    function = node.func
    called = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", None)
    return (
        called in {"import_module", "__import__"}
        and bool(node.args)
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and bool(node.args[0].value)
    )


def top_level_imports(roots: Path | Iterable[Path]) -> set[str]:
    """The top-level names imported by every Python file under `roots` (packages or modules)."""
    names: set[str] = set()
    for root in [roots] if isinstance(roots, Path) else roots:
        for path in python_files(root):
            names |= imports_in_source(path.read_text(encoding="utf-8"), filename=str(path))
    return names


def interpreter_folders() -> list[Path]:
    """Where Python and the packages installed for it live: the standard library and the site-packages of
    this interpreter and of its base, and the user's site-packages."""
    places = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, site.getusersitepackages()}
    return [Path(place).resolve() for place in places]


def module_location(name: str) -> Path | None:
    """The folder of a package or the file of a module named `name`, found without importing it."""
    loaded = sys.modules.get(name)
    if loaded is not None:
        where = getattr(loaded, "__path__", None)
        if where:
            return Path(next(iter(where))).resolve()
        file = getattr(loaded, "__file__", None)
        return Path(file).resolve() if file else None
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations))).resolve()
    if spec.origin and spec.origin not in {"built-in", "frozen"}:
        return Path(spec.origin).resolve()
    return None


def origin(
    name: str, *, installed: Distributions, own: Iterable[str] = (), folders: Sequence[Path] | None = None
) -> tuple[Origin, Path | None]:
    """Where the top-level module `name` comes from, and its folder or file when that is on disk."""
    if name in set(own):
        return Origin.OWN, None
    if name in sys.stdlib_module_names or name in sys.builtin_module_names:
        return Origin.STDLIB, None
    if name in installed:
        return Origin.INSTALLED, None
    location = module_location(name)
    if location is None:
        return Origin.MISSING, None
    inside = interpreter_folders() if folders is None else folders
    if any(location.is_relative_to(folder) for folder in inside):
        return Origin.INTERPRETER, location
    return Origin.LOCAL, location


def requirements(names: Iterable[str], installed: Distributions) -> dict[str, str]:
    """The distributions that install `names`, each with the version installed here, sorted by name."""
    found: dict[str, str] = {}
    for name in sorted(set(names)):
        for distribution in installed.get(name, ()):
            if distribution in found:
                continue
            try:
                found[distribution] = metadata.version(distribution)
            except metadata.PackageNotFoundError:
                continue
    return dict(sorted(found.items(), key=lambda item: item[0].lower()))


def code_requirements(code_root: Path, installed: Distributions) -> dict[str, str]:
    """What a bundle's code folder needs installed: the distributions of every name it imports that is
    neither Python's own nor one of the folder's modules, with the versions installed here."""
    own = set(code_names(code_root))
    names = {
        name
        for name in top_level_imports(code_root)
        if name not in own and name not in sys.stdlib_module_names and name not in sys.builtin_module_names
    }
    return requirements(names, installed)


def local_modules(
    imported: Iterable[str], *, installed: Distributions, own: Iterable[str] = ()
) -> tuple[list[Path], list[str]]:
    """The project's own modules a piece of code needs, found from the names it imports.

    Each imported name that comes from a folder of the project (on disk, outside the interpreter's
    folders, installed by no distribution) is followed, and the names its files import are followed
    too. Returns the folders and files to carry, sorted by name, and the names found nowhere, which a
    service will have to provide itself.
    """
    skip = set(own)
    found: dict[str, Path] = {}
    missing: set[str] = set()
    pending = sorted(set(imported))
    while pending:
        name = pending.pop()
        if name in skip:
            continue
        skip.add(name)
        kind, where = origin(name, installed=installed)
        if kind is Origin.LOCAL and where is not None:
            found[name] = where
            pending.extend(sorted(top_level_imports(where) - skip))
        elif kind is Origin.MISSING:
            missing.add(name)
    return [found[name] for name in sorted(found)], sorted(missing)


def project_package(top: str, *, installed: Distributions) -> tuple[list[Path], list[str]]:
    """The project's own top-level package (or module) `top`, as it is on disk, with the project's other
    modules its code imports: the folders and files to carry, and the names imported that were found
    nowhere here, which a service will have to provide itself."""
    spread = list(getattr(sys.modules.get(top), "__path__", None) or [])
    if len(spread) > 1:
        raise BundleError(
            f"{top!r} is a package without an __init__.py, spread over {len(spread)} folders; give it an "
            "__init__.py, so the bundle can carry it as one folder",
            name=top,
        )
    root = module_location(top)
    if root is None:
        raise BundleError(f"{top!r} has no folder or file to copy", name=top)
    paths, missing = local_modules(top_level_imports(root), installed=installed, own={top})
    return [root, *paths], missing


def code_for_class(cls: type, *, installed: Distributions) -> tuple[BundleCode, str]:
    """The code a bundle carries so a service can build `cls` again, found from the class itself, and the
    predictor the manifest names in it (`"module:Class.load"`).

    - A class imported from a module brings the top-level package (or module) it was imported from, as it
      is on disk, and the project's own modules that code imports.
    - A class defined in `__main__` (a notebook cell, or the script being run) brings a module written
      from the code that defined it, with what it takes from the other cells, and the project's own
      modules that module imports.

    Warns when a file the bundle carries changed on disk after this process imported it, and logs the
    imported names found nowhere here.
    """
    if "<locals>" in cls.__qualname__:
        raise BundleError(
            f"{cls.__name__} is defined inside a function ({cls.__qualname__}); define it at the top level "
            "of a module or of a cell, so the service can import it by name",
            name=cls.__qualname__,
        )
    if cls.__module__ == "__main__":
        name = module_name_for(cls)
        text = export_module(cls)
        paths, missing = local_modules(imports_in_source(text), installed=installed, own={name})
        code = BundleCode(paths, modules={name: text})
        predictor = f"{name}:{cls.__qualname__}.load"
    else:
        paths, missing = project_package(cls.__module__.split(".")[0], installed=installed)
        code = BundleCode(paths)
        predictor = f"{cls.__module__}:{cls.__qualname__}.load"
    report_code(code, missing, owner=cls.__name__)
    return code, predictor


def report_code(code: BundleCode, missing: Sequence[str], *, owner: str) -> None:
    """Warns about a file the bundle carries that changed on disk after this process imported it, and
    about the names its code imports that were found nowhere here."""
    edited = edited_after_import(code.paths)
    if edited:
        logger.warning(
            "%s changed on disk after this process imported %s: the bundle carries the files as they are "
            "now, while this process runs them as they were when imported. If the change touched the model, "
            "restart the kernel and train again",
            ", ".join(str(path) for path in edited),
            "it" if len(edited) == 1 else "them",
        )
    if missing:
        logger.warning(
            "the code of %s imports %s, found nowhere here: the service will have to provide %s",
            owner,
            ", ".join(missing),
            "it" if len(missing) == 1 else "them",
        )


def edited_after_import(roots: Path | Iterable[Path]) -> list[Path]:
    """The source files under `roots` of modules this process already imported, and that changed on disk
    after they were compiled.

    Python records, in the header of a module's `.pyc`, the time and size of the source it compiled (or its
    hash). A source that no longer matches was edited after this process, or the last one to import it,
    compiled it. Without a `.pyc` (bytecode turned off, a folder that cannot be written) nothing is known,
    and nothing is reported.
    """
    folders = [root.resolve() for root in ([roots] if isinstance(roots, Path) else roots)]
    # Only a module whose file has the name of one of these files can be one of them: the costly part,
    # resolving each module's path, is left for those.
    names = {path.name for folder in folders for path in python_files(folder)}
    edited: set[Path] = set()
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not file or not str(file).endswith(".py") or os.path.basename(file) not in names:
            continue
        source = Path(file).resolve()
        if any(source == folder or source.is_relative_to(folder) for folder in folders):
            if _changed_since_compiled(source):
                edited.add(source)
    return sorted(edited)


def _changed_since_compiled(source: Path) -> bool:
    try:
        cached = Path(importlib.util.cache_from_source(str(source)))
        header = cached.read_bytes()[:16]
        stat = source.stat()
    except (NotImplementedError, ValueError, OSError):
        return False
    if len(header) < 16 or header[:4] != importlib.util.MAGIC_NUMBER:
        return False
    flags = int.from_bytes(header[4:8], "little")
    if flags & 0b1:  # a hash-based .pyc (PEP 552) records the source's hash instead of its time and size
        return header[8:16] != importlib.util.source_hash(source.read_bytes())
    mtime, size = struct.unpack("<II", header[8:16])
    return (int(stat.st_mtime) & 0xFFFFFFFF, stat.st_size & 0xFFFFFFFF) != (mtime, size)
