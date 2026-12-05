"""Every package is used through its `__init__`, which re-exports the names it offers.

Code outside a package imports `from torchstack64.training.trainer import FitState`, never from the
module that happens to define it, so a module can move or split without touching anyone else.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

import torchstack64

PACKAGE_ROOT = Path(torchstack64.__file__).parent


def _modules(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in root.rglob("*.py"):
        parts = (root.name, *path.relative_to(root).with_suffix("").parts)
        found[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return found


def _imported_names(path: Path, package: str) -> Iterator[tuple[int, str]]:
    """The absolute module name of every import in `path`, with its line; `package` is the file's own."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                yield node.lineno, node.module
            elif node.level and node.module:  # `from .module import name`
                base = package.rsplit(".", node.level - 1)[0] if node.level > 1 else package
                yield node.lineno, f"{base}.{node.module}"


def imports_past_a_facade(root: Path) -> list[str]:
    """The imports of a module of some package, made from outside that package."""
    modules = _modules(root)
    packages = {name for name, path in modules.items() if path.name == "__init__.py"}
    found = []
    for name, path in sorted(modules.items()):
        own_package = name if name in packages else name.rpartition(".")[0]
        for line, target in _imported_names(path, own_package):
            package = target.rpartition(".")[0]
            if target not in modules or target in packages or package not in packages:
                continue  # another library, or a package itself: that is the facade
            if name != package and not name.startswith(package + "."):
                found.append(f"{name}:{line} imports {target}; import from {package}")
    return found


def test_nothing_imports_a_module_past_the_facade_of_its_package() -> None:
    assert imports_past_a_facade(PACKAGE_ROOT) == []


def test_the_check_finds_an_import_past_a_facade_and_lets_a_package_use_its_own_modules(tmp_path) -> None:
    files = {
        "toy/__init__.py": "",
        "toy/a/__init__.py": "from toy.a.inner import thing\n",
        "toy/a/inner.py": "thing = 1\n",
        "toy/a/sibling.py": "from toy.a.inner import thing\nfrom .inner import thing as again\n",
        "toy/b/__init__.py": "",
        "toy/b/outside.py": "from toy.a.inner import thing\nfrom toy.a import thing as fine\nimport os\n",
        "toy/top.py": "from toy.b import outside\n",
    }
    for relative, text in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    expected = ["toy.b.outside:1 imports toy.a.inner; import from toy.a"]
    assert imports_past_a_facade(tmp_path / "toy") == expected


def test_the_artifacts_facade_offers_the_contract_and_nothing_of_its_floors() -> None:
    import torchstack64.artifacts as artifacts

    assert len(artifacts.__all__) == 24
    assert {
        "save_bundle",
        "ProofError",
        "BundlePredictor",
        "TorchPredictor",
        "TorchClassifier",
        "check_example",
        "load_trusted_predictor",
    } <= set(artifacts.__all__)
    assert "Example" not in artifacts.__all__  # the example is made by the data, not by hand
    assert artifacts.ProofError is torchstack64.core.ProofError
    assert artifacts.save_bundle is torchstack64.artifacts.saving.save_bundle
