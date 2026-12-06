"""Reading what a project's code needs without running it: its imports, where each comes from, the
distributions that install them, and whether a module in memory still matches its file."""

import importlib
import os
import py_compile
import sys
import time
from importlib import metadata

import pytest

from torchstack64.artifacts.code import (
    Origin,
    edited_after_import,
    imports_in_source,
    origin,
    requirements,
    top_level_imports,
)
from torchstack64.artifacts.code.inspection import _changed_since_compiled
from torchstack64.core import BundleError

pytestmark = pytest.mark.usefixtures("isolated_imports")


def test_every_absolute_import_counts_and_relative_ones_do_not() -> None:
    text = """
import numpy as np, torch.nn
from sklearn.isotonic import IsotonicRegression
from . import sibling
from .model import mlp
import importlib


def later(name):
    import yaml
    importlib.import_module("onnxruntime.capi")
    __import__("cv2")
    importlib.import_module(name)  # a name only known at run time cannot be read
"""
    assert imports_in_source(text) == {"numpy", "torch", "sklearn", "importlib", "yaml", "onnxruntime", "cv2"}


def test_a_folder_is_read_file_by_file_without_bytecode_or_hidden_files(tmp_path) -> None:
    package = tmp_path / "project"
    (package / "__pycache__").mkdir(parents=True)
    (package / ".ipynb_checkpoints").mkdir()
    (package / "__init__.py").write_text("import json\n")
    (package / "serving.py").write_text("import numpy\n")
    (package / "__pycache__" / "stale.py").write_text("import never_read\n")
    (package / ".ipynb_checkpoints" / "serving-checkpoint.py").write_text("import never_read\n")
    loose = tmp_path / "helpers.py"
    loose.write_text("import torch\n")

    assert top_level_imports(package) == {"json", "numpy"}
    assert top_level_imports([package, loose]) == {"json", "numpy", "torch"}


def test_code_that_is_not_python_says_which_file(tmp_path) -> None:
    broken = tmp_path / "broken.py"
    broken.write_text("def oops(:\n")
    with pytest.raises(BundleError, match="broken.py is not valid Python"):
        top_level_imports(broken)


def test_each_name_is_told_apart_by_where_it_comes_from(tmp_path) -> None:
    (tmp_path / "local_helper_x1.py").write_text("VALUE = 1\n")
    sys.path.insert(0, str(tmp_path))
    importlib.invalidate_caches()
    installed = {"numpy": ["numpy"]}

    assert origin("json", installed=installed) == (Origin.STDLIB, None)
    assert origin("project", installed=installed, own=["project"]) == (Origin.OWN, None)
    assert origin("numpy", installed=installed) == (Origin.INSTALLED, None)
    assert origin("no_such_module_x1", installed=installed) == (Origin.MISSING, None)
    kind, where = origin("local_helper_x1", installed=installed)
    assert kind is Origin.LOCAL and where == (tmp_path / "local_helper_x1.py").resolve()
    kind, _ = origin("local_helper_x1", installed=installed, folders=[tmp_path.resolve()])
    assert kind is Origin.INTERPRETER


def test_requirements_name_the_distributions_with_the_versions_installed_here() -> None:
    installed = {"pytest": ["pytest"], "_pytest": ["pytest"], "gone": ["not-installed-dist-x1"]}
    found = requirements(["_pytest", "pytest", "gone", "json"], installed)
    assert found == {"pytest": metadata.version("pytest")}


def test_a_file_edited_after_its_import_is_told_apart(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    package = tmp_path / "staleproject_x1"
    package.mkdir()
    (package / "__init__.py").write_text("")
    model = package / "model.py"
    model.write_text("def width():\n    return 1\n")
    sys.path.insert(0, str(tmp_path))
    importlib.invalidate_caches()
    imported = importlib.import_module("staleproject_x1.model")

    assert edited_after_import(package) == []

    model.write_text("def width():\n    return 22\n")
    later = time.time() + 5
    os.utime(model, (later, later))

    assert edited_after_import([package]) == [model.resolve()]
    assert imported.width() == 1  # what runs here is still the code that was imported


def test_a_hash_based_bytecode_is_compared_by_the_hash_of_its_source(tmp_path) -> None:
    source = tmp_path / "hashed_x1.py"
    source.write_text("VALUE = 1\n")
    py_compile.compile(str(source), invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
    assert not _changed_since_compiled(source)
    source.write_text("VALUE = 2\n")
    assert _changed_since_compiled(source)


def test_a_module_without_bytecode_reports_nothing(tmp_path) -> None:
    source = tmp_path / "never_compiled_x1.py"
    source.write_text("VALUE = 1\n")
    assert not _changed_since_compiled(source)
