"""A bundle that carries the project's own code: written, verified, and served from the bundle's own code,
or with the code the service brings."""

import importlib
import json
import os
import sys
import textwrap
import time
import uuid
from pathlib import Path

import pytest
from bundle_checks import check_bundle_code, outside_modules

from torchstack64.artifacts import (
    ArtifactBundle,
    BundleError,
    BundleFile,
    BundleIntegrityError,
    CodeConflictError,
    LabelSchema,
    MissingDependencyError,
    TrustRequiredError,
    load_trusted_predictor,
)
from torchstack64.artifacts.bundle import BundleManifest
from torchstack64.artifacts.code import BundleCode, import_predictor_factory

SCHEMA = LabelSchema("binary", (0, 1), threshold=0.5)

pytestmark = pytest.mark.usefixtures("isolated_imports")


def make_project(folder: Path, *, answer: int = 1, imports: str = "", name: str | None = None) -> Path:
    """A package as a project keeps it: the model's constants in one module, the predictor in another."""
    name = name or f"project_{uuid.uuid4().hex[:8]}"
    package = folder / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "model.py").write_text(f"ANSWER = {answer}\n")
    serving = f"""
        {imports}
        from {name}.model import ANSWER


        class Predictor:
            def __init__(self, bundle, device):
                self.label_schema = bundle.label_schema
                self.device = device

            @classmethod
            def load(cls, bundle, device="cpu"):
                return cls(bundle, device)

            def predict(self, inputs):
                return [ANSWER for _ in inputs]


        not_a_function = 3


        def not_a_predictor(bundle, device):
            return object()
        """
    (package / "serving.py").write_text(textwrap.dedent(serving))
    return package


def write(root: Path, package: Path, *, predictor: str | None = None, files=None) -> ArtifactBundle:
    return ArtifactBundle.write(
        root,
        label_schema=SCHEMA,
        files=files or {"config": BundleFile.json("config.json", {"hidden": 8})},
        code=BundleCode(package),
        predictor=predictor or f"{package.name}.serving:Predictor.load",
    )


def test_the_code_is_copied_checksummed_and_named_in_the_manifest(tmp_path) -> None:
    package = make_project(tmp_path / "src")
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "model.cpython-312.pyc").write_bytes(b"bytecode")
    (package / ".env").write_text("TOKEN=secret")
    bundle = write(tmp_path / "bundle", package)

    assert bundle.code == "code" and bundle.predictor == f"{package.name}.serving:Predictor.load"
    copied = {p.relative_to(bundle.root).as_posix() for p in (bundle.root / "code").rglob("*") if p.is_file()}
    assert copied == {f"code/{package.name}/{n}" for n in ("__init__.py", "model.py", "serving.py")}
    assert copied <= set(bundle.manifest.checksums)
    on_disk = json.loads((bundle.root / "bundle.json").read_text())
    assert on_disk["code"] == "code" and on_disk["predictor"] == f"{package.name}.serving:Predictor.load"
    assert on_disk["bundle_version"] == "1"
    assert ArtifactBundle.read(bundle.root, verify=True).manifest == bundle.manifest


def test_requires_lists_the_distributions_the_code_imports_and_nothing_else(tmp_path) -> None:
    from importlib import metadata

    pytest.importorskip("numpy")
    package = make_project(tmp_path / "src", imports="import json, numpy, pytest")
    bundle = write(tmp_path / "bundle", package)
    # json is Python's own, the project's model module is its own; pytest is imported by the code too
    assert bundle.manifest.requires == {
        "numpy": metadata.version("numpy"),
        "pytest": metadata.version("pytest"),
    }
    assert json.loads((bundle.root / "bundle.json").read_text())["requires"] == bundle.manifest.requires
    assert "rich" not in bundle.manifest.requires  # imported by this process, not by the bundle's code


def test_a_single_module_is_copied_too(tmp_path) -> None:
    module = tmp_path / f"loose_{uuid.uuid4().hex[:8]}.py"
    module.write_text(
        "def build(bundle, device):\n    return Answer()\n\nclass Answer:\n    label_schema = None\n"
        "    def predict(self, inputs):\n        return [0 for _ in inputs]\n"
    )
    bundle = ArtifactBundle.write(
        tmp_path / "bundle",
        files={},
        code=BundleCode([module]),
        predictor=f"{module.stem}:build",
    )
    assert (bundle.root / "code" / module.name).is_file()
    predictor = load_trusted_predictor(bundle.root, device="cpu")
    assert predictor.predict(["a", "b"]) == [0, 0]


def test_a_module_written_from_text_goes_in_beside_the_copied_ones(tmp_path) -> None:
    text = "def build(bundle, device):\n    return Answer()\n\nclass Answer:\n    label_schema = None\n"
    text += "    def predict(self, inputs):\n        return [7 for _ in inputs]\n"
    name = f"written_{uuid.uuid4().hex[:8]}"
    bundle = ArtifactBundle.write(
        tmp_path / "bundle",
        files={},
        code=BundleCode(modules={name: text}),
        predictor=f"{name}:build",
    )
    assert (bundle.root / "code" / f"{name}.py").read_text() == text
    assert load_trusted_predictor(bundle.root).predict(["x"]) == [7]
    with pytest.raises(BundleError, match="is not valid Python"):
        ArtifactBundle.write(
            tmp_path / "broken",
            files={},
            code=BundleCode(modules={"b": "def (:"}),
            predictor="b:f",
        )
    with pytest.raises(BundleError, match="already a module of Python"):
        ArtifactBundle.write(
            tmp_path / "hidden",
            files={},
            code=BundleCode(modules={"json": ""}),
            predictor="json:f",
        )


def test_a_bundle_without_code_records_none(tmp_path) -> None:
    bundle = ArtifactBundle.write(tmp_path / "b", files={"c": BundleFile.json("c.json", {})})
    assert bundle.code is None and bundle.predictor is None
    on_disk = json.loads((bundle.root / "bundle.json").read_text())
    assert on_disk["code"] is None and on_disk["predictor"] is None
    with pytest.raises(BundleError, match="names no predictor; load it with the class that wrote it"):
        import_predictor_factory(bundle)


@pytest.mark.parametrize(
    ("make", "predictor", "message"),
    [
        (lambda tmp: tmp / "missing", "missing.x:y", "nothing to copy"),
        (lambda tmp: _touch(tmp / "weights.bin"), "weights.x:y", "packages \\(folders\\) and modules"),
        (lambda tmp: _touch(tmp / "my-model.py"), "my.x:y", "not a module name"),
        (lambda tmp: _touch(tmp / "json.py"), "json:y", "already a module of Python"),
        (lambda tmp: _mkdir(tmp / "torchstack64"), "torchstack64:y", "of torchstack64"),
        (
            lambda tmp: make_project(tmp, name="present"),
            "present.absent:Predictor",
            "is not in the bundle's code",
        ),
        (
            lambda tmp: make_project(tmp, name="present"),
            "elsewhere.serving:Predictor",
            "which holds \\['present'\\]",
        ),
    ],
)
def test_code_that_cannot_be_imported_back_is_refused_when_writing(
    tmp_path, make, predictor, message
) -> None:
    source = make(tmp_path)
    with pytest.raises(BundleError, match=message):
        ArtifactBundle.write(tmp_path / "bundle", files={}, code=BundleCode(source), predictor=predictor)
    assert not (tmp_path / "bundle").exists()


def _touch(path: Path) -> Path:
    path.write_text("")
    return path


def _mkdir(path: Path) -> Path:
    path.mkdir()
    return path


def test_two_paths_with_one_name_and_a_file_inside_code_are_refused(tmp_path) -> None:
    one = make_project(tmp_path / "a", name="same")
    other = make_project(tmp_path / "b", name="same")
    with pytest.raises(BundleError, match="both imported as 'same'"):
        ArtifactBundle.write(
            tmp_path / "bundle",
            files={},
            code=BundleCode([one, other]),
            predictor="same.serving:P",
        )
    with pytest.raises(BundleError, match="holds the bundle's code"):
        write(tmp_path / "bundle", one, files={"notes": BundleFile.text("code/notes.txt", "x")})


def test_a_predictor_is_named_as_module_and_attribute(tmp_path) -> None:
    for bad in ("serving.Predictor", "serving:", ":Predictor", "my-project.serving:P", "a:b c"):
        with pytest.raises(ValueError, match="module:attribute"):
            ArtifactBundle.write(tmp_path / "bundle", files={}, predictor=bad)
    with pytest.raises(ValueError, match="at least one"):
        BundleCode([])
    with pytest.raises(BundleError, match="is not in the bundle's code, which holds \\[\\]"):
        ArtifactBundle.write(tmp_path / "bundle", files={}, predictor="elsewhere:P.load")
    library = ArtifactBundle.write(  # the library's own predictor is never in the bundle's code
        tmp_path / "library", files={}, predictor="torchstack64.artifacts:TorchClassifier.load"
    )
    assert library.predictor == "torchstack64.artifacts:TorchClassifier.load" and library.code is None


def test_the_loader_serves_the_bundles_own_predictor_when_trusted(tmp_path) -> None:
    package = make_project(tmp_path / "src", answer=1)
    bundle = write(tmp_path / "bundle", package)

    predictor = load_trusted_predictor(bundle.root, device="cpu")

    assert predictor.predict(["a", "b"]) == [1, 1]
    assert predictor.device == "cpu" and predictor.label_schema == SCHEMA
    served_from = Path(sys.modules[f"{package.name}.serving"].__file__).resolve()
    assert served_from.is_relative_to((bundle.root / "code").resolve())
    again = load_trusted_predictor(bundle.root)  # already imported from the bundle: reused
    assert type(again) is type(predictor)


def test_a_bundle_without_weights_is_not_a_network_to_bring_code_for(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    package = make_project(tmp_path / "src")
    bundle = write(tmp_path / "bundle", package)
    sys.modules.pop(f"{package.name}.serving", None)

    from torchstack64.artifacts import TorchClassifier

    # the service's own network is not enough: this bundle keeps no weights, and its code is never opened
    with pytest.raises(BundleError, match="keeps no weights for TorchClassifier") as caught:
        TorchClassifier.load(bundle.root, network=torch.nn.Linear(1, 1), prepare=list)
    assert not isinstance(caught.value, TrustRequiredError)  # the code is the caller's: nothing to trust
    assert f"{package.name}.serving" not in sys.modules


def test_reading_a_bundle_never_imports_its_code_and_the_trusted_door_checks_the_files_first(
    tmp_path,
) -> None:
    package = make_project(tmp_path / "src")
    bundle = write(tmp_path / "bundle", package)
    ArtifactBundle.read(bundle.root, verify=True)  # reading checks the files and runs nothing
    assert f"{package.name}.serving" not in sys.modules
    with pytest.raises(TypeError, match="unexpected keyword argument 'verify'"):
        load_trusted_predictor(bundle.root, verify=False)  # the code never runs on unchecked files
    assert f"{package.name}.serving" not in sys.modules


def test_changed_code_is_refused_before_any_of_it_runs(tmp_path) -> None:
    package = make_project(tmp_path / "src")
    bundle = write(tmp_path / "bundle", package)
    marker = tmp_path / "ran.txt"
    serving = bundle.root / "code" / package.name / "serving.py"
    serving.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n" + serving.read_text()
    )

    with pytest.raises(BundleIntegrityError) as caught:
        load_trusted_predictor(bundle.root)
    assert caught.value.changed == [f"code/{package.name}/serving.py"]
    assert not marker.exists()


def test_the_bytecode_python_writes_on_import_does_not_change_the_bundle(tmp_path) -> None:
    package = make_project(tmp_path / "src")
    bundle = write(tmp_path / "bundle", package)
    load_trusted_predictor(bundle.root)
    cache = bundle.root / "code" / package.name / "__pycache__"
    cache.mkdir(exist_ok=True)  # Python wrote it on import, unless bytecode is turned off here
    (cache / "serving.cpython-312.pyc").write_bytes(b"bytecode")

    ArtifactBundle.read(bundle.root).verify(strict=True)


def test_a_different_module_of_the_same_name_already_imported_is_a_conflict(tmp_path) -> None:
    name = f"project_{uuid.uuid4().hex[:8]}"
    first = write(tmp_path / "first", make_project(tmp_path / "v1", answer=1, name=name))
    same = write(tmp_path / "same", make_project(tmp_path / "v1-copy", answer=1, name=name))
    other = write(tmp_path / "other", make_project(tmp_path / "v2", answer=0, name=name))

    assert load_trusted_predictor(first.root).predict(["x"]) == [1]
    assert load_trusted_predictor(same.root).predict(["x"]) == [1]
    with pytest.raises(CodeConflictError, match="a process of its own") as caught:
        load_trusted_predictor(other.root)
    assert isinstance(caught.value, ImportError) and caught.value.context["name"] == name


def test_a_module_edited_after_its_import_is_not_reused_even_with_the_same_files(
    tmp_path, monkeypatch
) -> None:
    """The notebook imported the project, a file was edited, and the bundle copied the edited file: the
    files match, but what this process would run is the code imported before the edit."""
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    package = make_project(tmp_path / "src", answer=1)
    sys.path.insert(0, str(package.parent))
    importlib.invalidate_caches()
    assert importlib.import_module(f"{package.name}.serving").ANSWER == 1
    model = package / "model.py"
    model.write_text("ANSWER = 22\n")
    later = time.time() + 5
    os.utime(model, (later, later))
    bundle = write(tmp_path / "bundle", package)  # it carries ANSWER = 22

    with pytest.raises(CodeConflictError, match="changed on disk") as caught:
        load_trusted_predictor(bundle.root)
    assert caught.value.context["edited"] == [str(model.resolve())]


def test_a_package_the_code_needs_and_this_environment_lacks_is_refused_before_it_runs(
    tmp_path, caplog
) -> None:
    package = make_project(tmp_path / "src")
    bundle = write(tmp_path / "bundle", package)
    manifest = json.loads((bundle.root / "bundle.json").read_text())
    manifest["requires"] = {"not-installed-x5": "1.2.0", "torch-like-x5": "2.15.0+cpu", "pytest": "0.0.1"}
    (bundle.root / "bundle.json").write_text(json.dumps(manifest))

    with pytest.raises(MissingDependencyError) as caught:
        load_trusted_predictor(bundle.root)
    message = str(caught.value)
    assert "not installed here: not-installed-x5 1.2.0, torch-like-x5 2.15.0+cpu" in message
    assert 'pip install "not-installed-x5==1.2.0" "torch-like-x5==2.15.0"' in message
    assert "https://pytorch.org/get-started/locally/" in message
    assert caught.value.missing == ["not-installed-x5", "torch-like-x5"]
    assert isinstance(caught.value, ImportError)
    assert "written with pytest 0.0.1 (here" in caplog.text  # another version only gets a warning
    assert f"{package.name}.serving" not in sys.modules


def test_a_factory_that_is_missing_not_callable_or_not_a_predictor_is_an_error(tmp_path) -> None:
    package = make_project(tmp_path / "src")
    for attribute, message in [
        ("Absent.load", "has no"),
        ("not_a_function", "is not callable"),
        ("not_a_predictor", "has no predict method"),
    ]:
        root = tmp_path / attribute
        write(root, package, predictor=f"{package.name}.serving:{attribute}")
        with pytest.raises(BundleError, match=message):
            load_trusted_predictor(root)


def test_the_manifest_checks_the_code_and_predictor_fields() -> None:
    data = BundleManifest(artifacts={}).to_json()
    for bad in ([], {"root": "code"}, 1):
        with pytest.raises(BundleError, match="'code' must be null"):
            BundleManifest.from_json({**data, "code": bad})
    with pytest.raises(BundleError, match="'predictor' must be null"):
        BundleManifest.from_json({**data, "predictor": ["a:b"]})
    with pytest.raises(BundleError, match="invalid field"):
        BundleManifest.from_json({**data, "predictor": "no colon"})
    with pytest.raises(BundleError, match="stay inside the bundle"):
        BundleManifest.from_json({**data, "code": "../elsewhere"})
    for field in ("code", "predictor"):
        without = {name: value for name, value in data.items() if name != field}
        with pytest.raises(BundleError, match=f"lacks {field}"):
            BundleManifest.from_json(without)


def test_check_bundle_code_serves_the_bundle_alone_in_a_fresh_interpreter(tmp_path) -> None:
    bundle = write(tmp_path / "bundle", make_project(tmp_path / "src", answer=1))
    assert check_bundle_code(bundle.root, ["a", "bb"]).root == bundle.root


def edit_after_import(package: Path, answer: int) -> None:
    """Imports the project, then changes its answer on disk, as a notebook does when a file is edited and
    the kernel is not restarted."""
    sys.path.insert(0, str(package.parent))
    importlib.invalidate_caches()
    importlib.import_module(f"{package.name}.serving")
    model = package / "model.py"
    model.write_text(f"ANSWER = {answer}\n")
    later = time.time() + 5
    os.utime(model, (later, later))


def test_check_bundle_code_fails_when_this_process_runs_code_older_than_its_files(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    package = make_project(tmp_path / "src", answer=1)
    edit_after_import(package, answer=0)
    bundle = write(tmp_path / "bundle", package)
    with pytest.raises(AssertionError, match="cannot serve the bundle with the code it holds"):
        check_bundle_code(bundle.root, ["a"])


def test_check_bundle_code_compares_the_answers_even_without_bytecode_to_tell(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # no .pyc: the edit cannot be seen on disk
    package = make_project(tmp_path / "src", answer=1)
    edit_after_import(package, answer=0)
    bundle = write(tmp_path / "bundle", package)
    with pytest.raises(
        AssertionError, match=r"answers differently .*example 0's answer is 1 here and 0 there"
    ):
        check_bundle_code(bundle.root, ["a"])


def test_check_bundle_code_leaves_the_comparison_out_when_another_version_is_loaded(tmp_path) -> None:
    name = f"project_{uuid.uuid4().hex[:8]}"
    older = make_project(tmp_path / "v1", answer=1, name=name)
    sys.path.insert(0, str(older.parent))
    importlib.invalidate_caches()
    importlib.import_module(f"{name}.serving")
    later = write(tmp_path / "later", make_project(tmp_path / "v2", answer=0, name=name))
    assert check_bundle_code(later.root, ["a"]).root == later.root  # served by a process of its own


def test_check_bundle_code_fails_when_the_code_needs_a_module_it_does_not_carry(
    tmp_path, monkeypatch
) -> None:
    helper = f"helper_{uuid.uuid4().hex[:8]}"
    (tmp_path / "beside").mkdir()
    (tmp_path / "beside" / f"{helper}.py").write_text("VALUE = 1\n")
    package = make_project(tmp_path / "src", imports=f"import {helper}")
    bundle = write(tmp_path / "bundle", package)

    with pytest.raises(AssertionError, match=f"No module named '{helper}'"):
        check_bundle_code(bundle.root, ["a"])

    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "beside"))  # found, but no service would have it
    with pytest.raises(AssertionError, match="imported modules it does not carry"):
        check_bundle_code(bundle.root, ["a"])
    check_bundle_code(bundle.root, ["a"], allow=[helper])

    without = ArtifactBundle.write(tmp_path / "plain", files={"c": BundleFile.json("c.json", {})})
    with pytest.raises(AssertionError, match="names no predictor"):
        check_bundle_code(without.root, ["a"])


def test_outside_modules_names_what_came_from_neither_the_bundle_nor_an_installed_place(tmp_path) -> None:
    package = make_project(tmp_path / "src")
    sys.path.insert(0, str(tmp_path / "src"))
    __import__(f"{package.name}.serving")
    assert any(found.startswith(package.name) for found in outside_modules(tmp_path / "bundle", set()))
    assert not any(found.startswith(package.name) for found in outside_modules(tmp_path / "src", set()))
    assert not any(found.startswith(package.name) for found in outside_modules(tmp_path, {package.name}))


def test_check_bundle_code_without_inputs_needs_the_example_a_proved_bundle_keeps(tmp_path) -> None:
    bundle = write(tmp_path / "bundle", make_project(tmp_path / "src"))  # written without a class: no example
    with pytest.raises(AssertionError, match="keeps no example .*: pass the inputs to check it with"):
        check_bundle_code(bundle.root)
    assert check_bundle_code(bundle.root, ["a"]).root == bundle.root
