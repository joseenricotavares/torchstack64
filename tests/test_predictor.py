"""A predictor read back from a bundle: a class of the project's own for a model the library does not run,
saved with its code through `save_bundle`, and a PyTorch network from a project's package, served alone.

Each class here lives where a project keeps it, in a package on disk, or in notebook cells (simulated the
way IPython runs them), because the bundle carries the code from where it was defined.
"""

import builtins
import functools
import importlib
import linecache
import os
import sys
import textwrap
import time
import uuid
from importlib import metadata
from typing import get_args

import pytest

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")

from bundle_checks import check_bundle_code  # noqa: E402

from torchstack64 import LabeledData, save_bundle  # noqa: E402
from torchstack64.artifacts import (  # noqa: E402
    ArtifactBundle,
    BundleError,
    BundleFile,
    BundlePredictor,
    LabelSchema,
    LocalPathSource,
    TorchClassifier,
    UnknownArtifactError,
    load_trusted_predictor,
)
from torchstack64.core import Predictor, ProbabilisticPredictor  # noqa: E402

pytestmark = pytest.mark.usefixtures("isolated_imports")

BINARY = LabelSchema("binary", (0, 1), threshold=0.5)
INPUTS = ["a", "ab", "abc", "abcd"]

ECHO = """
from torchstack64.artifacts import BundlePredictor, LabelSchema


class Echo(BundlePredictor[str, int]):
    label_schema = LabelSchema("binary", (0, 1), threshold=0.5)

    def __init__(self, threshold):
        self.threshold = threshold

    @classmethod
    def pack(cls, model):
        return {"config": {"threshold": model["threshold"]}, "card": "answers 1 for long inputs"}

    @classmethod
    def unpack(cls, bundle, device):
        return cls(bundle.read_json("config")["threshold"])

    @classmethod
    def trained_predict(cls, model, rows):
        return [int(len(x) >= model["threshold"]) for x in rows]

    def predict(self, inputs):
        return [int(len(x) >= self.threshold) for x in inputs]
"""


def import_from_package(folder, name: str, files: dict[str, str]):
    """Writes a package under `folder`, puts `folder` on the import path and imports the package."""
    package = folder / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    for relative, text in files.items():
        (package / relative).write_text(textwrap.dedent(text).lstrip("\n"))
    sys.path.insert(0, str(folder))
    importlib.invalidate_caches()
    return package


@pytest.fixture
def echo(tmp_path):
    name = f"echo_{uuid.uuid4().hex[:8]}"
    package = import_from_package(tmp_path / "src", name, {"serving.py": ECHO})
    return importlib.import_module(f"{name}.serving").Echo, package


def rule(threshold: int):
    """The trained model's answers: the model an echo packs is a rule, `len(x) >= threshold`."""

    def answers(rows):
        return [int(len(x) >= threshold) for x in rows]

    return answers


def echo_data(threshold: int, schema: LabelSchema = BINARY) -> LabeledData:
    return LabeledData(INPUTS, rule(threshold)(INPUTS), prepare=list, schema=schema)


def test_save_writes_the_bundle_with_the_class_and_its_code(echo, tmp_path) -> None:
    Echo, package = echo
    bundle = save_bundle(
        {"threshold": 3},
        tmp_path / "bundle",
        data=echo_data(3),
        predictor=Echo,
        metrics={"val_f1": 0.5},
    )

    assert bundle.label_schema == BINARY
    assert bundle.manifest.artifacts == {"config": "config.json", "card": "card.txt"}
    assert bundle.proofs.passed == ("determinism", "answers", "batch", "contract", "labels")
    assert bundle.proofs.example == "proofs/example.json"
    assert bundle.predictor == f"{package.name}.serving:Echo.load" and bundle.code == "code"
    assert (bundle.root / "code" / package.name / "serving.py").read_text() == (
        package / "serving.py"
    ).read_text()
    assert bundle.manifest.requires == {"torchstack64": metadata.version("torchstack64")}
    assert bundle.metrics == {"val_f1": 0.5}


def test_load_builds_the_predictor_from_a_folder_a_source_or_a_text(echo, tmp_path) -> None:
    Echo, _ = echo
    written = save_bundle({"threshold": 3}, tmp_path / "bundle", data=echo_data(3), predictor=Echo)

    for source in (written.root, LocalPathSource(written.root), str(written.root), written):
        predictor = Echo.load(source)
        assert predictor.predict(["ab", "abc", "abcd"]) == [0, 1, 1]
        assert predictor.bundle.manifest == written.manifest
        assert predictor.label_schema == BINARY
    assert isinstance(predictor, Predictor) and not isinstance(predictor, ProbabilisticPredictor)


def test_the_label_schema_of_the_data_travels_in_its_bundle(echo, tmp_path) -> None:
    Echo, _ = echo
    other = LabelSchema("binary", (1, 0), threshold=0.5)
    save_bundle({"threshold": 1}, tmp_path / "bundle", data=echo_data(1, other), predictor=Echo)
    assert Echo.load(tmp_path / "bundle").label_schema == other
    assert Echo.label_schema == BINARY  # the class keeps its own


def test_the_input_and_output_types_are_declared_on_the_class(echo) -> None:
    Echo, _ = echo
    assert get_args(Echo.__orig_bases__[0]) == (str, int)


def test_a_bundle_another_class_wrote_fails_on_the_artifact_it_lacks_and_lists_the_ones_it_has(
    echo, tmp_path
) -> None:
    Echo, _ = echo
    ArtifactBundle.write(tmp_path / "other", files={"coefficients": BundleFile.json("c.json", {})})
    with pytest.raises(UnknownArtifactError, match="no artifact named 'config'") as caught:
        Echo.load(tmp_path / "other")
    assert caught.value.known == ["coefficients"]


def test_a_class_that_is_not_finished_cannot_be_saved_or_loaded(tmp_path) -> None:
    class NoPredict(BundlePredictor[str, str]):
        @classmethod
        def pack(cls, model):
            return {}

    with pytest.raises(
        TypeError, match="cannot be saved: it does not write predict, trained_predict, unpack"
    ):
        save_bundle(None, tmp_path / "a", data=echo_data(1), predictor=NoPredict)
    with pytest.raises(TypeError, match="Can't instantiate abstract class NoPredict"):
        NoPredict()
    assert not (tmp_path / "a").exists()


def test_a_class_that_does_not_say_how_the_trained_model_answers_cannot_be_saved(tmp_path) -> None:
    class NoReference(BundlePredictor[str, int]):
        @classmethod
        def pack(cls, model):
            return {}

        @classmethod
        def unpack(cls, bundle, device):
            return cls()

        def predict(self, inputs):
            return [0 for _ in inputs]

    with pytest.raises(TypeError, match="NoReference cannot be saved: it does not write trained_predict"):
        save_bundle(None, tmp_path / "a", data=echo_data(1), predictor=NoReference)
    assert not (tmp_path / "a").exists()


def test_what_the_class_says_the_trained_model_answers_is_one_answer_per_row(tmp_path) -> None:
    class OneNumber(BundlePredictor[str, int]):
        @classmethod
        def pack(cls, model):
            return {}

        @classmethod
        def unpack(cls, bundle, device):
            return cls()

        @classmethod
        def trained_predict(cls, model, rows):
            return 1

        def predict(self, inputs):
            return [1 for _ in inputs]

    with pytest.raises(
        TypeError, match="OneNumber.trained_predict gives one answer per row, as a list or an array"
    ):
        save_bundle(None, tmp_path / "a", data=echo_data(1), predictor=OneNumber)
    assert not (tmp_path / "a").exists()


def test_pack_and_unpack_that_break_the_contract_say_so(tmp_path) -> None:
    name = f"broken_{uuid.uuid4().hex[:8]}"
    import_from_package(
        tmp_path / "src",
        name,
        {
            "serving.py": """
                from torchstack64.artifacts import BundlePredictor


                class Listy(BundlePredictor[str, str]):
                    @classmethod
                    def pack(cls, model):
                        return ["not", "a", "mapping"]

                    @classmethod
                    def unpack(cls, bundle, device):
                        return cls()

                    @classmethod
                    def trained_predict(cls, model, rows):
                        return list(rows)

                    def predict(self, inputs):
                        return list(inputs)


                class Wrong(Listy):
                    @classmethod
                    def pack(cls, model):
                        return {"config": {}}

                    @classmethod
                    def unpack(cls, bundle, device):
                        return object()
            """
        },
    )
    serving = importlib.import_module(f"{name}.serving")
    data = LabeledData(INPUTS, INPUTS, prepare=list, schema=LabelSchema.of(INPUTS))
    with pytest.raises(TypeError, match="Listy.pack must return a mapping"):
        save_bundle(None, tmp_path / "listy", data=data, predictor=serving.Listy)
    with pytest.raises(BundleError, match="Wrong.unpack returned object, not a Wrong"):
        save_bundle(None, tmp_path / "wrong", data=data, predictor=serving.Wrong)
    assert not (tmp_path / "wrong").exists()  # the staged bundle was read back before it was published


def test_saving_warns_when_the_class_file_changed_after_its_import(echo, tmp_path, caplog) -> None:
    Echo, package = echo
    serving = package / "serving.py"
    serving.write_text(serving.read_text() + "\n# edited after the import\n")
    later = time.time() + 5
    os.utime(serving, (later, later))
    if not (package / "__pycache__").exists():
        pytest.skip("bytecode is not written here, so an edit after the import cannot be seen")
    save_bundle({"threshold": 1}, tmp_path / "bundle", data=echo_data(1), predictor=Echo)
    assert "changed on disk after this process imported it" in caplog.text


def test_a_class_defined_in_notebook_cells_travels_as_a_module_and_serves_alone(tmp_path) -> None:
    namespace = {"__name__": "__main__", "__builtins__": builtins}
    names = []
    try:
        for text in (
            "from torchstack64.artifacts import BundlePredictor, LabelSchema\nLIMIT = 3\n",
            "def longer(x):\n    return int(len(x) >= LIMIT)\n",
            textwrap.dedent(
                """
                class CellEcho(BundlePredictor[str, int]):
                    label_schema = LabelSchema("binary", (0, 1), threshold=0.5)

                    @classmethod
                    def pack(cls, model):
                        return {"config": {}}

                    @classmethod
                    def unpack(cls, bundle, device):
                        return cls()

                    @classmethod
                    def trained_predict(cls, model, rows):
                        return [longer(x) for x in rows]

                    def predict(self, inputs):
                        return [longer(x) for x in inputs]
                """
            ).lstrip(),
        ):
            filename = f"<cell-{uuid.uuid4().hex[:12]}>"
            linecache.cache[filename] = (len(text), None, text.splitlines(keepends=True), filename)
            names.append(filename)
            exec(compile(text, filename, "exec"), namespace)

        bundle = save_bundle(None, tmp_path / "bundle", data=echo_data(3), predictor=namespace["CellEcho"])
    finally:
        for filename in names:
            linecache.cache.pop(filename, None)

    assert bundle.predictor == "cell_echo:CellEcho.load"
    generated = (bundle.root / "code" / "cell_echo.py").read_text()
    assert generated.startswith("# Generated by torchstack64 from the notebook cells that define CellEcho")
    assert "LIMIT = 3" in generated and "def longer(x):" in generated
    assert bundle.manifest.requires == {"torchstack64": metadata.version("torchstack64")}
    check_bundle_code(bundle.root)  # the module alone serves its example, in a fresh interpreter


# -- a PyTorch network from a project's package --------------------------------------------------------------

TORCH_MODEL = """
from torch import nn


def build_model(hidden=4):
    return nn.Sequential(nn.Linear(4, hidden), nn.Dropout(0.5), nn.Linear(hidden, 2))
"""

PREPARATION = """
import numpy as np
import torch


class Vocabulary:
    def __init__(self, words):
        self.ids = {word: n for n, word in enumerate(words)}


def rows(inputs):
    return torch.as_tensor(np.asarray(inputs, dtype="float32"))


def counted(inputs, vocabulary):
    return torch.as_tensor(np.asarray(inputs, dtype="float32")) * len(vocabulary.ids)
"""


@pytest.fixture
def project(tmp_path):
    pytest.importorskip("safetensors")
    name = f"tiny_{uuid.uuid4().hex[:8]}"
    import_from_package(tmp_path / "src", name, {"model.py": TORCH_MODEL, "preparation.py": PREPARATION})
    model = importlib.import_module(f"{name}.model")
    preparation = importlib.import_module(f"{name}.preparation")
    rows = torch.randn(10, 4, generator=torch.Generator().manual_seed(0))
    labels = [int(value > 0) for value in rows[:, 0].tolist()]
    return model, preparation, rows, labels


def test_a_network_of_a_package_serves_alone_in_inference_mode(project, tmp_path) -> None:
    model, preparation, rows, labels = project
    network = model.build_model(hidden=8)
    data = LabeledData(rows.numpy(), labels, prepare=preparation.rows, schema=BINARY)
    bundle = save_bundle(network, tmp_path / "bundle", data=data, predictor=TorchClassifier)

    assert {"numpy", "torch", "torchstack64", "safetensors"} <= set(bundle.manifest.requires)
    package = preparation.__name__.split(".")[0]
    assert (bundle.root / "code" / package / "preparation.py").is_file()

    predictor = load_trusted_predictor(bundle.root, device="cpu")
    raw = [[0.1, 0.2, 0.3, 0.4], [1.0, -1.0, 0.5, 0.0]]
    assert predictor.network.training is False  # dropout is off when serving
    assert predictor.predict_proba(raw) == predictor.predict_proba(raw)
    out = predictor.forward(torch.ones(1, 4))
    assert not out.requires_grad and out.device.type == "cpu"
    for name, value in network.state_dict().items():
        assert torch.equal(predictor.network.state_dict()[name], value)
    assert network.training is True  # the proofs ran it in evaluation mode, and gave its mode back
    check_bundle_code(bundle.root, raw)
    check_bundle_code(bundle.root)  # the example the bundle keeps


def test_the_state_of_a_preparation_travels_inside_it(project, tmp_path) -> None:
    model, preparation, rows, labels = project
    vocabulary = preparation.Vocabulary(["a", "b", "c"])
    prepare = functools.partial(preparation.counted, vocabulary=vocabulary)
    data = LabeledData(rows.numpy(), labels, prepare=prepare, schema=BINARY)
    bundle = save_bundle(
        model.build_model(hidden=8), tmp_path / "bundle", data=data, predictor=TorchClassifier
    )
    served = load_trusted_predictor(bundle.root)
    assert isinstance(served.prepare, functools.partial) and served.prepare.keywords["vocabulary"].ids == {
        "a": 0,
        "b": 1,
        "c": 2,
    }
    assert served.prepare.keywords["vocabulary"] is not vocabulary  # read back, not shared
