"""`save_bundle`: the trained model and the validation data training used are all it takes; what cannot
travel is refused before anything is written, and a model of its own class goes through the same door.

The notebook is simulated the way IPython runs one: each cell is compiled from a file name the kernel keeps
in `linecache`, and every cell runs in one namespace named `__main__`.
"""

import builtins
import importlib
import json
import linecache
import logging
import textwrap
import uuid
from collections.abc import Iterator
from importlib import metadata
from typing import Any

import pytest
from conftest import import_package

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")
pytest.importorskip("safetensors")
datasets = pytest.importorskip("sklearn.datasets")
nn = torch.nn

from bundle_checks import check_bundle_code  # noqa: E402

from torchstack64 import LabeledData, LabelSchema, save_bundle  # noqa: E402
from torchstack64.artifacts import (  # noqa: E402
    ArtifactBundle,
    BundleError,
    BundleExistsError,
    ProofError,
    TorchClassifier,
    load_trusted_predictor,
)
from torchstack64.artifacts.saving import missing_evidence  # noqa: E402
from torchstack64.training import FitConfig, OptimConfig, SupervisedTask, Trainer  # noqa: E402

pytestmark = pytest.mark.usefixtures("isolated_imports")

DIGITS = (
    """
    import functools

    import numpy as np
    import torch
    from torch import nn
    """,
    """
    def mlp(hidden=32):
        return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 10))


    def to_network(images):  # 8 x 8 of 0 to 16 -> 64 numbers of 0 to 1
        return torch.as_tensor(np.asarray(images, dtype=np.float32).reshape(len(images), 64) / 16.0)
    """,
)

LINEAR = """
import numpy as np

from torchstack64.artifacts import BundlePredictor, LabelSchema


class Linear(BundlePredictor[list[float], int]):
    label_schema = LabelSchema.of([0, 1, 2])

    def __init__(self, coef, intercept):
        self.coef, self.intercept = coef, intercept

    @classmethod
    def pack(cls, model):
        return {"coefficients": {"coef": model.coef_, "intercept": model.intercept_}}

    @classmethod
    def unpack(cls, bundle, device):
        found = bundle.read_tensors("coefficients", framework="np")
        return cls(found["coef"], found["intercept"])

    @classmethod
    def trained_predict(cls, model, rows):
        return model.predict(rows)

    def predict(self, inputs):
        x = np.asarray(inputs, dtype="float64")
        return self.label_schema.decode((x @ self.coef.T + self.intercept).argmax(1).tolist())


def rows(inputs):
    return np.asarray(inputs, dtype="float64")
"""


@pytest.fixture
def cells() -> Iterator[Any]:
    """Runs cells as a notebook kernel would, and forgets them afterwards."""
    names: list[str] = []
    namespace: dict[str, Any] = {"__name__": "__main__", "__builtins__": builtins}

    def run(*texts: str) -> dict[str, Any]:
        for text in texts:
            source = textwrap.dedent(text).lstrip("\n")
            filename = f"<cell-{uuid.uuid4().hex[:12]}>"
            linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
            names.append(filename)
            exec(compile(source, filename, "exec"), namespace)
        return namespace

    yield run
    for filename in names:
        linecache.cache.pop(filename, None)


@pytest.fixture(scope="module")
def digits():
    found = datasets.load_digits()
    order = numpy.random.default_rng(0).permutation(len(found.target))
    return found.images[order], found.target[order]


def fit(network, loader, epochs=3):
    torch.manual_seed(0)
    task = SupervisedTask(nn.CrossEntropyLoss(), optim=OptimConfig(lr=3e-3))
    Trainer(network, task, FitConfig(epochs=epochs, device="cpu", seed=0)).fit(loader)
    return network


def test_the_digits_of_a_notebook_save_with_nothing_declared_twice_and_serve_alone(
    cells, digits, tmp_path, caplog
) -> None:
    caplog.set_level(logging.INFO, logger="torchstack64")
    notebook = cells(*DIGITS)
    images, target = digits
    data = LabeledData(images, target, prepare=notebook["to_network"], schema=LabelSchema.of(range(10)))
    train, val = data[:1300], data[1300:]
    model = fit(notebook["mlp"](hidden=32), train.loader(batch_size=64, shuffle=True))
    model.train()

    bundle = save_bundle(model, tmp_path / "digits", data=val, predictor=TorchClassifier)

    assert model.training  # given back in the mode it was in
    written = sorted(
        path.relative_to(bundle.root).as_posix() for path in bundle.root.rglob("*") if path.is_file()
    )
    module = next(name for name in written if name.startswith("code/notebook_"))
    assert written == sorted(
        [
            "bundle.json",
            module,
            "network.pt",
            "prepare.pt",
            "proofs/example.json",
            "reading.json",
            "weights.safetensors",
        ]
    )
    text = (bundle.root / module).read_text()
    assert "def to_network(images):" in text and "def mlp" not in text  # the network needs no function
    assert bundle.predictor == "torchstack64.artifacts:TorchClassifier.load" and bundle.code == "code"
    assert {"numpy", "torch", "safetensors", "torchstack64"} <= set(bundle.manifest.requires)
    assert bundle.manifest.requires["torch"] == metadata.version("torch")
    assert bundle.proofs.passed == (
        "determinism",
        "preparation",
        "round_trip",
        "outputs",
        "batch",
        "contract",
        "labels",
    )
    assert "proved on 32 examples" in caplog.text
    kept = json.loads((bundle.root / "proofs" / "example.json").read_text())
    assert (
        len(kept["inputs"]) == 32 and len(kept["inputs"][0]) == 8
    )  # the raw images, as a request sends them

    check_bundle_code(bundle.root)  # served alone, in a fresh interpreter, as the training process serves it
    served = load_trusted_predictor(bundle.root)
    model.eval()
    with torch.inference_mode():
        expected = model(notebook["to_network"](images[1300:1340])).argmax(1).tolist()
    assert served.predict(images[1300:1340].tolist()) == expected


@pytest.mark.parametrize(
    ("save", "error", "message"),
    [
        ({"data": "val"}, TypeError, "data is the validation data training used: a LabeledData"),
        ({"predictor": None}, TypeError, "save_bundle needs predictor=, the class that serves the model"),
        ({"outputs": "softmax"}, ValueError, "outputs is one of"),
        ({"batch_dependent": "yes"}, TypeError, "batch_dependent is True or False"),
        ({"predictor": object}, TypeError, "predictor is TorchClassifier, or a predictor class of your own"),
        ({"atol": -1}, ValueError, "atol is how far apart"),
    ],
)
def test_what_does_not_fit_is_refused_before_anything_is_written(
    cells, digits, tmp_path, save, error, message
) -> None:
    notebook = cells(*DIGITS)
    images, target = digits
    data = LabeledData(
        images[:40], target[:40], prepare=notebook["to_network"], schema=LabelSchema.of(range(10))
    )
    arguments = {"data": data, "predictor": TorchClassifier, **save}
    with pytest.raises(error, match=message):
        save_bundle(notebook["mlp"](), tmp_path / "bundle", **arguments)
    assert not any(tmp_path.iterdir())
    with pytest.raises(TypeError, match="TorchClassifier serves a trained PyTorch network, an nn.Module"):
        save_bundle(object(), tmp_path / "bundle", data=data, predictor=TorchClassifier)


def test_a_preparation_that_cannot_travel_is_refused_before_anything_is_written(
    cells, digits, tmp_path
) -> None:
    notebook = cells(
        *DIGITS,
        """
        MEAN = np.full(64, 8.0)  # built at run time, and read as a global by the preparation


        def centred(images):
            rows = np.asarray(images, dtype=np.float32).reshape(len(images), 64)
            return torch.as_tensor((rows - MEAN) / 16)


        def make():
            def inner(images):
                return to_network(images)

            return inner


        def with_mean(images, mean):
            rows = np.asarray(images, dtype=np.float32).reshape(len(images), 64)
            return torch.as_tensor((rows - mean) / 16)
        """,
    )
    images, target = digits
    schema = LabelSchema.of(range(10))
    model = notebook["mlp"]()
    for prepare, message in [
        (lambda batch: notebook["to_network"](batch), "it is, or holds, a lambda, which has no name"),
        (notebook["make"](), "make.<locals>.inner is defined inside a function"),
        (
            notebook["centred"],
            "MEAN is a ndarray built at run time. A value built at run time travels as the state",
        ),
    ]:
        data = LabeledData(images[:40], target[:40], prepare=prepare, schema=schema)
        with pytest.raises(BundleError, match=message):
            save_bundle(model, tmp_path / "bundle", data=data, predictor=TorchClassifier)
        assert not any(tmp_path.iterdir())
    # the way out the message gives: the value as the state of the preparation
    prepare = notebook["functools"].partial(notebook["with_mean"], mean=notebook["MEAN"])
    data = LabeledData(images[:40], target[:40], prepare=prepare, schema=schema)
    bundle = save_bundle(model, tmp_path / "bundle", data=data, predictor=TorchClassifier)
    assert "preparation" in bundle.proofs.passed


def test_a_folder_with_files_is_kept_unless_overwrite_and_metrics_and_metadata_are_recorded(
    cells, digits, tmp_path
) -> None:
    notebook = cells(*DIGITS)
    images, target = digits
    data = LabeledData(
        images[:40], target[:40], prepare=notebook["to_network"], schema=LabelSchema.of(range(10))
    )
    model = notebook["mlp"]()
    bundle = save_bundle(
        model,
        tmp_path / "bundle",
        data=data,
        predictor=TorchClassifier,
        metrics={"val_f1": 0.5},
        metadata={"run": "x"},
    )
    assert bundle.metrics == {"val_f1": 0.5} and bundle.metadata == {"run": "x"}
    with pytest.raises(BundleExistsError):
        save_bundle(model, tmp_path / "bundle", data=data, predictor=TorchClassifier)
    again = save_bundle(model, tmp_path / "bundle", data=data, predictor=TorchClassifier, overwrite=True)
    assert ArtifactBundle.read(tmp_path / "bundle", verify=True).manifest == again.manifest


# -- a model of its own class --------------------------------------------------------------------------------


@pytest.fixture
def linear(tmp_path):
    name = f"own_{uuid.uuid4().hex[:8]}"
    import_package(tmp_path / "src", name, {"serving.py": LINEAR})
    return importlib.import_module(f"{name}.serving")


def test_a_model_the_library_does_not_run_saves_with_its_class_and_its_answers(linear, tmp_path) -> None:
    linear_model = pytest.importorskip("sklearn.linear_model")
    generator = numpy.random.default_rng(0)
    x = generator.normal(size=(96, 4)) + 2.0
    y = (x[:, 0] > 2).astype(int) + (x[:, 1] > 2.5).astype(int)
    data = LabeledData(x, y, prepare=linear.rows, schema=LabelSchema.of([0, 1, 2]))
    model = linear_model.LogisticRegression(max_iter=500).fit(x[:64], y[:64])

    with pytest.raises(TypeError, match="unexpected keyword argument 'expected'"):
        save_bundle(
            model, tmp_path / "linear", data=data[64:], predictor=linear.Linear, expected=model.predict
        )
    with pytest.raises(ValueError, match="outputs= says how the library reads a network's outputs"):
        save_bundle(
            model,
            tmp_path / "linear",
            data=data[64:],
            predictor=linear.Linear,
            outputs="probabilities",
        )
    bundle = save_bundle(model, tmp_path / "linear", data=data[64:], predictor=linear.Linear)
    assert bundle.predictor == f"{linear.__name__}:Linear.load"
    assert {"answers", "labels", "determinism", "batch", "contract"} <= set(bundle.proofs.passed)
    assert bundle.proofs.skipped["preparation"] == "a model of its own class: the library does not run it"
    predictor = linear.Linear.load(bundle.root)  # with the class at hand, nothing to trust
    assert predictor.predict(x[:10].tolist()) == model.predict(x[:10]).tolist()
    served = load_trusted_predictor(bundle.root)
    assert served.predict(x[:10].tolist()) == model.predict(x[:10]).tolist()

    with pytest.raises(ProofError, match="not in the order of the model's classes_ \\(0, 1, 2\\)") as caught:
        save_bundle(
            model,
            tmp_path / "reordered",
            data=LabeledData(x, y, prepare=linear.rows, schema=LabelSchema("categorical", (2, 1, 0)))[64:],
            predictor=linear.Linear,
        )
    assert caught.value.proof == "labels"


def test_a_writer_for_the_mlflow_logger_is_checked_before_the_fit(cells, digits, linear) -> None:
    import functools

    notebook = cells(*DIGITS)
    images, target = digits
    data = LabeledData(
        images[:40], target[:40], prepare=notebook["to_network"], schema=LabelSchema.of(range(10))
    )
    own = functools.partial(save_bundle, data=data, predictor=TorchClassifier)
    assert missing_evidence(own) is None
    assert (
        missing_evidence(
            functools.partial(functools.partial(save_bundle), data=data, predictor=TorchClassifier)
        )
        is None
    )
    assert (
        "pass bundle=functools.partial(save_bundle, data=val, predictor=TorchClassifier)"
        in missing_evidence(save_bundle)
    )
    assert "without predictor=, the class that serves the model" in missing_evidence(
        functools.partial(save_bundle, data=data)
    )
    assert "data is the validation data training used: a LabeledData" in missing_evidence(
        functools.partial(save_bundle, data=[1, 2])
    )
    # a class of one's own is complete without the model: it says how the trained model answers itself
    assert missing_evidence(functools.partial(save_bundle, data=data, predictor=linear.Linear)) is None
    assert missing_evidence(lambda model, folder: None) is None  # a writer of one's own is not checked
