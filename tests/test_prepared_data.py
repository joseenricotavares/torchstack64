"""`PreparedData`: the raw inputs and the preparation, without labels. A network trained on it (an autoencoder
here) goes through the trainer and `save_bundle` like a classifier: a predictor class writes what the bundle
answers, and the proofs that compare labels say why they did not run."""

import copy
import importlib
import uuid

import pytest
from conftest import import_package

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")
pytest.importorskip("safetensors")
nn = torch.nn

from torchstack64 import LabeledData, LabelSchema, PreparedData, save_bundle  # noqa: E402
from torchstack64.artifacts import TorchClassifier, load_trusted_predictor  # noqa: E402
from torchstack64.artifacts.proofs import Example  # noqa: E402
from torchstack64.training import FitConfig, OptimConfig, SupervisedTask, Trainer  # noqa: E402

pytestmark = pytest.mark.usefixtures("isolated_imports")

PROJECT = """
import numpy as np
import torch
from torch import nn

from torchstack64.artifacts import TorchPredictor


def autoencoder():
    return nn.Sequential(nn.Linear(4, 2), nn.Tanh(), nn.Linear(2, 4))


def rows(inputs):
    return torch.as_tensor(np.asarray(inputs, dtype="float32"))


class ReconstructionError(TorchPredictor[list[float], float]):
    def predict(self, inputs):
        x = self.prepare(inputs)
        return ((self.forward(x).cpu() - x) ** 2).mean(1).tolist()
"""


@pytest.fixture
def project(tmp_path):
    name = f"unlabeled_{uuid.uuid4().hex[:8]}"
    import_package(tmp_path / "src", name, {"project.py": PROJECT})
    return importlib.import_module(f"{name}.project")


def points(rows=80, seed=0):
    """Points near a plane of two dimensions in four: what a two-dimensional autoencoder learns to rebuild."""
    generator = numpy.random.default_rng(seed)
    plane = generator.normal(size=(rows, 2))
    return plane @ generator.normal(size=(2, 4)) + 0.01 * generator.normal(size=(rows, 4))


class Counting:
    """A preparation that counts how many times, and on how many rows, it was called."""

    def __init__(self, prepare):
        self.prepare, self.calls = prepare, []

    def __call__(self, batch):
        self.calls.append(len(batch))
        return self.prepare(batch)


def test_the_inputs_are_prepared_once_and_served_alone_in_batches(project) -> None:
    counting = Counting(project.rows)
    data = PreparedData(points(10), prepare=counting)
    assert counting.calls == [10] and len(data) == 10 and data.prepared.shape == (10, 4)
    assert data.schema is None and not hasattr(data, "labels") and not hasattr(data, "targets")
    assert repr(data) == "PreparedData(10 rows; prepared Tensor (10, 4) float32)"
    part = data[[7, 2, 5]]
    assert type(part) is PreparedData and torch.equal(part.prepared, data.prepared[[7, 2, 5]])
    assert counting.calls == [10]  # the subset is not prepared again
    batches = list(data.loader(batch_size=4))
    assert [len(batch) for batch in batches] == [1, 1, 1]  # (prepared,), as the loader collates it
    assert [len(batch[0]) for batch in batches] == [4, 4, 2]
    assert torch.equal(batches[0][0], data.prepared[:4])
    with pytest.raises(ValueError, match="a PreparedData needs at least one row"):
        PreparedData([], prepare=project.rows)


def test_labeled_data_is_prepared_data_with_labels_and_keeps_its_kind_in_a_subset(project) -> None:
    labeled = LabeledData(
        points(10), [0, 1] * 5, prepare=project.rows, schema=LabelSchema.of([0, 1], threshold=0.5)
    )
    assert isinstance(labeled, PreparedData)
    part = labeled[[3, 4]]
    assert type(part) is LabeledData and part.labels == [1, 0] and part.targets.tolist() == [1, 0]
    assert part.schema is labeled.schema


def test_the_example_has_the_inputs_and_their_preparation_and_no_labels(project) -> None:
    data = PreparedData(points(40), prepare=project.rows)
    example = data.example()
    assert isinstance(example, Example) and len(example) == 32
    assert example.labels is None and example.targets is None
    assert torch.equal(example.prepared, project.rows(example.inputs))
    assert data.example().inputs == example.inputs  # the same rows, drawn with the same seed
    with pytest.raises(ValueError, match="a bundle is proved on at least 2 rows"):
        data[:1].example()


def test_an_autoencoder_trains_on_its_inputs_and_saves_with_a_class_that_writes_its_answer(
    project, tmp_path
) -> None:
    data = PreparedData(points(), prepare=project.rows)
    train, val = data[:60], data[60:]
    torch.manual_seed(0)
    model = project.autoencoder()
    untrained = copy.deepcopy(model)
    task = SupervisedTask(
        nn.MSELoss(), optim=OptimConfig(lr=1e-2), unpack=lambda batch: (batch[0], batch[0], None)
    )
    Trainer(model, task, FitConfig(epochs=40, device="cpu", seed=0)).fit(
        train.loader(batch_size=16, shuffle=True), val.loader(batch_size=20)
    )

    with pytest.raises(TypeError, match="answers one of a label schema's classes, and there is none"):
        save_bundle(model, tmp_path / "refused", data=val, predictor=TorchClassifier)
    assert not (tmp_path / "refused").exists()

    bundle = save_bundle(model, tmp_path / "autoencoder", data=val, predictor=project.ReconstructionError)
    assert bundle.label_schema is None
    assert bundle.proofs.passed == ("determinism", "preparation", "round_trip", "batch", "contract")
    assert bundle.proofs.skipped["outputs"] == "no label schema: the predictor answers no classes"
    assert bundle.proofs.skipped["labels"] == "the bundle answers no classes"
    assert bundle.proofs.skipped["units"] == "no labels and targets in the example"

    served = load_trusted_predictor(bundle.root)
    assert not hasattr(served, "predict_proba")
    x = val.prepared
    with torch.inference_mode():
        trained = ((model.eval()(x) - x) ** 2).mean(1)
        before = ((untrained.eval()(x) - x) ** 2).mean(1)
    assert numpy.allclose(served.predict(val.inputs.tolist()), trained.numpy(), atol=1e-6)
    assert trained.mean() < before.mean() / 2  # it learned to rebuild the plane
