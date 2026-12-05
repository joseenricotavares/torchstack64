"""`save_bundle` proves a bundle before it exists: each proof refuses the mistake it is there for, nothing is
published when one does, and the bundle keeps what was proved."""

import importlib
import json
import logging
import uuid

import pytest
from conftest import import_package

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")
pytest.importorskip("safetensors")
nn = torch.nn

from torchstack64 import LabeledData, LabelSchema, save_bundle  # noqa: E402
from torchstack64.artifacts import (  # noqa: E402
    ArtifactBundle,
    ProofError,
    TorchClassifier,
    TorchPredictor,
    load_trusted_predictor,
)
from torchstack64.training import FitConfig, OptimConfig, SupervisedTask, Trainer  # noqa: E402

pytestmark = pytest.mark.usefixtures("isolated_imports")

MODELS = """
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from torchstack64.artifacts import BundlePredictor, LabelSchema, TorchPredictor


def mlp(hidden=8, classes=3):
    return nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, classes))


def soft(hidden=8):
    return nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, 3), nn.Softmax(dim=1))


def one_logit():
    return nn.Sequential(nn.Linear(4, 1))


def sigmoid_ending(hidden=8):
    return nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, 1), nn.Sigmoid())


def rows(inputs):
    return torch.as_tensor(np.asarray(inputs, dtype="float32"))


class Shift:
    \"\"\"A preparation that learned a shift from the training rows, and whose pickling forgets it.\"\"\"

    def __init__(self, shift):
        self.shift = shift

    def __call__(self, inputs):
        return torch.as_tensor(np.asarray(inputs, dtype="float32") - self.shift)

    def __getstate__(self):
        return {"shift": 0.0}


class Sampling(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 3)

    def forward(self, x):
        return F.dropout(self.layer(x), p=0.5)  # without training=self.training: on when serving too


class Forgetful(nn.Module):
    \"\"\"A network whose pickling leaves out a value it computes with.\"\"\"

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 3)
        self.scale = 1.0

    def forward(self, x):
        return self.layer(x) * self.scale

    def __getstate__(self):
        state = dict(super().__getstate__())
        state["scale"] = 1.0
        return state


class CentredOnTheCall(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 3)

    def forward(self, x):
        return self.layer(x - x.mean(dim=0))  # a normalization fitted on the request itself


class OneColumn(TorchPredictor[list[float], int]):
    def predict_proba(self, inputs):
        return self.forward(self.prepare(inputs)).sigmoid().tolist()  # one column, for two classes

    def predict(self, inputs):
        return [int(row[0] >= 0.5) for row in self.predict_proba(inputs)]


class Standardized(TorchPredictor[list[float], float]):
    def predict(self, inputs):
        return self.forward(self.prepare(inputs)).squeeze(1).tolist()  # in the units the loss saw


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


class Proba(Linear):

    @classmethod
    def trained_predict_proba(cls, model, rows):
        return model.predict_proba(rows)

    def predict_proba(self, inputs):
        x = np.asarray(inputs, dtype="float64")
        scores = x @ self.coef.T + self.intercept
        exp = np.exp(scores - scores.max(1, keepdims=True))
        return (exp / exp.sum(1, keepdims=True)).tolist()


class ProbaOnlyOfTheModel(Linear):

    @classmethod
    def trained_predict_proba(cls, model, rows):  # the class gives no predict_proba to compare it with
        return model.predict_proba(rows)


class Forgets(Linear):

    @classmethod
    def unpack(cls, bundle, device):
        found = bundle.read_tensors("coefficients", framework="np")
        return cls(found["coef"], np.zeros_like(found["intercept"]))  # the intercept is lost
"""


@pytest.fixture
def models(tmp_path):
    name = f"proved_{uuid.uuid4().hex[:8]}"
    import_package(tmp_path / "src", name, {"models.py": MODELS})
    return importlib.import_module(f"{name}.models")


def data(rows=96, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, 4, generator=generator)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 0.5).long()
    return x, y


def labeled(models, *, prepare=None, labels=None, schema=None, targets=None):
    x, y = data()
    return LabeledData(
        x.numpy(),
        y.numpy() if labels is None else labels,
        prepare=models.rows if prepare is None else prepare,
        schema=LabelSchema.of([0, 1, 2]) if schema is None else schema,
        targets=targets,
    )


def train(network, loss, loader, epochs=4):
    task = SupervisedTask(loss, optim=OptimConfig(lr=1e-2))
    Trainer(network, task, FitConfig(epochs=epochs, device="cpu")).fit(loader)
    return network


def refused(network, folder, proof, *, predictor=TorchClassifier, **save):
    """Saves, expecting the proof `proof` to refuse; nothing is left at `folder` nor beside it."""
    with pytest.raises(ProofError) as caught:
        save_bundle(network, folder, predictor=predictor, **save)
    assert caught.value.proof == proof, caught.value
    assert caught.value.context["proof"] == proof
    assert not folder.exists() and not list(folder.parent.glob(f".{folder.name}.*"))
    return caught.value


# -- a bundle that proves itself -----------------------------------------------------------------------


def test_a_sound_bundle_passes_every_proof_and_keeps_what_was_proved(models, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger="torchstack64")
    whole = labeled(models)
    network = train(models.mlp(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    bundle = save_bundle(network, tmp_path / "bundle", data=whole[64:], predictor=TorchClassifier)

    record = bundle.proofs
    assert record.passed == (
        "determinism",
        "preparation",
        "round_trip",
        "outputs",
        "batch",
        "contract",
        "labels",
    )
    assert record.skipped == {
        "answers": "the library ran the network itself",
        "units": "the bundle answers classes",
    }
    assert record.example == "proofs/example.json" and record.device == "cpu" and not record.batch_dependent
    kept = json.loads((bundle.root / "proofs" / "example.json").read_text())
    assert len(kept["inputs"]) == len(kept["predict"]) == len(kept["predict_proba"]) == 32
    assert "proofs/example.json" in bundle.manifest.checksums
    assert ArtifactBundle.read(bundle.root, verify=True).proofs == record
    line = next(r.message for r in caplog.records if "proved on 32 examples" in r.message)
    assert "determinism, preparation, round trip, outputs, batch, contract, labels" in line
    assert "served accuracy on the example" in line
    assert line.endswith("; outputs read as logits (the default)")
    assert bundle.read_json("reading") == {"outputs": "logits"}


def test_the_log_says_how_the_outputs_were_read_and_whether_the_save_said_so(
    models, tmp_path, caplog
) -> None:
    caplog.set_level(logging.INFO, logger="torchstack64")
    whole = labeled(models)
    network = train(models.mlp(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    save_bundle(network, tmp_path / "explicit", data=whole[64:], predictor=TorchClassifier, outputs="logits")
    soft = train(models.soft(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    save_bundle(
        soft, tmp_path / "probabilities", data=whole[64:], predictor=TorchClassifier, outputs="probabilities"
    )
    lines = [r.message for r in caplog.records if "proved on 32 examples" in r.message]
    assert lines[0].endswith("; outputs read as logits (declared)")
    assert lines[1].endswith("; outputs read as probabilities (declared)")


# -- each proof, and the mistake only it catches -----------------------------------------------------------


def test_determinism_refuses_a_network_that_samples_when_serving_and_the_other_proofs_do_not_run(
    models, tmp_path
) -> None:
    whole = labeled(models)
    network = train(models.Sampling(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    error = refused(network, tmp_path / "bundle", "determinism", data=whole[64:])
    assert "something random is on at inference (F.dropout without training=self.training" in str(error)
    assert "The other proofs did not run" in str(error)


def test_preparation_refuses_a_preparation_whose_state_did_not_travel(models, tmp_path) -> None:
    whole = labeled(models, prepare=models.Shift(0.75))
    network = train(models.mlp(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    error = refused(network, tmp_path / "bundle", "preparation", data=whole[64:])
    message = str(error)
    assert (
        "the preparation read back from the bundle does not give what the preparation of this process"
        in message
    )
    assert "(here " in message and "from the bundle " in message and "a __getstate__" in message
    assert error.example is not None


def test_round_trip_refuses_a_network_that_answers_from_something_that_did_not_travel(
    models, tmp_path
) -> None:
    whole = labeled(models)
    network = train(models.Forgetful(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    network.scale = 3.0  # set after training, and left out by the network's own pickling
    error = refused(network, tmp_path / "bundle", "round_trip", data=whole[64:])
    assert "the network read back from the bundle answers differently from the trained one" in str(error)


def test_the_outputs_proof_refuses_a_softmax_or_a_sigmoid_read_twice_and_columns_that_do_not_fit(
    models, tmp_path
) -> None:
    whole = labeled(models)
    network = train(models.soft(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    error = refused(network, tmp_path / "bundle", "outputs", data=whole[64:])
    assert "the network ends in a softmax, and a second one would flatten every row" in str(error)
    assert "Pass outputs='probabilities' to save_bundle" in str(error)
    read_as_is = save_bundle(
        network,
        tmp_path / "declared-softmax",
        data=whole[64:],
        predictor=TorchClassifier,
        outputs="probabilities",
    )
    assert "outputs" in read_as_is.proofs.passed and read_as_is.read_json("reading") == {
        "outputs": "probabilities"
    }

    x, y = data()
    binary = (y > 0).long()
    schema = LabelSchema.of([0, 1], threshold=0.5)
    two = LabeledData(
        x.numpy(), binary.numpy(), prepare=models.rows, schema=schema, targets=binary.float()[:, None]
    )
    network = train(models.sigmoid_ending(), nn.BCELoss(), two[:64].loader(batch_size=16))
    error = refused(network, tmp_path / "sigmoid", "outputs", data=two[64:])
    assert "the network ends in a sigmoid, and a second one would put every probability" in str(error)
    declared = save_bundle(
        network, tmp_path / "declared", data=two[64:], predictor=TorchClassifier, outputs="probabilities"
    )
    assert "outputs" in declared.proofs.passed  # read as it is, the same network saves

    wider = labeled(models, schema=LabelSchema.of([0, 1, 2, 3]))
    network = train(models.mlp(classes=3), nn.CrossEntropyLoss(), wider[:64].loader(batch_size=16))
    error = refused(network, tmp_path / "wider", "outputs", data=wider[64:])
    assert "answers 3 columns per input, and the schema has 4 classes" in str(error)


def test_the_outputs_proof_refuses_logits_read_as_probabilities_and_says_what_to_leave_out(
    models, tmp_path
) -> None:
    whole = labeled(models)
    network = train(models.mlp(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    error = refused(network, tmp_path / "bundle", "outputs", data=whole[64:], outputs="probabilities")
    message = str(error)
    assert "reads the network's outputs as probabilities (outputs='probabilities')" in message
    assert "on the example they are not: row " in message  # which row, and why
    assert "read them as logits" in message


def test_a_softmax_in_half_precision_is_caught_when_read_as_logits_and_saves_when_declared(
    models, tmp_path
) -> None:
    whole = labeled(models)
    network = train(models.soft(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    network = network.to(torch.bfloat16)  # its rows sum to 1 within about 4e-3, not 1e-4
    error = refused(network, tmp_path / "default", "outputs", data=whole[64:])
    assert "the network ends in a softmax, and a second one would flatten every row" in str(error)
    declared = save_bundle(
        network, tmp_path / "declared", data=whole[64:], predictor=TorchClassifier, outputs="probabilities"
    )
    assert {"outputs", "contract"} <= set(declared.proofs.passed)


def test_answers_refuses_a_bundle_that_lost_part_of_a_model_the_library_cannot_run(models, tmp_path) -> None:
    linear_model = pytest.importorskip("sklearn.linear_model")
    x, y = data(seed=3)
    features, classes = (x + 2.0).numpy().astype("float64"), y.numpy()  # shifted: the intercept matters
    model = linear_model.LogisticRegression(max_iter=500).fit(features[:64], classes[:64])
    val = LabeledData(features, classes, prepare=numpy.asarray, schema=LabelSchema.of([0, 1, 2]))[64:]
    bundle = save_bundle(model, tmp_path / "linear", data=val, predictor=models.Linear)
    assert {"answers", "labels"} <= set(bundle.proofs.passed)
    error = refused(model, tmp_path / "forgets", "answers", data=val, predictor=models.Forgets)
    assert "differently from the trained model (trained_predict)" in str(error)
    assert "from the trained model, " in str(error) and "from the bundle" in str(error)
    # the class that also gives probabilities has them compared too
    both = save_bundle(model, tmp_path / "proba", data=val, predictor=models.Proba)
    assert "answers" in both.proofs.passed
    error = refused(model, tmp_path / "one-sided", "answers", data=val, predictor=models.ProbaOnlyOfTheModel)
    assert "predict_proba: given from the trained model, not given from the bundle" in str(error)
    # a class that is a network's does not write it: the library runs the network
    with pytest.raises(TypeError, match="writes trained_predict, which a PyTorch network does not take"):

        class Wrong(TorchPredictor[list[float], int]):
            @classmethod
            def trained_predict(cls, model, rows):
                return rows

            def predict(self, inputs):
                return []


def test_batch_refuses_an_answer_that_depends_on_the_rest_of_the_call_unless_declared(
    models, tmp_path, caplog
) -> None:
    caplog.set_level(logging.INFO, logger="torchstack64")
    whole = labeled(models)
    network = train(models.CentredOnTheCall(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    error = refused(network, tmp_path / "bundle", "batch", data=whole[64:])
    assert "the answers depend on the rest of the call" in str(error)
    assert "pass batch_dependent=True to save_bundle" in str(error)

    bundle = save_bundle(
        network, tmp_path / "declared", data=whole[64:], predictor=TorchClassifier, batch_dependent=True
    )
    assert bundle.proofs.batch_dependent and "batch" not in bundle.proofs.passed
    assert bundle.proofs.skipped["batch"].startswith("batch_dependent = True")
    load_trusted_predictor(bundle.root)  # the example is answered in one call, as when it was written
    assert "batch_dependent=True" in caplog.text


def test_contract_refuses_a_row_of_probabilities_with_one_column_for_two_classes(models, tmp_path) -> None:
    x, y = data()
    binary = (y > 0).long()
    schema = LabelSchema.of([0, 1], threshold=0.5)
    two = LabeledData(
        x.numpy(), binary.numpy(), prepare=models.rows, schema=schema, targets=binary.float()[:, None]
    )
    network = train(models.one_logit(), nn.BCEWithLogitsLoss(), two[:64].loader(batch_size=16))
    error = refused(network, tmp_path / "bundle", "contract", data=two[64:], predictor=models.OneColumn)
    assert "has 1 probabilities for the 2 classes" in str(error)


def test_units_refuses_a_regression_that_answers_in_the_units_the_loss_saw(models, tmp_path) -> None:
    x = data()[0]
    prices = 150.0 + 40.0 * x[:, 0] + 10.0 * x[:, 1]
    mean, std = prices[:64].mean(), prices[:64].std()
    scaled = ((prices - mean) / std).unsqueeze(1)
    whole = LabeledData(x.numpy(), prices.numpy(), prepare=models.rows, targets=scaled)
    network = train(nn.Sequential(nn.Linear(4, 1)), nn.MSELoss(), whole[:64].loader(batch_size=16), epochs=40)
    with pytest.raises(TypeError, match="and there is none .*: write predict in a TorchPredictor subclass"):
        save_bundle(network, tmp_path / "plain", data=whole[64:], predictor=TorchClassifier)
    error = refused(network, tmp_path / "bundle", "units", data=whole[64:], predictor=models.Standardized)
    assert "closer to the training targets" in str(error) and "Undo the target's transform in predict" in str(
        error
    )


def test_a_bundle_that_fails_its_proofs_never_replaces_the_one_there(models, tmp_path) -> None:
    whole = labeled(models)
    good = train(models.Forgetful(), nn.CrossEntropyLoss(), whole[:64].loader(batch_size=16))
    bundle = save_bundle(good, tmp_path / "bundle", data=whole[64:], predictor=TorchClassifier)
    good.scale = 2.5
    with pytest.raises(ProofError):
        save_bundle(good, tmp_path / "bundle", data=whole[64:], predictor=TorchClassifier, overwrite=True)
    assert ArtifactBundle.read(tmp_path / "bundle", verify=True).manifest == bundle.manifest
