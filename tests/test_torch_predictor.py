"""The PyTorch predictors: the network and the preparation come from the bundle as objects. `TorchClassifier`
reads the outputs as its `reading.json` says and derives `predict` and `predict_proba`; a `TorchPredictor`
subclass is written only for an answer the schema does not derive."""

import importlib
import logging
import sys
import uuid

import pytest
from conftest import import_package

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")
pytest.importorskip("safetensors")
nn = torch.nn

from torchstack64 import LabeledData, LabelSchema, PreparedData, save_bundle  # noqa: E402
from torchstack64.artifacts import (  # noqa: E402
    ArtifactBundle,
    BundleError,
    BundleFile,
    ProofError,
    TorchClassifier,
    TorchPredictor,
    TrustRequiredError,
    load_trusted_predictor,
)
from torchstack64.artifacts.predictor import OutputReading  # noqa: E402
from torchstack64.core import Predictor, ProbabilisticPredictor  # noqa: E402
from torchstack64.training import FitConfig, OptimConfig, SupervisedTask, Trainer  # noqa: E402

pytestmark = pytest.mark.usefixtures("isolated_imports")

MODELS = """
import numpy as np
import torch
from torch import nn

from torchstack64.artifacts import TorchClassifier, TorchPredictor


def mlp(hidden=8, classes=3):
    return nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, classes))


def one_logit():
    return nn.Sequential(nn.Linear(4, 1))


class TwoInputNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, ids, mask):
        summed = (self.embed(ids) * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.head(summed)


class TiedNet(nn.Module):
    # two names for one weight, and a buffer the state_dict leaves out
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 4)
        self.head = nn.Linear(4, 10, bias=False)
        self.head.weight = self.embed.weight
        self.register_buffer("scale", torch.tensor(0.5), persistent=False)

    def forward(self, ids):
        return self.head(self.embed(ids).mean(1)) * self.scale


def ids(inputs):
    return torch.tensor(inputs)


def rows(inputs):
    return torch.as_tensor(np.asarray(inputs, dtype="float32"))


def rows64(inputs):
    return np.asarray(inputs, dtype="float64")  # float64, for a float32 network


def tokens(inputs):
    ids = torch.tensor([item["ids"] for item in inputs])
    return {"ids": ids, "mask": (ids > 0).float()}


class Regressor(TorchPredictor[list[float], float]):
    def predict(self, inputs):
        return self.forward(self.prepare(inputs)).squeeze(1).tolist()


class Unwritten(TorchPredictor[list[float], float]):
    pass


class InSevens(TorchClassifier[list[float], int]):
    batch_size = 7


class Rated(TorchPredictor[list[float], int]):

    def predict_proba(self, inputs):
        return self.forward(self.prepare(inputs)).softmax(1).tolist()

    def predict(self, inputs):  # the expected position on the ordinal scale, rounded
        classes = self.label_schema.classes
        return [classes[round(sum(n * p for n, p in enumerate(row)))] for row in self.predict_proba(inputs)]
"""


@pytest.fixture
def models(tmp_path):
    name = f"models_{uuid.uuid4().hex[:8]}"
    import_package(tmp_path / "src", name, {"models.py": MODELS})
    return importlib.import_module(f"{name}.models")


def data(rows=60, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, 4, generator=generator)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 0.5).long()
    return x, y


def trained(network, loss, loader, epochs=3):
    Trainer(
        network, SupervisedTask(loss, optim=OptimConfig(lr=1e-2)), FitConfig(epochs=epochs, device="cpu")
    ).fit(loader)
    return network


# -- how the outputs are read ---------------------------------------------------------------------------

CATEGORICAL = LabelSchema("categorical", ("a", "b", "c"))
BINARY = LabelSchema("binary", ("no", "yes"), threshold=0.3)
ORDINAL = LabelSchema("ordinal", ("low", "mid", "high"))


def read(outputs, schema, declared="logits"):
    reading = OutputReading(declared)
    return reading.probabilities(torch.as_tensor(outputs, dtype=torch.float32), schema, subject="Subject")


def test_logits_are_read_by_a_softmax_over_one_column_per_class_and_log_softmax_gives_them_back() -> None:
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.0, 0.0, 3.0]])
    assert torch.allclose(read(logits, CATEGORICAL), logits.softmax(1))
    assert torch.allclose(read(logits.log_softmax(1), CATEGORICAL), logits.softmax(1), atol=1e-6)
    two = torch.tensor([[1.0, 0.0]])
    assert torch.allclose(read(two, BINARY), two.softmax(1))


def test_one_logit_is_read_by_a_sigmoid_and_declared_probabilities_as_they_are() -> None:
    logit = torch.tensor([[0.5], [-2.0]])
    p = logit.sigmoid()[:, 0]
    assert torch.allclose(read(logit, BINARY), torch.stack([1 - p, p], 1))
    assert torch.allclose(read(logit[:, 0], BINARY), torch.stack([1 - p, p], 1))  # (n,)
    q = torch.tensor([[0.8], [0.1]])
    assert torch.allclose(read(q, BINARY, "probabilities"), torch.tensor([[0.2, 0.8], [0.9, 0.1]]))
    probabilities = torch.tensor([[0.2, 0.3, 0.5]])
    assert torch.allclose(read(probabilities, CATEGORICAL, "probabilities"), probabilities)


@pytest.mark.parametrize(
    ("schema", "outputs", "message"),
    [
        (CATEGORICAL, [[0.1, 0.2, 0.3, 0.4]], "answers 4 columns per input"),
        (CATEGORICAL, [[0.1]], "answers 1 column per input"),
        (BINARY, [[0.1, 0.2, 0.3]], "a binary schema takes one column, or one per class"),
    ],
)
def test_a_reading_the_columns_do_not_fit_is_refused(schema, outputs, message) -> None:
    with pytest.raises(ProofError, match=message):
        read(outputs, schema)


def test_the_reading_travels_in_the_bundle_and_a_network_that_answers_no_tensor_is_refused() -> None:
    with pytest.raises(ProofError, match="answers a tuple"):
        OutputReading("logits").probabilities((torch.zeros(1, 3),), CATEGORICAL, subject="Subject")
    assert OutputReading.from_json(OutputReading("probabilities").to_json()) == OutputReading("probabilities")
    with pytest.raises(ValueError, match="an output reading is one of"):
        OutputReading.from_json({"outputs": None})


# -- the classifier read from a bundle -----------------------------------------------------------------------


def test_a_classifier_answers_like_the_trained_network_from_its_bundle(models, tmp_path) -> None:
    x, y = data()
    labeled = LabeledData(x.numpy(), y.numpy(), prepare=models.rows, schema=LabelSchema.of([0, 1, 2]))
    network = trained(models.mlp(), nn.CrossEntropyLoss(), labeled[:40].loader(batch_size=16))
    bundle = save_bundle(network, tmp_path / "bundle", data=labeled[40:], predictor=TorchClassifier)
    assert bundle.manifest.artifacts == {
        "network": "network.pt",
        "weights": "weights.safetensors",
        "prepare": "prepare.pt",
        "reading": "reading.json",
    }
    assert bundle.read_json("reading") == {"outputs": "logits"}
    assert bundle.predictor == "torchstack64.artifacts:TorchClassifier.load"

    predictor = load_trusted_predictor(bundle.root, device="cpu")
    assert type(predictor) is TorchClassifier and isinstance(predictor, ProbabilisticPredictor)
    assert predictor.network.training is False and predictor.label_schema == LabelSchema.of([0, 1, 2])
    raw = x[:20].tolist()
    network.eval()
    with torch.inference_mode():
        logits = network(x[:20])
    assert predictor.predict(raw) == logits.argmax(1).tolist()
    assert numpy.allclose(predictor.predict_proba(raw), logits.softmax(1).numpy(), atol=1e-6)
    out = predictor.forward(torch.ones(1, 4, dtype=torch.float64))  # float64 reaches a float32 network
    assert not out.requires_grad and out.dtype == torch.float32
    again = TorchClassifier.load(bundle.root, trust_code=True)  # the class's own door, the same trust
    assert again.predict(raw) == predictor.predict(raw)


def test_reading_a_bundle_that_keeps_objects_asks_for_trust(models, tmp_path) -> None:
    x, y = data()
    labeled = LabeledData(x.numpy(), y.numpy(), prepare=models.rows, schema=LabelSchema.of([0, 1, 2]))
    bundle = save_bundle(models.mlp().eval(), tmp_path / "bundle", data=labeled, predictor=TorchClassifier)
    message = "keeps the network and its preparation as Python objects, and reading them runs code"
    with pytest.raises(TrustRequiredError, match=message) as caught:
        TorchClassifier.load(bundle.root)
    assert isinstance(caught.value, BundleError)
    # the two calls that read it: with trust, or with the code the caller brings, through this class
    assert f'load_trusted_predictor("{bundle.root}")' in str(caught.value)
    assert (
        f'TorchClassifier.load("{bundle.root}", network=<your network>, prepare=<your preparation>)'
        in str(caught.value)
    )
    with pytest.raises(TrustRequiredError, match=message):
        models.Rated.load(bundle.root)  # a class of the project's own gives the same two calls
    with pytest.raises(ValueError, match="trust_code=True needs verify=True"):
        TorchClassifier.load(bundle.root, trust_code=True, verify=False)
    with pytest.raises(TypeError, match="TorchPredictor cannot be loaded: it does not write predict"):
        TorchPredictor.load(bundle.root, trust_code=True)  # the base answers nothing itself


def test_a_bundle_without_a_network_is_not_one_the_torch_classifier_reads(tmp_path) -> None:
    ArtifactBundle.write(
        tmp_path / "bundle",
        files={"config": BundleFile.json("config.json", {})},
        predictor="torchstack64.artifacts:TorchClassifier.load",
    )
    with pytest.raises(
        BundleError, match="keeps no network and preparation for TorchClassifier to read"
    ) as caught:
        load_trusted_predictor(tmp_path / "bundle")
    assert not isinstance(caught.value, TrustRequiredError)  # nothing to trust: there is nothing to read


# -- the code the service brings: no trust, the bundle's weights in the service's own network ----------------


def _saved_classifier(models, tmp_path):
    x, y = data()
    labeled = LabeledData(x.numpy(), y.numpy(), prepare=models.rows, schema=LabelSchema.of([0, 1, 2]))
    network = trained(models.mlp(), nn.CrossEntropyLoss(), labeled[:40].loader(batch_size=16))
    bundle = save_bundle(network, tmp_path / "bundle", data=labeled[40:], predictor=TorchClassifier)
    return x, network, bundle


def test_a_service_that_brings_its_own_code_gets_the_bundles_weights_without_running_the_bundles_code(
    models, tmp_path
) -> None:
    x, _, bundle = _saved_classifier(models, tmp_path)
    torch.manual_seed(7)
    theirs = models.mlp()  # the service's own network: the same layers, other numbers

    predictor = TorchClassifier.load(bundle.root, network=theirs, prepare=models.rows, device="cpu")

    assert type(predictor) is TorchClassifier and predictor.network is theirs  # the service's object, filled
    assert predictor.network.training is False and predictor.bundle.root == bundle.root
    assert predictor.label_schema == LabelSchema.of([0, 1, 2])
    inside = [
        n
        for n, m in sys.modules.items()
        if str(getattr(m, "__file__", "") or "").startswith(str(bundle.root))
    ]
    assert inside == []  # nothing the bundle carries as code was imported
    raw = x[:20].tolist()
    served = load_trusted_predictor(bundle.root)  # the bundle's own network, to compare with
    assert predictor.predict(raw) == served.predict(raw)
    assert numpy.allclose(predictor.predict_proba(raw), served.predict_proba(raw), atol=1e-6)


def test_the_weights_of_a_network_with_tied_weights_and_a_buffer_go_in_the_service_network(
    models, tmp_path
) -> None:
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randint(0, 10, (30, 3), generator=generator).tolist()
    labeled = LabeledData(
        inputs, [row[0] for row in inputs], prepare=models.ids, schema=LabelSchema.of(range(10))
    )
    bundle = save_bundle(models.TiedNet().eval(), tmp_path / "tied", data=labeled, predictor=TorchClassifier)

    theirs = models.TiedNet()
    predictor = TorchClassifier.load(bundle.root, network=theirs, prepare=models.ids)

    assert theirs.head.weight is theirs.embed.weight  # tied as the bundle wrote it
    served = load_trusted_predictor(bundle.root)
    assert predictor.predict(inputs) == served.predict(inputs)


def test_a_class_of_ones_own_reads_the_bundle_with_the_code_the_service_brings(models, tmp_path) -> None:
    x, y = data()
    labels = numpy.array(["low", "mid", "high"])[y.numpy()]
    labeled = LabeledData(x.numpy(), labels, prepare=models.rows, schema=ORDINAL)
    network = trained(models.mlp(), nn.CrossEntropyLoss(), labeled[:40].loader(batch_size=16))
    bundle = save_bundle(network, tmp_path / "rated", data=labeled[40:], predictor=models.Rated)

    predictor = models.Rated.load(bundle.root, network=models.mlp(), prepare=models.rows)

    assert type(predictor) is models.Rated
    assert predictor.predict(x[:10].tolist()) == load_trusted_predictor(bundle.root).predict(x[:10].tolist())
    with pytest.raises(TypeError, match="the schema is ordinal, which has no single rule"):
        TorchClassifier.load(bundle.root, network=models.mlp(), prepare=models.rows)  # a classifier's door


def test_the_code_the_service_brings_is_refused_when_it_does_not_fit_or_is_not_code(models, tmp_path) -> None:
    _, _, bundle = _saved_classifier(models, tmp_path)

    wider = models.mlp(hidden=5)
    before = [tensor.clone() for tensor in wider.state_dict().values()]
    with pytest.raises(BundleError, match="does not fit the bundle's weights") as caught:
        TorchClassifier.load(bundle.root, network=wider, prepare=models.rows)
    assert "0.weight is (8, 4) in the bundle and (5, 4) in your network" in str(caught.value)
    assert all(
        torch.equal(a, b) for a, b in zip(before, wider.state_dict().values(), strict=True)
    )  # untouched

    with pytest.raises(ValueError, match="network= and prepare= come together"):
        TorchClassifier.load(bundle.root, network=models.mlp())
    with pytest.raises(ValueError, match="network= and prepare= come together"):
        TorchClassifier.load(bundle.root, prepare=models.rows)
    with pytest.raises(ValueError, match="trust_code=True runs the bundle's code, and network= and prepare="):
        TorchClassifier.load(bundle.root, network=models.mlp(), prepare=models.rows, trust_code=True)
    with pytest.raises(
        TypeError, match="network= is the torch.nn.Module the bundle's weights go in; got str"
    ):
        TorchClassifier.load(bundle.root, network="mlp", prepare=models.rows)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="prepare= is the function that turns raw inputs"):
        TorchClassifier.load(bundle.root, network=models.mlp(), prepare=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TorchPredictor cannot be loaded: it does not write predict"):
        TorchPredictor.load(
            bundle.root, network=models.mlp(), prepare=models.rows
        )  # the base answers nothing


def test_the_example_is_checked_against_the_code_the_service_brings(models, tmp_path, caplog) -> None:
    _, _, bundle = _saved_classifier(models, tmp_path)

    def doubled(inputs):  # not the preparation the network was trained with
        return models.rows(inputs) * 2

    with pytest.raises(ProofError, match="answered its example differently when it was written") as caught:
        TorchClassifier.load(bundle.root, network=models.mlp(), prepare=doubled)
    assert caught.value.proof == "answers_at_load"
    caplog.set_level(logging.INFO, logger="torchstack64")
    TorchClassifier.load(bundle.root, network=models.mlp(), prepare=doubled, check_example=False)
    assert "example not checked (check_example=False)" in caplog.text


def test_a_binary_network_of_one_logit_answers_by_the_threshold_of_its_schema(models, tmp_path) -> None:
    x, y = data()
    answers = numpy.array(["yes" if value > 0 else "no" for value in y.tolist()])
    schema = LabelSchema.of(["no", "yes"], threshold=0.6)
    labeled = LabeledData(
        x.numpy(), answers, prepare=models.rows, schema=schema, targets=(y > 0).float().unsqueeze(1)
    )
    network = trained(models.one_logit(), nn.BCEWithLogitsLoss(), labeled[:40].loader(batch_size=16))
    bundle = save_bundle(network, tmp_path / "binary", data=labeled[40:], predictor=TorchClassifier)
    assert bundle.label_schema.threshold == 0.6
    predictor = load_trusted_predictor(bundle.root)
    rows = predictor.predict_proba(x[:30].tolist())
    with torch.inference_mode():
        p = network.eval()(x[:30])[:, 0].sigmoid()
    assert numpy.allclose([row[1] for row in rows], p.numpy(), atol=1e-6)
    assert predictor.predict(x[:30].tolist()) == ["yes" if value >= 0.6 else "no" for value in p.tolist()]


def test_the_answers_are_the_same_in_blocks_of_any_size(models) -> None:
    network = models.mlp().eval()
    whole = TorchClassifier(network, models.rows, LabelSchema.of([0, 1, 2]))
    blocks = models.InSevens(network, models.rows, LabelSchema.of([0, 1, 2]))
    raw = data(30)[0].tolist()
    assert blocks.predict(raw) == whole.predict(raw)
    assert numpy.allclose(blocks.predict_proba(raw), whole.predict_proba(raw), atol=1e-7)
    assert whole.predict([]) == [] and whole.predict_proba([]) == []


def test_a_dict_from_the_preparation_reaches_the_network_as_keyword_arguments(models, tmp_path) -> None:
    inputs = [{"ids": [1, 2, 0]}, {"ids": [3, 0, 0]}, {"ids": [4, 5, 6]}, {"ids": [7, 0, 0]}]
    schema = LabelSchema.of([0, 1], threshold=0.5)
    labeled = LabeledData(inputs, [1, 0, 1, 0], prepare=models.tokens, schema=schema)
    network = models.TwoInputNet().eval()
    bundle = save_bundle(network, tmp_path / "bundle", data=labeled, predictor=TorchClassifier)
    predictor = load_trusted_predictor(bundle.root)
    rows = predictor.predict_proba(inputs)
    assert len(rows) == 4 and all(abs(sum(row) - 1) < 1e-6 for row in rows)
    assert predictor.predict(inputs) == [1 if row[1] >= 0.5 else 0 for row in rows]


def test_a_classifier_needs_a_schema_with_a_single_rule_from_the_start(models, tmp_path) -> None:
    network = models.mlp().eval()
    with pytest.raises(TypeError, match="answers one of a label schema's classes, and there is none"):
        TorchClassifier(network, models.rows, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="the schema is ordinal, which has no single rule"):
        TorchClassifier(network, models.rows, ORDINAL)
    x = data()[0].numpy()
    with pytest.raises(TypeError, match="write predict in a TorchPredictor subclass"):
        save_bundle(
            network,
            tmp_path / "unlabeled",
            data=PreparedData(x, prepare=models.rows),
            predictor=TorchClassifier,
        )
    assert not (tmp_path / "unlabeled").exists()


# -- a class of one's own, only for an answer the schema does not derive -------------------------------------


def test_a_regression_that_writes_predict_gives_no_probabilities(models) -> None:
    predictor = models.Regressor(nn.Sequential(nn.Linear(4, 1)).eval(), models.rows64)
    assert isinstance(predictor, Predictor) and not isinstance(predictor, ProbabilisticPredictor)
    assert not hasattr(predictor, "predict_proba")
    assert len(predictor.predict([[0.0] * 4, [1.0] * 4])) == 2  # float64 inputs, a float32 network
    with pytest.raises(TypeError, match="abstract"):
        TorchPredictor(nn.Linear(4, 1), models.rows)  # the base answers nothing itself
    with pytest.raises(TypeError, match="abstract"):
        models.Unwritten(nn.Linear(4, 1), models.rows)


def test_a_network_predictor_of_ones_own_keeps_no_reading_and_takes_no_outputs(models, tmp_path) -> None:
    x = data()[0].numpy()
    unlabeled = PreparedData(x, prepare=models.rows)
    network = nn.Sequential(nn.Linear(4, 1)).eval()
    with pytest.raises(TypeError, match="Unwritten cannot be saved: it does not write predict"):
        save_bundle(network, tmp_path / "unwritten", data=unlabeled, predictor=models.Unwritten)
    with pytest.raises(ValueError, match="outputs= says how the library reads a classifier's outputs"):
        save_bundle(
            network, tmp_path / "declared", data=unlabeled, predictor=models.Regressor, outputs="logits"
        )
    bundle = save_bundle(network, tmp_path / "regressor", data=unlabeled, predictor=models.Regressor)
    assert "reading" not in bundle.manifest.artifacts and not (bundle.root / "reading.json").exists()
    assert bundle.predictor == f"{models.__name__}:Regressor.load"
    served = load_trusted_predictor(bundle.root)
    assert type(served).__name__ == "Regressor" and len(served.predict(x[:5].tolist())) == 5


def test_an_ordinal_scale_needs_a_class_that_writes_its_answer(models, tmp_path) -> None:
    x, y = data()
    labels = numpy.array(["low", "mid", "high"])[y.numpy()]
    labeled = LabeledData(x.numpy(), labels, prepare=models.rows, schema=ORDINAL)
    network = trained(models.mlp(), nn.CrossEntropyLoss(), labeled[:40].loader(batch_size=16))
    with pytest.raises(TypeError, match="the schema is ordinal, which has no single rule"):
        save_bundle(network, tmp_path / "plain", data=labeled[40:], predictor=TorchClassifier)
    assert not (tmp_path / "plain").exists()

    bundle = save_bundle(network, tmp_path / "rated", data=labeled[40:], predictor=models.Rated)
    assert bundle.predictor == f"{models.__name__}:Rated.load"
    assert bundle.proofs.skipped["outputs"] == "the predictor reads its network's outputs itself"
    assert "reading" not in bundle.manifest.artifacts
    predictor = load_trusted_predictor(bundle.root)
    assert type(predictor).__name__ == "Rated" and set(predictor.predict(x[:10].tolist())) <= {
        "low",
        "mid",
        "high",
    }


def test_a_class_written_the_old_way_is_refused_when_it_is_defined() -> None:
    with pytest.raises(
        TypeError, match="Digits writes architecture, prepare, which TorchPredictor no longer"
    ):

        class Digits(TorchPredictor[list[float], int]):
            architecture = staticmethod(lambda: nn.Linear(1, 1))

            @staticmethod
            def prepare(images):
                return images

    with pytest.raises(TypeError, match="batch_size is a whole number"):
        type("Bad", (TorchClassifier,), {"batch_size": 0})
    with pytest.raises(ValueError, match="outputs is one of"):
        TorchClassifier(nn.Linear(1, 1), list, CATEGORICAL, outputs="softmax")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="a PyTorch network is saved with save_bundle"):
        TorchPredictor.pack(nn.Linear(1, 1))
