"""Loading a bundle: through the class that reads it, which needs no trust, or through
`load_trusted_predictor`, which builds the predictor the bundle names and so runs the bundle's code, and the
example every load checks."""

from pathlib import Path

import pytest

import torchstack64
from torchstack64.artifacts import (
    ArtifactBundle,
    BundleError,
    BundleFile,
    BundleIntegrityError,
    BundlePredictor,
    LabelSchema,
    ProofError,
    TrustRequiredError,
    check_example,
    load_trusted_predictor,
)
from torchstack64.core import Predictor, ProbabilisticPredictor

SCHEMA = LabelSchema(kind="binary", classes=(0, 1), threshold=0.5)


class Stub(BundlePredictor[str, int]):
    """A predictor that keeps nothing: it answers 0, on whatever device it was loaded."""

    label_schema = SCHEMA

    def __init__(self, device: str) -> None:
        self.device = device

    @classmethod
    def pack(cls, model):
        return {}

    @classmethod
    def unpack(cls, bundle, device):
        return cls(device)

    @classmethod
    def trained_predict(cls, model, rows):
        return [0 for _ in rows]

    def predict(self, inputs):
        return [0 for _ in inputs]


def write_bundle(root: Path) -> Path:
    ArtifactBundle.write(
        root,
        label_schema=SCHEMA,
        files={"weights": BundleFile("weights.bin", lambda p: p.write_bytes(b"w"))},
    )
    return root


def test_a_class_loads_its_bundle_without_trusting_anything(tmp_path) -> None:
    root = write_bundle(tmp_path / "bundle")
    predictor = Stub.load(root, device="cpu")
    assert isinstance(predictor, Stub)
    assert isinstance(predictor, Predictor)
    assert not isinstance(predictor, ProbabilisticPredictor)
    assert predictor.device == "cpu" and predictor.label_schema == SCHEMA


def test_the_library_default_device_is_used_when_given_none(tmp_path) -> None:
    root = write_bundle(tmp_path / "bundle")
    with torchstack64.use_device("cpu"):
        predictor = Stub.load(root)
    assert predictor.device == "cpu"


def test_the_files_are_verified_by_default(tmp_path) -> None:
    root = write_bundle(tmp_path / "bundle")
    (root / "weights.bin").write_bytes(b"changed")
    with pytest.raises(BundleIntegrityError):
        Stub.load(root)
    assert Stub.load(root, verify=False)


def test_a_bundle_that_names_no_predictor_is_read_with_the_class_that_wrote_it(tmp_path) -> None:
    root = write_bundle(tmp_path / "bundle")
    with pytest.raises(BundleError, match=r"names no predictor to read it: load it with the class") as caught:
        load_trusted_predictor(root)
    assert not isinstance(caught.value, TrustRequiredError)  # trust would not help: it names no predictor


def test_a_bundle_in_an_mlflow_run_is_loaded_from_its_text(fake_mlflow, tmp_path) -> None:
    fake_mlflow.download_dir = write_bundle(tmp_path / "downloaded")
    predictor = Stub.load("runs:/run-7/model")
    assert isinstance(predictor, Stub)
    (call,) = fake_mlflow.of("download_artifacts")
    assert call[1]["run_id"] == "run-7" and call[1]["artifact_path"] == "model"


# -- every load answers the example again ---------------------------------------------------------------

SERVING = """
import os

from torchstack64.artifacts import BundlePredictor, LabelSchema


class Scored(BundlePredictor[float, int]):
    '''A rule with a score: the probability of 1 is the input, moved by what this machine adds to it.'''

    label_schema = LabelSchema("binary", (0, 1), threshold=0.5)
    calls = 0

    def __init__(self, shift):
        self.shift = shift

    @classmethod
    def pack(cls, model):
        return {"config": {"shift": model}}

    @classmethod
    def unpack(cls, bundle, device):
        drift = float(os.environ.get("SCORED_DRIFT", "0"))  # another machine's arithmetic, simulated
        return cls(bundle.read_json("config")["shift"] + drift)

    @classmethod
    def trained_predict(cls, model, rows):
        return [int(float(x) >= 0.5) for x in rows]

    def predict_proba(self, inputs):
        type(self).calls += 1
        return [[1 - (x + self.shift), x + self.shift] for x in inputs]

    def predict(self, inputs):
        return self.label_schema.decide(self.predict_proba(inputs))


class Rescored(Scored):
    '''A later version of the project: the same files, another rule.'''

    def predict_proba(self, inputs):
        type(self).calls += 1
        return [[x, 1 - x] for x in inputs]
"""


@pytest.fixture
def scored(tmp_path, isolated_imports):
    import importlib
    import uuid

    from conftest import import_package

    pytest.importorskip("torch")
    from torchstack64 import LabeledData, save_bundle

    package = import_package(tmp_path / "src", f"scored_{uuid.uuid4().hex[:8]}", {"serving.py": SERVING})
    serving = importlib.import_module(f"{package.__name__}.serving")
    inputs = [0.5, 0.1, 0.9, 0.3]
    labels = [int(x >= 0.5) for x in inputs]
    data = LabeledData(inputs, labels, prepare=list, schema=serving.Scored.label_schema)
    bundle = save_bundle(0.0, tmp_path / "bundle", data=data, predictor=serving.Scored)
    return serving, bundle


def test_a_class_that_answers_differently_from_the_bundle_is_refused_by_the_example(scored) -> None:
    serving, bundle = scored
    with pytest.raises(ProofError, match="answered its example differently when it was written") as caught:
        serving.Rescored.load(bundle.root)
    assert caught.value.proof == "answers_at_load"
    assert "Load it where it was written, or pass check_example=False" in str(caught.value)
    assert "the same versions wrote it and read it" in str(caught.value)


def test_check_example_false_loads_and_says_so(scored, caplog) -> None:
    import logging

    serving, bundle = scored
    caplog.set_level(logging.INFO, logger="torchstack64")
    predictor = serving.Rescored.load(bundle.root, check_example=False)
    assert predictor.predict([0.9]) == [0]
    assert "example not checked (check_example=False)" in caplog.text


def test_a_label_that_moves_at_a_near_tie_of_the_recorded_probabilities_still_loads(
    scored, monkeypatch
) -> None:
    serving, bundle = scored
    monkeypatch.setenv("SCORED_DRIFT", "-0.00002")  # 0.5 becomes 0.49998: the label of the first input flips
    predictor = serving.Scored.load(bundle.root)
    assert predictor.predict([0.5]) == [0]
    monkeypatch.setenv("SCORED_DRIFT", "-0.2")  # far beyond the tolerance
    with pytest.raises(
        ProofError, match=r"example \d's probabilities: \[[\d.]+, [\d.]+\] when it was written"
    ):
        serving.Scored.load(bundle.root)


def test_the_example_is_checked_once_whatever_loads_it(scored) -> None:
    serving, bundle = scored
    serving.Scored.calls = 0
    load_trusted_predictor(bundle.root)  # the bundle's code: the module already here, same files
    assert serving.Scored.calls == 2  # predict and predict_proba, once each
    serving.Scored.calls = 0
    serving.Scored.load(bundle.root)
    assert serving.Scored.calls == 2


def test_a_predictor_made_some_other_way_is_checked_against_the_example(scored) -> None:
    serving, bundle = scored
    read = ArtifactBundle.read(bundle.root, verify=True)  # nothing of the bundle runs
    check_example(serving.Scored(0.0), read)  # a predictor that answers as the bundle did: nothing to say
    with pytest.raises(ProofError, match="answered its example differently when it was written") as caught:
        check_example(serving.Rescored(0.0), read)
    assert caught.value.proof == "answers_at_load"
    with pytest.raises(ValueError, match="atol is how far apart two numbers may be"):
        check_example(serving.Scored(0.0), read, atol=-1)


def test_a_bundle_written_without_a_class_loads_with_a_warning_every_time(tmp_path, caplog) -> None:
    root = write_bundle(tmp_path / "bundle")
    for _ in range(2):
        Stub.load(root)
    warnings = [
        r for r in caplog.records if "was written without proofs (by ArtifactBundle.write)" in r.message
    ]
    assert len(warnings) == 2
    check_example(Stub("cpu"), ArtifactBundle.read(root))  # nothing to check: it warns, as loading does
    assert len([r for r in caplog.records if "written without proofs" in r.message]) == 3
