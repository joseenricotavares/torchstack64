"""The checks of `bundle_checks.py`: a helper that says a bundle is sound is worth what it refuses."""

import random

import pytest
from bundle_checks import check_bundle, check_predictor

from torchstack64.artifacts import ArtifactBundle, BundleFile, LabelSchema

SCHEMA = LabelSchema("binary", (0, 1), threshold=0.5)


@pytest.fixture
def bundle(tmp_path) -> ArtifactBundle:
    return ArtifactBundle.write(
        tmp_path / "b", label_schema=SCHEMA, files={"w": BundleFile.json("w.json", [1])}
    )


class Good:
    label_schema = SCHEMA

    def predict(self, inputs):
        return [len(str(x)) % 2 for x in inputs]

    def predict_proba(self, inputs):
        return [[0.25, 0.75] for _ in inputs]


def test_check_bundle_accepts_a_sound_bundle(bundle) -> None:
    assert check_bundle(bundle.root).manifest == bundle.manifest


def test_check_bundle_refuses_a_tampered_one(bundle) -> None:
    (bundle.root / "w.json").write_text("[2]")
    with pytest.raises(Exception, match="does not match"):
        check_bundle(bundle.root)


def test_check_predictor_accepts_a_sound_predictor(bundle) -> None:
    check_predictor(lambda b, d: Good(), bundle, ["a", "bb", "ccc"])


@pytest.mark.parametrize(
    ("method", "value", "message"),
    [
        ("predict", lambda self, inputs: [0], "inputs gave 1 answers"),
        ("predict", lambda self, inputs: [random.random() for _ in inputs], "answered differently"),
        ("predict", lambda self, inputs: [7 for _ in inputs], "outside the schema"),
        ("predict_proba", lambda self, inputs: [[0.5, 0.6] for _ in inputs], "sums to"),
        ("predict_proba", lambda self, inputs: [[1.0] for _ in inputs], "probabilities for 2 classes"),
        ("predict_proba", lambda self, inputs: [[1.5, -0.5] for _ in inputs], "outside \\[0, 1\\]"),
        ("predict_proba", lambda self, inputs: [], "rows of probabilities"),
    ],
)
def test_check_predictor_says_what_is_wrong(bundle, method, value, message) -> None:
    broken = type("Broken", (Good,), {method: value})
    with pytest.raises(AssertionError, match=message):
        check_predictor(lambda b, d: broken(), bundle, ["a", "bb", "ccc"])
