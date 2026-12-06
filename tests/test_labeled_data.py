"""`LabeledData`: the raw inputs, the labels, the preparation and the schema kept together; prepared once,
served in batches, checked against what training fed when given, and sampled for a bundle's proofs."""

import logging

import pytest

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")

from torchstack64 import LabeledData, LabelSchema  # noqa: E402
from torchstack64.artifacts.proofs import Example  # noqa: E402

SCHEMA = LabelSchema.of(["cat", "dog", "fox"])


def images(rows=10, seed=0):
    generator = numpy.random.default_rng(seed)
    return generator.integers(0, 17, (rows, 2, 2)).astype("float64")


def scaled(batch):
    return torch.as_tensor(numpy.asarray(batch, dtype="float32").reshape(len(batch), 4) / 16.0)


def labels(rows=10):
    return [["cat", "dog", "fox"][n % 3] for n in range(rows)]


class Counting:
    """A preparation that counts how many times, and on how many rows, it was called."""

    def __init__(self):
        self.calls = []

    def __call__(self, batch):
        self.calls.append(len(batch))
        return scaled(batch)


def test_the_preparation_runs_once_on_every_row_and_the_targets_are_the_schemas_columns() -> None:
    counting = Counting()
    data = LabeledData(images(), labels(), prepare=counting, schema=SCHEMA)
    assert counting.calls == [10]
    assert len(data) == 10 and data.prepared.shape == (10, 4) and data.prepared.dtype == torch.float32
    assert data.targets.tolist() == [0, 1, 2] * 3 + [0] and data.targets.dtype == torch.long
    assert data.prepare is counting and data.schema is SCHEMA
    assert repr(data) == (
        "LabeledData(10 rows; prepared Tensor (10, 4) float32; categorical schema of 3 classes "
        "('cat', 'dog', 'fox'))"
    )


def test_a_subset_keeps_the_preparation_and_the_rows_without_preparing_again() -> None:
    counting = Counting()
    data = LabeledData(images(), labels(), prepare=counting, schema=SCHEMA)
    for rows in ([7, 2, 5], numpy.array([7, 2, 5]), torch.tensor([7, 2, 5])):
        part = data[rows]
        assert len(part) == 3 and part.labels == ["dog", "fox", "fox"]
        assert torch.equal(part.prepared, data.prepared[[7, 2, 5]])
        assert numpy.array_equal(part.inputs, data.inputs[[7, 2, 5]])
    assert len(data[2:6]) == 4 and len(data[numpy.arange(10) % 2 == 0]) == 5
    assert counting.calls == [10]
    with pytest.raises(IndexError, match="row 12 is not a position among the 10 rows"):
        data[[12]]
    with pytest.raises(ValueError, match="a mask has one boolean per row: 3 for 10 rows"):
        data[[True, False, True]]
    with pytest.raises(TypeError, match="takes several rows"):
        data[3]


def test_the_loader_serves_prepared_rows_and_targets_in_batches() -> None:
    data = LabeledData(images(), labels(), prepare=scaled, schema=SCHEMA)
    batches = list(data.loader(batch_size=4))
    assert [len(targets) for _, targets in batches] == [4, 4, 2]
    inputs, targets = batches[0]
    assert torch.equal(inputs, data.prepared[:4]) and torch.equal(targets, data.targets[:4])
    shuffled = data.loader(batch_size=10, shuffle=True, generator=torch.Generator().manual_seed(0))
    inputs, targets = next(iter(shuffled))
    assert sorted(targets.tolist()) == sorted(data.targets.tolist())
    with pytest.raises(ValueError, match="batch_size is how many rows a batch has"):
        data.loader(batch_size=0)


def test_a_preparation_that_gives_a_dict_is_served_as_a_dict() -> None:
    def tokenize(texts):
        ids = torch.tensor(
            [[len(word) for word in text.split()][:3] + [0] * (3 - len(text.split()[:3])) for text in texts]
        )
        return {"ids": ids, "mask": (ids > 0).long()}

    texts = ["a bb", "ccc", "d ee fff g", "hh"]
    data = LabeledData(texts, ["cat", "dog", "fox", "cat"], prepare=tokenize, schema=SCHEMA)
    assert set(data.prepared) == {"ids", "mask"} and data.prepared["ids"].shape == (4, 3)
    inputs, targets = next(iter(data.loader(batch_size=2)))
    assert set(inputs) == {"ids", "mask"} and inputs["ids"].shape == (2, 3) and targets.tolist() == [0, 1]
    assert data[[1, 3]].prepared["ids"].tolist() == [[3, 0, 0], [2, 0, 0]]


def test_what_training_fed_is_checked_against_the_preparation_before_any_training() -> None:
    raw = images()
    right = scaled(raw)
    data = LabeledData(raw, labels(), prepare=scaled, schema=SCHEMA, prepared=right.numpy())
    assert torch.equal(data.prepared, right)

    def forgot_the_scale(batch):
        return torch.as_tensor(numpy.asarray(batch, dtype="float32").reshape(len(batch), 4))

    with pytest.raises(ValueError, match="prepared is not what prepare gives for these inputs") as caught:
        LabeledData(raw, labels(), prepare=forgot_the_scale, schema=SCHEMA, prepared=right)
    message = str(caught.value)
    assert "at row " in message and "prepared has" in message and "prepare gives" in message
    assert "leave prepared out and train on data.loader()" in message


def test_targets_given_are_checked_against_the_schema_and_a_label_outside_it_is_refused() -> None:
    binary = LabelSchema.of(["no", "yes"], threshold=0.5)
    answers = ["no", "yes", "yes", "no"]
    data = LabeledData(
        images(4), answers, prepare=scaled, schema=binary, targets=[[0.0], [1.0], [1.0], [0.0]]
    )
    assert data.targets.tolist() == [[0.0], [1.0], [1.0], [0.0]]  # what a BCE loss takes, kept as given
    with pytest.raises(ValueError, match="targets does not encode the labels the way the schema does"):
        LabeledData(images(4), answers, prepare=scaled, schema=binary, targets=[1, 0, 0, 1])
    with pytest.raises(ValueError, match="label 'wolf' \\(position 2\\) is not one of the schema's classes"):
        LabeledData(images(3), ["cat", "dog", "wolf"], prepare=scaled, schema=SCHEMA)


def test_a_preparation_that_gives_texts_keeps_them_as_a_list() -> None:
    data = LabeledData(["a b", "c", "d e f"], ["cat", "dog", "fox"], prepare=list, schema=SCHEMA)
    assert data.prepared == ["a b", "c", "d e f"] and data[[2, 0]].prepared == ["d e f", "a b"]
    inputs, targets = next(iter(data.loader(batch_size=2)))
    assert list(inputs) == ["a b", "c"] and targets.tolist() == [0, 1]  # the loader's own collation


def test_without_a_schema_the_targets_are_given() -> None:
    prices = [150.0, 210.0, 90.0]
    data = LabeledData(images(3), prices, prepare=scaled, targets=[[0.1], [1.2], [-1.0]])
    assert data.schema is None and data.targets.shape == (3, 1)
    with pytest.raises(ValueError, match="without a schema, pass targets="):
        LabeledData(images(3), prices, prepare=scaled)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"prepare": "scale"}, TypeError, "prepare is what turns a list of raw inputs"),
        ({"schema": ["cat", "dog"]}, TypeError, "schema is a LabelSchema"),
        ({"labels": ["cat"] * 3}, ValueError, "inputs has 10 rows, and labels has 3"),
        ({"prepare": lambda batch: scaled(batch)[:2]}, ValueError, "prepare gave 2 rows for 10 inputs"),
        (
            {"prepare": lambda batch: set(range(len(batch)))},
            TypeError,
            "what prepare gave must be a tensor, an",
        ),
    ],
)
def test_what_does_not_fit_is_refused_when_the_data_is_made(kwargs, error, message) -> None:
    arguments = {"inputs": images(), "labels": labels(), "prepare": scaled, "schema": SCHEMA, **kwargs}
    with pytest.raises(error, match=message):
        LabeledData(arguments.pop("inputs"), arguments.pop("labels"), **arguments)


def test_a_preparation_a_bundle_could_not_carry_is_said_when_the_data_is_made(caplog) -> None:
    caplog.set_level(logging.WARNING, logger="torchstack64")
    LabeledData(images(), labels(), prepare=lambda batch: scaled(batch), schema=SCHEMA)
    assert "the preparation is a lambda: training works, and save_bundle will refuse it" in caplog.text


def test_the_example_is_a_sample_of_the_rows_prepared_again_from_their_json() -> None:
    data = LabeledData(images(40), labels(40), prepare=scaled, schema=SCHEMA)
    example = data.example()
    assert isinstance(example, Example) and len(example) == 32
    again = data.example()
    assert example.inputs == again.inputs  # the same rows, drawn with the same seed
    assert data.example(seed=1).inputs != example.inputs
    assert all(isinstance(row, list) for row in example.inputs)  # JSON, as a request carries them
    assert torch.equal(example.prepared, scaled(example.inputs))
    rows = [next(n for n in range(40) if data.inputs[n].tolist() == row) for row in example.inputs[:5]]
    assert example.labels[:5] == [data.labels[n] for n in rows]
    assert example.targets[:5].tolist() == data.targets[rows].tolist()
    assert len(data[:5].example()) == 5
    with pytest.raises(ValueError, match="a bundle is proved on at least 2 rows"):
        data[:1].example()
