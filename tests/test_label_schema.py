"""The classes a classifier answers with: their order is the order of the model's columns, and a binary
schema says the threshold it decides by."""

import json

import pytest

from torchstack64.artifacts import LabelSchema


def test_of_takes_the_distinct_labels_in_increasing_order_as_plain_python() -> None:
    schema = LabelSchema.of([3, 1, 2, 1, 3])
    assert schema == LabelSchema("categorical", (1, 2, 3))
    assert LabelSchema.of(["viral", "not viral", "viral"], threshold=0.5) == LabelSchema(
        "binary", ("not viral", "viral"), threshold=0.5
    )
    assert LabelSchema.of(range(10)).classes == tuple(range(10))
    assert LabelSchema.of([True, False], threshold=0.3).classes == (False, True)


def test_numpy_and_torch_labels_become_python_values() -> None:
    numpy = pytest.importorskip("numpy")
    schema = LabelSchema.of(numpy.array([2, 0, 1, 2]))
    assert schema.classes == (0, 1, 2) and all(type(value) is int for value in schema.classes)
    assert (
        LabelSchema("binary", (numpy.int64(0), numpy.int64(1)), threshold=numpy.float32(0.25)).threshold
        == 0.25
    )
    torch = pytest.importorskip("torch")
    assert LabelSchema.of(torch.tensor([1, 0, 1]), threshold=0.5).classes == (0, 1)


def test_a_binary_schema_needs_its_threshold_and_no_other_kind_takes_one() -> None:
    with pytest.raises(
        ValueError, match="decides by a threshold on the probability of 1: write threshold=0.5"
    ):
        LabelSchema("binary", (0, 1))
    with pytest.raises(ValueError, match="decides by a threshold"):
        LabelSchema.of([0, 1, 1])
    for bad in (0.0, 1.0, 1.5, -0.1, True, "0.5"):
        with pytest.raises(ValueError, match="probability"):
            LabelSchema("binary", (0, 1), threshold=bad)
    with pytest.raises(ValueError, match="only a binary schema decides by a threshold"):
        LabelSchema("categorical", (0, 1, 2), threshold=0.5)
    with pytest.raises(ValueError, match="only a binary schema"):
        LabelSchema("ordinal", ("low", "high"), threshold=0.5)


def test_a_schema_refuses_what_could_not_be_told_apart_or_answered() -> None:
    with pytest.raises(ValueError, match="mix numbers and texts"):
        LabelSchema("categorical", (1, "1", 2))
    with pytest.raises(ValueError, match="mix numbers and texts"):
        LabelSchema.of([1, "1"])
    with pytest.raises(ValueError, match="at least two classes"):
        LabelSchema.of([7, 7, 7])
    with pytest.raises(ValueError, match="at least two classes"):
        LabelSchema("categorical", ())
    with pytest.raises(ValueError, match="unique"):
        LabelSchema("categorical", (0, 0, 1))
    with pytest.raises(ValueError, match="exactly two classes"):
        LabelSchema("binary", (0, 1, 2), threshold=0.5)
    with pytest.raises(ValueError, match="a class is a text, a number or a boolean"):
        LabelSchema("categorical", ((0,), (1,)))
    with pytest.raises(ValueError, match="finite"):
        LabelSchema("categorical", (0.0, float("nan")))
    with pytest.raises(ValueError, match="not one text"):
        LabelSchema.of("abc")
    with pytest.raises(ValueError, match="kind must be one of"):
        LabelSchema("multi-label", (0, 1))  # type: ignore[arg-type]


def test_an_ordinal_schema_keeps_the_order_it_was_written_in() -> None:
    schema = LabelSchema("ordinal", ("low", "medium", "high"))
    assert schema.encode(["high", "low"]) == [2, 0]
    with pytest.raises(ValueError, match="no single rule"):
        schema.decide([[0.2, 0.5, 0.3]])


def test_encode_gives_each_label_its_column_and_decode_goes_back() -> None:
    schema = LabelSchema("categorical", ("cat", "dog", "eight"))
    assert schema.encode(["eight", "cat", "dog", "eight"]) == [2, 0, 1, 2]
    assert schema.decode([2, 0, 1]) == ["eight", "cat", "dog"]
    with pytest.raises(ValueError, match=r"label 'bird' \(position 1\) is not one of the schema's classes"):
        schema.encode(["cat", "bird"])
    with pytest.raises(ValueError, match="not a column"):
        schema.decode([3])
    with pytest.raises(ValueError, match="not a column"):
        schema.decode([-1])  # Python would quietly read it as the last class
    numbers = LabelSchema("binary", (0, 1), threshold=0.5)
    assert numbers.encode([1, 0, 1.0]) == [1, 0, 1]
    with pytest.raises(ValueError, match="not one of"):
        numbers.encode(["1"])
    with pytest.raises(ValueError, match="not one of"):
        numbers.encode([True])  # a boolean is not the number 1 here


def test_decide_answers_the_most_probable_class_or_cuts_the_positive_one_at_the_threshold() -> None:
    categorical = LabelSchema("categorical", ("a", "b", "c"))
    assert categorical.decide([[0.1, 0.7, 0.2], [0.4, 0.4, 0.2]]) == ["b", "a"]  # a tie goes to the first
    binary = LabelSchema("binary", ("ham", "spam"), threshold=0.37)
    assert binary.decide([[0.6, 0.4], [0.64, 0.36], [0.63, 0.37]]) == ["spam", "ham", "spam"]
    with pytest.raises(ValueError, match="row 0 has 1 probabilities, and the schema has 2 classes"):
        binary.decide([[0.4]])


def test_the_schema_travels_as_json_with_its_threshold() -> None:
    schema = LabelSchema("binary", ("not viral", "viral"), threshold=0.37)
    data = json.loads(json.dumps(schema.to_json()))
    assert data == {"kind": "binary", "classes": ["not viral", "viral"], "threshold": 0.37}
    assert LabelSchema.from_json(data) == schema
    assert LabelSchema.from_json(LabelSchema("ordinal", (1, 2, 3)).to_json()) == LabelSchema(
        "ordinal", (1, 2, 3)
    )
