"""The pieces the proofs are made of: the example, two prepared inputs or two outputs compared number by
number, the targets read as columns, and two sets of answers compared."""

import json

import pytest

from torchstack64.artifacts import LabelSchema
from torchstack64.artifacts.proofs import (
    Example,
    answers_of,
    compare_answers,
    describe_difference,
    largest_difference,
    looks_like_probabilities,
    target_columns,
)
from torchstack64.artifacts.proofs.modules import probability_defect

# -- the example -------------------------------------------------------------------------------------


def test_sample_draws_the_same_rows_of_every_form_in_a_random_order_with_a_seed() -> None:
    inputs = [f"text {n}" for n in range(100)]
    labels = [n % 3 for n in range(100)]
    prepared = [[float(n)] for n in range(100)]
    example = Example.sample(inputs=inputs, prepared=prepared, labels=labels, targets=labels, size=10, seed=4)
    rows = [int(text.split()[1]) for text in example.inputs]
    assert len(example) == 10 and rows != sorted(rows)  # random rows, and not sorted
    assert example.prepared == [[float(n)] for n in rows]
    assert example.labels == [n % 3 for n in rows] and example.targets == example.labels
    again = Example.sample(inputs=inputs, prepared=prepared, labels=labels, targets=labels, size=10, seed=4)
    assert again.inputs == example.inputs
    assert Example.sample(inputs=inputs, size=10, seed=5).inputs != example.inputs
    assert len(Example.sample(inputs=inputs[:7])) == 7  # fewer rows than the size: all of them
    assert repr(example) == "Example(10 inputs, with prepared, labels, targets)"


def test_prepared_and_targets_can_be_the_functions_training_called() -> None:
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    schema = LabelSchema("categorical", ("short", "long", "longer"))
    raw = ["short", "short", "long", "long", "longer"]
    example = Example.sample(
        inputs=texts, labels=raw, prepared=lambda drawn: [len(text) for text in drawn], targets=schema.encode
    )
    assert example.prepared == [len(text) for text in example.inputs]
    assert example.targets == schema.encode(example.labels)
    with pytest.raises(ValueError, match="needs labels too"):
        Example.sample(inputs=texts, targets=schema.encode)


def test_forms_of_different_lengths_are_refused_with_each_length() -> None:
    with pytest.raises(ValueError, match="inputs has 4, and labels has 3"):
        Example.sample(inputs=[1, 2, 3, 4], labels=[0, 1, 0])
    with pytest.raises(ValueError, match="inputs has 3, and prepared has 2"):
        Example(inputs=[1, 2, 3], prepared=[[1], [2]])
    with pytest.raises(ValueError, match="different lengths"):
        Example.sample(inputs=[1, 2], prepared={"ids": [[1], [2]], "mask": [[1]]})
    with pytest.raises(ValueError, match="at least 2 inputs"):
        Example(inputs=["only one"])
    with pytest.raises(ValueError, match="a sequence of inputs"):
        Example(inputs="not a list")
    with pytest.raises(ValueError, match="at least 2"):
        Example.sample(inputs=[1, 2, 3], size=1)


def test_the_inputs_become_json_as_a_request_carries_them_and_what_json_cannot_hold_is_refused() -> None:
    numpy = pytest.importorskip("numpy")
    images = numpy.arange(3 * 2 * 2, dtype="float64").reshape(3, 2, 2)
    example = Example(inputs=images, labels=numpy.array([0, 1, 1]))
    assert example.inputs == [[[0.0, 1.0], [2.0, 3.0]], [[4.0, 5.0], [6.0, 7.0]], [[8.0, 9.0], [10.0, 11.0]]]
    assert all(type(value) is int for value in example.labels)
    assert json.loads(json.dumps(example.inputs)) == example.inputs  # it comes back exactly
    records = Example(inputs=[{"age": numpy.int64(31), "city": "x"}, {"age": 40, "city": "y"}])
    assert records.inputs[0] == {"age": 31, "city": "x"} and type(records.inputs[0]["age"]) is int
    with pytest.raises(
        ValueError, match=r"what a request carries, so they must be JSON: inputs\[1\] is a .*object"
    ):
        Example(inputs=["fine", object()])
    with pytest.raises(ValueError, match="keys of a JSON object are texts"):
        Example(inputs=[{1: "a"}, {2: "b"}])


def test_every_kind_of_form_is_indexed_by_its_first_dimension() -> None:
    numpy = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    rows = list(range(20))
    example = Example.sample(
        inputs=tuple(f"t{n}" for n in rows),
        prepared={"ids": torch.arange(20).reshape(20, 1), "mask": numpy.ones((20, 1))},
        labels=numpy.array(rows),
        targets=torch.tensor(rows),
        size=6,
    )
    drawn = [int(text[1:]) for text in example.inputs]
    assert example.prepared["ids"].flatten().tolist() == drawn
    assert example.prepared["mask"].shape == (6, 1)
    assert example.labels == drawn and example.targets.tolist() == drawn


def test_a_dataframe_is_refused_with_the_way_to_pass_it() -> None:
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame({"a": [1, 2, 3]})
    with pytest.raises(ValueError, match="df.to_numpy"):
        Example.sample(inputs=frame)


# -- prepared inputs and outputs -----------------------------------------------------------------------

torch = pytest.importorskip("torch")


def test_the_largest_difference_says_where_and_by_how_much() -> None:
    numpy = pytest.importorskip("numpy")
    expected = numpy.zeros((3, 5), dtype="float32")
    found = torch.zeros(3, 5, dtype=torch.float64)
    assert largest_difference(expected, found, atol=1e-6) is None
    found[2, 4] = 15.0
    difference = largest_difference(expected, found, atol=1e-6)
    assert difference["example"] == 2 and difference["position"] == [4] and difference["largest"] == 15.0
    assert difference["expected"] == 0.0 and difference["found"] == 15.0
    tokens = {"ids": torch.tensor([[1, 2]]), "mask": torch.tensor([[1, 1]])}
    assert (
        largest_difference(
            tokens, {"ids": torch.tensor([[1, 2]]), "mask": torch.tensor([[1, 0]])}, atol=1e-6
        )["where"]
        == "['mask']"
    )
    assert "keys" in largest_difference(tokens, {"ids": tokens["ids"]}, atol=1e-6)["reason"]
    assert "shapes" in largest_difference(torch.zeros(2, 3), torch.zeros(3, 2), atol=1e-6)["reason"]


def test_a_difference_is_described_in_a_few_words_with_the_row_it_is_in() -> None:
    difference = largest_difference(
        torch.zeros(3, 5), torch.tensor([[0.0] * 5] * 2 + [[0, 0, 0, 0, 15.0]]), atol=1e-6
    )
    assert describe_difference(difference, "training fed", "prepare gives") == (
        "the largest difference is 15, at example 2, position 4 (training fed 0, prepare gives 15)"
    )
    assert describe_difference(difference, "a", "b", place="row").startswith(
        "the largest difference is 15, at row 2"
    )
    shapes = largest_difference(torch.zeros(2, 3), torch.zeros(3, 2), atol=1e-6)
    assert describe_difference(shapes, "a", "b") == "the value differs: the shapes (2, 3) and (3, 2)"


def test_the_targets_are_read_as_the_column_of_each_class() -> None:
    assert target_columns([0, 2, 1], 3) == [0, 2, 1]
    assert target_columns(torch.tensor([[1.0], [0.0]]), 2) == [1, 0]  # a column, as a binary loss takes it
    for targets, message in [
        ([[0.2, 0.8]], "2 values per row"),
        ([0.5], "not the index of a class"),
        ([3], "outside the 3 columns"),
    ]:
        with pytest.raises(ValueError, match=message):
            target_columns(targets, 3)


def test_outputs_that_already_went_through_a_softmax_or_a_sigmoid_look_like_probabilities() -> None:
    torch.manual_seed(0)
    logits = torch.randn(32, 10) * 3
    assert not looks_like_probabilities(logits)
    assert looks_like_probabilities(logits.softmax(dim=1))
    assert not looks_like_probabilities(logits.log_softmax(dim=1))
    assert looks_like_probabilities(torch.rand(32, 1))  # one column, every value in [0, 1]: a sigmoid
    assert looks_like_probabilities(torch.rand(32))  # the same column, as a vector
    assert not looks_like_probabilities(torch.randn(32, 1))  # logits: the negatives below 0


def test_a_softmax_in_half_precision_sums_to_one_only_as_far_as_its_type_holds() -> None:
    torch.manual_seed(0)
    logits = torch.randn(32, 10) * 3
    for dtype in (torch.float16, torch.bfloat16):
        assert looks_like_probabilities(logits.to(dtype).softmax(dim=1)), dtype  # off by more than 1e-4
        assert not looks_like_probabilities(logits.to(dtype))  # the wider tolerance does not admit logits
    assert not looks_like_probabilities(logits.softmax(dim=1) + 0.01)  # rows off by 0.1 are not one


def test_the_defect_says_which_row_is_not_a_row_of_probabilities_and_how() -> None:
    assert probability_defect(torch.tensor([[0.2, 0.8], [0.5, 0.5]])) is None
    assert probability_defect(torch.tensor([[0.2, 0.8], [0.5, 0.6]])) == (
        "row 1 sums to 1.1, not 1: [0.5, 0.6]"
    )
    assert probability_defect(torch.tensor([[0.2, 0.8], [-0.5, 1.5]])) == (
        "row 1 has values outside [0, 1]: [-0.5, 1.5]"
    )
    assert probability_defect(torch.tensor([0.1, 2.3])) == "row 1 has values outside [0, 1]: [2.3]"
    assert probability_defect([[0.5, 0.5]]) == "they are not a tensor with a row per input"
    assert probability_defect(torch.tensor(0.5)) == "they are not a tensor with a row per input"


# -- answers -------------------------------------------------------------------------------------------


class Fixed:
    def __init__(self, labels, rows=None):
        self.labels, self.rows = labels, rows

    def predict(self, inputs):
        return self.labels[: len(inputs)]

    def predict_proba(self, inputs):
        return self.rows[: len(inputs)]


def test_answers_are_read_as_json_with_the_probabilities_when_there_are_some() -> None:
    numpy = pytest.importorskip("numpy")
    found = answers_of(Fixed(numpy.array([1, 0]), numpy.array([[0.25, 0.75], [0.5, 0.5]])), ["a", "b"])
    assert found == {"predict": [1, 0], "predict_proba": [[0.25, 0.75], [0.5, 0.5]]}
    assert type(found["predict"][0]) is int
    without = type("Labels", (), {"predict": lambda self, inputs: ["x" for _ in inputs]})()
    assert answers_of(without, ["a"]) == {"predict": ["x"]}


def test_labels_must_be_equal_and_numbers_close() -> None:
    reference = {"predict": [1, 2, 3], "predict_proba": [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7]]}
    assert compare_answers(reference, json.loads(json.dumps(reference)), atol=1e-5) is None
    moved = {"predict": [1, 2, 3], "predict_proba": [[0.1, 0.9], [0.2 + 1e-6, 0.8], [0.3, 0.7]]}
    assert compare_answers(reference, moved, atol=1e-5) is None
    changed = {"predict": [1, 5, 3], "predict_proba": reference["predict_proba"]}
    difference = compare_answers(reference, changed, atol=1e-5)
    assert difference.part == "predict" and difference.example == 1 and difference.count == 1
    assert difference.describe() == "example 1's answer: 2 before, 5 now"
    rows = compare_answers(
        {"predict_proba": [[0.123456, 0.876544]]}, {"predict_proba": [[0.5, 0.5]]}, atol=1e-5
    )
    assert rows.describe(reference="first", found="then") == (
        "example 0's probabilities: [0.1235, 0.8765] first, [0.5, 0.5] then"
    )
    far = {"predict": [1, 2, 3], "predict_proba": [[0.1, 0.9], [0.5, 0.5], [0.3, 0.7]]}
    difference = compare_answers(reference, far, atol=1e-5)
    assert difference.part == "predict_proba" and difference.example == 1
    assert difference.largest == pytest.approx(0.3)
    assert compare_answers(reference, {"predict": [1, 2, 3]}, atol=1e-5).found == "not given"
    assert compare_answers({"predict": ["a", True]}, {"predict": ["a", 1]}, atol=0.5) is not None


def test_a_label_may_change_only_at_a_near_tie_of_the_recorded_probabilities() -> None:
    categorical = LabelSchema("categorical", ("a", "b", "c"))
    reference = {"predict": ["a", "b"], "predict_proba": [[0.40, 0.40001, 0.19999], [0.1, 0.8, 0.1]]}
    swapped = {"predict": ["b", "b"], "predict_proba": reference["predict_proba"]}
    assert compare_answers(reference, swapped, atol=1e-4, schema=categorical) is None
    assert compare_answers(reference, swapped, atol=1e-6, schema=categorical) is not None  # not that close
    assert compare_answers(reference, swapped, atol=1e-4) is not None  # without a schema, labels are exact
    clear = {"predict": ["a", "c"], "predict_proba": reference["predict_proba"]}
    assert compare_answers(reference, clear, atol=1e-4, schema=categorical).example == 1

    binary = LabelSchema("binary", ("no", "yes"), threshold=0.37)
    reference = {"predict": ["yes", "no"], "predict_proba": [[0.63, 0.37], [0.9, 0.1]]}
    flipped = {"predict": ["no", "no"], "predict_proba": [[0.63 + 2e-5, 0.37 - 2e-5], [0.9, 0.1]]}
    assert compare_answers(reference, flipped, atol=1e-4, schema=binary) is None
    assert (
        compare_answers(
            reference,
            {"predict": ["yes", "yes"], "predict_proba": reference["predict_proba"]},
            atol=1e-4,
            schema=binary,
        ).example
        == 1
    )
