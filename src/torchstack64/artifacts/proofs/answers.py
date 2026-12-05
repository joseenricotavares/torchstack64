"""Two sets of answers compared: what a predictor answered once, and what it, or another, answers now.

The same comparison runs when a bundle is saved, when it is loaded, and in a project's tests, so it is
written once, here, with the standard library only.

- Labels must be equal; numbers equal within `atol`; texts, booleans and `None` exactly equal.
- A label may differ at a near tie: when the recorded probabilities put the two labels so close that
  another arithmetic (another machine, another version of a library) can legitimately swap them. The
  probabilities themselves are still compared within `atol`, so a near tie can never hide a real change.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from torchstack64.artifacts.proofs.example import as_json
from torchstack64.core import LabelSchema


def answers_of(predictor: Any, inputs: Sequence[Any]) -> dict[str, list[Any]]:
    """What a predictor answers for `inputs`, as JSON: its answers under `predict`, and its rows of
    probabilities under `predict_proba` when it gives them."""
    answers = predictor.predict(inputs)
    found: dict[str, list[Any]] = {"predict": [as_json(a, f"answer {n}") for n, a in enumerate(answers)]}
    predict_proba = getattr(predictor, "predict_proba", None)
    if callable(predict_proba):
        rows = predict_proba(inputs)
        found["predict_proba"] = [as_json(row, f"row {n} of probabilities") for n, row in enumerate(rows)]
    return found


@dataclass(frozen=True, slots=True)
class Difference:
    """Where two sets of answers part: the first example that differs, what each side says there, how many
    examples differ, and the largest difference between numbers."""

    part: str  # "predict" or "predict_proba"
    example: int | None  # None when the two do not even have the same examples
    reference: Any
    found: Any
    count: int
    largest: float | None

    def describe(self, *, reference: str = "before", found: str = "now") -> str:
        """`example 7's answer: 3 when it was written, 8 now`, with the two moments a caller names. Numbers
        are shown to four decimals: enough to see a difference, short enough to read."""
        if self.example is None:
            return f"{self.part}: {self.reference} {reference}, {self.found} {found}"
        what = "probabilities" if self.part == "predict_proba" else "answer"
        return (
            f"example {self.example}'s {what}: {rounded(self.reference)!r} {reference}, "
            f"{rounded(self.found)!r} {found}"
        )


def rounded(value: Any) -> Any:
    """An answer with its numbers to four decimals, for a message."""
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, list | tuple):
        return [rounded(item) for item in value]
    if isinstance(value, Mapping):
        return {key: rounded(item) for key, item in value.items()}
    return value


def compare_answers(
    reference: Mapping[str, Sequence[Any]],
    found: Mapping[str, Sequence[Any]],
    *,
    atol: float,
    schema: LabelSchema | None = None,
) -> Difference | None:
    """The first place where `found` parts from `reference`, or `None` when they agree.

    Every part `reference` has must be in `found`. With a `schema` and recorded probabilities, a label
    that differs only at a near tie is accepted: for a categorical schema, when the recorded probabilities
    of the two labels are within `2 * atol` of each other (each can move by `atol`); for a binary one,
    when the recorded probability of the positive class is within `atol` of the threshold.
    """
    for part in ("predict_proba", "predict"):
        if part not in reference:
            continue
        expected = list(reference[part])
        if part not in found:
            return Difference(part, None, "given", "not given", len(expected), None)
        given = list(found[part])
        if len(given) != len(expected):
            return Difference(part, None, f"{len(expected)} rows", f"{len(given)} rows", len(expected), None)
        first: int | None = None
        count = 0
        largest = 0.0
        for index, (one, other) in enumerate(zip(expected, given, strict=True)):
            gap = _gap(one, other)
            if gap is not None and math.isfinite(gap):
                largest = max(largest, gap)
            if _agree(one, other, atol) or (
                part == "predict" and _near_tie(reference, index, one, other, schema, atol)
            ):
                continue
            count += 1
            if first is None:
                first = index
        if first is not None:
            return Difference(part, first, expected[first], given[first], count, largest or None)
    return None


def _agree(one: Any, other: Any, atol: float) -> bool:
    if isinstance(one, bool) or isinstance(other, bool) or one is None or other is None:
        return type(one) is type(other) and one == other
    if isinstance(one, int | float) and isinstance(other, int | float):
        if math.isnan(one) or math.isnan(other):
            return math.isnan(one) and math.isnan(other)
        return abs(one - other) <= atol
    if isinstance(one, Mapping) and isinstance(other, Mapping):
        return one.keys() == other.keys() and all(_agree(one[key], other[key], atol) for key in one)
    if isinstance(one, list | tuple) and isinstance(other, list | tuple):
        return len(one) == len(other) and all(_agree(a, b, atol) for a, b in zip(one, other, strict=True))
    return bool(type(one) is type(other) and one == other)


def _gap(one: Any, other: Any) -> float | None:
    """The largest difference between the numbers of two answers of the same shape, or `None`."""
    if isinstance(one, bool) or isinstance(other, bool):
        return None
    if isinstance(one, int | float) and isinstance(other, int | float):
        return abs(float(one) - float(other))
    if isinstance(one, list | tuple) and isinstance(other, list | tuple) and len(one) == len(other):
        gaps = [gap for a, b in zip(one, other, strict=True) if (gap := _gap(a, b)) is not None]
        return max(gaps) if gaps else None
    return None


def _near_tie(
    reference: Mapping[str, Sequence[Any]],
    index: int,
    label: Any,
    other: Any,
    schema: LabelSchema | None,
    atol: float,
) -> bool:
    rows = reference.get("predict_proba")
    if schema is None or rows is None or schema.kind == "ordinal":
        return False
    try:
        row = [float(value) for value in rows[index]]
        columns = schema.encode([label, other])
    except (TypeError, ValueError, IndexError):
        return False
    if len(row) != len(schema.classes):
        return False
    if schema.kind == "binary":
        assert schema.threshold is not None
        return abs(row[1] - schema.threshold) <= atol
    return abs(row[columns[0]] - row[columns[1]]) <= 2 * atol
