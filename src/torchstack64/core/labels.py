from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args

LabelKind = Literal["binary", "categorical", "ordinal"]
LABEL_KINDS: tuple[str, ...] = get_args(LabelKind)

Label = str | int | float | bool
"""A class a classifier answers with: a text, a number or a boolean, as JSON holds it."""


@dataclass(frozen=True, slots=True)
class LabelSchema:
    """The classes a classifier answers with, in the order of the columns its model gives.

    - `binary`: exactly two classes; `classes[1]` is the positive one, the class whose probability the
      `threshold` cuts. The threshold is required: a 0.5 nobody wrote would silently replace one tuned
      for an unbalanced problem.
    - `categorical`: two classes or more; the answer is the most probable one. No threshold.
    - `ordinal`: classes whose order means something (low, medium, high), written by hand. No threshold.

    `LabelSchema.of(labels)` builds one from the labels of the training data. `encode` turns labels into
    the column indices training should use as targets, so column `k` of the model is `classes[k]` by
    construction; `decode` goes back, and `decide` turns rows of probabilities into answers.
    """

    kind: LabelKind
    classes: tuple[Label, ...]
    threshold: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in LABEL_KINDS:
            raise ValueError(f"kind must be one of {LABEL_KINDS}; got {self.kind!r}")
        if isinstance(self.classes, str | bytes):
            raise ValueError(f"classes is a sequence of classes, not one text; got {self.classes!r}")
        classes = tuple(_plain_class(value) for value in self.classes)
        object.__setattr__(self, "classes", classes)
        if len(classes) < 2:
            raise ValueError(f"a label schema needs at least two classes; got {classes}")
        families = {_family(value) for value in classes}
        if len(families) > 1:
            raise ValueError(
                f"the classes mix {' and '.join(sorted(families))} ({classes}): a label such as 1 and one "
                "such as '1' would then both be valid answers; write them all one way"
            )
        if len(set(classes)) != len(classes):
            raise ValueError(f"classes must be unique; got {classes}")
        if self.kind == "binary" and len(classes) != 2:
            raise ValueError(f"a binary schema has exactly two classes; got {classes}")
        self._check_threshold()

    def _check_threshold(self) -> None:
        threshold = self.threshold
        if self.kind != "binary":
            if threshold is not None:
                raise ValueError(
                    f"only a binary schema decides by a threshold; a {self.kind} one answers the most "
                    f"probable class, so leave threshold out (got {threshold!r})"
                )
            return
        if threshold is None:
            raise ValueError(
                f"a binary schema decides by a threshold on the probability of {self.classes[1]!r}: write "
                "threshold=0.5, or the one you tuned"
            )
        given: Any = threshold
        plain = given.item() if _is_scalar_of_an_array_library(given) else given
        if isinstance(plain, bool) or not isinstance(plain, int | float):
            raise ValueError(f"the threshold is a probability; got {threshold!r}")
        value = float(plain)
        if not 0.0 < value < 1.0:
            raise ValueError(f"the threshold is a probability strictly between 0 and 1; got {threshold!r}")
        object.__setattr__(self, "threshold", value)

    @classmethod
    def of(cls, labels: Iterable[Any], *, threshold: float | None = None) -> LabelSchema:
        """The schema of the labels training uses: their distinct values, in increasing order, as plain
        Python values (a NumPy integer becomes an `int`).

        Two classes make a `binary` schema, which needs the `threshold`; more make a `categorical` one.
        An `ordinal` schema is written by hand, since sorting texts would not keep the order of their
        meaning.
        """
        if isinstance(labels, str | bytes):
            raise ValueError(f"labels is a sequence of labels, not one text; got {labels!r}")
        distinct = {_plain_class(value) for value in labels}
        families = {_family(value) for value in distinct}
        if len(families) > 1:
            raise ValueError(
                f"the labels mix {' and '.join(sorted(families))}: {sorted(map(repr, distinct))}"
            )
        if len(distinct) < 2:
            raise ValueError(
                f"the labels have {len(distinct)} distinct value{'s' if len(distinct) != 1 else ''} "
                f"({sorted(map(repr, distinct))}): a classifier needs at least two classes"
            )
        ordered = tuple(sorted(distinct))  # type: ignore[type-var]
        return cls("binary" if len(ordered) == 2 else "categorical", ordered, threshold)

    def encode(self, labels: Iterable[Any]) -> list[int]:
        """The column of each label: what training should use as its targets. A label that is not one of
        the classes is a `ValueError` that lists them."""
        index = {(_family(value), value): position for position, value in enumerate(self.classes)}
        found: list[int] = []
        for position, label in enumerate(labels):
            plain = _plain_class(label)
            column = index.get((_family(plain), plain))
            if column is None:
                raise ValueError(
                    f"label {label!r} (position {position}) is not one of the schema's classes {self.classes}"
                )
            found.append(column)
        return found

    def decode(self, indices: Iterable[Any]) -> list[Label]:
        """The class of each column index: the way back from `encode`."""
        found: list[Label] = []
        for position, value in enumerate(indices):
            plain = _plain_class(value)
            if isinstance(plain, bool) or not isinstance(plain, int) or not 0 <= plain < len(self.classes):
                raise ValueError(
                    f"index {value!r} (position {position}) is not a column of the {len(self.classes)} "
                    f"classes {self.classes}"
                )
            found.append(self.classes[plain])
        return found

    def decide(self, probabilities: Iterable[Sequence[Any]]) -> list[Label]:
        """The answer for each row of probabilities, one column per class in this schema's order.

        A `categorical` schema answers the most probable class (the first one, on a tie); a `binary` one
        answers `classes[1]` when its probability is at least the threshold, and `classes[0]` otherwise.
        An `ordinal` schema has no single rule, so it is refused.
        """
        if self.kind == "ordinal":
            raise ValueError(
                "an ordinal schema has no single rule to turn probabilities into an answer (cumulative "
                "logits, a plain softmax): write the rule in predict"
            )
        answers: list[Label] = []
        width = len(self.classes)
        for position, row in enumerate(probabilities):
            values = [float(value) for value in row]
            if len(values) != width:
                raise ValueError(
                    f"row {position} has {len(values)} probabilities, and the schema has {width} classes "
                    f"{self.classes}"
                )
            if self.kind == "binary":
                assert self.threshold is not None  # checked when the schema was made
                answers.append(self.classes[1] if values[1] >= self.threshold else self.classes[0])
            else:
                answers.append(self.classes[max(range(width), key=values.__getitem__)])
        return answers

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "classes": list(self.classes), "threshold": self.threshold}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> LabelSchema:
        return cls(
            kind=cast(LabelKind, data["kind"]),
            classes=tuple(data["classes"]),
            threshold=data.get("threshold"),
        )


def _is_scalar_of_an_array_library(value: Any) -> bool:
    """A NumPy scalar, or an array or tensor of one element, told apart without importing either."""
    if type(value).__module__.split(".")[0] not in {"numpy", "torch"} or not hasattr(value, "item"):
        return False
    size = getattr(value, "size", 1)
    size = size() if callable(size) else size  # a tensor's size is a method, an array's a number
    try:
        return int(math.prod(size) if isinstance(size, tuple) else size) == 1
    except (TypeError, ValueError):
        return False


def _plain_class(value: Any) -> Any:
    """A class as plain Python: a NumPy or PyTorch scalar becomes its Python value. Anything that is not
    a text, a number or a boolean is refused, and so is a number that is not finite."""
    if _is_scalar_of_an_array_library(value):
        value = value.item()
    if not isinstance(value, str | int | float | bool):
        raise ValueError(f"a class is a text, a number or a boolean; got {value!r} ({type(value).__name__})")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"a class must be a finite number; got {value!r}")
    return value


def _family(value: Any) -> str:
    """Which kind of class a value is: classes of one schema are all of one kind."""
    if isinstance(value, bool):
        return "booleans"
    if isinstance(value, str):
        return "texts"
    return "numbers"
