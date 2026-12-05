"""The example a bundle is proved on: a few validation inputs, in the four forms the proofs compare.

The proofs compare the way training saw the data with the way serving will. Each form is one side of a
comparison:

- `inputs`: the raw inputs, as a request carries them (JSON). What the service receives.
- `prepared`: what the preparation of the training process gives for those inputs: what the preparation
  read back from the bundle must give too.
- `labels`: the true answers, as the service would give them.
- `targets`: what the loss received for them. The labels and the targets together say in which order
  training put the classes, and in which units a regression was trained.

Nobody writes one by hand: the data's `example()` draws it from the validation data training used (data
without labels gives an example without labels and targets, and the proofs that compare them do not run).
`Example.sample` draws the same rows of the four, with a fixed seed, so the same data always proves with
the same example, and the example is not stuck on the first rows of a data set that may be sorted.

Only the standard library is used here: the contract imports without PyTorch or NumPy, whose arrays and
tensors are told apart by their type's module.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

EXAMPLE_SIZE = 32
EXAMPLE_FILE = "proofs/example.json"


@dataclass(frozen=True, slots=True)
class Example:
    """Validation inputs in four forms: `inputs` (raw, as a request carries them), `prepared` (what the
    network receives for them), `labels` (the true answers) and `targets` (what the loss received).

    `prepared` and `targets` may be functions, applied to the inputs and to the labels.

    The inputs and the labels become JSON when the example is made (arrays become lists, NumPy scalars
    Python numbers), because they are what a request carries and what a service answers; the bundle keeps
    the inputs. A value JSON cannot hold is refused. The data's `example()` (a `PreparedData`, or a
    `LabeledData` with its labels and targets) makes the one a bundle is proved on, with
    `Example.sample(...)`, which draws the rows.
    """

    inputs: list[Any]
    prepared: Any = None
    labels: list[Any] | None = None
    targets: Any = None

    def __post_init__(self) -> None:
        raw = self.inputs
        if isinstance(raw, str | bytes | Mapping) or not (isinstance(raw, Sequence) or _is_array(raw)):
            raise ValueError(
                f"an example's inputs are a sequence of inputs, one per row; got a {type(raw).__name__}"
            )
        size = rows_of(raw, "inputs")
        if size < 2:
            raise ValueError(
                "an example needs at least 2 inputs, so the batch proof can compare an input alone with the "
                f"same input among others; got {size}"
            )
        labels = self.labels
        if callable(self.targets) and not _is_array(self.targets) and labels is None:
            raise ValueError("targets is a function of the labels, so the example needs labels too")
        prepared = _applied(self.prepared, raw)
        targets = _applied(self.targets, labels)
        for name, value in (("prepared", prepared), ("labels", labels), ("targets", targets)):
            if value is not None and rows_of(value, name) != size:
                raise ValueError(
                    f"an example's forms are the same rows: inputs has {size}, and {name} has "
                    f"{rows_of(value, name)}"
                )
        object.__setattr__(self, "inputs", [as_request(row, f"inputs[{n}]") for n, row in enumerate(raw)])
        object.__setattr__(self, "prepared", prepared)
        if labels is not None:
            object.__setattr__(self, "labels", [as_json(row, f"labels[{n}]") for n, row in enumerate(labels)])
        object.__setattr__(self, "targets", targets)

    def __len__(self) -> int:
        return len(self.inputs)

    def __repr__(self) -> str:
        given = [name for name in ("prepared", "labels", "targets") if getattr(self, name) is not None]
        return f"Example({len(self.inputs)} inputs{', with ' + ', '.join(given) if given else ''})"

    @classmethod
    def sample(
        cls,
        *,
        inputs: Any,
        prepared: Any = None,
        labels: Any = None,
        targets: Any = None,
        size: int = EXAMPLE_SIZE,
        seed: int = 0,
    ) -> Example:
        """`size` rows drawn with `seed` from validation data, the same rows in each form given, in a
        random order.

        Each form is a list, a tuple, a NumPy array, a PyTorch tensor, or a dict of them (a tokenizer's
        output), indexed by its first dimension; forms of different lengths are a `ValueError` that says
        each length. `prepared` and `targets` may also be functions, applied to the drawn inputs and labels.
        All the rows are taken when there are fewer than `size`.
        """
        if isinstance(size, bool) or not isinstance(size, int) or size < 2:
            raise ValueError(f"size is how many rows the example draws, at least 2; got {size!r}")
        total = rows_of(inputs, "inputs")
        for name, value in (("prepared", prepared), ("labels", labels), ("targets", targets)):
            if value is not None and not _is_function(value) and rows_of(value, name) != total:
                raise ValueError(
                    f"the forms must have the same rows: inputs has {total}, and {name} has "
                    f"{rows_of(value, name)}"
                )
        if _is_function(targets) and labels is None:
            raise ValueError("targets is a function of the labels, so the example needs labels too")
        # A random order, not a sorted one: a data set sorted by length would otherwise give a sorted
        # example, and a predictor that sorts a call and forgets to put it back would go unseen.
        rows = random.Random(seed).sample(range(total), min(size, total))
        drawn_inputs = take(inputs, rows)
        drawn_labels = take(labels, rows) if labels is not None else None
        return cls(
            inputs=drawn_inputs,
            prepared=_applied(prepared, drawn_inputs) if _is_function(prepared) else _taken(prepared, rows),
            labels=drawn_labels,
            targets=_applied(targets, drawn_labels) if _is_function(targets) else _taken(targets, rows),
        )


def _is_function(value: Any) -> bool:
    return callable(value) and not _is_array(value)


def _applied(value: Any, argument: Any) -> Any:
    """`value(argument)` when `value` is a function, else `value` as it is."""
    return value(argument) if _is_function(value) else value


def _taken(value: Any, rows: list[int]) -> Any:
    return take(value, rows) if value is not None else None


def _module(value: Any) -> str:
    return type(value).__module__.split(".")[0]


def _is_array(value: Any) -> bool:
    """A NumPy array or a PyTorch tensor."""
    return (_module(value) == "numpy" and type(value).__name__ == "ndarray") or (
        _module(value) == "torch" and hasattr(value, "shape") and hasattr(value, "tolist")
    )


def rows_of(value: Any, name: str) -> int:
    """How many rows a form has: its length, the first dimension of an array, or that of every value of a
    dict, which must agree."""
    if isinstance(value, Mapping):
        lengths = {key: rows_of(item, f"{name}[{key!r}]") for key, item in value.items()}
        if not lengths:
            raise ValueError(f"{name} is an empty dict")
        if len(set(lengths.values())) > 1:
            raise ValueError(f"the values of {name} have different lengths: {lengths}")
        return next(iter(lengths.values()))
    if _is_array(value):
        shape = tuple(value.shape)
        if not shape:
            raise ValueError(f"{name} is a single value, not one row per input")
        return int(shape[0])
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        hint = (
            " (for a DataFrame, pass df.to_numpy() or a list of its rows)"
            if _module(value) == "pandas"
            else ""
        )
        raise ValueError(
            f"{name} must be a list, a tuple, an array, a tensor or a dict of them{hint}; got a "
            f"{type(value).__name__}"
        )
    return len(value)


def take(value: Any, rows: list[int]) -> Any:
    """The rows `rows` of a form, in that order, in the form's own kind (a list for a sequence)."""
    if isinstance(value, Mapping):
        return {key: take(item, rows) for key, item in value.items()}
    if _is_array(value):
        if _module(value) == "torch":
            import torch  # the tensor is here, so PyTorch is installed and imported already

            return value[torch.as_tensor(rows, dtype=torch.long, device=value.device)]
        return value[list(rows)]
    return [value[row] for row in rows]


def as_json(value: Any, where: str = "the value") -> Any:
    """`value` as JSON holds it: arrays and tensors become lists, NumPy and PyTorch scalars Python numbers,
    tuples lists. Anything JSON cannot hold is a `ValueError` that says where it is."""
    if _module(value) in {"numpy", "torch"} and hasattr(value, "tolist"):
        found = value.detach().cpu().tolist() if _module(value) == "torch" else value.tolist()
        return as_json(found, where)
    if value is None or isinstance(value, bool | str | int | float):
        return value
    if isinstance(value, Mapping):
        converted = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{where} has the key {key!r}, and the keys of a JSON object are texts")
            converted[key] = as_json(item, f"{where}[{key!r}]")
        return converted
    if isinstance(value, list | tuple):
        return [as_json(item, f"{where}[{index}]") for index, item in enumerate(value)]
    raise ValueError(
        f"{where} is a {type(value).__module__}.{type(value).__qualname__}, which JSON cannot hold"
    )


def as_request(value: Any, where: str) -> Any:
    """An example's input as a request carries it: `as_json`, with the reason in its refusal."""
    try:
        return as_json(value, where)
    except ValueError as error:
        raise ValueError(
            f"an example's inputs are what a request carries, so they must be JSON: {error}; convert it "
            "(a list of numbers, a text)"
        ) from None


def example_file(inputs: list[Any], answers: Mapping[str, list[Any]]) -> str:
    """The text of `proofs/example.json`: the example's inputs and the bundle's answers to them."""
    return json.dumps({"inputs": inputs, **answers}, ensure_ascii=False) + "\n"


def read_example_file(text: str) -> dict[str, Any]:
    """What `example_file` wrote, checked: the inputs, and the answers recorded for them."""
    data = json.loads(text)
    if not (
        isinstance(data, dict)
        and isinstance(data.get("inputs"), list)
        and isinstance(data.get("predict"), list)
    ):
        raise ValueError("an example file holds an object with the lists 'inputs' and 'predict'")
    rows = len(data["inputs"])
    probabilities = data.get("predict_proba", data["predict"])
    if len(data["predict"]) != rows or not isinstance(probabilities, list) or len(probabilities) != rows:
        raise ValueError("an example file has one answer per input")
    return data
