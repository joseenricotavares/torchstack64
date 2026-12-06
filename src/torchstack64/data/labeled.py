"""Raw inputs and labels prepared for supervised training.

`LabeledData` extends `PreparedData` with a label schema and encoded targets. It keeps the classes,
network inputs, labels, and targets together, so training batches and saved bundles use the same data
contract.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Self

import torch

from torchstack64.artifacts.proofs import Example, rows_of, take, target_columns
from torchstack64.core import LabelSchema
from torchstack64.data.base import PreparedData, as_tensors, described, rows_list


class LabeledData(PreparedData):
    """Adds labels and loss targets to `PreparedData`.

    `labels` holds the true answer for each row. `schema` lists the classes in network-column order;
    when present, it encodes labels into targets. Use `targets=` for a different target format, such as
    binary values for `BCEWithLogitsLoss`.

    `loader()` returns `(prepared, targets)` batches.

        data = LabeledData(images, labels, prepare=to_network, schema=LabelSchema.of(range(10)))
    """

    __slots__ = ("_labels", "_schema", "_targets")

    def __init__(
        self,
        inputs: Any,
        labels: Any,
        *,
        prepare: Callable[[list[Any]], Any],
        schema: LabelSchema | None = None,
        prepared: Any = None,
        targets: Any = None,
    ) -> None:
        if schema is not None and not isinstance(schema, LabelSchema):
            raise TypeError(f"schema is a LabelSchema (LabelSchema.of(labels)) or None; got {schema!r}")
        size = rows_of(inputs, "inputs")
        if rows_of(labels, "labels") != size:
            raise ValueError(f"inputs has {size} rows, and labels has {rows_of(labels, 'labels')}")
        super().__init__(inputs, prepare=prepare, prepared=prepared)
        self._labels = labels
        self._schema = schema
        self._targets = _targets_of(labels, schema, targets, size)

    # -- what it holds, beyond the prepared inputs -----------------------------------------------------------

    @property
    def labels(self) -> Any:
        """The true answer of each row, as they were given."""
        return self._labels

    @property
    def schema(self) -> LabelSchema | None:
        """The classes, in the order of the network's columns, or `None`."""
        return self._schema

    @property
    def targets(self) -> Any:
        """What the loss receives for every row: the column of each label, unless `targets=` said so."""
        return self._targets

    def __repr__(self) -> str:
        if self._schema is None:
            classes = "no schema"
        else:
            shown = ", ".join(repr(c) for c in self._schema.classes[:4])
            more = ", ..." if len(self._schema.classes) > 4 else ""
            classes = f"{self._schema.kind} schema of {len(self._schema.classes)} classes ({shown}{more})"
        return f"LabeledData({len(self)} rows; prepared {described(self._prepared)}; {classes})"

    # -- what a subset, a batch and the example carry beyond the prepared inputs -----------------------------

    def _taken(self, picked: list[int]) -> Self:
        """The rows `picked`, with their labels and targets, and the same schema."""
        made = super()._taken(picked)
        made._labels, made._schema = take(self._labels, picked), self._schema
        made._targets = take(self._targets, picked)
        return made

    def _batch_parts(self) -> tuple[Any, ...]:
        """What each batch carries, in order: the prepared rows and their targets."""
        return self._prepared, self._targets

    def _drawn(self, size: int, seed: int) -> Example:
        """The example's rows as drawn, before they are prepared again: the inputs, their labels and their
        targets."""
        return Example.sample(
            inputs=self._inputs, labels=self._labels, targets=self._targets, size=size, seed=seed
        )


def _targets_of(labels: Any, schema: LabelSchema | None, targets: Any, size: int) -> Any:
    if schema is None:
        if targets is None:
            raise ValueError(
                "without a schema, pass targets=: what the loss receives for each label. A classifier gives "
                "schema=LabelSchema.of(labels) instead; data without labels is a PreparedData"
            )
        given = as_tensors(targets, "targets")
        if rows_of(given, "targets") != size:
            raise ValueError(f"inputs has {size} rows, and targets has {rows_of(given, 'targets')}")
        return given
    columns = schema.encode(rows_list(labels))
    if targets is None:
        return torch.as_tensor(columns, dtype=torch.long)
    given = as_tensors(targets, "targets")
    if rows_of(given, "targets") != size:
        raise ValueError(f"inputs has {size} rows, and targets has {rows_of(given, 'targets')}")
    found = target_columns(given, len(schema.classes))
    for index, (column, target) in enumerate(zip(columns, found, strict=True)):
        if column != target:
            label = rows_list(labels)[index]
            label = label.item() if hasattr(label, "item") else label  # a NumPy or PyTorch scalar, as Python
            raise ValueError(
                f"targets does not encode the labels the way the schema does: the schema puts {label!r} at "
                f"column {column}, and targets has {target} (row {index}). Leave targets out, so they are "
                "schema.encode(labels), or write the schema in the order the targets use"
            )
    return given
