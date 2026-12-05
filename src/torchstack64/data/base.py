"""Raw inputs and the preparation that turns them into network inputs.

`PreparedData` keeps inputs and preparation together, preparing the rows once and serving them in batches.
It also supplies the preparation and example data saved in a bundle. Use `LabeledData` from
`torchstack64.data.labeled` when the task needs labels and targets.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, Self

import torch
from torch.utils.data import DataLoader, Dataset

from torchstack64.artifacts.proofs import (
    EXAMPLE_SIZE,
    PREPARED_ATOL,
    PREPARED_RTOL,
    Example,
    describe_difference,
    largest_difference,
    rows_of,
    take,
)
from torchstack64.core import LabelSchema

logger = logging.getLogger(__name__)


class PreparedData:
    """Raw inputs paired with the tensors or dictionaries sent to the network.

    `inputs` holds one raw value per row. `prepare` converts all rows at once and may be a function or a
    callable that retains learned state, such as a vocabulary. The result is cached in `prepared`.

    Pass a previously prepared result with `prepared=` to check that it matches `prepare(inputs)`.
    Slicing with `data[rows]` does not prepare the rows again.

        data = PreparedData(images, prepare=to_network)
        train, val = data[train_rows], data[val_rows]

    `save_bundle` uses `prepare`, `schema`, and `example()` from the data. Without labels, `schema` is
    `None`; use `predictor=` to define the bundle's answer, such as an embedding or reconstruction error.
    """

    __slots__ = ("_inputs", "_prepare", "_prepared")

    def __init__(self, inputs: Any, *, prepare: Callable[[list[Any]], Any], prepared: Any = None) -> None:
        if not callable(prepare):
            raise TypeError(
                f"prepare is what turns a list of raw inputs into what the network receives, a function or "
                f"an object that can be called; got {type(prepare).__name__}"
            )
        size = rows_of(inputs, "inputs")
        if size < 1:
            raise ValueError(f"a {type(self).__name__} needs at least one row")
        _warn_if_it_cannot_travel(prepare)
        made = as_tensors(prepare(rows_list(inputs)), "what prepare gave")
        if rows_of(made, "what prepare gave") != size:
            raise ValueError(
                f"prepare gave {rows_of(made, 'what prepare gave')} rows for {size} inputs: it must give one "
                "row per input, in the same order"
            )
        if prepared is not None:
            given = as_tensors(prepared, "prepared")
            difference = largest_difference(given, made, atol=PREPARED_ATOL, rtol=PREPARED_RTOL)
            if difference is not None:
                raise ValueError(
                    "prepared is not what prepare gives for these inputs: "
                    f"{describe_difference(difference, 'prepared has', 'prepare gives', place='row')}. "
                    "Pass the function that made prepared, or leave prepared out and train on data.loader()"
                )
            made = given
        self._inputs = inputs
        self._prepare = prepare
        self._prepared = made

    # -- what it holds -------------------------------------------------------------------------------------

    @property
    def inputs(self) -> Any:
        """The raw inputs, one per row, as they were given."""
        return self._inputs

    @property
    def prepare(self) -> Callable[[list[Any]], Any]:
        """The preparation: a list of raw inputs in, what the network receives out."""
        return self._prepare

    @property
    def prepared(self) -> Any:
        """What the network receives for every row: a tensor, or a dict of tensors."""
        return self._prepared

    @property
    def schema(self) -> LabelSchema | None:
        """The classes, in the order of the network's columns: none, for data without labels. What
        `save_bundle` writes in the bundle; a `LabeledData` has its own."""
        return None

    def __len__(self) -> int:
        return rows_of(self._prepared, "prepared")

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self)} rows; prepared {described(self._prepared)})"

    # -- a subset, and the batches ---------------------------------------------------------------------------

    def __getitem__(self, rows: Any) -> Self:
        """The rows `rows` (a slice, a list or an array of positions, or a mask of booleans), as data of
        the same kind, with the same preparation; nothing is prepared again."""
        return self._taken(_positions(rows, len(self)))

    def _taken(self, picked: list[int]) -> Self:
        """The rows `picked`, already prepared and checked: nothing is prepared or checked again. A
        subclass takes its own values of each row too."""
        made = object.__new__(type(self))
        made._inputs, made._prepare = take(self._inputs, picked), self._prepare
        made._prepared = take(self._prepared, picked)
        return made

    def loader(self, batch_size: int, *, shuffle: bool = False, **dataloader_args: Any) -> DataLoader[Any]:
        """A `DataLoader` of batches of the prepared rows, stacked (a dict stays a dict): `(prepared,)`
        here, and `(prepared, targets)` in a `LabeledData`. `dataloader_args` go to the `DataLoader`
        as they are (`generator=`, `num_workers=`, `drop_last=`)."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size is how many rows a batch has, at least 1; got {batch_size!r}")
        rows = _Rows(self._batch_parts())
        return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, **dataloader_args)

    def _batch_parts(self) -> tuple[Any, ...]:
        """What each batch carries, in order: the prepared rows."""
        return (self._prepared,)

    # -- the rows a bundle is proved on ----------------------------------------------------------------------

    def example(self, size: int = EXAMPLE_SIZE, *, seed: int = 0) -> Example:
        """`size` rows drawn with `seed`, in the forms the proofs of a bundle compare: the raw inputs (as
        JSON, what a request carries) and what the preparation gives for exactly those inputs; in a
        `LabeledData`, their labels and targets too. All the rows when there are fewer than `size`.

        The prepared rows are made again from the drawn inputs, as a service will make them: a preparation
        whose width depends on the call (a tokenizer that pads to the longest text) gives the width of
        these rows, not the one of the whole data."""
        if len(self) < 2:
            raise ValueError(
                f"a bundle is proved on at least 2 rows, so the batch proof can compare one input alone with "
                f"the same input among others; this data has {len(self)}"
            )
        drawn = self._drawn(size, seed)
        return Example(
            inputs=drawn.inputs,
            prepared=as_tensors(self._prepare(list(drawn.inputs)), "what prepare gave"),
            labels=drawn.labels,
            targets=drawn.targets,
        )

    def _drawn(self, size: int, seed: int) -> Example:
        """The example's rows as drawn, before they are prepared again: the inputs."""
        return Example.sample(inputs=self._inputs, size=size, seed=seed)


class _Rows(Dataset[Any]):
    """Values with one row per position, the prepared rows first: one tuple of rows per position, what
    `loader` iterates."""

    def __init__(self, parts: tuple[Any, ...]) -> None:
        self.parts = parts
        self.size = rows_of(parts[0], "prepared")

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[Any, ...]:
        return tuple(_row(part, index) for part in self.parts)


def _row(value: Any, index: int) -> Any:
    if isinstance(value, Mapping):
        return {key: item[index] for key, item in value.items()}
    return value[index]


def rows_list(inputs: Any) -> list[Any]:
    """The inputs as a list of rows: what a preparation receives, here as in a service."""
    if isinstance(inputs, list):
        return inputs
    return list(inputs)


def as_tensors(value: Any, name: str) -> Any:
    """What a preparation gave, as PyTorch tensors when it can be one: a tensor as it is, a NumPy array or a
    list of numbers turned into one, a dict (a tokenizer's output) turned into a dict of them. A list that is
    no tensor (texts, for a model of its own class that takes them) stays a list, one row per input."""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, Mapping):
        return {str(key): as_tensors(item, f"{name}[{key!r}]") for key, item in value.items()}
    try:
        return torch.as_tensor(value)
    except (TypeError, ValueError, RuntimeError) as error:
        if isinstance(value, list | tuple):
            return list(value)
        raise TypeError(
            f"{name} must be a tensor, an array, a list, or a dict of them, one row per input; got "
            f"{type(value).__name__} ({error})"
        ) from None


def described(value: Any) -> str:
    """The prepared rows in a few words, for a `repr`: the kind, the shape and the type."""
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key!r}: {described(item)}" for key, item in value.items()) + "}"
    if isinstance(value, torch.Tensor):
        shape = ", ".join(str(size) for size in value.shape)
        return f"Tensor ({shape}) {str(value.dtype).removeprefix('torch.')}"
    return type(value).__name__


def _positions(rows: Any, size: int) -> list[int]:
    """Positions from a slice, an integer sequence or array, or a boolean mask of every row."""
    if isinstance(rows, slice):
        return list(range(size))[rows]
    if isinstance(rows, bool) or isinstance(rows, int):
        raise TypeError(
            "data[rows] takes several rows (a slice, a list of positions, a mask); got one number"
        )
    values = rows.tolist() if hasattr(rows, "tolist") else list(rows)
    if values and all(isinstance(value, bool) for value in values):
        if len(values) != size:
            raise ValueError(f"a mask has one boolean per row: {len(values)} for {size} rows")
        return [index for index, keep in enumerate(values) if keep]
    picked = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or not -size <= value < size:
            raise IndexError(f"row {value!r} is not a position among the {size} rows")
        picked.append(value % size)
    return picked


def _warn_if_it_cannot_travel(prepare: Any) -> None:
    """A preparation a bundle cannot carry (a lambda, a function made inside another) trains fine, and is
    refused only when the bundle is saved, after the training: said now, while it is cheap to change."""
    target = prepare
    while hasattr(target, "func") and callable(getattr(target, "func", None)):
        target = target.func  # functools.partial, possibly nested
    name = getattr(target, "__qualname__", "")
    if name.endswith("<lambda>") or "<locals>" in name:
        kind = "a lambda" if name.endswith("<lambda>") else f"defined inside a function ({name})"
        logger.warning(
            "the preparation is %s: training works, and save_bundle will refuse it, since a service could "
            "not import it by name; write it with def, at the top of a cell or a module",
            kind,
        )
