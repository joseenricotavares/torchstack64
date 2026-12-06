from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass(slots=True)
class Predictions:
    outputs: dict[str, torch.Tensor]
    targets: torch.Tensor | None = None
    ids: list[Any] | None = None

    SINGLE = "preds"

    def __len__(self) -> int:
        for tensor in self.outputs.values():
            return int(tensor.shape[0])
        if self.targets is not None:
            return int(self.targets.shape[0])
        return len(self.ids or [])

    @property
    def names(self) -> list[str]:
        return list(self.outputs)

    def select(self, output: str | None = None) -> torch.Tensor:
        """One output: the only one when `output` is None, or the one named."""
        if output is None:
            if len(self.outputs) == 1:
                return next(iter(self.outputs.values()))
            raise ValueError(
                f"these predictions have several outputs {self.names}: name one (Monitor(output=...))"
            )
        try:
            return self.outputs[output]
        except KeyError:
            raise ValueError(f"no output named {output!r}; outputs: {self.names}") from None

    def columns(self) -> dict[str, list[Any]]:
        """A table, one column per field: `id`, `target`, and each output (a 2-D output becomes one
        column per class, `score_0`, `score_1`...). Ready for a CSV, a DataFrame or `mlflow.log_table`."""
        table: dict[str, list[Any]] = {}
        if self.ids is not None:
            table["id"] = list(self.ids)
        if self.targets is not None:
            table.update(self._columns_of("target", self.targets))
        for name, tensor in self.outputs.items():
            table.update(self._columns_of(name, tensor))
        return table

    @staticmethod
    def _columns_of(name: str, tensor: torch.Tensor) -> dict[str, list[Any]]:
        """The column or columns of one tensor: one for a 1-D tensor, one per class (`name_0`, `name_1`...)
        for a 2-D one, and a column of lists for more dimensions."""
        if tensor.dim() <= 1:
            return {name: tensor.reshape(-1).tolist()}
        if tensor.dim() == 2:
            return {f"{name}_{index}": tensor[:, index].tolist() for index in range(tensor.shape[1])}
        return {name: [row.tolist() for row in tensor]}

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        table = self.columns()
        names = list(table)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(names)
            writer.writerows(zip(*(table[n] for n in names), strict=True))
        return path


@dataclass(slots=True, frozen=True)
class Evaluation:
    loss: float | None
    predictions: Predictions
    score: float | None
    logs: dict[str, float] = field(default_factory=dict)
