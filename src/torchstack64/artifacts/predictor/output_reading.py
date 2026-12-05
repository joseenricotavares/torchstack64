"""How a classifier's network outputs become probabilities, in `TorchClassifier.predict_proba`.

A network trained with `CrossEntropyLoss` or `BCEWithLogitsLoss` answers logits: raw numbers, one per
column. A network that ends in a softmax or a sigmoid answers probabilities. `save_bundle(outputs=...)` says
which, and `"logits"`, what almost every classifier is trained to answer, is the default; the bundle keeps
it in `reading.json`, and the save's log says which one it applied and whether it was the default. The
columns say the rest:

| `outputs` | The network answers | The reading |
|---|---|---|
| `"logits"` | one column per class | a softmax over the columns |
| `"logits"` | one column, for a binary schema | a sigmoid over the column: `[1 - p, p]` |
| `"probabilities"` | one column per class | the columns as they are |
| `"probabilities"` | one column, for a binary schema | the column as it is: `[1 - p, p]` |
| any | another number of columns | refused |

The save proves the reading on the example, in both directions: outputs read as logits that already look
like probabilities are refused, and so are outputs read as probabilities that are not (the `outputs` proof
names the one to pass instead). A network that ends in a `log_softmax` is read as logits: the softmax of its
outputs gives its probabilities back.

Who calls it: `TorchClassifier` applies the reading in `predict_proba`, and tells the save which one to
prove; the outputs proof checks it on the example; a loaded classifier reads it back from `reading.json`.
Nothing outside the library needs it: the one thing a user says is `save_bundle(outputs=...)`, and only for a
network that already ends in a softmax or a sigmoid.

An ordinal schema never reaches it (`TorchClassifier` refuses one, since there are too many conventions to
pick one silently), nor do multi-label networks and regressions: a `TorchPredictor` subclass of their own
writes `predict` (and `predict_proba`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, get_args

from torchstack64.core import LabelSchema, ProofError

Outputs = Literal["logits", "probabilities"]
OUTPUTS: tuple[str, ...] = get_args(Outputs)


@dataclass(frozen=True, slots=True)
class OutputReading:
    """How the outputs of a classifier's network are read: as `logits` or as `probabilities`. The bundle
    keeps it, so a service reads them as they were read when the bundle was written."""

    outputs: Outputs

    def to_json(self) -> dict[str, Any]:
        return {"outputs": self.outputs}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> OutputReading:
        outputs = data.get("outputs")
        if outputs not in OUTPUTS:
            raise ValueError(f"an output reading is one of {OUTPUTS}; got {outputs!r}")
        return cls(outputs)  # type: ignore[arg-type]

    def probabilities(self, outputs: Any, schema: LabelSchema, *, subject: str) -> Any:
        """The network's `outputs` as one row of probabilities per input, one column per class, as a
        tensor; or `ProofError` naming the shape received and the one expected."""
        import torch

        if not isinstance(outputs, torch.Tensor):
            raise ProofError(
                f"the network of {subject} answers a {type(outputs).__name__}, and the derived reading needs "
                "one tensor with a row per input and a column per class: write predict_proba (and predict) "
                "to read it",
                proof="outputs",
            )
        values = outputs.detach()
        if not values.is_floating_point() or values.dtype in (torch.float16, torch.bfloat16):
            values = values.float()  # a softmax in half precision loses what the comparisons look at
        if values.dim() == 1:
            values = values.unsqueeze(1)  # one logit per input, as a binary network often answers
        classes = len(schema.classes)
        if values.dim() != 2:
            raise ProofError(
                f"the network of {subject} answers a tensor of shape {tuple(outputs.shape)}, and the derived "
                f"reading needs one row per input and one column per class ({classes}): write predict_proba",
                proof="outputs",
            )
        columns = values.shape[1]
        if columns == classes:
            return values.softmax(dim=1) if self.outputs == "logits" else values
        if columns == 1 and schema.kind == "binary":
            positive = values[:, 0].sigmoid() if self.outputs == "logits" else values[:, 0]
            return torch.stack([1 - positive, positive], dim=1)
        raise ProofError(
            f"the network of {subject} answers {columns} column{'s' if columns != 1 else ''} per input, and "
            f"the schema has {classes} classes {schema.classes}"
            + (": a binary schema takes one column, or one per class" if schema.kind == "binary" else ""),
            proof="outputs",
        )
