"""`TorchClassifier`: the library's own predictor for a PyTorch classifier, the one `save_bundle` is given
(`predictor=TorchClassifier`) when the data has classes and the network answers them.

A subclass changes `batch_size`, or writes `predict_proba` to read the probabilities another way (an average
over shifted copies of each input, say), and `predict` still decides over them. An answer the schema does
not derive (an ordinal scale, a regression) is not a classifier's: a `TorchPredictor` subclass writes it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from torchstack64.artifacts.bundle import ArtifactBundle
from torchstack64.artifacts.predictor.output_reading import OUTPUTS, OutputReading, Outputs
from torchstack64.artifacts.predictor.torch_predictor import TorchPredictor
from torchstack64.artifacts.proofs import feed
from torchstack64.core import LabelSchema

if TYPE_CHECKING:
    from torch import nn

READING = "reading"  # how the network's outputs are read: reading.json


class TorchClassifier[InputT, OutputT](TorchPredictor[InputT, OutputT]):
    """The predictor of a bundle `save_bundle` wrote from a PyTorch classifier: the network, the preparation,
    the label schema and the reading of the outputs, all from the bundle; `predict_proba` and `predict`
    derived from them.

    `batch_size` is how many inputs `predict_proba` gives the network at once.
    """

    batch_size: ClassVar[int] = 256
    label_schema: LabelSchema

    def __init__(
        self,
        network: nn.Module,
        prepare: Callable[[list[Any]], Any],
        label_schema: LabelSchema,
        *,
        outputs: Outputs = "logits",
        device: str = "cpu",
    ) -> None:
        if outputs not in OUTPUTS:
            raise ValueError(f"outputs is one of {OUTPUTS}; got {outputs!r}")
        type(self)._refuse_if_cannot_answer(label_schema)
        super().__init__(network, prepare, label_schema, device=device)
        self.reading = OutputReading(outputs)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        size = vars(cls).get("batch_size", 1)
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise TypeError(
                f"{cls.__name__}.batch_size is a whole number of inputs, at least 1; got {size!r}"
            )

    def predict_proba(self, inputs: Sequence[InputT]) -> list[list[float]]:
        """One row of probabilities per input, one column per class in the schema's order, read from the
        network's outputs as the bundle says."""
        rows: list[list[float]] = []
        for start in range(0, len(inputs), self.batch_size):
            outputs = feed(self.network, self.prepare(list(inputs[start : start + self.batch_size])))
            rows.extend(
                self.reading.probabilities(outputs, self.label_schema, subject=type(self).__name__).tolist()
            )
        return rows

    def predict(self, inputs: Sequence[InputT]) -> list[OutputT]:
        """One class per input: the schema's decision over `predict_proba`, the most probable class or the
        threshold of a binary schema."""
        return self.label_schema.decide(self.predict_proba(inputs))  # type: ignore[return-value]

    # -- what the save and the load ask ---------------------------------------------------------------------

    @classmethod
    def _refuse_if_cannot_answer(cls, schema: LabelSchema | None) -> None:
        """A classifier answers one of the schema's classes, so it needs a schema, and one with a single rule
        from outputs to answers."""
        if schema is None:
            raise TypeError(
                f"{cls.__name__} answers one of a label schema's classes, and there is none (a network "
                "trained without labels, or LabeledData without schema=): write predict in a TorchPredictor "
                "subclass, and give it to save_bundle(..., predictor=)"
            )
        if schema.kind == "ordinal":
            raise TypeError(
                "the schema is ordinal, which has no single rule to read a network's outputs (cumulative "
                "logits, a plain softmax) nor to turn them into an answer: write predict (and predict_proba) "
                "in a TorchPredictor subclass, and give it to save_bundle(..., predictor=)"
            )

    @classmethod
    def _reading_to_prove(cls, outputs: Outputs) -> OutputReading | None:
        """How the save reads the network's outputs, for the outputs proof: `None` when a subclass writes its
        own `predict_proba`, and reads them itself."""
        if cls.predict_proba is not TorchClassifier.predict_proba:
            return None
        return OutputReading(outputs)

    @classmethod
    def _keywords_from(cls, bundle: ArtifactBundle) -> dict[str, Any]:
        """The reading of the outputs the bundle recorded, for the constructor."""
        return {"outputs": OutputReading.from_json(bundle.read_json(READING)).outputs}
