"""What serving code calls: raw inputs in, one answer per input out.

A predictor hides everything its model needs (cleaning, tokenizing, batching, the device), so the
service only ever sees `predict(inputs)`. The answer's type is a parameter: a classifier answers with
labels, a scorer with probabilities, a multi-head model with records.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from torchstack64.core.labels import LabelSchema

if TYPE_CHECKING:
    from torchstack64.artifacts import ArtifactBundle


@runtime_checkable
class Predictor[InputT, OutputT](Protocol):
    """The serving interface every kind of model implements."""

    @property
    def label_schema(self) -> LabelSchema | None:
        """The classes it answers with, or `None` for a model that does not classify."""
        ...

    def predict(self, inputs: Sequence[InputT]) -> list[OutputT]:
        """One answer per input, in the same order."""
        ...

    @classmethod
    def load(cls, bundle: ArtifactBundle, device: str = "cpu") -> Predictor[InputT, OutputT]:
        """Builds a ready predictor from a bundle."""
        ...


@runtime_checkable
class ProbabilisticPredictor[InputT, OutputT](Predictor[InputT, OutputT], Protocol):
    """A predictor that can also say how sure it is: one probability per class, in schema order."""

    def predict_proba(self, inputs: Sequence[InputT]) -> list[list[float]]: ...
