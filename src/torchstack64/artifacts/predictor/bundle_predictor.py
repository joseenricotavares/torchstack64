"""`BundlePredictor`: the base of every predictor that is loaded from a bundle, and the class a project writes
for a model the library does not run itself (scikit-learn, LightGBM, a rule).

A predictor is what serving code calls: raw inputs in, one answer per input out (`core.Predictor`). For a
PyTorch classifier, the library has its own, `TorchClassifier`, and nothing needs to be written; any other
answer from a PyTorch network is a `TorchPredictor` subclass that writes `predict`. For any other model, a
subclass of this class says four things the library cannot know:

- `pack(model)`: what of the trained model goes in the bundle, by logical name (a state dict becomes
  safetensors, a dict JSON, a text a text file);
- `unpack(bundle, device)`: how those files become the predictor again;
- `predict(inputs)`: how it answers, raw inputs in;
- `trained_predict(model, rows)`: what the trained model answers, for the save to prove the bundle against.

`save_bundle(model, folder, data=val, predictor=MyPredictor)` writes the bundle and proves it before it
exists; `MyPredictor.load(folder)` reads it back with the class's own code, after it
answered the bundle's example as it did when it was written.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Self

from torchstack64.artifacts.bundle import ArtifactBundle
from torchstack64.artifacts.proofs import examine
from torchstack64.artifacts.sources import ModelSource
from torchstack64.core import BundleError, LabelSchema, Predictor
from torchstack64.devices import current_device

logger = logging.getLogger(__name__)

SAVE_ATOL = 1e-5  # two runs on one device: the noise measured on a CPU is about 2e-7
LOAD_ATOL = 1e-4  # maybe another machine, another version, another device


class BundlePredictor[InputT, OutputT](Predictor[InputT, OutputT]):
    """A predictor that loads itself from a bundle, checking the bundle's example first.

    A subclass for a model of its own writes `pack`, `unpack`, `predict` and `trained_predict` (and
    `predict_proba`, if it can say how sure it is, with `trained_predict_proba`), and, for a classifier,
    sets `label_schema`. Then:

        save_bundle(model, "outputs/my-model", data=val, predictor=MyPredictor)
        predictor = MyPredictor.load("outputs/my-model")   # or a ModelSource, "hf://...", "runs:/..."
        predictor.predict(inputs)

    A class reads the bundles it wrote: the bundle records the class's path (`bundle.predictor`), and the
    files `unpack` asks for by name must be in it. A bundle another class wrote lacks some of them, and the
    `UnknownArtifactError` that says so lists what the bundle does have.
    """

    label_schema: LabelSchema | None = None
    bundle: ArtifactBundle

    @classmethod
    @abstractmethod
    def pack(cls, model: Any) -> Mapping[str, Any]:
        """What of a trained model goes in the bundle, by logical name: a state dict becomes safetensors,
        a `str` text, a `Path` a copy, anything JSON can hold a JSON file (`as_bundle_file`)."""

    @classmethod
    @abstractmethod
    def unpack(cls, bundle: ArtifactBundle, device: str) -> Self:
        """The predictor, built from a bundle this class saved, on `device`."""

    @abstractmethod
    def predict(self, inputs: Sequence[InputT]) -> list[OutputT]:
        """One answer per input, in the same order; everything before the model (cleaning, tokenizing,
        batching) happens here, because a service only ever passes raw inputs."""

    @classmethod
    @abstractmethod
    def trained_predict(cls, model: Any, rows: Any) -> Sequence[Any]:
        """What the trained `model` answers for `rows`, the example's inputs after the project's preparation,
        one answer per row. Only `save_bundle` calls it, with the model it was given: the bundle is proved
        against these answers, and refused if it answers differently. A PyTorch network needs none, because
        the library runs it itself."""

    @classmethod
    def trained_predict_proba(cls, model: Any, rows: Any) -> Sequence[Any] | None:
        """What the trained `model` gives as probabilities for `rows`, one row per example, when this class
        writes `predict_proba`; `None` otherwise, and then only `predict` is proved."""
        return None

    # -- load --------------------------------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        source: ArtifactBundle | ModelSource | str | os.PathLike[str],
        device: str | None = None,
        *,
        verify: bool = True,
        check_example: bool = True,
        atol: float = LOAD_ATOL,
    ) -> Self:
        """The predictor built from the bundle `source` names, on `device` (the library's default when
        `None`), after it answered the bundle's example as the bundle did when it was written.

        `source` is a folder, a `ModelSource`, a text (`"hf://<repo>@<revision>"`, `"runs:/<run id>/model"`)
        or a bundle already read. The bundle's files are checked against their checksums first, unless
        `verify=False`. This class's own code builds the predictor: the code the bundle carries is not
        imported, so nothing needs to be trusted. A different answer to the example, beyond `atol`, is a
        `ProofError` that says what changed since the save; `check_example=False` skips the check, and the
        log says so.
        """
        return cls._load_with(
            cls._from_bundle, source, device, verify=verify, check_example=check_example, atol=atol
        )

    @classmethod
    def _load_with(
        cls,
        build: Callable[[ArtifactBundle, str], Self],
        source: ArtifactBundle | ModelSource | str | os.PathLike[str],
        device: str | None,
        *,
        verify: bool,
        check_example: bool,
        atol: float,
    ) -> Self:
        """What every `load` does around the way it builds the predictor: refuse an incomplete class, read the
        bundle (and check its files), build, and check the example."""
        cls._refuse_if_incomplete("loaded")
        check_atol(atol)
        if isinstance(source, ArtifactBundle):
            bundle, read_here = source, False  # a loader read and verified it already
        else:
            bundle, read_here = ArtifactBundle.read(source, verify=verify), True
        resolved = current_device(device)
        predictor = build(bundle, resolved)
        outcome = examine(predictor, bundle, check_example=check_example, atol=atol)
        logger.log(
            logging.INFO if read_here else logging.DEBUG,
            "loaded the bundle at %s on %s with %s; %s",
            bundle.root,
            resolved,
            cls.__qualname__,
            outcome,
        )
        return predictor

    @classmethod
    def _from_bundle(cls, bundle: ArtifactBundle, device: str) -> Self:
        """The predictor of a bundle already read, on `device`, without the example's check: what `load`
        builds before checking it, and what `load_trusted_predictor` builds before checking it once."""
        cls._refuse_if_incomplete("loaded")
        cls._refuse_if_cannot_answer(bundle.label_schema)
        predictor = cls.unpack(bundle, device)
        if not isinstance(predictor, cls):
            raise BundleError(
                f"{cls.__name__}.unpack returned {type(predictor).__name__}, not a {cls.__name__}",
                root=str(bundle.root),
            )
        predictor.bundle = bundle
        if not isinstance(inspect.getattr_static(cls, "label_schema", None), property):
            predictor.label_schema = bundle.label_schema  # what these weights were trained on
        return predictor

    @classmethod
    def _refuse_if_cannot_answer(cls, schema: LabelSchema | None) -> None:
        """A class that leaves something to derive and lacks what it is derived from. Nothing here."""

    @classmethod
    def _refuse_if_incomplete(cls, action: str) -> None:
        missing = sorted(getattr(cls, "__abstractmethods__", ()))
        if missing:
            raise TypeError(f"{cls.__name__} cannot be {action}: it does not write {', '.join(missing)}")


def classes_of(model: Any) -> tuple[Any, ...] | None:
    """The order of a model's columns, when it keeps it (`classes_`, as scikit-learn does), as Python."""
    try:
        classes = getattr(model, "classes_", None)
    except Exception:  # a model whose attributes fail to compute keeps nothing here
        return None
    if classes is None or isinstance(classes, str | bytes):
        return None
    try:
        return tuple(value.item() if hasattr(value, "item") else value for value in classes)
    except TypeError:
        return None


def check_atol(atol: float) -> None:
    if isinstance(atol, bool) or not isinstance(atol, int | float) or not math.isfinite(atol) or atol < 0:
        raise ValueError(f"atol is how far apart two numbers may be, a number of 0 or more; got {atol!r}")
