"""From a bundle to a ready predictor, for a bundle you trust: a service, a command, an HTTP layer.

    predictor = load_trusted_predictor("outputs/digits")

The manifest says the predictor that reads the bundle: the library's own `TorchClassifier`, for a
classifier's network and its preparation, or a class in the bundle's own code. This door builds it with the
bundle's code, so it runs that code: the objects are read back and the predictor imported, after every file
matched its checksum and the packages the bundle needs were found installed. Use it for a bundle from a
source you trust.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

from torchstack64.artifacts.bundle import ArtifactBundle
from torchstack64.artifacts.code import import_predictor_factory
from torchstack64.artifacts.predictor import LOAD_ATOL, BundlePredictor, TorchPredictor, check_atol
from torchstack64.artifacts.proofs import examine
from torchstack64.artifacts.sources import ModelSource
from torchstack64.core import BundleError, Predictor
from torchstack64.devices import current_device

logger = logging.getLogger(__name__)

_Builder = Callable[[ArtifactBundle, str], Predictor[Any, Any]]
"""Builds a predictor from a bundle and a device name; a predictor class's `load` is one."""


def load_trusted_predictor(
    source: ModelSource | str | os.PathLike[str],
    *,
    device: str | None = None,
    check_example: bool = True,
    atol: float = LOAD_ATOL,
) -> Predictor[Any, Any]:
    """The predictor of the bundle `source` names, on `device` (the library's default when `None`), after
    it answered the bundle's example as the bundle did when it was written. **It runs the bundle's code**
    (its objects are read back, its predictor imported): use it for a bundle from a source you trust.

    `source` is a folder, a `ModelSource`, or a text: `"hf://<repo>@<revision>"`, `"runs:/<run id>/model"`.
    The predictor is the one the manifest names (the library's own `TorchClassifier`, or a class in the
    bundle's code). The bundle's files are checked against their checksums before any of its code runs. A
    predictor loaded this way keeps the bundle it came from in `bundle`. For a bundle you do not trust, bring
    the code yourself: `TorchClassifier.load(folder, network=..., prepare=...)`.

    The example is checked once: an answer that differs beyond `atol` is a `ProofError` that says what
    changed since the save; `check_example=False` skips it, and the log says so. A bundle written without
    proofs loads with a warning.
    """
    bundle = ArtifactBundle.read(source, verify=True)
    builder = _builder_of(bundle)
    resolved = current_device(device)
    predictor = _build_predictor(builder, bundle, resolved)
    outcome = examine(predictor, bundle, check_example=check_example, atol=atol)
    logger.info(
        "loaded the bundle at %s on %s, with %s; %s",
        bundle.root,
        resolved,
        bundle.predictor,
        outcome,
    )
    return predictor


def check_example(predictor: Any, bundle: ArtifactBundle, *, atol: float = LOAD_ATOL) -> None:
    """Checks a predictor you built yourself against the bundle's example: it answers the example's inputs,
    and must answer what the bundle answered when it was written. Raises `ProofError`, saying what changed,
    when it does not. Every other door does this on its own; this one is for a predictor made some other way
    (a network run by another engine, say) from a bundle read with `ArtifactBundle.read(folder, verify=True)`.

    A bundle written without proofs has no example to check: this warns, as loading it does.
    """
    check_atol(atol)
    examine(predictor, bundle, check_example=True, atol=atol)


def _builder_of(bundle: ArtifactBundle) -> _Builder:
    """What builds the bundle's predictor: the predictor its manifest names, imported now (which runs the
    bundle's code); `BundleError` when the manifest names none."""
    if bundle.predictor is None:
        raise BundleError(
            f"the bundle at {bundle.root} names no predictor to read it: load it with the class that wrote "
            "it, MyClass.load(folder)",
            root=str(bundle.root),
        )
    return import_predictor_factory(bundle)


def _predictor_class_of(factory: _Builder) -> type[BundlePredictor[Any, Any]] | None:
    """The predictor class whose own, unchanged `load` `factory` is, or `None`."""
    owner = getattr(factory, "__self__", None)
    function = getattr(factory, "__func__", None)
    if isinstance(owner, type) and issubclass(owner, BundlePredictor) and function in _CLASS_LOADS:
        return owner
    return None


# The functions behind every class's own `load`: the base's, and the one every PyTorch predictor inherits
# (`TorchClassifier`'s too), which asks for trust when called by hand; here the loader has already decided.
_CLASS_LOADS = (vars(BundlePredictor)["load"].__func__, vars(TorchPredictor)["load"].__func__)


def _build_predictor(builder: _Builder, bundle: ArtifactBundle, device: str) -> Predictor[Any, Any]:
    """What `builder` builds from the bundle on `device`, refused when it cannot answer `predict`. A
    predictor class's own `load` builds it without checking the example, which the loader checks once."""
    owner = _predictor_class_of(builder)
    predictor = owner._from_bundle(bundle, device) if owner is not None else builder(bundle, device)
    if not callable(getattr(predictor, "predict", None)):
        raise BundleError(
            f"{bundle.predictor} returned {type(predictor).__name__}, which has no predict method",
            root=str(bundle.root),
        )
    return predictor
