"""From a trained model to a bundle that is proved before it exists: `save_bundle`.

    save_bundle(model, "outputs/digits", data=val, predictor=TorchClassifier)

`model` is what training produced, `data` the validation data training used: a `LabeledData` (the raw
inputs, the labels, the preparation and the classes), or a `PreparedData` (the raw inputs and the
preparation) for a network trained without labels; and `predictor` the class that serves the model once
loaded, which is always said: `TorchClassifier` for a classifier, a class based on `TorchPredictor` for
any other PyTorch network, or a class based on `BundlePredictor` for a model the of the project's own
for any other answer.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import logging
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

from torchstack64.artifacts.bundle import ArtifactBundle, BundleFile, as_bundle_file, write_bundle
from torchstack64.artifacts.code import (
    LIBRARY,
    code_for_class,
    code_for_objects,
    distributions,
    requirements,
    tensors_set_aside,
)
from torchstack64.artifacts.manifest import ProofRecord
from torchstack64.artifacts.predictor import (
    NETWORK,
    OUTPUTS,
    PREPARE,
    READING,
    SAVE_ATOL,
    WEIGHTS,
    BundlePredictor,
    OutputReading,
    Outputs,
    TorchClassifier,
    TorchPredictor,
    check_atol,
    classes_of,
)
from torchstack64.artifacts.proofs import (
    Example,
    Proved,
    Subject,
    device_of,
    network_of,
    prove_on_example,
    shown_names,
)
from torchstack64.core import LabelSchema, ProofError
from torchstack64.devices import current_device

logger = logging.getLogger(__name__)

LIBRARY_PREDICTOR = "torchstack64.artifacts:TorchClassifier.load"


def save_bundle(
    model: Any,
    folder: str | os.PathLike[str],
    *,
    data: Any,
    predictor: type[BundlePredictor[Any, Any]] | None = None,
    outputs: Outputs | None = None,
    batch_dependent: bool = False,
    metrics: Mapping[str, float] | None = None,
    metadata: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    atol: float = SAVE_ATOL,
) -> ArtifactBundle:
    """Writes the bundle of `model` at `folder`, proved on a sample of `data`, and returns it.

    - `data`: the validation data, as training used it: a `LabeledData`, or a `PreparedData` for a network
      trained without labels. Its preparation and its schema (none, without labels) go in the bundle, and
      its rows are what the bundle is proved on.
    - `predictor`: the class that serves the model once the bundle is loaded, always given. The library's
      own `TorchClassifier` serves a PyTorch classifier, whose data has classes. A class of the project's own
      serves any other answer: for a PyTorch network, a `TorchPredictor` subclass that writes `predict`; it
      travels in the bundle. For any other model, a `BundlePredictor` subclass with `pack`, `unpack`,
      `predict` and `trained_predict` (what the trained model answers, which the bundle is proved against).
    - `outputs`: how a classifier's network outputs are read, `"logits"` (a network trained with
      `CrossEntropyLoss` or `BCEWithLogitsLoss`, and what is read when this is left out) or
      `"probabilities"` (one that ends in a softmax or a sigmoid). The proofs check it on the example in
      both directions, and the log says which reading the bundle got and whether it was the default.
    - `batch_dependent=True`: the model's answer to an input depends, on purpose, on the rest of its call;
      the batch proof is skipped, and the bundle says so at every load.
    - `atol`: how far apart two numbers may be in the proofs' comparisons.

    A folder with files in it is refused unless `overwrite=True`; a proof that fails leaves no bundle, and
    the folder as it was, even then. The model is given back in the mode it was in (training or evaluation).
    """
    data = _prepared_data(data)
    check_atol(atol)
    if outputs is not None and outputs not in OUTPUTS:
        raise ValueError(f"outputs is one of {OUTPUTS}; got {outputs!r}")
    if not isinstance(batch_dependent, bool):
        raise TypeError(f"batch_dependent is True or False; got {batch_dependent!r}")
    if predictor is None:
        raise TypeError(
            "save_bundle needs predictor=, the class that serves the model: TorchClassifier for a PyTorch "
            "classifier; a TorchPredictor subclass of yours that writes predict, for any other PyTorch "
            "network; a BundlePredictor subclass of yours, with pack, unpack, predict and trained_predict, "
            "for a model the library does not run (scikit-learn, LightGBM, a rule)"
        )
    if not (isinstance(predictor, type) and issubclass(predictor, BundlePredictor)):
        raise TypeError(
            "predictor is TorchClassifier, or a predictor class of your own: a subclass of TorchPredictor "
            f"(for a network) or of BundlePredictor (for any other model); got {predictor!r}"
        )
    if issubclass(predictor, TorchPredictor):
        if outputs is not None and not issubclass(predictor, TorchClassifier):
            raise ValueError(
                f"outputs= says how the library reads a classifier's outputs, and {predictor.__name__} reads "
                "its network's outputs itself"
            )
        return _save_network(
            model,
            Path(folder),
            data=data,
            cls=predictor,
            outputs=outputs or "logits",
            outputs_declared=outputs is not None,
            batch_dependent=batch_dependent,
            metrics=metrics,
            metadata=metadata,
            overwrite=overwrite,
            atol=atol,
        )
    if outputs not in (None, "logits"):
        raise ValueError(
            f"outputs= says how the library reads a network's outputs, and {predictor.__name__} reads its "
            "model's answers itself"
        )
    return _save_with_class(
        model,
        Path(folder),
        data=data,
        cls=predictor,
        batch_dependent=batch_dependent,
        metrics=metrics,
        metadata=metadata,
        overwrite=overwrite,
        atol=atol,
    )


# -- a PyTorch network ---------------------------------------------------------------------------------------


def _save_network(
    model: Any,
    folder: Path,
    *,
    data: Any,
    cls: type[TorchPredictor[Any, Any]],
    outputs: Outputs,
    outputs_declared: bool,
    batch_dependent: bool,
    metrics: Mapping[str, float] | None,
    metadata: Mapping[str, Any] | None,
    overwrite: bool,
    atol: float,
) -> ArtifactBundle:
    network = network_of(model)
    if not _is_module(network):
        raise TypeError(
            f"{cls.__name__} serves a trained PyTorch network, an nn.Module; got {type(model).__name__}. A "
            "model of another kind is saved with predictor= a BundlePredictor class of your own"
        )
    schema = data.schema
    cls._refuse_if_incomplete("saved")
    cls._refuse_if_cannot_answer(schema)
    reading = cls._reading_to_prove(outputs) if issubclass(cls, TorchClassifier) else None
    skipped = {}
    if reading is None:
        skipped["outputs"] = (
            "the predictor reads its network's outputs itself"
            if schema is not None
            else "no label schema: the predictor answers no classes"
        )
    example = data.example()
    device = device_of(network)
    installed = distributions()
    with tensors_set_aside(network) as tensors:
        objects = code_for_objects(
            {"the network": network, "the preparation": data.prepare},
            installed=installed,
            classes=[] if cls is TorchClassifier else [cls],
        )
        structure = objects.pickled(network)
        preparation = objects.pickled(data.prepare)
    files = {
        NETWORK: BundleFile("network.pt", functools.partial(_write_bytes, data=structure)),
        WEIGHTS: BundleFile.tensors("weights.safetensors", tensors.tensors, metadata=tensors.metadata()),
        PREPARE: BundleFile("prepare.pt", functools.partial(_write_bytes, data=preparation)),
    }
    if issubclass(cls, TorchClassifier):  # only a classifier's outputs are read by the library
        files[READING] = BundleFile.json("reading.json", OutputReading(outputs).to_json())
    reader = LIBRARY_PREDICTOR if cls is TorchClassifier else f"{objects.where(cls)}:{cls.__qualname__}.load"
    needs = {**objects.requires, **requirements({LIBRARY, "safetensors", "torch"}, installed)}
    subject = Subject(cls.__name__, schema, batch_dependent=batch_dependent, network=network, reading=reading)
    found: list[Proved] = []

    def prove(staged: ArtifactBundle) -> tuple[ProofRecord, Mapping[str, Any]]:
        with _imported_from(staged.root):
            proved = prove_on_example(
                staged,
                load=functools.partial(cls._from_bundle, device=device),
                subject=subject,
                example=example,
                atol=atol,
                device=device,
                skipped=skipped,
            )
        found.append(proved)
        return proved.record, proved.files

    bundle = write_bundle(
        folder,
        files=files,
        label_schema=schema,
        code=objects.code,
        predictor=reader,
        requires=needs,
        metrics=metrics,
        metadata=metadata,
        overwrite=overwrite,
        installed=installed,
        prove=prove,
    )
    _log_saved(bundle, found[0], len(example), reading, declared=outputs_declared)
    return bundle


def _write_bytes(path: Path, *, data: bytes) -> None:
    path.write_bytes(data)


@contextlib.contextmanager
def _imported_from(root: Path) -> Iterator[None]:
    """For the time of the block, the bundle's code may be imported from `root`, the staging folder, without
    Python writing its bytecode there; after it, what was imported from there leaves `sys.modules` and `root`
    leaves the import path, so the bundle, once moved into place, is imported from its own folder the next
    time it is loaded."""
    inside = root.resolve()
    path = list(sys.path)
    bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = bytecode
        for name, module in list(sys.modules.items()):
            where = getattr(module, "__file__", None)
            if where and Path(where).resolve().is_relative_to(inside):
                del sys.modules[name]
        sys.path[:] = [entry for entry in sys.path if entry in path]
        importlib.invalidate_caches()


def _is_module(value: Any) -> bool:
    return any(
        kind.__name__ == "Module" and kind.__module__ == "torch.nn.modules.module"
        for kind in type(value).__mro__
    )


# -- a model of its own class -------------------------------------------------------------------------------


def _save_with_class(
    model: Any,
    folder: Path,
    *,
    data: Any,
    cls: type[BundlePredictor[Any, Any]],
    batch_dependent: bool,
    metrics: Mapping[str, float] | None,
    metadata: Mapping[str, Any] | None,
    overwrite: bool,
    atol: float,
) -> ArtifactBundle:
    cls._refuse_if_incomplete("saved")
    schema, by_classes = _schema_for(cls, model, data.schema)
    cls._refuse_if_cannot_answer(schema)
    example = data.example()
    answers = _trained_answers(cls, model, example)
    passed = ["labels"] if by_classes else []
    skipped = {"outputs": "a model of its own class: it reads its model's answers itself"}
    subject = Subject(cls.__name__, schema, trained=answers, batch_dependent=batch_dependent)
    installed = distributions()
    code, reader = code_for_class(cls, installed=installed)
    values = cls.pack(model)
    if not isinstance(values, Mapping):
        raise TypeError(
            f"{cls.__name__}.pack must return a mapping of logical names to values; got "
            f"{type(values).__name__}"
        )
    files = {str(name): as_bundle_file(str(name), value) for name, value in values.items()}
    device = current_device(None)
    found: list[Proved] = []

    def prove(staged: ArtifactBundle) -> tuple[ProofRecord, Mapping[str, Any]]:
        proved = prove_on_example(
            staged,
            load=functools.partial(cls._from_bundle, device=device),
            subject=subject,
            example=example,
            atol=atol,
            device=device,
            passed=passed,
            skipped=skipped,
        )
        found.append(proved)
        return proved.record, proved.files

    bundle = write_bundle(
        folder,
        files=files,
        label_schema=schema,
        code=code,
        predictor=reader,
        metrics=metrics,
        metadata=metadata,
        overwrite=overwrite,
        installed=installed,
        prove=prove,
    )
    _log_saved(bundle, found[0], len(example))
    return bundle


def _schema_for(
    cls: type[BundlePredictor[Any, Any]], model: Any, given: LabelSchema | None
) -> tuple[LabelSchema | None, bool]:
    """This fit's schema: the data's, or the class's; or, for a model that keeps the order of its columns in
    `classes_` (scikit-learn, LightGBM), derived from it, and checked against it. Says whether `classes_`
    proved the order."""
    schema = given if given is not None else cls.label_schema
    if schema is not None and not isinstance(schema, LabelSchema):
        raise TypeError(f"{cls.__name__}'s label_schema must be a LabelSchema or None; got {schema!r}")
    classes = classes_of(model)
    if classes is not None and schema is None:
        kind: Literal["binary", "categorical"] = "binary" if len(classes) == 2 else "categorical"
        schema = LabelSchema(kind, classes, threshold=0.5 if kind == "binary" else None)
    elif classes is not None and schema is not None and tuple(schema.classes) != classes:
        raise ProofError(
            f"the schema's classes {schema.classes} are not in the order of the model's classes_ "
            f"{classes}, which is the order of its columns: write the schema in that order, "
            f"LabelSchema(..., {classes})",
            proof="labels",
        )
    return schema, classes is not None


def _trained_answers(
    cls: type[BundlePredictor[Any, Any]], model: Any, example: Example
) -> dict[str, list[Any]]:
    """What the trained model answers for the example's prepared rows, as the class says it: `predict`, and
    the probabilities when the class says those too."""
    answers = {"predict": _as_list(cls.trained_predict(model, example.prepared), cls, "trained_predict")}
    probabilities = cls.trained_predict_proba(model, example.prepared)
    if probabilities is not None:
        answers["predict_proba"] = _as_list(probabilities, cls, "trained_predict_proba")
    return answers


def _as_list(found: Any, cls: type[BundlePredictor[Any, Any]], method: str) -> list[Any]:
    try:
        return found.tolist() if hasattr(found, "tolist") else list(found)
    except TypeError:
        raise TypeError(
            f"{cls.__name__}.{method} gives one answer per row, as a list or an array; got "
            f"{type(found).__name__}"
        ) from None


# -- shared --------------------------------------------------------------------------------------------------


def _prepared_data(data: Any) -> Any:
    """`data` when it is a `PreparedData` (a `LabeledData` is one), told without importing PyTorch: neither
    can exist without it."""
    module = sys.modules.get("torchstack64.data.base")
    kind = getattr(module, "PreparedData", None) if module is not None else None
    if kind is None or not isinstance(data, kind):
        raise TypeError(
            "data is the validation data training used: a LabeledData(inputs, labels, prepare=..., "
            "schema=...), or a PreparedData(inputs, prepare=...) for a network trained without labels; got "
            f"{type(data).__name__}"
        )
    return data


def _log_saved(
    bundle: ArtifactBundle,
    proved: Proved,
    size: int,
    reading: OutputReading | None = None,
    *,
    declared: bool = False,
) -> None:
    """The save's one line: what was proved, the accuracy on the example and, when the library reads the
    network's outputs, how it read them and whether `outputs=` said so or it was the default."""
    accuracy = proved.accuracy
    logger.info(
        "bundle at %s proved on %d examples: %s%s%s",
        bundle.root,
        size,
        shown_names(proved.record.passed),
        f" (served accuracy on the example {accuracy:.3f})" if accuracy is not None else "",
        f"; outputs read as {reading.outputs} ({'declared' if declared else 'the default'})"
        if reading is not None
        else "",
    )


def writer_of(writer: Any) -> tuple[Callable[..., Any], dict[str, Any]]:
    """The function a writer calls, with the keywords `functools.partial` gave it, the outer ones winning."""
    keywords: dict[str, Any] = {}
    target = writer
    while isinstance(target, functools.partial):
        keywords = {**target.keywords, **keywords}
        target = target.func
    return target, keywords


def missing_evidence(writer: Any) -> str | None:
    """Why `writer` could not prove the bundles it writes, or `None`.

    `writer` is what an `MLflowLogger` is given to write the bundle at the end of the fit. `save_bundle`
    needs the validation data then, so one given without it is refused before the first epoch, not after
    the last. Any other function (a project's own writer) is not checked.
    """
    target, keywords = writer_of(writer)
    if target is not save_bundle:
        return None
    if "data" not in keywords:
        return (
            "bundle=save_bundle cannot prove the bundles it writes: pass "
            "bundle=functools.partial(save_bundle, data=val, predictor=TorchClassifier)"
        )
    try:
        _prepared_data(keywords["data"])
    except TypeError as error:
        return f"bundle=save_bundle cannot prove the bundles it writes: {error}"
    if keywords.get("predictor") is None:
        return (
            "bundle=save_bundle cannot prove the bundles it writes without predictor=, the class that serves "
            "the model: pass bundle=functools.partial(save_bundle, data=val, predictor=TorchClassifier)"
        )
    return None
