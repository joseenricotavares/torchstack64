"""The proofs a bundle passes before it exists, in their order, and the check every load makes.

`save_bundle` writes the bundle in a staging folder, loads it back from there as a service will, and proves
the loaded predictor against the trained model on the example (a few validation rows, `example.py`):

| # | Proof | What it catches |
|---|---|---|
| 1 | `determinism` | something random left on when serving (`F.dropout` without `training=`) |
| 2 | `preparation` | a preparation whose state did not travel: read back, it prepares differently |
| 3 | `round_trip` | a network that answers from something that did not travel with it |
| 4 | `outputs` | a softmax or a sigmoid read twice, logits read as probabilities, columns that do not fit |
| 5 | `answers` | what `pack` or `unpack` lost, for a model the library does not run (`trained_predict`) |
| 6 | `batch` | an answer that depends on the rest of its call (a mask, padding, a BatchNorm) |
| 7 | `contract` | one answer per input, labels in the schema, probabilities that sum to 1 |
| 8 | `labels` | a schema whose classes are not in the order training encoded them |
| 9 | `units` | a regression that answers in the units the loss saw, not the labels' |

They run in that order and stop at the first refusal, which is a `ProofError` naming the proof, the first
example that differs and by how much. Nothing is published before the last one passes.

Every load then answers the example again, and compares with what the bundle answered when it was written.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

from torchstack64.artifacts.bundle import ArtifactBundle, BundleFile
from torchstack64.artifacts.manifest import ProofRecord
from torchstack64.artifacts.proofs.answers import Difference, answers_of, compare_answers, rounded
from torchstack64.artifacts.proofs.example import (
    EXAMPLE_FILE,
    Example,
    as_json,
    example_file,
    read_example_file,
)
from torchstack64.artifacts.proofs.modules import (
    evaluated,
    exact_arithmetic,
    feed,
    floating_dtype_of,
    largest_difference,
    probability_defect,
    sum_tolerance,
)
from torchstack64.core import BundleIntegrityError, LabelSchema, ProofError

logger = logging.getLogger(__name__)

PROOF_ORDER = (
    "determinism",
    "preparation",
    "round_trip",
    "outputs",
    "answers",
    "batch",
    "contract",
    "labels",
    "units",
)
"""Every proof's name, as the manifest records it, in the order they run."""

PREPARED_ATOL, PREPARED_RTOL = 1e-6, 1e-5  # a preparation is the same arithmetic on the same data
PROBABILITY_SUM_ATOL = 1e-4


@dataclass(frozen=True, slots=True)
class Subject:
    """What the proofs need to know about the model whose bundle they prove, given by `save_bundle`.

    `name` is the predictor's class, for the messages; `network` the trained PyTorch network, for a bundle
    the library runs itself; `reading` how its outputs are read, when the library reads them (a classifier's
    derived `predict_proba`); `trained` what the trained model answers (`predict`, and `predict_proba` when
    the class says those), for one the library does not run.
    """

    name: str
    schema: LabelSchema | None
    trained: Mapping[str, Sequence[Any]] | None = None
    batch_dependent: bool = False
    network: Any = None
    reading: Any = None


@dataclass(slots=True)
class Proved:
    """What the proofs on the example found: the record for the manifest, the files they add to the bundle
    (the example and its answers), and the accuracy the bundle reached on the example."""

    record: ProofRecord
    files: dict[str, BundleFile] = field(default_factory=dict)
    accuracy: float | None = None


def shown_names(names: Sequence[str], *, last: str = ", ") -> str:
    """`determinism, outputs, round trip`: proof names as a sentence shows them; `last=" and "` joins the last
    two with a word."""
    shown = [name.replace("_", " ") for name in names]
    return ", ".join(shown[:-1]) + last + shown[-1] if len(shown) > 1 else "".join(shown)


def ordered(names: Sequence[str]) -> tuple[str, ...]:
    return tuple(name for name in PROOF_ORDER if name in set(names))


def prove_on_example(
    staged: ArtifactBundle,
    *,
    load: Callable[[ArtifactBundle], Any],
    subject: Subject,
    example: Example,
    atol: float,
    device: str,
    passed: Sequence[str] = (),
    skipped: Mapping[str, str] | None = None,
) -> Proved:
    """Loads the staged bundle with `load` and proves it on `example`, in order; `passed` and `skipped`
    are what the proofs before writing found. Raises `ProofError` at the first refusal."""
    done, left = list(passed), dict(skipped or {})
    context = exact_arithmetic(device) if subject.network is not None else contextlib.nullcontext()
    with context:
        predictor = load(staged)
        answers = _determinism(predictor, example, subject, atol)
        done.append("determinism")
        if subject.network is not None:
            prepared = _preparation(predictor, example)
            done.append("preparation")
            _round_trip(predictor, prepared, subject, atol)
            done.append("round_trip")
            if subject.reading is not None:
                _outputs(predictor, prepared, subject)
                done.append("outputs")
        else:
            reason = "a model of its own class: the library does not run it"
            left.update({name: reason for name in ("preparation", "round_trip")})
        if subject.trained is not None:
            _answers(answers, subject, atol)
            done.append("answers")
        else:
            left["answers"] = "the library ran the network itself"
        if subject.batch_dependent:
            left["batch"] = (
                "batch_dependent = True: by the class's own declaration, an answer depends on its call"
            )
        else:
            _batch(predictor, example, answers, subject, atol)
            done.append("batch")
        _contract(answers, example, subject)
        done.append("contract")
        accuracy = None
        if subject.schema is not None:
            left["units"] = "the bundle answers classes"
            accuracy, why = _labels(answers, example, subject)
            if why is None:
                done.append("labels")
            elif "labels" not in done:
                left["labels"] = why
        else:
            left["labels"] = "the bundle answers no classes"
            why = _units(answers, example, subject)
            if why is None:
                done.append("units")
            else:
                left["units"] = why
        del predictor  # nothing of the staged bundle stays open when it is moved into place
    record = ProofRecord(
        passed=ordered(done),
        skipped={name: reason for name, reason in left.items() if name not in done},
        example=EXAMPLE_FILE,
        batch_dependent=subject.batch_dependent,
        device=device,
    )
    files = {"example": BundleFile.text(EXAMPLE_FILE, example_file(example.inputs, answers))}
    return Proved(record, files, accuracy)


# -- each proof -------------------------------------------------------------------------------------------


def _determinism(predictor: Any, example: Example, subject: Subject, atol: float) -> dict[str, list[Any]]:
    first = _answering(predictor, example.inputs, subject)
    second = _answering(predictor, example.inputs, subject)
    difference = compare_answers(first, second, atol=atol, schema=subject.schema)
    if difference is not None:
        raise ProofError(
            f"{subject.name} answers the same example differently twice, in evaluation mode "
            f"({difference.describe(reference='the first time', found='the second time')}): something random "
            "is on at inference (F.dropout without training=self.training, a sampling step). The other "
            "proofs did not run, since they compare answers",
            proof="determinism",
            example=difference.example,
        )
    return first


def _answering(predictor: Any, inputs: Sequence[Any], subject: Subject) -> dict[str, list[Any]]:
    try:
        return answers_of(predictor, inputs)
    except ValueError as error:
        if "JSON cannot hold" not in str(error):
            raise
        raise ProofError(
            f"{subject.name}'s answers must be what JSON holds, as a service sends them: {error}",
            proof="contract",
        ) from None


def _preparation(predictor: Any, example: Example) -> Any:
    prepared = predictor.prepare(list(example.inputs))
    difference = largest_difference(example.prepared, prepared, atol=PREPARED_ATOL, rtol=PREPARED_RTOL)
    if difference is not None:
        raise ProofError(
            "the preparation read back from the bundle does not give what the preparation of this process "
            f"gives for the same inputs: {describe_difference(difference, 'here', 'from the bundle')}. "
            "What a preparation learned must travel inside it: an object whose pickling leaves part of its "
            "state out (a __getstate__), or a function that reads a value kept outside it, serves "
            "something else. Keep the state in the object (functools.partial(encode, vocabulary=...))",
            proof="preparation",
            example=difference.get("example"),
        )
    return prepared


def _round_trip(predictor: Any, prepared: Any, subject: Subject, atol: float) -> None:
    with evaluated(subject.network):
        trained = feed(subject.network, prepared)
    served = feed(predictor.network, prepared)
    difference = largest_difference(trained, served, atol=atol)
    if difference is not None:
        where = describe_difference(difference, "the trained network gives", "the bundle gives")
        raise ProofError(
            "the network read back from the bundle answers differently from the trained one, on the same "
            f"prepared example ({where}): something it computes with did not travel with it, such as an "
            "attribute its pickling leaves out (a __getstate__), a global variable, or a file. If the "
            f"difference is the arithmetic of a GPU, raise atol (now {atol:g})",
            proof="round_trip",
            example=difference.get("example"),
        )


def _outputs(predictor: Any, prepared: Any, subject: Subject) -> None:
    outputs = feed(predictor.network, prepared)
    reading = subject.reading
    assert subject.schema is not None
    reading.probabilities(outputs, subject.schema, subject=subject.name)  # the columns fit the schema
    defect = probability_defect(outputs, atol=PROBABILITY_SUM_ATOL)
    if reading.outputs == "probabilities":
        if defect is not None:
            raise ProofError(
                "the bundle reads the network's outputs as probabilities (outputs='probabilities'), and on "
                f"the example they are not: {defect}. The network answers logits, or the log of "
                "probabilities: read them as logits, which is what save_bundle does unless outputs= says "
                "otherwise",
                proof="outputs",
            )
        return
    if defect is not None:
        return
    if outputs.dim() == 1 or outputs.shape[1] == 1:
        raise ProofError(
            "every output of the network on the example is in [0, 1], and the bundle reads them as logits: "
            "the network ends in a sigmoid, and a second one would put every probability between 0.5 and "
            "0.73. Pass outputs='probabilities' to save_bundle. (A network that does answer "
            "logits gives the negatives logits below 0 once it separates the classes, and this one does not "
            "yet.)",
            proof="outputs",
        )
    raise ProofError(
        "the network's outputs on the example look like probabilities (every row is in [0, 1] and sums to "
        "1), and the bundle reads them as logits: the network ends in a softmax, and a second one would "
        "flatten every row. Pass outputs='probabilities' to save_bundle",
        proof="outputs",
    )


def _answers(answers: dict[str, list[Any]], subject: Subject, atol: float) -> None:
    trained = subject.trained or {}
    reference = {key: as_json(list(value), f"the trained model's {key}") for key, value in trained.items()}
    difference = compare_answers(reference, answers, atol=atol, schema=subject.schema)
    if difference is not None:
        rows = len(answers["predict"])
        where = difference.describe(reference="from the trained model", found="from the bundle")
        raise ProofError(
            f"the bundle answers {difference.count} of the {rows} examples differently from the trained "
            f"model (trained_predict): {where}. The bundle lost something in pack or unpack, or prepares the "
            "inputs differently from training",
            proof="answers",
            example=difference.example,
        )


def _batch(
    predictor: Any, example: Example, answers: dict[str, list[Any]], subject: Subject, atol: float
) -> None:
    alone: dict[str, list[Any]] = {part: [] for part in answers}
    for item in example.inputs:
        one = answers_of(predictor, [item])
        for part in alone:
            alone[part].extend(one.get(part, []))
    difference = compare_answers(alone, answers, atol=atol, schema=subject.schema)
    if difference is not None:
        raise ProofError(
            f"the answers depend on the rest of the call: example {difference.example} gets "
            f"{rounded(difference.reference)!r} alone, and {rounded(difference.found)!r} inside the call of "
            f"{len(example)}. "
            "The usual causes are a mask that does not reach the network, padding on the side the network "
            "reads, a normalization fitted on the request itself, a BatchNorm in training mode, or a call "
            "reordered and not put back. If the model depends on the call on purpose, pass "
            "batch_dependent=True to save_bundle",
            proof="batch",
            example=difference.example,
        )


def _contract(answers: dict[str, list[Any]], example: Example, subject: Subject) -> None:
    rows, schema = len(example), subject.schema
    predicted = answers["predict"]
    if len(predicted) != rows:
        raise ProofError(f"{subject.name} gave {len(predicted)} answers for {rows} inputs", proof="contract")
    if schema is not None:
        try:
            schema.encode(predicted)
        except ValueError as error:
            raise ProofError(
                f"{subject.name} answers outside its schema: {error}", proof="contract"
            ) from None
    tolerance = (
        PROBABILITY_SUM_ATOL
        if subject.network is None
        else sum_tolerance(floating_dtype_of(subject.network), PROBABILITY_SUM_ATOL)
    )
    for index, row in enumerate(answers.get("predict_proba", [])):
        values = row if isinstance(row, list) else [row]
        if not all(isinstance(value, int | float) and not isinstance(value, bool) for value in values):
            raise ProofError(
                f"row {index} of probabilities is {row!r}, not numbers", proof="contract", example=index
            )
        if schema is not None and len(values) != len(schema.classes):
            raise ProofError(
                f"row {index} has {len(values)} probabilities for the {len(schema.classes)} classes "
                f"{schema.classes}: predict_proba gives one column per class, in the schema's order",
                proof="contract",
                example=index,
            )
        if not all(0.0 <= value <= 1.0 for value in values):
            raise ProofError(
                f"row {index} has probabilities outside [0, 1]: {values}", proof="contract", example=index
            )
        if not math.isclose(sum(values), 1.0, abs_tol=tolerance):
            raise ProofError(
                f"row {index} of probabilities sums to {sum(values)}, not 1", proof="contract", example=index
            )


def _labels(
    answers: dict[str, list[Any]], example: Example, subject: Subject
) -> tuple[float | None, str | None]:
    """The labels proof (`None` when it ran), and the accuracy on the example when the labels are known."""
    schema = subject.schema
    assert schema is not None
    labels, targets = example.labels, example.targets
    if labels is None or targets is None:
        return None, "no labels and targets in the example"
    accuracy = sum(a == b for a, b in zip(answers["predict"], labels, strict=True)) / len(labels)
    encoded = schema.encode(labels)
    try:
        columns = target_columns(targets, len(schema.classes))
    except ValueError as error:
        raise ProofError(f"the labels proof cannot read the targets: {error}", proof="labels") from None
    for index, (column, target) in enumerate(zip(encoded, columns, strict=True)):
        if column != target:
            raise ProofError(
                f"the schema encodes the labels differently from training: it puts {labels[index]!r} at "
                f"column {column}, and training put it at column {target} (example {index}). Encode the "
                "training targets with the schema (LabeledData does, unless targets= says otherwise), or "
                "write the schema in the order training used",
                proof="labels",
                example=index,
            )
    return accuracy, None


def target_columns(targets: Any, classes: int) -> list[int]:
    """The column of each target, from a tensor, an array or a list of class indices (or of 0.0 and 1.0,
    as a binary loss takes them, one per row or in a column of one). Anything else is a `ValueError` that
    says which target and why."""
    values = as_json(targets, "targets")
    if isinstance(values, list) and values and all(isinstance(row, list) for row in values):
        if all(len(row) == 1 for row in values):
            values = [row[0] for row in values]  # a column of targets, (n, 1)
        else:
            raise ValueError(
                f"the targets have {len(values[0])} values per row, and one class index per row is "
                "expected: for one-hot targets, pass targets=y.argmax(1)"
            )
    columns = []
    for index, value in enumerate(values if isinstance(values, list) else [values]):
        if isinstance(value, bool) or not isinstance(value, int | float) or not float(value).is_integer():
            raise ValueError(f"target {index} is {value!r}, not the index of a class")
        if not 0 <= int(value) < classes:
            raise ValueError(f"target {index} is {value!r}, outside the {classes} columns")
        columns.append(int(value))
    return columns


def _units(answers: dict[str, list[Any]], example: Example, subject: Subject) -> str | None:
    """The units proof, or why it did not run."""
    labels, targets = example.labels, example.targets
    if labels is None or targets is None:
        return "no labels and targets in the example"
    truth, seen, predicted = (
        _numbers(labels),
        _numbers(as_json(targets, "targets")),
        _numbers(answers["predict"]),
    )
    if truth is None or seen is None or predicted is None:
        return "the answers, the labels or the targets are not numbers"
    if not (len(truth) == len(seen) == len(predicted)):
        return "the answers, the labels and the targets have different sizes"
    if all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip(truth, seen, strict=True)):
        return "the labels and the targets are the same: the loss saw the labels' own units"
    to_labels = sum(abs(p - t) for p, t in zip(predicted, truth, strict=True)) / len(truth)
    to_targets = sum(abs(p - t) for p, t in zip(predicted, seen, strict=True)) / len(seen)
    if to_targets < to_labels:
        raise ProofError(
            f"the predictions are closer to the training targets ({to_targets:.4g} on average) than to the "
            f"labels ({to_labels:.4g}): they are in the units the loss saw. Undo the target's transform in "
            "predict, so the bundle answers in the labels' units",
            proof="units",
        )
    return None


def _numbers(values: Any) -> list[float] | None:
    flat: list[float] = []

    def walk(value: Any) -> bool:
        if isinstance(value, bool):
            return False
        if isinstance(value, int | float):
            flat.append(float(value))
            return True
        if isinstance(value, list):
            return all(walk(item) for item in value)
        return False

    return flat if walk(values) else None


def describe_difference(
    difference: Mapping[str, Any], expected: str, found: str, *, place: str = "example"
) -> str:
    """Where two prepared inputs or two outputs differ, from `largest_difference`, in a few words: the
    largest difference, the row (`place`) and the position in it, and what each side has there."""
    if "reason" in difference:
        return f"{difference['where'] or 'the value'} differs: {difference['reason']}"
    where = difference.get("where") or ""
    position = difference.get("position") or []
    at = f"{place} {difference['example']}" + (
        f", position {position[0] if len(position) == 1 else tuple(position)}" if position else ""
    )
    return (
        f"the largest difference is {difference['largest']:.4g}{' in ' + where if where else ''}, at {at} "
        f"({expected} {difference['expected']:.6g}, {found} {difference['found']:.6g})"
    )


# -- every load ----------------------------------------------------------------------------------------------


def examine(predictor: Any, bundle: ArtifactBundle, *, check_example: bool, atol: float) -> str:
    """What a load says about the bundle's proofs, and the check of its example: the predictor answers the
    example again, and must answer what the bundle answered when it was written.

    A bundle without proofs loads with a warning, every time. Returns a few words for the load's log line.
    """
    record = bundle.manifest.proofs
    if record is None:
        logger.warning(
            "the bundle at %s was written without proofs (by ArtifactBundle.write), so nothing shows it "
            "answers like the model that was trained",
            bundle.root,
        )
        return "written without proofs"
    if record.batch_dependent:
        logger.info(
            "the bundle at %s answers each input depending on the rest of its call, as it was saved "
            "(batch_dependent=True)",
            bundle.root,
        )
    if not check_example:
        logger.info("example not checked (check_example=False) for the bundle at %s", bundle.root)
        return "example not checked"
    recorded = _recorded_example(bundle, record.example)
    found = answers_of(predictor, recorded["inputs"])
    reference: dict[str, Any] = {
        part: recorded[part] for part in ("predict", "predict_proba") if part in recorded
    }
    difference = compare_answers(reference, found, atol=atol, schema=bundle.label_schema)
    if difference is not None:
        raise ProofError(
            _changed_since_written(bundle, difference, atol),
            proof="answers_at_load",
            example=difference.example,
        )
    return f"the example's {len(recorded['inputs'])} answers match"


def _recorded_example(bundle: ArtifactBundle, relative: str) -> dict[str, Any]:
    path = bundle.root / relative
    if not path.is_file():
        raise BundleIntegrityError(
            f"the bundle at {bundle.root} has no {relative}, which its manifest names", missing=[relative]
        )
    try:
        return read_example_file(path.read_text(encoding="utf-8"))
    except (ValueError, json.JSONDecodeError) as error:
        raise BundleIntegrityError(
            f"the bundle's {relative} cannot be read: {error}", changed=[relative]
        ) from None


def _changed_since_written(bundle: ArtifactBundle, difference: Difference, atol: float) -> str:
    what = difference.describe(reference="when it was written", found="now")
    if difference.largest is not None:
        what += f" (its answers differ by up to {difference.largest:.4g})"
    versions = _versions_since(bundle.manifest.created_with)
    wrote = bundle.manifest.proofs.device if bundle.manifest.proofs is not None else None
    return (
        f"this bundle answered its example differently when it was written: {what}. Something changed "
        f"between the save and this load: the code that builds the predictor, a dependency ({versions}), or "
        f"the device{f' (it was proved on {wrote})' if wrote else ''}. Load it where it was written, or pass "
        f"check_example=False if you know why (the tolerance is atol={atol:g})"
    )


def _versions_since(created_with: Mapping[str, str]) -> str:
    """The distributions whose version here differs from the one that wrote the bundle."""
    import platform

    changed = []
    for name, wrote in created_with.items():
        if name == "python":
            here = platform.python_version()
        else:
            try:
                here = metadata.version(name)
            except metadata.PackageNotFoundError:
                continue
        if here != wrote:
            changed.append(f"{name} {wrote} wrote it, {name} {here} reads it")
    return "; ".join(changed[:5]) if changed else "the same versions wrote it and read it"
