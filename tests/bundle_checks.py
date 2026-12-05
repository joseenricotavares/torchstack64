"""Checks that a bundle serves on its own, for the library's own tests.

`check_bundle_code` serves a bundle in a fresh interpreter, started from an empty folder, as a service
would, and compares its answers with this process's. It proves what the proofs `save_bundle` runs cannot:
there the project's code is importable, so a module left out of the bundle would still be found.

This file is also the program that runs in the fresh interpreter (`python -P bundle_checks.py ...`, see
`main`). It is run by its path, with `-P`, so that nothing next to it, nor the empty folder it starts in, is
on the import path: it imports only the standard library and `torchstack64`, and carries what it needs.

The checks look at shape and invariants, never at the quality of a model. Each failure is an `AssertionError`
that says what is wrong, so it reads naturally inside a pytest test.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from torchstack64.artifacts import ArtifactBundle, CodeConflictError, load_trusted_predictor
from torchstack64.artifacts.code import interpreter_folders
from torchstack64.artifacts.proofs import answers_of, compare_answers, read_example_file


def check_bundle(root: str | Path) -> ArtifactBundle:
    """Reads the bundle at `root`, verifies every checksum, checks that every logical name resolves to a
    file or folder, and that the manifest survives a round trip. Returns the bundle."""
    bundle = ArtifactBundle.read(root, verify=True)
    manifest = bundle.manifest
    for name in manifest.artifacts:
        assert bundle.path_for(name).exists(), f"artifact {name!r} does not resolve to a file in {root}"
    again = type(manifest).from_json(manifest.to_json())
    assert again == manifest, "the manifest changes when written and read back"
    return bundle


def check_predictor(
    load: Callable[[ArtifactBundle, str], Any],
    bundle: ArtifactBundle,
    inputs: Sequence[Any],
    *,
    device: str = "cpu",
    atol: float = 1e-5,
) -> None:
    """Loads the predictor twice and predicts twice: one answer per input, the same answers every time,
    labels inside the bundle's schema, and probabilities that sum to one, one per class."""
    first = load(bundle, device)
    second = load(bundle, device)
    answers = list(first.predict(inputs))
    assert len(answers) == len(inputs), f"{len(inputs)} inputs gave {len(answers)} answers"
    assert list(first.predict(inputs)) == answers, "the same predictor answered differently the second time"
    assert list(second.predict(inputs)) == answers, "a second load of the same bundle answers differently"
    schema = bundle.label_schema
    if schema is not None:
        outside = [a for a in answers if a not in schema.classes]
        assert not outside, f"answers outside the schema's classes {schema.classes}: {outside[:5]}"
    predict_proba = getattr(first, "predict_proba", None)
    if callable(predict_proba):
        rows = list(predict_proba(inputs))
        assert len(rows) == len(inputs), f"{len(inputs)} inputs gave {len(rows)} rows of probabilities"
        for index, row in enumerate(rows):
            values = [float(p) for p in row]
            if schema is not None:
                assert len(values) == len(schema.classes), (
                    f"row {index} has {len(values)} probabilities for {len(schema.classes)} classes"
                )
            assert all(0.0 <= p <= 1.0 for p in values), f"row {index} has probabilities outside [0, 1]"
            assert math.isclose(sum(values), 1.0, abs_tol=atol), f"row {index} sums to {sum(values)}, not 1"


def check_bundle_code(
    root: str | Path,
    inputs: Sequence[Any] | None = None,
    *,
    device: str = "cpu",
    atol: float = 1e-5,
    allow: Sequence[str] = (),
) -> ArtifactBundle:
    """Serves the bundle in a fresh interpreter, started from an empty folder, with nothing but the bundle and
    the installed packages, runs `check_predictor` there, and compares its answers with the ones this
    process gives. Returns the bundle.

    Without `inputs`, the inputs of the example the bundle keeps are used. The fresh interpreter loads the
    bundle as a service does (`load_trusted_predictor(root)`), so it also checks that the code
    that travels answers the example as the bundle recorded.

    A test in the training process cannot prove the first part: the project's code is importable there, so
    a module left out of the bundle would still be found. The fresh interpreter also fails when the bundle's
    code imports a module from neither the bundle nor an installed package (a sibling folder of the project,
    an editable install), which the service would not have; `allow` names top-level modules that may come
    from there. The inputs travel to it pickled.

    The comparison catches the opposite mistake: this process runs the code it imported, and the bundle
    carries the code on disk, which differ when a file was edited after its import (a notebook's kernel
    that was not restarted). For the comparison the bundle is loaded here too, as
    `load_trusted_predictor(root)` would; when this process already holds another version of the
    bundle's code, only the fresh interpreter can serve it, and the comparison is left out.
    """
    bundle = check_bundle(root)
    assert bundle.predictor is not None, (
        f"the bundle at {root} names no predictor: write it with save_bundle, or with predictor= in "
        "ArtifactBundle.write"
    )
    if inputs is None:
        inputs = _example_inputs(bundle)
    with tempfile.TemporaryDirectory() as scratch:
        payload = Path(scratch) / "inputs.pickle"
        payload.write_bytes(pickle.dumps(list(inputs)))
        answers = Path(scratch) / "answers.pickle"
        command = [
            sys.executable,
            "-P",
            str(Path(__file__).resolve()),
            str(bundle.root.resolve()),
            str(payload),
            device,
            repr(atol),
            json.dumps(list(allow)),
            str(answers),
        ]
        done = subprocess.run(
            command,
            cwd=scratch,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout=600,
        )
        if done.returncode != 0:
            tail = "\n".join(done.stderr.strip().splitlines()[-20:])
            raise AssertionError(
                f"the bundle's code did not serve on its own, in a fresh interpreter:\n{tail}"
            )
        fresh = pickle.loads(answers.read_bytes())
    here = _answers_here(bundle, inputs, device)
    if here is not None:
        difference = compare_answers(here, fresh, atol=atol, schema=bundle.label_schema)
        if difference is not None:
            what = "probabilities" if difference.part == "predict_proba" else "answer"
            place = (
                f"example {difference.example}'s {what}"
                if difference.example is not None
                else difference.part
            )
            raise AssertionError(
                f"the bundle's code answers differently in a fresh interpreter than in this process ({place} "
                f"is {difference.reference!r} here and {difference.found!r} there): this process runs code "
                "it imported before a file of it changed on disk, and the bundle carries the file as it is "
                "now. Restart the kernel, then train and save again"
            )
    return bundle


def _example_inputs(bundle: ArtifactBundle) -> list[Any]:
    """The inputs of the example the bundle keeps, for a check given none."""
    record = bundle.proofs
    assert record is not None, (
        f"the bundle at {bundle.root} keeps no example (it was written by ArtifactBundle.write): pass the "
        "inputs to check it with"
    )
    found: list[Any] = read_example_file((bundle.root / record.example).read_text(encoding="utf-8"))["inputs"]
    return found


def _answers_here(bundle: ArtifactBundle, inputs: Sequence[Any], device: str) -> dict[str, Any] | None:
    """This process's answers for the bundle, or `None` when it cannot load the bundle's code: another
    version of that code is loaded here, or a module the fresh interpreter found (through an environment
    variable set after this process started) is not on this process's import path."""
    try:
        predictor = load_trusted_predictor(bundle.root, device=device, check_example=False)
    except CodeConflictError as error:
        if error.context.get("edited"):
            raise AssertionError(
                f"this process cannot serve the bundle with the code it holds: {error.message}"
            ) from error
        return None
    except ImportError:
        return None
    return answers_of(predictor, inputs)


def outside_modules(code_root: Path, allow: set[str]) -> list[str]:
    """The top-level modules imported from neither the bundle's code nor where Python installs things
    (the standard library, site-packages): a sibling folder of the project, an editable install, a
    `PYTHONPATH` entry. A service would not have them."""
    roots = [*interpreter_folders(), code_root.resolve()]
    found = []
    for name, module in sorted(sys.modules.items()):
        if "." in name or name.startswith("_") or name in allow or name == "torchstack64":
            continue
        file = getattr(module, "__file__", None)
        if file and not any(Path(file).resolve().is_relative_to(root) for root in roots):
            found.append(f"{name} ({Path(file).resolve()})")
    return found


def main(argv: list[str]) -> int:
    """What runs in the fresh interpreter, started as

        python -P bundle_checks.py <bundle> <inputs.pickle> <device> <atol> <allowed, as JSON>
            <answers.pickle>

    `-P` and the empty folder keep the project's own files off the import path, so the predictor and the
    objects the bundle keeps can only be read with the bundle's code. The bundle is loaded as a service
    loads it, so the example it keeps is checked here too. The answers it gives are written to
    `answers.pickle`, for the test process to compare with its own."""
    root, payload, device, atol, allow, answers = argv
    bundle = ArtifactBundle.read(root, verify=True)
    assert bundle.predictor is not None, f"the bundle at {root} names no predictor"
    inputs = pickle.loads(Path(payload).read_bytes())
    served = load_trusted_predictor(bundle.root, device=device)  # as a service: the example checked

    def again(read: ArtifactBundle, on: str) -> Any:
        return load_trusted_predictor(read.root, device=on, check_example=False)

    check_predictor(again, bundle, inputs, device=device, atol=float(atol))
    code_root = bundle.root / bundle.code if bundle.code is not None else bundle.root
    outside = outside_modules(code_root, set(json.loads(allow)))
    assert not outside, (
        f"the bundle's code imported modules it does not carry and no package installs: {outside}; copy "
        "them into the bundle with BundleCode, or install them as packages"
    )
    Path(answers).write_bytes(pickle.dumps(answers_of(served, inputs)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
