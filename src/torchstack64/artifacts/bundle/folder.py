"""The bundle as a folder: written atomically, read and checked field by field, verified file by file."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

from torchstack64.artifacts.bundle.files import BundleFile
from torchstack64.artifacts.bundle.tensors import load_tensors
from torchstack64.artifacts.code import (
    BYTECODE_FOLDER,
    CODE_ROOT,
    BundleCode,
    Distributions,
    check_predictor,
    code_requirements,
    distributions,
    write_code,
)
from torchstack64.artifacts.manifest import (
    BundleManifest,
    ProofRecord,
    safe_relative_path,
    split_predictor_path,
)
from torchstack64.artifacts.sources import ModelSource, as_source
from torchstack64.core import (
    BundleError,
    BundleExistsError,
    BundleIntegrityError,
    BundleNotFoundError,
    LabelSchema,
    UnknownArtifactError,
)

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "bundle.json"
PROOFS_ROOT = "proofs"
_CHUNK = 1 << 20

Proving = Callable[["ArtifactBundle"], tuple[ProofRecord, Mapping[str, BundleFile]]]
"""Proves a bundle written in the staging folder: returns the record of what it proved, and the files it
adds under `proofs/`. It raises to refuse the bundle."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def hash_tree(root: Path) -> dict[str, str]:
    """The SHA-256 of every file under `root`, by POSIX relative path, the manifest excluded.

    Bytecode caches are not part of a bundle: Python writes a `__pycache__` beside the bundle's code when
    it imports it, and that must not read as a changed bundle.
    """
    checksums: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root)
        if relative.as_posix() != MANIFEST_FILENAME and BYTECODE_FOLDER not in relative.parts:
            checksums[relative.as_posix()] = sha256_of(path)
    return checksums


def provenance(installed: Distributions | None = None) -> dict[str, str]:
    """What wrote the bundle: Python, and each installed package the process has imported, by the
    name it is installed under. Nothing is imported for this."""
    from torchstack64 import __version__

    owners = distributions() if installed is None else installed
    found = {"torchstack64": __version__, "python": platform.python_version()}
    for name in sorted(sys.modules):
        if "." in name or name.startswith("_") or name in sys.stdlib_module_names:
            continue
        for distribution in owners.get(name, ()):
            found.setdefault(distribution, metadata.version(distribution))
    return found


class ArtifactBundle:
    """A folder holding a `bundle.json` manifest and the files it describes."""

    MANIFEST_FILENAME = MANIFEST_FILENAME

    def __init__(self, root: str | Path, manifest: BundleManifest) -> None:
        self.root = Path(root)
        self.manifest = manifest

    def __repr__(self) -> str:
        return f"ArtifactBundle(root={str(self.root)!r})"

    @property
    def label_schema(self) -> LabelSchema | None:
        return self.manifest.label_schema

    @property
    def predictor(self) -> str | None:
        """The predictor that reads the bundle, as `"module:attribute"`, or `None`."""
        return self.manifest.predictor

    @property
    def code(self) -> str | None:
        """The folder, inside the bundle, of the project's own code that travels with it, or `None`."""
        return self.manifest.code

    @property
    def proofs(self) -> ProofRecord | None:
        """What `save_bundle` proved about the bundle, or `None` when nothing did."""
        return self.manifest.proofs

    @property
    def metrics(self) -> dict[str, float]:
        return self.manifest.metrics

    @property
    def metadata(self) -> dict[str, Any]:
        return self.manifest.metadata

    def path_for(self, logical_name: str) -> Path:
        """The file (or folder) on disk behind a logical name such as `"weights"`."""
        try:
            relative = self.manifest.artifacts[logical_name]
        except KeyError:
            raise UnknownArtifactError(logical_name, list(self.manifest.artifacts), self.root) from None
        return self.root / relative

    def read_json(self, logical_name: str) -> Any:
        return json.loads(self.path_for(logical_name).read_text(encoding="utf-8"))

    def read_text(self, logical_name: str) -> str:
        return self.path_for(logical_name).read_text(encoding="utf-8")

    def read_tensors(
        self, logical_name: str, *, device: str = "cpu", framework: Literal["pt", "np"] = "pt"
    ) -> dict[str, Any]:
        """The tensors a safetensors artifact holds, as PyTorch tensors on `device`, or as NumPy arrays
        (`framework="np"`). Reading them never runs code."""
        return load_tensors(self.path_for(logical_name), device=device, framework=framework)

    def verify(self, *, strict: bool = False) -> None:
        """Checks every file against the SHA-256 the manifest recorded when the bundle was written.

        A missing or changed file raises `BundleIntegrityError`. A file the manifest does not know (a
        model card the Hub added, an editor's backup) is only logged, unless `strict=True`.
        """
        expected = self.manifest.checksums
        found = hash_tree(self.root)
        missing = sorted(set(expected) - set(found))
        changed = sorted(p for p in set(expected) & set(found) if expected[p] != found[p])
        unexpected = sorted(set(found) - set(expected))
        if missing or changed or (strict and unexpected):
            parts = [
                f"{label}: {names}" for label, names in [("missing", missing), ("changed", changed)] if names
            ]
            if strict and unexpected:
                parts.append(f"unexpected: {unexpected}")
            raise BundleIntegrityError(
                f"the bundle at {self.root} does not match its manifest ({'; '.join(parts)})",
                missing=missing,
                changed=changed,
                unexpected=unexpected if strict else (),
            )
        if unexpected:
            logger.warning(
                "bundle at %s has files its manifest does not list: %s", self.root, unexpected[:10]
            )
        logger.debug("bundle at %s verified: %d files", self.root, len(expected))

    @classmethod
    def write(
        cls,
        root: str | os.PathLike[str],
        *,
        files: Mapping[str, BundleFile],
        label_schema: LabelSchema | None = None,
        code: BundleCode | None = None,
        predictor: str | None = None,
        metrics: Mapping[str, float] | None = None,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> ArtifactBundle:
        """Writes every file in a staging folder next to `root`, hashes them, writes the manifest, and
        only then moves the folder into place.

        A writer that fails, or a process that dies halfway, leaves no half bundle at `root`. A folder
        that already has files is never written over unless `overwrite=True`. With `code`, the project's
        own code goes into `code/`, checksummed like every other file, and the manifest lists the
        distributions that code imports (`requires`), so the service knows what to install. `predictor`
        names the predictor that reads the bundle (`"module:Class.load"`), in that code or in the library,
        so a service can load the bundle with `load_trusted_predictor(folder)`.

        Nothing proves a bundle written this way: its manifest records no proofs, and every load says so.
        `save_bundle` writes a bundle it proved first.
        """
        return write_bundle(
            root,
            files=files,
            label_schema=label_schema,
            code=code,
            predictor=predictor,
            metrics=metrics,
            metadata=metadata,
            overwrite=overwrite,
        )

    @classmethod
    def read(cls, source: str | os.PathLike[str] | ModelSource, *, verify: bool = False) -> ArtifactBundle:
        """Reads the manifest of the bundle `source` names, checks every artifact it lists exists, and with
        `verify=True` checks every file's SHA-256. Nothing in the bundle runs.

        `source` is a folder, a `ModelSource`, or a text such as `"hf://<repo>@<revision>"` or
        `"runs:/<run id>/model"`: reading a bundle before trusting its code is one line.
        """
        root = Path(as_source(source).resolve())
        manifest_path = root / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise BundleNotFoundError(f"no {MANIFEST_FILENAME} at {root}", root=str(root))
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise BundleError(f"{manifest_path} is not valid JSON: {error}", root=str(root)) from error
        bundle = cls(root, BundleManifest.from_json(data))
        missing = sorted(p for p in bundle.manifest.artifacts.values() if not (root / p).exists())
        if missing:
            raise BundleIntegrityError(
                f"the bundle at {root} is missing artifacts: {missing}", missing=missing
            )
        if verify:
            bundle.verify()
        return bundle


def write_bundle(
    root: str | os.PathLike[str],
    *,
    files: Mapping[str, BundleFile],
    label_schema: LabelSchema | None = None,
    code: BundleCode | None = None,
    predictor: str | None = None,
    requires: Mapping[str, str] | None = None,
    metrics: Mapping[str, float] | None = None,
    metadata: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    installed: Distributions | None = None,
    proofs: ProofRecord | None = None,
    prove: Proving | None = None,
) -> ArtifactBundle:
    """`ArtifactBundle.write`, for a caller that already read the map of installed distributions
    (`installed`): reading it takes a fraction of a second, and the provenance and `requires` both use it.
    `requires` adds distributions the bundle needs besides what its code imports: the libraries its saved
    objects are made of.

    `prove`, when given, receives the bundle as it is in the staging folder, files, code and manifest
    written, before anything is moved into place: what it proves is what a service will load. It returns
    the record of what it proved and the files it adds under `proofs/` (the example, with its answers),
    which are checksummed with the rest. A `prove` that raises leaves no bundle anywhere, and the folder at
    `root` as it was, even with `overwrite=True`: a bundle that does not prove itself never replaces one.
    Without `prove`, `proofs` is the record the manifest keeps (`None`: nothing was proved).
    """
    if prove is not None and proofs is not None:
        raise ValueError("pass the proofs a bundle already has, or the function that proves it, not both")
    root = Path(root)
    if predictor is not None:
        split_predictor_path(predictor)
    if root.exists() and (not root.is_dir() or any(root.iterdir())) and not overwrite:
        raise BundleExistsError(
            f"{root} already exists and is not empty; choose another folder or pass overwrite=True",
            root=str(root),
        )
    owners = distributions() if installed is None else installed
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = root.parent / f".{root.name}.{uuid.uuid4().hex[:8]}.staging"
    staging.mkdir()
    try:
        artifacts: dict[str, str] = {}
        for logical_name, bundle_file in files.items():
            relative = safe_relative_path(bundle_file.relative_path)
            if relative == MANIFEST_FILENAME:
                raise BundleError(f"{MANIFEST_FILENAME} is the manifest's own name; pick another path")
            if code is not None and relative.split("/")[0] == CODE_ROOT:
                raise BundleError(
                    f"{CODE_ROOT}/ holds the bundle's code; put {logical_name!r} somewhere else",
                    artifact=logical_name,
                )
            if relative.split("/")[0] == PROOFS_ROOT:
                raise BundleError(
                    f"{PROOFS_ROOT}/ holds what the library proved about the bundle; put {logical_name!r} "
                    "somewhere else",
                    artifact=logical_name,
                )
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            bundle_file.write(target)
            if not target.exists():
                raise BundleError(
                    f"the writer of {logical_name!r} did not create {relative}", artifact=logical_name
                )
            artifacts[logical_name] = relative
        code_root = write_code(code, staging) if code is not None else None
        if predictor is not None:
            check_predictor(predictor, staging, code_root)
        needed = code_requirements(staging / CODE_ROOT, owners) if code_root is not None else {}
        manifest = BundleManifest(
            artifacts=artifacts,
            label_schema=label_schema,
            predictor=predictor,
            code=code_root,
            requires=dict(sorted({**needed, **(requires or {})}.items(), key=lambda item: item[0].lower())),
            proofs=proofs,
            metrics={str(k): float(v) for k, v in (metrics or {}).items()},
            checksums=hash_tree(staging),
            metadata=dict(metadata or {}),
            created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            created_with=provenance(owners),
        )
        _write_manifest(staging, manifest)
        if prove is not None:
            record, added = prove(ArtifactBundle(staging, manifest))
            for name, bundle_file in added.items():
                relative = safe_relative_path(bundle_file.relative_path)
                if relative.split("/")[0] != PROOFS_ROOT:
                    raise BundleError(
                        f"a proof writes under {PROOFS_ROOT}/ only; {name!r} went to {relative}"
                    )
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                bundle_file.write(target)
            manifest = dataclasses.replace(manifest, proofs=record, checksums=hash_tree(staging))
            _write_manifest(staging, manifest)
        _move_into_place(staging, root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    logger.info(
        "bundle written to %s: %d artifacts, %d files%s",
        root,
        len(artifacts),
        len(manifest.checksums),
        f", read by {predictor}" if predictor is not None else "",
    )
    return ArtifactBundle(root, manifest)


def _write_manifest(folder: Path, manifest: BundleManifest) -> None:
    try:
        text = json.dumps(manifest.to_json(), indent=2, ensure_ascii=False)
    except TypeError as error:
        raise BundleError(f"the bundle's metadata must be JSON: {error}") from error
    (folder / MANIFEST_FILENAME).write_text(text + "\n", encoding="utf-8")


def _move_into_place(staging: Path, root: Path) -> None:
    """Renames the finished staging folder to `root`, replacing what is there (already allowed)."""
    if root.is_dir() and not any(root.iterdir()):
        root.rmdir()
    if not root.exists():
        os.replace(staging, root)
        return
    retired = root.parent / f".{root.name}.{uuid.uuid4().hex[:8]}.old"
    os.replace(root, retired)
    try:
        os.replace(staging, root)
    except BaseException:
        os.replace(retired, root)
        raise
    if retired.is_dir():
        shutil.rmtree(retired, ignore_errors=True)
    else:
        retired.unlink(missing_ok=True)
