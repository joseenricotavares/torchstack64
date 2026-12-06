"""The manifest of a bundle (`bundle.json`): what is in the folder, and how to read it back.

The classes it records are a `LabelSchema`, which lives in `torchstack64.core`: training and serving use it
beyond the manifest.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import PurePosixPath
from typing import Any

from torchstack64.core import BundleError, LabelSchema

BUNDLE_FORMAT = "torchstack64.bundle"
BUNDLE_VERSION = "1"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def split_predictor_path(text: str) -> tuple[str, str]:
    """`"package.module:Class.load"` as `("package.module", "Class.load")`, or `ValueError` saying why.

    It is how a manifest names the predictor that reads the bundle: the module to import, and the attribute
    in it that builds the predictor from the bundle."""
    module, colon, attribute = str(text).partition(":")
    parts = [*module.split("."), *attribute.split(".")]
    if not colon or not all(part.isidentifier() for part in parts):
        raise ValueError(
            "a predictor is named as 'module:attribute', such as 'my_project.serving:MyPredictor.load'; got "
            f"{text!r}"
        )
    return module, attribute


def safe_relative_path(path: str) -> str:
    """`path` as a POSIX path inside the bundle, or `BundleError` if it would point outside it."""
    text = str(path).replace("\\", "/").strip()
    pure = PurePosixPath(text)
    if not text or pure.is_absolute() or re.match(r"^[A-Za-z]:", text) or ".." in pure.parts:
        raise BundleError(
            f"a bundle path must be relative and stay inside the bundle; got {path!r}", path=path
        )
    normalized = pure.as_posix()
    if normalized in {"", "."}:
        raise BundleError(f"a bundle path must name a file or a folder; got {path!r}", path=path)
    return normalized


@dataclass(frozen=True, slots=True, kw_only=True)
class ProofRecord:
    """What `save_bundle` proved about the bundle, and what it did not, with the reason.

    - `passed`: the proofs that ran and passed, in the order they ran;
    - `skipped`: each proof that did not run, and why (a model the library does not run, a regression);
    - `example`: where the bundle keeps the example it was proved on, with its answers;
    - `batch_dependent`: the save said that an answer depends on the rest of its call, on purpose;
    - `device`: where the proofs ran.
    """

    passed: tuple[str, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)
    example: str = "proofs/example.json"
    batch_dependent: bool = False
    device: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "passed": list(self.passed),
            "skipped": dict(self.skipped),
            "example": self.example,
            "batch_dependent": self.batch_dependent,
            "device": self.device,
        }

    @classmethod
    def from_json(cls, data: object) -> ProofRecord:
        """Reads a record as `to_json` writes it, checking every field: it comes from the disk."""
        if not isinstance(data, Mapping):
            raise BundleError("bundle.json 'proofs' must be null, or an object")
        missing = [f.name for f in fields(cls) if f.name not in data]
        if missing:
            raise BundleError(f"bundle.json 'proofs' lacks {', '.join(missing)}", missing=missing)
        passed, skipped = data["passed"], data["skipped"]
        if not isinstance(passed, list) or not all(isinstance(name, str) for name in passed):
            raise BundleError("bundle.json 'proofs.passed' must list the names of the proofs that passed")
        if not isinstance(skipped, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in skipped.items()
        ):
            raise BundleError("bundle.json 'proofs.skipped' must map each proof that did not run to why")
        example, device = data["example"], data["device"]
        if not isinstance(example, str):
            raise BundleError("bundle.json 'proofs.example' must be the path of the example in the bundle")
        if device is not None and not isinstance(device, str):
            raise BundleError("bundle.json 'proofs.device' must be null or a string")
        if not isinstance(data["batch_dependent"], bool):
            raise BundleError("bundle.json 'proofs.batch_dependent' must be true or false")
        return cls(
            passed=tuple(passed),
            skipped=dict(skipped),
            example=safe_relative_path(example),
            batch_dependent=data["batch_dependent"],
            device=device,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class BundleManifest:
    """What `bundle.json` says.

    - `artifacts`: each file of the bundle, by its logical name (`"weights"`) and relative path.
    - `label_schema`: the classes the predictor answers with, in the order of the model's columns.
    - `predictor`: the predictor that reads the bundle, as `"module:attribute"`: the library's own
      `TorchClassifier`, or a class in the bundle's code. `None` for a bundle written without one.
    - `code`: the folder, inside the bundle, of the project's own code that travels with it, or `None`.
    - `requires`: the installed distributions that code and the saved objects need, each with the version
      that wrote the bundle: what a service installs. `created_with` is wider: every distribution the
      writing process had imported, notebook tools included.
    - `proofs`: what `save_bundle` proved about the bundle; `None` for a bundle written without it
      (`ArtifactBundle.write`), which nothing proved.
    """

    artifacts: dict[str, str]
    label_schema: LabelSchema | None = None
    predictor: str | None = None
    code: str | None = None
    requires: dict[str, str] = field(default_factory=dict)
    proofs: ProofRecord | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    checksums: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None
    created_with: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "format": BUNDLE_FORMAT,
            "bundle_version": BUNDLE_VERSION,
            "label_schema": self.label_schema.to_json() if self.label_schema is not None else None,
            "predictor": self.predictor,
            "code": self.code,
            "requires": dict(self.requires),
            "proofs": self.proofs.to_json() if self.proofs is not None else None,
            "artifacts": dict(self.artifacts),
            "checksums": dict(sorted(self.checksums.items())),
            "metrics": dict(self.metrics),
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "created_with": dict(self.created_with),
        }
        return data

    @classmethod
    def from_json(cls, data: object) -> BundleManifest:
        """Reads a manifest as `to_json` writes it, checking every field: it comes from the disk."""
        if not isinstance(data, Mapping):
            raise BundleError("bundle.json must hold a JSON object")
        fmt = data.get("format")
        if fmt != BUNDLE_FORMAT:
            raise BundleError(f"bundle.json is not a torchstack64 manifest (format {fmt!r})", format=fmt)
        version = data.get("bundle_version")
        if version != BUNDLE_VERSION:
            raise BundleError(
                f"this bundle was written with manifest version {version!r}, and this torchstack64 reads "
                f"version {BUNDLE_VERSION!r}: upgrade torchstack64",
                bundle_version=version,
            )
        # `format` and `bundle_version` are present, checked above; every field with a default is
        # still required on the disk, because `to_json` always writes it.
        missing = [f.name for f in fields(cls) if f.name not in data]
        if missing:
            raise BundleError(f"bundle.json lacks {', '.join(missing)}", missing=missing)
        artifacts = data["artifacts"]
        if not isinstance(artifacts, Mapping) or not all(isinstance(v, str) for v in artifacts.values()):
            raise BundleError("bundle.json must map each artifact name to a relative path")
        checksums = data["checksums"]
        if not isinstance(checksums, Mapping) or not all(
            isinstance(v, str) and _SHA256.match(v) for v in checksums.values()
        ):
            raise BundleError("bundle.json has checksums that are not SHA-256 hex digests")
        for name in ("metrics", "metadata", "created_with"):
            if not isinstance(data[name], Mapping):
                raise BundleError(f"bundle.json '{name}' must be an object")
        requires = data["requires"]
        if not isinstance(requires, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in requires.items()
        ):
            raise BundleError("bundle.json 'requires' must map each distribution's name to its version")
        created_at = data["created_at"]
        if created_at is not None and not isinstance(created_at, str):
            raise BundleError("bundle.json 'created_at' must be a string")
        predictor, code = data["predictor"], data["code"]
        if predictor is not None and not isinstance(predictor, str):
            raise BundleError("bundle.json 'predictor' must be null, or 'module:attribute'")
        if code is not None and not isinstance(code, str):
            raise BundleError("bundle.json 'code' must be null, or the folder of the bundle's code")
        proofs = ProofRecord.from_json(data["proofs"]) if data["proofs"] is not None else None
        schema = data["label_schema"]
        try:
            label_schema = LabelSchema.from_json(schema) if schema is not None else None
            if predictor is not None:
                split_predictor_path(predictor)
            metrics = {str(k): float(v) for k, v in data["metrics"].items()}
        except (KeyError, TypeError, ValueError) as error:
            raise BundleError(f"bundle.json has an invalid field: {error}") from error
        return cls(
            artifacts={str(name): safe_relative_path(path) for name, path in artifacts.items()},
            label_schema=label_schema,
            predictor=predictor,
            code=safe_relative_path(code) if code is not None else None,
            requires=dict(requires),
            proofs=proofs,
            metrics=metrics,
            checksums={safe_relative_path(path): str(digest) for path, digest in checksums.items()},
            metadata=dict(data["metadata"]),
            created_at=created_at,
            created_with={str(k): str(v) for k, v in data["created_with"].items()},
        )
