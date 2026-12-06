from __future__ import annotations

from collections.abc import Sequence


class TorchstackError(Exception):
    """The base of every error raised on purpose. `context` carries free details for the log."""

    def __init__(self, message: str, **context: object) -> None:
        super().__init__(message)
        self.message = message
        self.context = dict(context)


class MissingExtraError(TorchstackError, ImportError):
    """Install an optional dependency: the message names the extra and the pip line."""

    def __init__(self, module: str, *, extra: str, purpose: str | None = None) -> None:
        needs = f"{purpose} needs" if purpose else "This needs"
        message = (
            f"{needs} the optional dependency {module!r}, which is not installed. "
            f"Install it with: pip install 'torchstack64[{extra}]'"
        )
        if extra == "training":
            message += (
                ". For a GPU, install the CUDA build of PyTorch first, from the index that "
                "https://pytorch.org/get-started/locally/ gives for your machine: the default "
                "wheel on Windows only runs on the CPU"
            )
        super().__init__(message, module=module, extra=extra)
        self.name = module
        self.extra = extra


class DeviceUnavailableError(TorchstackError, RuntimeError):
    """Choose another device: the one asked for does not exist on this machine."""


class NoActiveRunError(TorchstackError, RuntimeError):
    """Open an MLflow run first (`mlflow.start_run()`), or let the logger stay silent without one."""


class CheckpointError(TorchstackError):
    """A saved training state that cannot resume this trainer: another model, another task."""


class BundleError(TorchstackError):
    """A bundle that cannot be read or written as asked."""


class BundleNotFoundError(BundleError, FileNotFoundError):
    """Point at a folder that holds a `bundle.json`."""


class BundleExistsError(BundleError, FileExistsError):
    """Choose an empty folder, or pass `overwrite=True` to replace the bundle that is there."""


class BundleIntegrityError(BundleError):
    """Download or write the bundle again: its files are not the ones its manifest describes."""

    def __init__(
        self,
        message: str,
        *,
        missing: Sequence[str] = (),
        changed: Sequence[str] = (),
        unexpected: Sequence[str] = (),
    ) -> None:
        super().__init__(message, missing=list(missing), changed=list(changed), unexpected=list(unexpected))
        self.missing = list(missing)
        self.changed = list(changed)
        self.unexpected = list(unexpected)


class TrustRequiredError(BundleError):
    """This bundle keeps its network and its preparation as Python objects, and reading them runs code: trust
    where it came from (`load_trusted_predictor`), or bring the code yourself through the class that reads it
    (`Class.load(folder, network=..., prepare=...)`)."""


class CodeConflictError(BundleError, ImportError):
    """Load this bundle in a process of its own: the process already imported another version of a
    module the bundle's code carries, or imported it before its files changed on disk, and one process
    holds one version of each module."""


class MissingDependencyError(BundleError, ImportError):
    """Install the packages the bundle's code imports: the message has the `pip` line, with the versions
    that wrote the bundle."""

    def __init__(self, message: str, *, missing: Sequence[str]) -> None:
        super().__init__(message, missing=list(missing))
        self.missing = list(missing)


class ProofError(BundleError):
    """Find what differs between the model that was trained and the one the bundle serves: the message
    names the proof that failed, the first example where the two differ, by how much, and the usual causes.

    `proof` is the name the manifest records it under (`preparation`, `round_trip`, `batch`...), and `example`
    the position of that first example in the bundle's example, or `None` for a proof that needs none.
    """

    def __init__(self, message: str, *, proof: str, example: int | None = None, **context: object) -> None:
        super().__init__(message, proof=proof, example=example, **context)
        self.proof = proof
        self.example = example


class UnknownArtifactError(BundleError, ValueError):
    """Fix the logical name: the message lists the names the bundle has."""

    def __init__(self, name: str, known: Sequence[str], root: object) -> None:
        super().__init__(
            f"The bundle at {root} has no artifact named {name!r}; known artifacts: {sorted(known)}",
            name=name,
            known=sorted(known),
        )
        self.name = name
        self.known = sorted(known)
