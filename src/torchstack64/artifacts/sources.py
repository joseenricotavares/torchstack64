"""Where a bundle lives, and the local folder each source puts it in.

A source can also be named by a text, which is what a configuration file or an environment variable can
hold: `hf://<repo>@<revision>[/<subfolder>]` for the Hugging Face Hub, `runs:/<run id>/<path>` (MLflow's
own scheme) for an MLflow run, and any other text for a folder on this machine.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from torchstack64.core import require

HF_HUB_SCHEME = "hf://"
MLFLOW_RUNS_SCHEME = "runs:/"


@runtime_checkable
class ModelSource(Protocol):
    """Anything that can put a bundle in a local folder and say where."""

    def resolve(self) -> Path:
        """Returns a local folder holding `bundle.json` and the bundle's files."""
        ...


class LocalPathSource:
    """A bundle already on this machine."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def __repr__(self) -> str:
        return f"LocalPathSource({str(self.path)!r})"

    def resolve(self) -> Path:
        return self.path


class MLflowRunSource:
    """A bundle logged as artifacts of an MLflow run.

    The tracking server is passed to the download itself, so resolving a source never changes the
    tracking URI of the whole process (which the notebook may be using for something else).
    """

    def __init__(
        self,
        run_id: str,
        artifact_path: str = "model",
        tracking_uri: str | None = None,
        dst_path: str | Path | None = None,
    ) -> None:
        self.run_id = run_id
        self.artifact_path = artifact_path
        self.tracking_uri = tracking_uri
        self.dst_path = dst_path

    def __repr__(self) -> str:
        return f"MLflowRunSource(run_id={self.run_id!r}, artifact_path={self.artifact_path!r})"

    def resolve(self) -> Path:
        mlflow = require("mlflow", extra="mlflow", purpose="MLflowRunSource")
        local = mlflow.artifacts.download_artifacts(
            run_id=self.run_id,
            artifact_path=self.artifact_path,
            tracking_uri=self.tracking_uri,
            dst_path=None if self.dst_path is None else str(self.dst_path),
        )
        return Path(local)


class HubSource:
    """A bundle in a Hugging Face Hub repository, at an exact revision.

    The revision is required, with no `"main"` default: a service pins a tag or a commit, so the model it
    serves cannot change under it when someone pushes. `subfolder` reads a bundle that is one folder of
    the repository; only that folder is downloaded unless `allow_patterns` says otherwise.
    """

    def __init__(
        self,
        repo_id: str,
        revision: str,
        *,
        subfolder: str | None = None,
        allow_patterns: Sequence[str] | None = None,
        token: str | None = None,
        cache_dir: str | Path | None = None,
        repo_type: str = "model",
    ) -> None:
        if not revision:
            raise ValueError(
                "HubSource needs an exact revision (a tag or a commit), so what is served is fixed"
            )
        self.repo_id = repo_id
        self.revision = revision
        self.subfolder = subfolder.strip("/") if subfolder else None
        self.allow_patterns = list(allow_patterns) if allow_patterns is not None else None
        self._token = token
        self.cache_dir = cache_dir
        self.repo_type = repo_type

    def __repr__(self) -> str:  # never shows the token
        return f"HubSource({self.repo_id!r}, revision={self.revision!r}, subfolder={self.subfolder!r})"

    def resolve(self) -> Path:
        hub = require("huggingface_hub", extra="hub", purpose="HubSource")
        patterns = self.allow_patterns
        if patterns is None and self.subfolder:
            patterns = [f"{self.subfolder}/*"]
        local = hub.snapshot_download(
            repo_id=self.repo_id,
            revision=self.revision,
            repo_type=self.repo_type,
            allow_patterns=patterns,
            token=self._token,
            cache_dir=None if self.cache_dir is None else str(self.cache_dir),
        )
        path = Path(local)
        return path / self.subfolder if self.subfolder else path


def as_source(value: ModelSource | str | os.PathLike[str]) -> ModelSource:
    """The source `value` names: a `ModelSource` as it is; a text starting with `hf://` or `runs:/`, the
    Hub or an MLflow run; any other text, or a path, a folder on this machine.

    Only those two schemes are read, so a Windows path (`C:\\models\\digits`) is never taken for one. The
    Hub's token never goes in the text: `huggingface_hub` reads it from `HF_TOKEN`. An MLflow run is read
    from the tracking server this process uses (`MLFLOW_TRACKING_URI`, or `mlflow.set_tracking_uri`).
    """
    if isinstance(value, str):
        if value.startswith(HF_HUB_SCHEME):
            return _hub_source(value)
        if value.startswith(MLFLOW_RUNS_SCHEME):
            return _run_source(value)
        return LocalPathSource(value)
    if isinstance(value, os.PathLike):
        return LocalPathSource(os.fspath(value))
    if isinstance(value, ModelSource):
        return value
    raise TypeError(
        "a bundle's source is a folder, a text such as 'hf://<repo>@<revision>' or 'runs:/<run id>/<path>', "
        f"or a ModelSource; got {type(value).__name__}"
    )


def _hub_source(text: str) -> HubSource:
    repo, at, rest = text[len(HF_HUB_SCHEME) :].partition("@")
    revision, _, subfolder = rest.partition("/")
    if not at or not repo.strip("/") or not revision:
        raise ValueError(
            "a Hugging Face Hub source names its revision, so what is served cannot change under the "
            f"service: hf://<repo>@<tag or commit>[/<subfolder>]; got {text!r}"
        )
    return HubSource(repo.strip("/"), revision, subfolder=subfolder.strip("/") or None)


def _run_source(text: str) -> MLflowRunSource:
    run_id, _, path = text[len(MLFLOW_RUNS_SCHEME) :].lstrip("/").partition("/")
    if not run_id:
        raise ValueError(f"an MLflow run source is runs:/<run id>/<artifact path>; got {text!r}")
    return MLflowRunSource(run_id, artifact_path=path.strip("/") or "model")
