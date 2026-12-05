"""Where a bundle lives: a folder, an MLflow run or the Hugging Face Hub, as an object or as a text."""

from pathlib import Path

import pytest

from torchstack64.artifacts import (
    ArtifactBundle,
    BundleFile,
    HubSource,
    LabelSchema,
    LocalPathSource,
    MLflowRunSource,
    ModelSource,
    as_source,
)

SCHEMA = LabelSchema(kind="binary", classes=(0, 1), threshold=0.5)


def write_bundle(root: Path) -> Path:
    ArtifactBundle.write(
        root,
        label_schema=SCHEMA,
        files={"weights": BundleFile("weights.bin", lambda p: p.write_bytes(b"w"))},
    )
    return root


def test_sources_are_one_method_protocols(tmp_path) -> None:
    assert isinstance(LocalPathSource(tmp_path), ModelSource)
    assert LocalPathSource(str(tmp_path)).resolve() == tmp_path
    assert "LocalPathSource" in repr(LocalPathSource(tmp_path))


def test_the_mlflow_source_passes_the_tracking_uri_to_the_download_only(fake_mlflow, tmp_path) -> None:
    fake_mlflow.download_dir = write_bundle(tmp_path / "downloaded")
    source = MLflowRunSource("run-1", artifact_path="bundle", tracking_uri="http://tracking:5000")

    assert ArtifactBundle.read(source).label_schema == SCHEMA

    (call,) = fake_mlflow.of("download_artifacts")
    assert call[1] == {
        "run_id": "run-1",
        "artifact_path": "bundle",
        "tracking_uri": "http://tracking:5000",
        "dst_path": None,
    }
    assert "set_tracking_uri" not in fake_mlflow.names()
    assert "run-1" in repr(source)


def test_the_hub_source_pins_a_revision_and_downloads_only_its_folder(fake_hub) -> None:
    write_bundle(fake_hub.folder / "models" / "text")
    source = HubSource("me/repo", "v0.1.0", subfolder="models/text/", token="secret")

    path = source.resolve()

    assert path == fake_hub.folder / "models" / "text"
    (call,) = fake_hub.calls
    assert call["revision"] == "v0.1.0" and call["repo_id"] == "me/repo"
    assert call["allow_patterns"] == ["models/text/*"] and call["token"] == "secret"
    assert "secret" not in repr(source)
    assert ArtifactBundle.read(path, verify=True).label_schema == SCHEMA


def test_the_hub_source_refuses_a_missing_revision() -> None:
    with pytest.raises(ValueError, match="exact revision"):
        HubSource("me/repo", "")


@pytest.mark.parametrize(
    ("text", "kind", "fields"),
    [
        (
            "hf://me/digits@v0.1.0",
            HubSource,
            {"repo_id": "me/digits", "revision": "v0.1.0", "subfolder": None},
        ),
        (
            "hf://me/digits@0123abcd/models/text/",
            HubSource,
            {"repo_id": "me/digits", "revision": "0123abcd", "subfolder": "models/text"},
        ),
        ("runs:/abc123/model", MLflowRunSource, {"run_id": "abc123", "artifact_path": "model"}),
        ("runs:/abc123/bundles/best", MLflowRunSource, {"run_id": "abc123", "artifact_path": "bundles/best"}),
        ("runs:/abc123", MLflowRunSource, {"run_id": "abc123", "artifact_path": "model"}),
        ("outputs/digits", LocalPathSource, {"path": Path("outputs/digits")}),
        ("C:\\models\\digits", LocalPathSource, {"path": Path("C:\\models\\digits")}),
    ],
)
def test_a_text_names_its_source(text, kind, fields) -> None:
    source = as_source(text)
    assert type(source) is kind
    assert {name: getattr(source, name) for name in fields} == fields


def test_a_source_or_a_path_is_taken_as_it_is(tmp_path) -> None:
    hub = HubSource("me/repo", "v1")
    assert as_source(hub) is hub
    assert as_source(tmp_path).resolve() == tmp_path
    with pytest.raises(TypeError, match="a bundle's source is a folder"):
        as_source(42)  # type: ignore[arg-type]


@pytest.mark.parametrize("text", ["hf://me/digits", "hf://me/digits@", "hf://@v1", "runs:/", "runs:///"])
def test_a_text_that_does_not_fix_what_is_served_is_refused(text) -> None:
    with pytest.raises(ValueError, match="hf://<repo>@<tag or commit>|runs:/<run id>"):
        as_source(text)


def test_a_bundle_is_read_from_a_text_naming_a_hub_revision(fake_hub) -> None:
    write_bundle(fake_hub.folder)
    assert ArtifactBundle.read("hf://me/repo@v0.2.0", verify=True).label_schema == SCHEMA
    (call,) = fake_hub.calls
    assert call["repo_id"] == "me/repo" and call["revision"] == "v0.2.0"


def test_sources_without_their_extra_say_what_to_install(no_mlflow, monkeypatch) -> None:
    import sys

    with pytest.raises(ImportError, match=r"torchstack64\[mlflow\]"):
        MLflowRunSource("run").resolve()
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ImportError, match=r"torchstack64\[hub\]"):
        HubSource("me/repo", "v1").resolve()
