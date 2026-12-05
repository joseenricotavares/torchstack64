import json
import sys
import types

import pytest

from torchstack64.artifacts import (
    ArtifactBundle,
    BundleError,
    BundleExistsError,
    BundleFile,
    BundleIntegrityError,
    BundleNotFoundError,
    LabelSchema,
    UnknownArtifactError,
)
from torchstack64.artifacts.bundle import (
    BundleManifest,
    as_bundle_file,
    load_tensors,
    provenance,
    safe_relative_path,
    save_tensors,
)

SCHEMA = LabelSchema(kind="binary", classes=(0, 1), threshold=0.5)


def write(root, **overrides):
    files = overrides.pop("files", None) or {
        "weights": BundleFile("weights.bin", lambda p: p.write_bytes(b"\x00\x01")),
        "config": BundleFile.json("config.json", {"hidden": 8}),
    }
    return ArtifactBundle.write(root, files=files, label_schema=SCHEMA, **overrides)


def test_write_then_read_round_trips_the_manifest_and_the_files(tmp_path) -> None:
    root = tmp_path / "bundle"
    written = write(root, metrics={"val_ap": 0.41}, metadata={"model_version": "0.1.0"})

    bundle = ArtifactBundle.read(root, verify=True)
    assert bundle.manifest == written.manifest
    assert bundle.label_schema == SCHEMA
    assert bundle.metrics == {"val_ap": 0.41} and bundle.metadata == {"model_version": "0.1.0"}
    assert bundle.path_for("weights").read_bytes() == b"\x00\x01"
    assert bundle.read_json("config") == {"hidden": 8}
    assert set(bundle.manifest.checksums) == {"weights.bin", "config.json"}
    assert bundle.manifest.created_with["torchstack64"]
    assert bundle.manifest.created_at.endswith("Z")
    on_disk = json.loads((root / "bundle.json").read_text())
    assert on_disk["format"] == "torchstack64.bundle" and on_disk["bundle_version"] == "1"
    assert on_disk["requires"] == {}  # a bundle without code needs nothing installed to run it
    assert "flavor" not in on_disk  # what kind of bundle it is, the predictor and the artifacts already say


def test_a_bundle_takes_no_name_for_its_kind_and_its_repr_shows_where_it_is(tmp_path) -> None:
    from torchstack64.artifacts.bundle import write_bundle

    with pytest.raises(TypeError, match="flavor"):
        ArtifactBundle.write(tmp_path / "a", flavor="x", files={})
    with pytest.raises(TypeError, match="flavor"):
        write_bundle(tmp_path / "b", flavor="x", files={})
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
    assert repr(write(tmp_path / "c")) == f"ArtifactBundle(root={str(tmp_path / 'c')!r})"


def test_a_bundle_whose_manifest_still_has_the_old_kind_field_is_read_and_the_field_ignored(tmp_path) -> None:
    root = tmp_path / "bundle"
    written = write(root)
    on_disk = json.loads((root / "bundle.json").read_text())
    (root / "bundle.json").write_text(json.dumps({**on_disk, "flavor": "torch"}))

    bundle = ArtifactBundle.read(root, verify=True)
    assert bundle.manifest == written.manifest
    assert "flavor" not in bundle.manifest.to_json()


def test_provenance_names_the_imported_packages_by_their_installed_name(monkeypatch) -> None:
    from importlib import metadata

    found = provenance()
    assert found["pytest"] == metadata.version("pytest")  # imported, though no list names it
    assert "json" not in found and "python" in found

    monkeypatch.setitem(sys.modules, "fakelib", types.ModuleType("fakelib"))
    monkeypatch.setattr(metadata, "packages_distributions", lambda: {"fakelib": ["fake-lib"]})
    monkeypatch.setattr(metadata, "version", lambda name: "1.2.3" if name == "fake-lib" else "0")
    assert provenance()["fake-lib"] == "1.2.3"


def test_the_constructors_write_text_copies_and_folders(tmp_path) -> None:
    source = tmp_path / "checkpoint"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "model.bin").write_bytes(b"abc")
    single = tmp_path / "model.onnx"
    single.write_bytes(b"onnx")
    bundle = write(
        tmp_path / "bundle",
        files={
            "card": BundleFile.text("README.md", "# card"),
            "encoder": BundleFile.copy("text/encoder", source),
            "onnx": BundleFile.copy("text/model.onnx", single),
        },
    )
    assert bundle.read_text("card") == "# card"
    assert (bundle.path_for("encoder") / "nested" / "model.bin").read_bytes() == b"abc"
    assert "text/encoder/nested/model.bin" in bundle.manifest.checksums
    with pytest.raises(BundleError, match="nothing to copy"):
        write(tmp_path / "other", files={"x": BundleFile.copy("x", tmp_path / "missing")})


def test_an_unknown_logical_name_lists_the_known_ones(tmp_path) -> None:
    bundle = write(tmp_path / "bundle")
    with pytest.raises(UnknownArtifactError, match="known artifacts: \\['config', 'weights'\\]"):
        bundle.path_for("tokenizer")


def test_a_changed_or_missing_file_fails_verification(tmp_path) -> None:
    root = tmp_path / "bundle"
    write(root)
    (root / "weights.bin").write_bytes(b"tampered")
    with pytest.raises(BundleIntegrityError) as caught:
        ArtifactBundle.read(root, verify=True)
    assert caught.value.changed == ["weights.bin"]

    (root / "config.json").unlink()
    with pytest.raises(BundleIntegrityError) as caught:
        ArtifactBundle.read(root)
    assert caught.value.missing == ["config.json"]


def test_an_unexpected_file_is_only_logged_unless_strict(tmp_path, caplog) -> None:
    root = tmp_path / "bundle"
    bundle = write(root)
    (root / ".gitattributes").write_text("*.bin lfs")
    bundle.verify()
    assert "does not list" in caplog.text
    with pytest.raises(BundleIntegrityError) as caught:
        bundle.verify(strict=True)
    assert caught.value.unexpected == [".gitattributes"]


def test_a_failing_writer_leaves_no_half_bundle(tmp_path) -> None:
    def explode(path):
        path.write_bytes(b"half")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        write(tmp_path / "bundle", files={"weights": BundleFile("weights.bin", explode)})
    assert list(tmp_path.iterdir()) == []


def test_a_folder_with_files_is_never_written_over_unless_asked(tmp_path) -> None:
    root = tmp_path / "bundle"
    root.mkdir()
    (root / "notes.txt").write_text("mine")
    with pytest.raises(BundleExistsError):
        write(root)
    assert (root / "notes.txt").read_text() == "mine"

    rewritten = write(root, overwrite=True)
    assert not (root / "notes.txt").exists()
    assert ArtifactBundle.read(root, verify=True).manifest == rewritten.manifest
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bundle"]


def test_an_empty_folder_is_fine(tmp_path) -> None:
    root = tmp_path / "bundle"
    root.mkdir()
    write(root)
    assert (root / "bundle.json").is_file()


def test_paths_that_leave_the_bundle_are_refused(tmp_path) -> None:
    for bad in ("../outside.txt", "/etc/passwd", "C:/Windows/x", "a/../../b", ""):
        with pytest.raises(BundleError):
            safe_relative_path(bad)
    assert safe_relative_path("text\\model.onnx") == "text/model.onnx"
    with pytest.raises(BundleError):
        write(tmp_path / "b", files={"x": BundleFile.text("../x.txt", "no")})
    with pytest.raises(BundleError, match="manifest's own name"):
        write(tmp_path / "c", files={"x": BundleFile.text("bundle.json", "no")})


def test_a_writer_that_writes_nothing_is_an_error(tmp_path) -> None:
    with pytest.raises(BundleError, match="did not create"):
        write(tmp_path / "bundle", files={"x": BundleFile("x.bin", lambda p: None)})


def valid_manifest(**fields):
    """A manifest as `to_json` writes it, with `fields` changed; `None` removes a field."""
    data = BundleManifest(artifacts={}).to_json()
    data.update(fields)
    return {name: value for name, value in data.items() if value is not None or name not in fields}


def test_a_manifest_from_a_newer_library_or_another_tool_is_refused(tmp_path) -> None:
    root = tmp_path / "b"
    root.mkdir()
    (root / "bundle.json").write_text(json.dumps(valid_manifest(bundle_version="9")))
    with pytest.raises(BundleError, match="upgrade torchstack64"):
        ArtifactBundle.read(root)
    for fmt in ("other", None):  # another tool's manifest, or one with no format at all
        (root / "bundle.json").write_text(json.dumps(valid_manifest(format=fmt)))
        with pytest.raises(BundleError, match="not a torchstack64 manifest"):
            ArtifactBundle.read(root)
    (root / "bundle.json").write_text("{not json")
    with pytest.raises(BundleError, match="not valid JSON"):
        ArtifactBundle.read(root)
    with pytest.raises(BundleNotFoundError):
        ArtifactBundle.read(tmp_path / "nowhere")


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ([], "JSON object"),
        (valid_manifest(checksums=None, metadata=None), "lacks checksums, metadata"),
        (valid_manifest(artifacts={"a": 1}), "relative path"),
        (valid_manifest(checksums={"a": "not-a-digest"}), "SHA-256"),
        (valid_manifest(label_schema={"kind": "weird", "classes": [0]}), "invalid field"),
        (valid_manifest(metadata=[]), "'metadata' must be an object"),
        (valid_manifest(created_at=20261123), "'created_at' must be a string"),
        (valid_manifest(requires=None), "lacks requires"),
        (valid_manifest(requires={"torch": 2}), "'requires' must map"),
        (valid_manifest(requires=["torch"]), "'requires' must map"),
    ],
)
def test_invalid_manifests_say_what_is_wrong(manifest, message) -> None:
    with pytest.raises(BundleError, match=message):
        BundleManifest.from_json(manifest)
    assert BundleManifest.from_json(valid_manifest()) == BundleManifest(artifacts={})


def test_label_schemas_are_checked() -> None:
    with pytest.raises(ValueError):
        LabelSchema("binary", (0, 1, 2))
    with pytest.raises(ValueError):
        LabelSchema("categorical", (0, 0))
    with pytest.raises(ValueError):
        LabelSchema("categorical", ())
    assert LabelSchema.from_json(LabelSchema("ordinal", (1, 2, 3)).to_json()) == LabelSchema(
        "ordinal", (1, 2, 3)
    )


def test_a_bundle_without_classes_is_valid(tmp_path) -> None:
    bundle = ArtifactBundle.write(tmp_path / "encoder", files={"cfg": BundleFile.json("config.json", {})})
    assert ArtifactBundle.read(bundle.root).label_schema is None
    assert "encoder" in repr(bundle)


def test_metadata_must_be_json(tmp_path) -> None:
    with pytest.raises(BundleError, match="JSON"):
        write(tmp_path / "b", metadata={"when": object()})
    assert not (tmp_path / "b").exists()


def test_tensors_are_written_without_pickle_and_read_back(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    shared = torch.arange(6.0).reshape(2, 3)
    state = {"embed.weight": shared, "head.weight": shared, "bias": torch.zeros(3)}  # tied weights
    bundle = write(tmp_path / "b", files={"weights": BundleFile.tensors("model.safetensors", state)})
    loaded = load_tensors(bundle.path_for("weights"))
    assert torch.equal(loaded["head.weight"], shared) and torch.equal(loaded["embed.weight"], shared)
    as_numpy = load_tensors(bundle.path_for("weights"), framework="np")
    assert as_numpy["bias"].shape == (3,)


def test_a_value_becomes_the_file_its_type_calls_for(tmp_path) -> None:
    notes = tmp_path / "notes.md"
    notes.write_text("# notes")
    folder = tmp_path / "vocabulary"
    folder.mkdir()
    (folder / "words.txt").write_text("a\nb")
    values = {
        "config": {"hidden": 8, "classes": [0, 1]},
        "card": "a model card",
        "notes": notes,
        "vocabulary": folder,
        "raw": BundleFile("raw.bin", lambda p: p.write_bytes(b"\x01")),
        "empty": {},
    }
    files = {name: as_bundle_file(name, value) for name, value in values.items()}
    bundle = write(tmp_path / "b", files=files)

    assert bundle.manifest.artifacts == {
        "config": "config.json",
        "card": "card.txt",
        "notes": "notes.md",
        "vocabulary": "vocabulary",
        "raw": "raw.bin",
        "empty": "empty.json",
    }
    assert bundle.read_json("config") == {"hidden": 8, "classes": [0, 1]}
    assert bundle.read_text("card") == "a model card"
    assert (bundle.path_for("vocabulary") / "words.txt").read_text() == "a\nb"
    assert bundle.read_json("empty") == {}


def test_a_value_with_no_file_of_its_own_says_what_to_do() -> None:
    with pytest.raises(BundleError, match="'config' is a object, which is not tensors"):
        as_bundle_file("config", object())


def test_a_state_dict_becomes_safetensors_and_reads_back_on_a_device(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    state = {"w": torch.ones(2, 2), "b": torch.nn.Parameter(torch.zeros(2)), "steps": torch.tensor(3)}
    bundle = write(tmp_path / "b", files={"weights": as_bundle_file("weights", state)})

    assert bundle.manifest.artifacts["weights"] == "weights.safetensors"
    loaded = bundle.read_tensors("weights", device="cpu")
    assert torch.equal(loaded["w"], state["w"]) and loaded["steps"].item() == 3
    assert bundle.read_tensors("weights", framework="np")["b"].shape == (2,)

    with pytest.raises(BundleError, match="mixes tensors with other values \\(hidden\\)"):
        as_bundle_file("weights", {"w": torch.ones(1), "hidden": 8})
    with pytest.raises(BundleError, match="put it in a mapping"):
        as_bundle_file("embeddings", torch.ones(3))


def test_a_bundle_is_read_from_a_source_or_a_text_naming_one(tmp_path) -> None:
    from torchstack64.artifacts import LocalPathSource

    written = write(tmp_path / "bundle")
    assert ArtifactBundle.read(LocalPathSource(written.root)).manifest == written.manifest
    assert ArtifactBundle.read(str(written.root)).manifest == written.manifest
    assert ArtifactBundle.read(written.root, verify=True).manifest == written.manifest


def test_numpy_arrays_are_written_too(tmp_path) -> None:
    numpy = pytest.importorskip("numpy")
    pytest.importorskip("safetensors")

    path = tmp_path / "arrays.safetensors"
    save_tensors(path, {"w": numpy.ones((2, 2), dtype=numpy.float32)}, metadata={"note": "x"})
    assert load_tensors(path, framework="np")["w"].sum() == 4


def test_an_array_in_fortran_order_comes_back_with_its_values_in_place(tmp_path) -> None:
    numpy = pytest.importorskip("numpy")
    pytest.importorskip("safetensors")

    coef = numpy.asfortranarray(
        numpy.arange(12, dtype=numpy.float32).reshape(3, 4)
    )  # as scikit-learn keeps it
    path = tmp_path / "coefficients.safetensors"
    save_tensors(path, {"coef": coef})
    assert numpy.array_equal(load_tensors(path, framework="np")["coef"], coef)


# -- the record of the proofs, and the write that proves before it publishes ----------------------------


def test_a_bundle_written_without_save_bundle_records_no_proofs() -> None:
    from torchstack64.artifacts.bundle import ProofRecord

    data = BundleManifest(artifacts={}).to_json()
    assert data["proofs"] is None
    record = ProofRecord(
        passed=("determinism",),
        skipped={"batch": "batch_dependent = True"},
        batch_dependent=True,
        device="cpu",
    )
    assert record.example == "proofs/example.json"
    again = BundleManifest.from_json(BundleManifest(artifacts={}, proofs=record).to_json())
    assert again.proofs == record


@pytest.mark.parametrize(
    ("proofs", "message"),
    [
        ([], "'proofs' must be null, or an object"),
        ({"passed": ["a"]}, "'proofs' lacks skipped"),
        (
            {
                **{"skipped": {}, "example": "proofs/example.json", "batch_dependent": False, "device": None},
                "passed": "determinism",
            },
            "proofs.passed",
        ),
        (
            {
                **{"passed": [], "example": "proofs/example.json", "batch_dependent": False, "device": None},
                "skipped": {"batch": 1},
            },
            "proofs.skipped",
        ),
        (
            {
                **{"passed": [], "skipped": {}, "example": "proofs/example.json", "device": None},
                "batch_dependent": "no",
            },
            "proofs.batch_dependent",
        ),
        (
            {
                **{"passed": [], "skipped": {}, "batch_dependent": False, "device": None},
                "example": None,
            },
            "proofs.example' must be the path of the example",
        ),
        (
            {
                **{"passed": [], "skipped": {}, "batch_dependent": False, "device": None},
                "example": "../outside.json",
            },
            "stay inside the bundle",
        ),
    ],
)
def test_an_invalid_record_of_proofs_says_what_is_wrong(proofs, message) -> None:
    with pytest.raises(BundleError, match=message):
        BundleManifest.from_json(valid_manifest(proofs=proofs))
    without = {name: value for name, value in valid_manifest().items() if name != "proofs"}
    with pytest.raises(BundleError, match="lacks proofs"):
        BundleManifest.from_json(without)


def proving(answer="ok"):
    """A proof that records what it found and adds the example's file under proofs/."""
    from torchstack64.artifacts.bundle import ProofRecord

    seen = []

    def prove(staged):
        seen.append((staged.root, staged.read_json("config"), staged.proofs))
        files = {
            "example": BundleFile.json("proofs/example.json", {"inputs": [1, 2], "predict": [answer] * 2})
        }
        return ProofRecord(passed=("determinism",), example="proofs/example.json", device="cpu"), files

    return prove, seen


def test_the_proof_sees_the_staged_bundle_and_what_it_adds_is_checksummed(tmp_path) -> None:
    from torchstack64.artifacts.bundle import write_bundle

    prove, seen = proving()
    root = tmp_path / "bundle"
    bundle = write_bundle(root, files={"config": BundleFile.json("config.json", {"a": 1})}, prove=prove)

    ((staged, config, before),) = seen
    assert (
        staged.name.endswith(".staging")
        and staged.parent == tmp_path
        and config == {"a": 1}
        and before is None
    )
    assert bundle.proofs.passed == ("determinism",) and bundle.proofs.example == "proofs/example.json"
    assert "proofs/example.json" in bundle.manifest.checksums
    read = ArtifactBundle.read(root, verify=True)
    assert read.manifest == bundle.manifest
    (root / "proofs" / "example.json").write_text('{"inputs": [1, 2], "predict": ["changed", "ok"]}')
    with pytest.raises(BundleIntegrityError) as caught:
        ArtifactBundle.read(root, verify=True)
    assert caught.value.changed == ["proofs/example.json"]


def test_a_proof_that_refuses_leaves_no_bundle_and_the_old_one_stays(tmp_path) -> None:
    from torchstack64.artifacts.bundle import write_bundle

    def refuse(staged):
        raise RuntimeError("the bundle does not answer like the model")

    root = tmp_path / "bundle"
    files = {"config": BundleFile.json("config.json", {"a": 1})}
    with pytest.raises(RuntimeError, match="does not answer"):
        write_bundle(root, files=files, prove=refuse)
    assert list(tmp_path.iterdir()) == []

    old = write(root)
    with pytest.raises(RuntimeError, match="does not answer"):
        write_bundle(root, files=files, overwrite=True, prove=refuse)
    assert ArtifactBundle.read(root, verify=True).manifest == old.manifest
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bundle"]


def test_the_proofs_folder_belongs_to_the_library(tmp_path) -> None:
    from torchstack64.artifacts.bundle import write_bundle

    with pytest.raises(BundleError, match="proofs/ holds what the library proved"):
        write(tmp_path / "a", files={"mine": BundleFile.json("proofs/mine.json", {})})

    def astray(staged):
        from torchstack64.artifacts.bundle import ProofRecord

        return ProofRecord(), {"example": BundleFile.json("elsewhere.json", {})}

    with pytest.raises(BundleError, match="a proof writes under proofs/ only"):
        write_bundle(tmp_path / "b", files={}, prove=astray)
    with pytest.raises(ValueError, match="not both"):
        write_bundle(tmp_path / "c", files={}, prove=astray, proofs=astray(None)[0])
    assert not (tmp_path / "b").exists() and not (tmp_path / "c").exists()
