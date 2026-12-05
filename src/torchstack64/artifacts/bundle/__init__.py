"""What a bundle is on disk: its manifest, the folder and its atomic write, the files it is written from,
the tensors.

The manifest's code lives next to this package, in `torchstack64.artifacts.manifest`, because the code a
bundle carries (`torchstack64.artifacts.code`) needs it too and this package needs that code; its names are
offered here, with the rest of the format.
"""

from torchstack64.artifacts.bundle.files import BundleFile, as_bundle_file
from torchstack64.artifacts.bundle.folder import (
    MANIFEST_FILENAME,
    PROOFS_ROOT,
    ArtifactBundle,
    Proving,
    hash_tree,
    provenance,
    sha256_of,
    write_bundle,
)
from torchstack64.artifacts.bundle.tensors import load_tensors, read_tensor_metadata, save_tensors
from torchstack64.artifacts.manifest import (
    BUNDLE_FORMAT,
    BUNDLE_VERSION,
    BundleManifest,
    ProofRecord,
    safe_relative_path,
    split_predictor_path,
)

__all__ = [
    "BUNDLE_FORMAT",
    "BUNDLE_VERSION",
    "MANIFEST_FILENAME",
    "PROOFS_ROOT",
    "ArtifactBundle",
    "BundleFile",
    "BundleManifest",
    "ProofRecord",
    "Proving",
    "as_bundle_file",
    "hash_tree",
    "load_tensors",
    "provenance",
    "read_tensor_metadata",
    "safe_relative_path",
    "save_tensors",
    "sha256_of",
    "split_predictor_path",
    "write_bundle",
]
