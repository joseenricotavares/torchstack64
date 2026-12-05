"""The contract between training and serving: a trained model written as a bundle that is proved before it
exists, and read back as a predictor, raw inputs in, answers out.

    data = LabeledData(images, labels, prepare=to_network, schema=LabelSchema.of(range(10)))
    ...                                                # training, on data[train_rows].loader(...)
    save_bundle(model, "outputs/digits", data=val, predictor=TorchClassifier)   # proved before it exists
    load_trusted_predictor("outputs/digits").predict(images)           # in a service, anywhere

A bundle is a folder: the trained network (its structure and, apart, its weights), the preparation, the
classes, the project's code they need, the example it was proved on, and a manifest that lists every file
with its checksum. Nothing in it is declared by hand: it all comes from the model and the data training used.

One floor down:

- `torchstack64.artifacts.bundle`: the format on disk: the manifest, the atomic write, the files, the
  tensors;
- `torchstack64.artifacts.code`: the project's code inside a bundle: what is copied, what the saved objects
  need, how both are read back;
- `torchstack64.artifacts.proofs`: what shows a bundle answers like the model that was trained;
- `torchstack64.artifacts.predictor`: the predictors a bundle is read back into;
- `saving` and `loading`: the two doors, `save_bundle` and `load_trusted_predictor`; `check_example`, for a
  predictor made some other way; and `missing_evidence`, which the `MLflowLogger` asks, before a fit, whether
  the writer it was given can prove the bundles it writes.

Only the standard library is needed to import this package and to read a bundle's manifest; PyTorch,
safetensors, MLflow and the Hub are imported inside the functions that use them.
"""

from torchstack64.artifacts.bundle import ArtifactBundle, BundleFile
from torchstack64.artifacts.loading import check_example, load_trusted_predictor
from torchstack64.artifacts.predictor import BundlePredictor, TorchClassifier, TorchPredictor
from torchstack64.artifacts.saving import missing_evidence, save_bundle
from torchstack64.artifacts.sources import (
    HubSource,
    LocalPathSource,
    MLflowRunSource,
    ModelSource,
    as_source,
)
from torchstack64.core import (
    BundleError,
    BundleExistsError,
    BundleIntegrityError,
    BundleNotFoundError,
    CodeConflictError,
    LabelSchema,
    MissingDependencyError,
    ProofError,
    TrustRequiredError,
    UnknownArtifactError,
)

__all__ = [
    "ArtifactBundle",
    "BundleError",
    "BundleExistsError",
    "BundleFile",
    "BundleIntegrityError",
    "BundleNotFoundError",
    "BundlePredictor",
    "CodeConflictError",
    "HubSource",
    "LabelSchema",
    "LocalPathSource",
    "MLflowRunSource",
    "MissingDependencyError",
    "ModelSource",
    "ProofError",
    "TorchClassifier",
    "TorchPredictor",
    "TrustRequiredError",
    "UnknownArtifactError",
    "as_source",
    "check_example",
    "load_trusted_predictor",
    "missing_evidence",
    "save_bundle",
]
