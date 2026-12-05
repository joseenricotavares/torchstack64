"""The predictors a bundle is read back into: what serving code calls, raw inputs in, answers out.

- `bundle_predictor`: `BundlePredictor`, the base every predictor loaded from a bundle shares, and the class
  a project writes for a model the library does not run itself: it writes `pack`, `unpack` and `predict`.
- `torch_predictor`: `TorchPredictor`, the base for a PyTorch network: the network and its preparation come
  from the bundle, and a subclass writes `predict`, for an answer the schema does not derive.
- `torch_classifier`: `TorchClassifier`, the library's own predictor for a PyTorch classifier: the schema
  and the reading of the outputs come from the bundle too, and `predict` and `predict_proba` are derived.
- `output_reading`: how a classifier's outputs are read: as logits, by default, or as probabilities.
"""

from torchstack64.artifacts.predictor.bundle_predictor import (
    LOAD_ATOL,
    SAVE_ATOL,
    BundlePredictor,
    check_atol,
    classes_of,
)
from torchstack64.artifacts.predictor.output_reading import OUTPUTS, OutputReading, Outputs
from torchstack64.artifacts.predictor.torch_classifier import READING, TorchClassifier
from torchstack64.artifacts.predictor.torch_predictor import (
    NETWORK,
    PREPARE,
    WEIGHTS,
    TorchPredictor,
    untrusted_message,
)

__all__ = [
    "LOAD_ATOL",
    "NETWORK",
    "OUTPUTS",
    "PREPARE",
    "READING",
    "SAVE_ATOL",
    "WEIGHTS",
    "BundlePredictor",
    "OutputReading",
    "Outputs",
    "TorchClassifier",
    "TorchPredictor",
    "check_atol",
    "classes_of",
    "untrusted_message",
]
