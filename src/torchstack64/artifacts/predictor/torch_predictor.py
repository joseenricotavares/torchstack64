"""Base predictor for PyTorch bundles.

`save_bundle` stores the trained network and its preparation. Loading restores them as
`self.network` and `self.prepare`. Subclasses implement `predict` and, optionally,
`predict_proba`. Classifiers should use `TorchClassifier`.

A bundle is read in one of two ways. With `trust_code=True` the bundle's own pickles are read, which runs
the code they name. Or the service brings the code, `load(folder, network=..., prepare=...)`: the weights go
in the network it built, the preparation is its own, and nothing the bundle carries as code is read.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Self

from torchstack64.artifacts.bundle import ArtifactBundle, read_tensor_metadata
from torchstack64.artifacts.code import import_bundle_code, place_tensors, read_network, read_object
from torchstack64.artifacts.predictor.bundle_predictor import LOAD_ATOL, BundlePredictor
from torchstack64.artifacts.proofs import floating_dtype_of, on_device
from torchstack64.artifacts.sources import ModelSource
from torchstack64.core import BundleError, LabelSchema, TrustRequiredError

if TYPE_CHECKING:
    from torch import nn

NETWORK = "network"  # the network's structure, every tensor empty: network.pt
WEIGHTS = "weights"  # every tensor of the network, by name: weights.safetensors
PREPARE = "prepare"  # the preparation, with its state: prepare.pt

# What a subclass may not write: the network and the preparation come from the bundle, as objects.
_NOT_WRITTEN = ("architecture", "prepare", "build", "config", "pack", "unpack", "unchecked")
# What the library does for a network, so a subclass has nothing to say about it.
_RUN_BY_THE_LIBRARY = ("trained_predict", "trained_predict_proba")


class TorchPredictor[InputT, OutputT](BundlePredictor[InputT, OutputT]):
    """The predictor of a bundle `save_bundle` wrote from a PyTorch network: the network, the preparation and,
    when the data had classes, the label schema, all from the bundle. A subclass writes `predict` (and
    `predict_proba`).
    """

    def __init__(
        self,
        network: nn.Module,
        prepare: Callable[[list[Any]], Any],
        label_schema: LabelSchema | None = None,
        *,
        device: str = "cpu",
    ) -> None:
        self.network = network
        self.prepare = prepare
        self.label_schema = label_schema
        self.device = device

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        written = [name for name in _NOT_WRITTEN if name in vars(cls)]
        if written:
            raise TypeError(
                f"{cls.__name__} writes {', '.join(written)}, which TorchPredictor no longer takes: the "
                "network and the preparation travel as objects. Train the network as it is, give the "
                "preparation to LabeledData(..., prepare=...), and save with save_bundle(model, folder, "
                "data=val, predictor=...); a subclass writes only predict (and predict_proba)"
            )
        reference = [name for name in _RUN_BY_THE_LIBRARY if name in vars(cls)]
        if reference:
            raise TypeError(
                f"{cls.__name__} writes {', '.join(reference)}, which a PyTorch network does not take: the "
                "library runs the network itself, so a subclass writes only predict (and predict_proba)"
            )

    def forward(self, *inputs: Any, **named: Any) -> Any:
        """The network's output for `inputs`, each moved to the device (tensors, NumPy arrays, and lists,
        tuples and dicts of them), floating ones in the weights' type, with gradients off."""
        import torch

        dtype = floating_dtype_of(self.network)
        with torch.inference_mode():
            return self.network(
                *on_device(inputs, self.device, dtype), **on_device(named, self.device, dtype)
            )

    # -- the bundle ----------------------------------------------------------------------------------------

    @classmethod
    def pack(cls, model: Any) -> Mapping[str, Any]:
        """Not how a PyTorch network is saved: `save_bundle` writes it, with its preparation."""
        raise TypeError("a PyTorch network is saved with save_bundle(model, folder, data=val, predictor=...)")

    @classmethod
    def trained_predict(cls, model: Any, rows: Any) -> Any:
        """Not asked of a PyTorch network: the library runs it itself, so `save_bundle` never calls this."""
        raise TypeError(
            "the library runs a PyTorch network itself, so it asks no trained_predict of its class"
        )

    @classmethod
    def unpack(cls, bundle: ArtifactBundle, device: str) -> Self:
        """The network and the preparation read back from the bundle, the network on `device` in evaluation
        mode. This runs the bundle's code: the bundle must be trusted."""
        import_bundle_code(bundle)
        weights = bundle.path_for(WEIGHTS)
        network = read_network(
            bundle.path_for(NETWORK),
            bundle.read_tensors(WEIGHTS, device=device),
            read_tensor_metadata(weights),
        )
        prepare = read_object(bundle.path_for(PREPARE))
        return cls(
            network.to(device).eval(),
            prepare,
            bundle.label_schema,
            device=device,
            **cls._keywords_from(bundle),
        )

    @classmethod
    def _keywords_from(cls, bundle: ArtifactBundle) -> dict[str, Any]:
        """What the constructor takes from the bundle besides the network, the preparation, the schema and the
        device: nothing, here; a classifier's reading of its outputs."""
        return {}

    @classmethod
    def load(  # type: ignore[override]
        cls,
        source: ArtifactBundle | ModelSource | str | os.PathLike[str],
        device: str | None = None,
        *,
        network: nn.Module | None = None,
        prepare: Callable[[list[Any]], Any] | None = None,
        trust_code: bool = False,
        verify: bool = True,
        check_example: bool = True,
        atol: float = LOAD_ATOL,
    ) -> Self:
        """The predictor of the bundle `source` names, on `device`, after it answered the bundle's example
        as the bundle did when it was written. `load_trusted_predictor(source)` does the same without the
        class at hand.

        The code comes from one of two places, and one must be given:

        - `network=` and `prepare=`: the network the service built (its layers, with any weights) and its
          preparation. The bundle's weights are placed in that network, which must have the same tensor names
          and shapes, and which is the object that is filled; nothing the bundle carries as code is read, so
          nothing needs to be trusted. If the preparation learned something in training (a vocabulary, a
          scaler), it has to be the same one.
        - `trust_code=True`: the bundle's own network and preparation are read, which runs its code, for a
          bundle from a source you trust, after its files matched their checksums.
        """
        if network is not None or prepare is not None:
            if network is None or prepare is None:
                raise ValueError(
                    "network= and prepare= come together: they are what the bundle's own code would have "
                    "built"
                )
            if trust_code:
                raise ValueError(
                    "trust_code=True runs the bundle's code, and network= and prepare= replace it: pass one "
                    "or the other"
                )
            _refuse_what_is_not_code(network, prepare)

            build = functools.partial(cls._from_objects, network=network, prepare=prepare)
            return cls._load_with(
                build, source, device, verify=verify, check_example=check_example, atol=atol
            )
        if not trust_code:
            raise TrustRequiredError(untrusted_message(source, cls.__name__))
        if not verify:
            raise ValueError(
                "trust_code=True needs verify=True: the bundle's code runs only after its files match "
                "their checksums"
            )
        return super().load(source, device, verify=verify, check_example=check_example, atol=atol)

    @classmethod
    def _from_objects(
        cls, bundle: ArtifactBundle, device: str, *, network: nn.Module, prepare: Callable[[list[Any]], Any]
    ) -> Self:
        """The predictor of a bundle already read, built from a network and a preparation the caller brought:
        the bundle's weights are placed in the network, and nothing the bundle carries as code is read."""
        if WEIGHTS not in bundle.manifest.artifacts:
            raise BundleError(
                f"the bundle at {bundle.root} keeps no weights for {cls.__name__} to place in your network",
                root=str(bundle.root),
            )
        cls._refuse_if_incomplete("loaded")
        cls._refuse_if_cannot_answer(bundle.label_schema)
        place_tensors(
            network,
            bundle.read_tensors(WEIGHTS, device=device),
            read_tensor_metadata(bundle.path_for(WEIGHTS)),
            must_fit=True,
        )
        predictor = cls(
            network.to(device).eval(),
            prepare,
            bundle.label_schema,
            device=device,
            **cls._keywords_from(bundle),
        )
        predictor.bundle = bundle
        return predictor

    @classmethod
    def _from_bundle(cls, bundle: ArtifactBundle, device: str) -> Self:
        """The predictor of a bundle already read and trusted, on `device`, without the example's check. Any
        bundle that keeps a network and its preparation is read."""
        if NETWORK not in bundle.manifest.artifacts or PREPARE not in bundle.manifest.artifacts:
            raise BundleError(
                f"the bundle at {bundle.root} keeps no network and preparation for {cls.__name__} to read",
                root=str(bundle.root),
            )
        cls._refuse_if_incomplete("loaded")
        cls._refuse_if_cannot_answer(bundle.label_schema)
        predictor = cls.unpack(bundle, device)
        predictor.bundle = bundle
        return predictor


def untrusted_message(source: Any, class_name: str = "TorchClassifier") -> str:
    """Why a bundle that keeps objects is not read without trust, and the two calls that read it: with trust,
    or with the code the caller brings, through the class that reads the bundle."""
    where = source.root if isinstance(source, ArtifactBundle) else source  # a Path has a `root` of its own
    return (
        f"the bundle at {where} keeps the network and its preparation as Python objects, and reading them "
        f'runs code. If you trust where it came from: load_trusted_predictor("{where}"). If not, '
        f'bring the code yourself: {class_name}.load("{where}", network=<your network>, '
        "prepare=<your preparation>)"
    )


def _refuse_what_is_not_code(network: Any, prepare: Any) -> None:
    """`network=` is a PyTorch module and `prepare=` a function; anything else fails later, far from here."""
    from torch import nn

    if not isinstance(network, nn.Module):
        raise TypeError(
            f"network= is the torch.nn.Module the bundle's weights go in; got {type(network).__name__}"
        )
    if not callable(prepare):
        raise TypeError(
            f"prepare= is the function that turns raw inputs into what the network takes; got {prepare!r}"
        )
