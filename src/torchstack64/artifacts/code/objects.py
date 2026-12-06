"""Objects a bundle keeps as they are, the trained network and the preparation, with the code they need.

A trained network is an object: its structure (the layers, their sizes, a dropout's rate, a temperature set
after training) and its weights. A preparation is an object too: a function, or one that holds what it
learned from the training data (a vocabulary, a tokenizer). Python writes an object with `pickle` (here
through `torch.save`): the object's own data, and, for each class and function it is made of, only a
reference by name, such as "the class `Residual` of the module `__main__`". Reading it back imports each of
those names. So the code behind the names has to travel with the object, or be installed where it is read:

- a class or function of the notebook (`__main__`) is written as a module of the bundle, from the cells
  that defined it (`notebook.py`), and the object is written naming that module instead of `__main__`,
  which in a service is another program;
- one from the project's own package on disk travels with that package (`inspection.project_package`);
- one from an installed library (PyTorch, transformers) is not copied: the manifest's `requires` asks the
  service to install it, at the version that wrote the bundle.

The network is written in two files: its structure, with every tensor replaced by an empty one on PyTorch's
`meta` device, and every tensor in safetensors, by name, its parameters and all its buffers, those the
`state_dict` leaves out included. Weights read from safetensors never run code, a service that does not
read pickles at all can still take them, and a tensor shared by two names (tied embeddings) is written once,
with the other name in the file's metadata.

Reading the structure or the preparation back runs code: unpickling imports and calls what the object
names. A loader does it only for a bundle it was told to trust.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pickle
import sys
import types
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torchstack64.artifacts.code.copy import LIBRARY, BundleCode
from torchstack64.artifacts.code.inspection import (
    Distributions,
    Origin,
    imports_in_source,
    local_modules,
    origin,
    project_package,
    report_code,
    requirements,
)
from torchstack64.artifacts.code.notebook import export_module
from torchstack64.core import BundleError

NOTEBOOK_PREFIX = "notebook_"
ALIASES_KEY = "torchstack64.aliases"  # the safetensors metadata that names the tensors shared by two names
_MAIN = "__main__"
_LAMBDA = "<lambda>"


@dataclass(frozen=True, slots=True)
class ObjectCode:
    """What a set of objects needs to be read back in another program.

    - `code`: the project's own code to carry: the module written from the notebook, the project's
      packages; `None` when everything comes from installed libraries.
    - `requires`: the installed distributions the objects name, with the versions installed here.
    - `module`: the name of the module written from the notebook, or `None`.
    - `main`: the classes and functions of the notebook that module defines, whose references the
      objects are written with.
    """

    code: BundleCode | None
    requires: dict[str, str]
    module: str | None
    main: tuple[Any, ...]

    def pickled(self, value: Any) -> bytes:
        """`value` written by `torch.save`, every class and function of the notebook named as one of
        `module`, the module the bundle carries, instead of `__main__`."""
        import torch

        buffer = io.BytesIO()
        with _named_from(self.main, self.module):
            torch.save(value, buffer)
        return buffer.getvalue()

    def where(self, cls: type) -> str:
        """The module a class is imported from in the bundle: the notebook's module for a class of the
        notebook, its own module otherwise."""
        if cls.__module__ == _MAIN:
            assert self.module is not None, "a class of the notebook is in the module written for it"
            return self.module
        return cls.__module__


def code_for_objects(
    objects: Mapping[str, Any], *, installed: Distributions, classes: Sequence[type] = ()
) -> ObjectCode:
    """The code and the distributions `objects` need to be read back elsewhere, found by writing them once
    and noting every class and function they name; `classes` adds classes to carry (a predictor class of
    the project's own, which reads the bundle).

    Refuses, before anything is written, what a service could not import by name: a lambda, a function or a
    class made inside another function, and a name of the notebook whose code cannot be written.
    """
    found: dict[int, Any] = {}
    for role, value in objects.items():
        for named in references(value, role=role):
            found.setdefault(id(named), named)
    for cls in classes:
        found.setdefault(id(cls), cls)
    main = tuple(named for named in found.values() if named.__module__ == _MAIN)
    tops = {named.__module__.split(".")[0] for named in found.values() if named.__module__ != _MAIN}
    tops.discard(LIBRARY)  # the library reads every bundle: it is installed wherever one is read
    paths: list[Path] = []
    missing: list[str] = []
    installed_names: set[str] = set()
    for top in sorted(tops):
        kind, _ = origin(top, installed=installed)
        if kind is Origin.LOCAL:
            carried, absent = project_package(top, installed=installed)
            paths.extend(path for path in carried if path not in paths)
            missing.extend(absent)
        elif kind is Origin.INSTALLED:
            installed_names.add(top)
        elif kind is Origin.MISSING and top != LIBRARY:
            missing.append(top)
    modules: dict[str, str] = {}
    module = None
    if main:
        text = export_module(*main)
        module = NOTEBOOK_PREFIX + hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
        modules[module] = text
        carried, absent = local_modules(imports_in_source(text), installed=installed, own={module})
        paths.extend(path for path in carried if path not in paths)
        missing.extend(absent)
    code = BundleCode(paths, modules=modules) if paths or modules else None
    owner = ", ".join(sorted(objects))
    if code is not None:
        report_code(code, sorted(set(missing)), owner=owner)
    return ObjectCode(code, requirements(installed_names, installed), module, main)


def references(value: Any, *, role: str = "the object") -> list[Any]:
    """Every class and function `value` names when it is written, as pickling it would, in the order
    found; a lambda or a function made inside another is refused, naming `role`."""
    import torch

    seen: list[Any] = []
    refused: list[str] = []
    made: list[_Recording] = []

    class Noted(_Recording):  # torch.save subclasses pickle_module.Pickler: it must be a class
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.seen, self.refused = seen, refused
            made.append(self)

    recording = types.ModuleType("torchstack64_recording_pickle")
    vars(recording).update({name: getattr(pickle, name) for name in dir(pickle) if not name.startswith("__")})
    recording.Pickler = Noted  # type: ignore[attr-defined]
    try:
        torch.save(value, io.BytesIO(), pickle_module=recording)
    except (pickle.PicklingError, TypeError, AttributeError) as error:
        if refused:
            raise BundleError(f"{role} cannot travel in a bundle: {refused[0]}", refused=refused) from None
        raise BundleError(
            f"{role} cannot be written: {error}. An object a bundle keeps is written with pickle, so what it "
            "holds must be picklable (no open file, no lock, no generator)",
            role=role,
        ) from error
    if refused:
        raise BundleError(f"{role} cannot travel in a bundle: {refused[0]}", refused=refused)
    return seen


class _Recording(pickle.Pickler):
    """A pickler that notes every class and function it writes by name, and refuses the ones a service could
    not import by name. It only looks: each name is written as a stand-in, so a name this process could not
    look up (a class of a notebook simulated in a test) is still noted, and the rest of the object, its data,
    is written as pickle writes it, so what cannot be pickled at all is found too."""

    seen: list[Any]
    refused: list[str]

    def reducer_override(self, obj: Any) -> Any:
        if not isinstance(obj, type | types.FunctionType) or obj is _named or obj.__module__ == "builtins":
            return NotImplemented
        name = getattr(obj, "__qualname__", "")
        if name == _LAMBDA or name.endswith("." + _LAMBDA):
            self.refused.append(
                "it is, or holds, a lambda, which has no name a service could import it by: write it "
                "with def, at the top of a cell or a module"
            )
        elif "<locals>" in name:
            self.refused.append(
                f"{name} is defined inside a function: define it at the top of a cell or a module, so a "
                "service can import it by name"
            )
        elif all(obj is not known for known in self.seen):
            self.seen.append(obj)
        return _named, (f"{obj.__module__}.{name}",)


def _named(name: str) -> str:
    """What a class or function is written as while `references` looks for names: its name, nothing more."""
    return name


@contextlib.contextmanager
def _named_from(main: Sequence[Any], module: str | None) -> Iterator[None]:
    """For the time of the block, the classes and functions of the notebook say they come from `module`, a
    module that holds them, so pickle writes them under that name; everything goes back after it."""
    if not main:
        yield
        return
    assert module is not None
    stand_in = types.ModuleType(module)
    for named in main:
        setattr(stand_in, named.__name__, named)
    previous = sys.modules.get(module)
    saved = {id(named): named.__module__ for named in main}
    sys.modules[module] = stand_in
    try:
        for named in main:
            named.__module__ = module
        yield
    finally:
        for named in main:
            named.__module__ = saved[id(named)]
        if previous is None:
            sys.modules.pop(module, None)
        else:
            sys.modules[module] = previous


# -- the network: the structure and the tensors, apart ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NetworkTensors:
    """The tensors of a network by name, each written once, and the other names of a tensor shared by two."""

    tensors: dict[str, Any]
    aliases: dict[str, str]

    def metadata(self) -> dict[str, str]:
        """What the safetensors file keeps beside the tensors: the shared names."""
        return {ALIASES_KEY: json.dumps(self.aliases, sort_keys=True)} if self.aliases else {}


@contextlib.contextmanager
def tensors_set_aside(network: Any) -> Iterator[NetworkTensors]:
    """For the time of the block, every parameter and buffer of `network` is an empty tensor of the same
    shape and type on PyTorch's `meta` device, so the network can be written without its weights; the
    tensors are handed to the block, and put back after it, the same objects, whatever happens.

    A tensor shared by two names stays shared: both names hold the same empty tensor, and the second one is
    an alias of the first. Nothing is copied: the weights are in memory once.
    """
    import torch
    from torch import nn

    places = list(_tensor_places(network))
    first: dict[int, str] = {}
    tensors: dict[str, Any] = {}
    aliases: dict[str, str] = {}
    empty: dict[int, Any] = {}
    for name, _, _, tensor, is_parameter in places:
        key = id(tensor)
        if key in first:
            aliases[name] = first[key]
            continue
        first[key] = name
        tensors[name] = tensor
        stand_in = torch.empty_like(tensor, device="meta")
        empty[key] = nn.Parameter(stand_in, requires_grad=tensor.requires_grad) if is_parameter else stand_in
    try:
        for _, owner, leaf, tensor, _ in places:
            setattr(owner, leaf, empty[id(tensor)])
        yield NetworkTensors(tensors, aliases)
    finally:
        for _, owner, leaf, tensor, _ in places:
            setattr(owner, leaf, tensor)


def _tensor_places(network: Any) -> Iterator[tuple[str, Any, str, Any, bool]]:
    """Every parameter and buffer of `network`, shared ones under each of their names: the full name, the
    module that holds it, its name there, the tensor, and whether it is a parameter."""
    for owner_name, owner in network.named_modules(remove_duplicate=False):
        for leaf, tensor in list(owner._parameters.items()):
            if tensor is not None:
                yield (f"{owner_name}.{leaf}" if owner_name else leaf), owner, leaf, tensor, True
        for leaf, tensor in list(owner._buffers.items()):
            if tensor is not None:
                yield (f"{owner_name}.{leaf}" if owner_name else leaf), owner, leaf, tensor, False


def read_object(path: Path, *, on_cpu: bool = True) -> Any:
    """An object written by `ObjectCode.pickled`, its tensors on the CPU (`on_cpu=False` leaves them where
    they were written: the empty ones of a network's structure stay empty). This runs code: the bundle must
    be trusted, and its code already importable (`importing.import_bundle_code`)."""
    import torch

    with path.open("rb") as handle:
        return torch.load(handle, map_location="cpu" if on_cpu else None, weights_only=False)


def read_network(structure: Path, tensors: Mapping[str, Any], metadata: Mapping[str, str]) -> Any:
    """The network written by `tensors_set_aside` and `ObjectCode.pickled`: its structure read back, and
    each tensor put in its place, the shared ones shared again. Refuses a structure with a place no tensor
    filled. This runs code, as `read_object` does."""
    import torch
    from torch import nn

    network = read_object(structure, on_cpu=False)
    if not isinstance(network, nn.Module):
        raise BundleError(f"{structure.name} holds a {type(network).__name__}, not a network")
    place_tensors(network, tensors, metadata)
    empty = sorted(
        name
        for name, owner, leaf, _, _ in _tensor_places(network)
        if isinstance(getattr(owner, leaf), torch.Tensor) and getattr(owner, leaf).is_meta
    )
    if empty:
        raise BundleError(f"the bundle's weights leave places of the network empty: {empty[:5]}", empty=empty)
    return network


def place_tensors(
    network: Any, tensors: Mapping[str, Any], metadata: Mapping[str, str], *, must_fit: bool = False
) -> None:
    """Puts each tensor of a bundle's weights in its place in `network`, by name, and shares again the
    tensors the bundle wrote once for two names.

    The network keeps what the bundle says: the tensors' values and types, and which names share one tensor.
    With `must_fit=True`, for a network somebody else built, the names (both ways) and the shapes are checked
    first, and a network that does not fit is refused, naming what differs, before anything is changed: a
    network of another shape would otherwise take the bundle's weights and quietly become the bundle's
    network, while the code that built it says something else.
    """
    from torch import nn

    places = {
        name: (owner, leaf, is_parameter) for name, owner, leaf, _, is_parameter in _tensor_places(network)
    }
    aliases = json.loads(metadata.get(ALIASES_KEY, "{}"))
    if must_fit:
        _refuse_a_network_that_does_not_fit(places, tensors, aliases)
    unknown = sorted((set(tensors) | set(aliases) | set(aliases.values())) - set(places))
    if unknown:
        raise BundleError(f"the weights name tensors the network does not have: {unknown[:5]}")
    for name, tensor in tensors.items():
        owner, leaf, is_parameter = places[name]
        old = getattr(owner, leaf)
        value = nn.Parameter(tensor, requires_grad=old.requires_grad) if is_parameter else tensor
        setattr(owner, leaf, value)
    for name, target in aliases.items():
        owner, leaf, _ = places[name]
        target_owner, target_leaf, _ = places[target]
        setattr(owner, leaf, getattr(target_owner, target_leaf))


def _refuse_a_network_that_does_not_fit(
    places: Mapping[str, tuple[Any, str, bool]], tensors: Mapping[str, Any], aliases: Mapping[str, str]
) -> None:
    """The names the network and the bundle do not share, and the tensors whose shapes differ."""
    given = set(tensors) | set(aliases)
    own_only = sorted(set(places) - given)
    bundle_only = sorted(given - set(places))
    shapes: list[str] = []
    for name in sorted(set(places) & given):
        owner, leaf, _ = places[name]
        theirs = tensors[aliases.get(name, name)]
        ours = getattr(owner, leaf)
        if tuple(ours.shape) != tuple(theirs.shape):
            shapes.append(
                f"{name} is {tuple(theirs.shape)} in the bundle and {tuple(ours.shape)} in your network"
            )
    if not (own_only or bundle_only or shapes):
        return
    parts = [
        *_listed(shapes),
        *_listed([f"{name} is in your network and not in the bundle" for name in own_only]),
        *_listed([f"{name} is in the bundle and not in your network" for name in bundle_only]),
    ]
    raise BundleError(
        "the network you passed does not fit the bundle's weights: " + "; ".join(parts),
        shapes=shapes,
        only_in_network=own_only,
        only_in_bundle=bundle_only,
    )


def _listed(lines: list[str]) -> list[str]:
    """At most five of `lines`, and how many more there are."""
    shown = lines[:5]
    if len(lines) > 5:
        shown.append(f"and {len(lines) - 5} more like these")
    return shown
