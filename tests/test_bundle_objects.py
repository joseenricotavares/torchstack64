"""Objects kept as they are, the network and the preparation, with the code they need: what they name is
found by writing them, the classes and functions of the notebook travel as a module written from the cells,
the project's packages as they are, and the network's tensors apart from its structure; each read back in a
fresh interpreter that has nothing but what was written.

The notebook is simulated the way IPython runs one: each cell is compiled from a file name the kernel keeps
in `linecache`, and every cell runs in one namespace named `__main__`.
"""

import builtins
import functools
import json
import linecache
import subprocess
import sys
import textwrap
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from conftest import import_package

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
nn = torch.nn

from torchstack64.artifacts.bundle import load_tensors, read_tensor_metadata, save_tensors  # noqa: E402
from torchstack64.artifacts.code import (  # noqa: E402
    ALIASES_KEY,
    NOTEBOOK_PREFIX,
    code_for_objects,
    distributions,
    place_tensors,
    read_network,
    read_object,
    references,
    tensors_set_aside,
    write_code,
)
from torchstack64.core import BundleError  # noqa: E402

pytestmark = pytest.mark.usefixtures("isolated_imports")

SENTIMENT = """
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.rnn import pack_padded_sequence


class SentimentLSTM(nn.Module):  # as reviews-semantics-dl writes it: packed sequences, a dropout
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, dropout=0.3, padding_idx=0):
        super().__init__()
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        lengths = (x != self.padding_idx).sum(dim=1).clamp(min=1)
        embedded = self.embedding(x)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.fc(self.dropout(torch.cat((hidden[-2], hidden[-1]), dim=1)))
"""

NOTEBOOK = (
    """
    import re

    import torch
    from torch import nn
    """,
    """
    class Residual(nn.Module):
        def __init__(self, width=8):
            super().__init__()
            self.inp = nn.Linear(4, width)
            self.block = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            self.out = nn.Linear(width, 3)
            self.temperature = 1.0  # set after training, outside any argument

        def forward(self, x):
            hidden = self.inp(x)
            return self.out(hidden + self.block(hidden)) / self.temperature
    """,
    """
    class Vocabulary:
        def __init__(self):
            self.ids = {"<pad>": 0, "<unk>": 1}

        def fit(self, texts):
            for text in texts:
                for word in re.findall(r"\\w+", text.lower()):
                    self.ids.setdefault(word, len(self.ids))
            return self


    def encode(texts, vocabulary, width=6):
        rows = [[vocabulary.ids.get(w, 1) for w in re.findall(r"\\w+", t.lower())][:width] for t in texts]
        return torch.tensor([row + [0] * (width - len(row)) for row in rows])
    """,
)


@pytest.fixture
def cells() -> Iterator[Any]:
    """Runs cells as a notebook kernel would, and forgets them afterwards."""
    names: list[str] = []
    namespace: dict[str, Any] = {"__name__": "__main__", "__builtins__": builtins}

    def run(*texts: str) -> dict[str, Any]:
        for text in texts:
            source = textwrap.dedent(text).lstrip("\n")
            filename = f"<cell-{uuid.uuid4().hex[:12]}>"
            linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
            names.append(filename)
            exec(compile(source, filename, "exec"), namespace)
        return namespace

    yield run
    for filename in names:
        linecache.cache.pop(filename, None)


def write(folder: Path, objects: dict[str, Any], *, network: Any = None) -> dict[str, Any]:
    """Writes `objects` (and `network`, its tensors apart) the way a bundle does, in `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    everything = dict(objects)
    with tensors_set_aside(network) if network is not None else _nothing() as tensors:
        if network is not None:
            everything["network"] = network
        code = code_for_objects(everything, installed=distributions())
        for name, value in everything.items():
            (folder / f"{name}.pt").write_bytes(code.pickled(value))
    if network is not None:
        save_tensors(folder / "weights.safetensors", tensors.tensors, metadata=tensors.metadata())
    if code.code is not None:
        write_code(code.code, folder)
    return {"code": code, "tensors": tensors}


class _nothing:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


READ = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("code").resolve()))
import torch
from torchstack64.artifacts.bundle import load_tensors, read_tensor_metadata
from torchstack64.artifacts.code import read_network, read_object

objects = {}
if Path("weights.safetensors").exists():
    objects["network"] = read_network(
        Path("network.pt"), load_tensors("weights.safetensors"), read_tensor_metadata("weights.safetensors")
    ).eval()
for path in Path(".").glob("*.pt"):
    if path.stem not in ("network", "inputs", "answers"):
        objects[path.stem] = read_object(path)
inputs = torch.load("inputs.pt")
answers = {}
with torch.no_grad():
    for name, value in inputs.items():
        answers[name] = objects[name](value) if name in objects else None
torch.save(answers, "answers.pt")
print(json.dumps(sorted(type(o).__module__ + "." + type(o).__qualname__ for o in objects.values())))
"""


def read_fresh(folder: Path, inputs: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Reads the objects in `folder` in a fresh interpreter (`-I`, started there), calls each one on its
    inputs, and returns the answers and the types read."""
    torch.save(inputs, folder / "inputs.pt")
    done = subprocess.run(
        [sys.executable, "-I", "-c", READ], cwd=folder, capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return torch.load(folder / "answers.pt"), json.loads(done.stdout.strip().splitlines()[-1])


# -- what the objects name -----------------------------------------------------------------------------------


def test_what_an_object_names_is_found_by_writing_it(cells) -> None:
    namespace = cells(*NOTEBOOK)
    residual = namespace["Residual"]()
    assert namespace["Residual"] in references(residual)
    assert {torch.nn.Linear, torch.nn.Sequential} <= set(references(residual))
    vocabulary = namespace["Vocabulary"]().fit(["a fine movie"])
    found = references(functools.partial(namespace["encode"], vocabulary=vocabulary))
    assert namespace["encode"] in found and namespace["Vocabulary"] in found
    plain = references(nn.Sequential(nn.Linear(4, 2), nn.ReLU()))
    assert all(value.__module__ != "__main__" for value in plain)


def test_a_lambda_or_a_function_made_inside_another_cannot_travel() -> None:
    def make():
        def inner(rows):
            return rows

        return inner

    with pytest.raises(
        BundleError, match="the preparation cannot travel in a bundle: it is, or holds, a lambda"
    ):
        references(lambda rows: rows, role="the preparation")
    with pytest.raises(BundleError, match="make.<locals>.inner is defined inside a function"):
        references(functools.partial(make(), 1), role="the preparation")
    with pytest.raises(BundleError, match="the network cannot be written: .* must be picklable"):
        references({"rows": (n for n in range(3))}, role="the network")


def test_objects_of_installed_libraries_carry_no_code_and_ask_for_the_library() -> None:
    code = code_for_objects({"network": nn.Sequential(nn.Linear(4, 2))}, installed=distributions())
    assert code.code is None and code.module is None and code.main == ()
    assert "torch" in code.requires


# -- written, and read back elsewhere ------------------------------------------------------------------------


def test_a_network_and_a_preparation_of_the_notebook_travel_as_a_module_and_answer_the_same(
    cells, tmp_path
) -> None:
    namespace = cells(*NOTEBOOK)
    torch.manual_seed(0)
    network = namespace["Residual"]().eval()
    network.temperature = 2.5  # a value outside the weights travels with the structure
    vocabulary = namespace["Vocabulary"]().fit(["a fine movie", "an awful plot"])
    prepare = functools.partial(namespace["encode"], vocabulary=vocabulary)
    written = write(tmp_path / "bundle", {"prepare": prepare}, network=network)

    code = written["code"]
    assert code.module.startswith(NOTEBOOK_PREFIX) and set(code.code.modules) == {code.module}
    text = code.code.modules[code.module]
    assert "class Residual(nn.Module):" in text and "class Vocabulary:" in text and "def encode(" in text
    assert namespace["Residual"].__module__ == "__main__"  # given back after the writing

    x = torch.randn(5, 4, generator=torch.Generator().manual_seed(1))
    texts = ["a fine plot", "an unknown word"]
    answers, types = read_fresh(tmp_path / "bundle", {"network": x, "prepare": texts})
    with torch.no_grad():
        assert torch.equal(answers["network"], network(x))
    assert torch.equal(answers["prepare"], prepare(texts))
    assert f"{code.module}.Residual" in types and "functools.partial" in types


def test_the_reviews_semantics_lstm_travels_with_its_package_as_it_is(tmp_path) -> None:
    name = f"paradigms_{uuid.uuid4().hex[:8]}"
    package = import_package(tmp_path / "src", name, {"model.py": SENTIMENT})
    model = __import__(f"{name}.model", fromlist=["SentimentLSTM"])
    torch.manual_seed(0)
    network = model.SentimentLSTM(30, 8, 6, 5, dropout=0.5).eval()
    written = write(tmp_path / "bundle", {}, network=network)

    code = written["code"]
    assert code.code.paths == (Path(package.__path__[0]).resolve(),) and code.module is None
    assert (tmp_path / "bundle" / "code" / name / "model.py").is_file()
    ids = torch.tensor([[3, 4, 5, 0, 0], [7, 8, 0, 0, 0], [9, 10, 11, 12, 13]])
    answers, types = read_fresh(tmp_path / "bundle", {"network": ids})
    with torch.no_grad():
        assert torch.allclose(answers["network"], network(ids), atol=1e-6)
    assert types == [f"{name}.model.SentimentLSTM"]


# -- the network's tensors, apart from its structure ---------------------------------------------------------


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 4)
        self.head = nn.Linear(4, 10, bias=False)
        self.head.weight = self.embed.weight  # one tensor under two names, as a language model ties them
        self.register_buffer("positions", torch.arange(10), persistent=False)  # left out of state_dict

    def forward(self, ids):
        return self.head(self.embed(ids)) + self.positions[: ids.shape[1]].float().sum()


def test_the_tensors_are_set_aside_and_put_back_the_same_objects() -> None:
    torch.manual_seed(0)
    network = Tied()
    before = {name: tensor for name, tensor in network.named_parameters(remove_duplicate=False)}
    with tensors_set_aside(network) as tensors:
        assert all(tensor.is_meta for tensor in network.parameters())
        assert network.head.weight is network.embed.weight  # still one tensor, now empty
        assert set(tensors.tensors) == {"embed.weight", "positions"}
        assert tensors.aliases == {"head.weight": "embed.weight"}
    after = dict(network.named_parameters(remove_duplicate=False))
    assert all(after[name] is tensor for name, tensor in before.items())
    with pytest.raises(RuntimeError, match="boom"), tensors_set_aside(network):
        raise RuntimeError("boom")
    assert not any(tensor.is_meta for tensor in network.parameters())


def test_tied_weights_and_buffers_outside_the_state_dict_come_back(tmp_path) -> None:
    torch.manual_seed(0)
    network = Tied().eval()
    with tensors_set_aside(network) as tensors:
        structure = code_for_objects({"network": network}, installed=distributions()).pickled(network)
    (tmp_path / "network.pt").write_bytes(structure)
    save_tensors(tmp_path / "weights.safetensors", tensors.tensors, metadata=tensors.metadata())
    assert json.loads(read_tensor_metadata(tmp_path / "weights.safetensors")[ALIASES_KEY]) == {
        "head.weight": "embed.weight"
    }
    back = read_network(
        tmp_path / "network.pt",
        load_tensors(tmp_path / "weights.safetensors"),
        read_tensor_metadata(tmp_path / "weights.safetensors"),
    ).eval()
    assert back.head.weight is back.embed.weight  # tied again
    assert torch.equal(back.positions, torch.arange(10)) and "positions" not in back.state_dict()
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        assert torch.equal(back(ids), network(ids))


def _saved_weights(tmp_path, network):
    """What a bundle keeps of `network`'s tensors: the tensors by name, and the file's metadata."""
    with tensors_set_aside(network) as tensors:
        pass
    save_tensors(tmp_path / "weights.safetensors", tensors.tensors, metadata=tensors.metadata())
    return load_tensors(tmp_path / "weights.safetensors"), read_tensor_metadata(
        tmp_path / "weights.safetensors"
    )


def test_weights_are_placed_in_a_network_somebody_else_built(tmp_path) -> None:
    torch.manual_seed(0)
    saved = Tied().eval()
    weights, metadata = _saved_weights(tmp_path, saved)
    torch.manual_seed(1)
    theirs = Tied().eval()  # the same code, other numbers
    place_tensors(theirs, weights, metadata, must_fit=True)
    assert theirs.head.weight is theirs.embed.weight  # tied as the bundle wrote it
    assert torch.equal(theirs.embed.weight, saved.embed.weight)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        assert torch.equal(theirs(ids), saved(ids))


def test_a_network_that_does_not_fit_the_weights_is_refused_naming_what_differs_and_left_alone(
    tmp_path,
) -> None:
    torch.manual_seed(0)
    weights, metadata = _saved_weights(tmp_path, nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2)))

    wider = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2))
    before = {name: tensor.clone() for name, tensor in wider.state_dict().items()}
    with pytest.raises(BundleError, match="does not fit the bundle's weights") as caught:
        place_tensors(wider, weights, metadata, must_fit=True)
    assert "0.weight is (3, 4) in the bundle and (5, 4) in your network" in str(caught.value)
    assert all(
        torch.equal(wider.state_dict()[name], tensor) for name, tensor in before.items()
    )  # nothing moved

    renamed = nn.Sequential()
    renamed.add_module("first", nn.Linear(4, 3))
    renamed.add_module("act", nn.ReLU())
    renamed.add_module("last", nn.Linear(3, 2))
    with pytest.raises(BundleError) as caught:
        place_tensors(renamed, weights, metadata, must_fit=True)
    message = str(caught.value)
    assert "first.weight is in your network and not in the bundle" in message
    assert "0.weight is in the bundle and not in your network" in message
    assert caught.value.context["only_in_network"][0] == "first.bias"

    many = nn.ModuleDict({f"x{n}": nn.Linear(2, 2) for n in range(4)})  # eight names the bundle lacks
    with pytest.raises(BundleError, match="and 3 more like these"):
        place_tensors(many, weights, metadata, must_fit=True)


def test_a_network_tied_otherwise_than_the_bundle_takes_the_bundles_way(tmp_path) -> None:
    torch.manual_seed(0)
    saved = Tied().eval()
    weights, metadata = _saved_weights(tmp_path, saved)
    untied = Tied().eval()
    untied.head.weight = nn.Parameter(torch.randn(10, 4))  # the service forgot to tie them
    place_tensors(untied, weights, metadata, must_fit=True)
    assert untied.head.weight is untied.embed.weight
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        assert torch.equal(untied(ids), saved(ids))


def test_a_structure_with_a_place_no_tensor_fills_is_refused(tmp_path) -> None:
    network = nn.Sequential(nn.Linear(4, 2))
    with tensors_set_aside(network) as tensors:
        structure = code_for_objects({"network": network}, installed=distributions()).pickled(network)
    (tmp_path / "network.pt").write_bytes(structure)
    with pytest.raises(BundleError, match="leave places of the network empty: \\['0.bias'\\]"):
        read_network(tmp_path / "network.pt", {"0.weight": tensors.tensors["0.weight"]}, {})
    with pytest.raises(BundleError, match="name tensors the network does not have: \\['0.gamma'\\]"):
        read_network(tmp_path / "network.pt", {**tensors.tensors, "0.gamma": torch.zeros(1)}, {})
    (tmp_path / "other.pt").write_bytes(code_for_objects({}, installed={}).pickled({"not": "a network"}))
    with pytest.raises(BundleError, match="holds a dict, not a network"):
        read_network(tmp_path / "other.pt", {}, {})
    assert read_object(tmp_path / "other.pt") == {"not": "a network"}
