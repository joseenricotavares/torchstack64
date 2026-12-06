"""The silent failures of serving a trained model, each one either impossible on the way the data and the
network travel now, or refused by the proof that is there for it.

A silent failure is a bundle that loads, answers every request, and answers differently from the model that
was trained, with nothing raising an error. Each case below was measured in tabular data, images, text,
regression and the library's own training, in a small network trained here with the library's trainer.

- **Impossible on the data's way.** The preparation and the classes are given once, to the `LabeledData`
  training uses, and travel from there: a second preparation, or a second order of the classes, can only
  come from someone who prepared the data another way and says what training fed (`prepared=`,
  `targets=`), and that is refused when the data is made, before any training.
- **Impossible since the network travels as it is.** Nothing is rebuilt from code: a value set on the network
  after it was made travels with it.
- **Still refused by a proof**, when the bundle is saved: what is wrong with the model or the preparation
  themselves (randomness left on, an answer that depends on the call, outputs read twice, the units of a
  regression).
- **Caught only where the bundle is served**: a value kept outside the objects, in a global of a module,
  is what the training process holds and the bundle does not; the check every load makes refuses it.

The controls are the same models served right, and each one must save with every proof passed.
"""

import importlib
import random
import uuid

import pytest
from conftest import import_package

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")
pytest.importorskip("safetensors")
datasets = pytest.importorskip("sklearn.datasets")
nn = torch.nn

from bundle_checks import check_bundle_code  # noqa: E402

from torchstack64 import LabeledData, LabelSchema, save_bundle  # noqa: E402
from torchstack64.artifacts import ProofError, TorchClassifier, load_trusted_predictor  # noqa: E402
from torchstack64.training import FitConfig, OptimConfig, SupervisedTask, Trainer  # noqa: E402

pytestmark = pytest.mark.usefixtures("isolated_imports")

MODELS = """
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from torchstack64.artifacts import TorchPredictor

POSITIVE = ["good", "great", "fine", "nice", "happy", "superb"]
NEGATIVE = ["bad", "awful", "poor", "sad", "angry", "dull"]
NEUTRAL = ["the", "a", "movie", "was", "really", "and", "it", "very", "plot", "actors", "so", "quite"]
VOCAB = {"<pad>": 0, "<unk>": 1, **{word: n + 2 for n, word in enumerate(POSITIVE + NEGATIVE + NEUTRAL)}}


def tokenize(texts, *, lower=True, max_len=40, pad="right", mask=True, sort=False):
    rows = [[VOCAB.get(word, 1) for word in (t.lower() if lower else t).split()[:max_len]] for t in texts]
    if sort:  # sorted by length for speed, and never put back in order
        rows = sorted(rows, key=len, reverse=True)
    width = max(len(row) for row in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    attention = torch.zeros(len(rows), width, dtype=torch.long)
    for n, row in enumerate(rows):
        where = slice(0, len(row)) if pad == "right" else slice(width - len(row), width)
        ids[n, where], attention[n, where] = torch.tensor(row, dtype=torch.long), 1
    return {"ids": ids, "mask": attention} if mask else {"ids": ids}


def tokenize_left(texts):
    return tokenize(texts, pad="left")


def tokenize_cased(texts):
    return tokenize(texts, lower=False)


def tokenize_cut(texts):
    return tokenize(texts, max_len=8)


def tokenize_unmasked(texts):
    return tokenize(texts, mask=False)


def tokenize_sorted(texts):
    return tokenize(texts, sort=True)


WORDS = {"<pad>": 0, "<unk>": 1}  # a vocabulary a notebook fills at run time, in a global of the module


def fill_words(texts):
    for text in texts:
        for word in re.findall(r"\\w+", text.lower()):
            WORDS.setdefault(word, len(WORDS))


def tokenize_with_words(texts):
    rows = [[WORDS.get(word, 1) for word in re.findall(r"\\w+", t.lower())][:40] for t in texts]
    width = max(len(row) for row in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    for n, row in enumerate(rows):
        ids[n, : len(row)] = torch.tensor(row, dtype=torch.long)
    return {"ids": ids, "mask": (ids > 0).long()}


def pixels(images):
    return np.asarray(images, dtype="float32").reshape(len(images), 64) / 16.0


def pixels_not_scaled(images):
    return np.asarray(images, dtype="float32").reshape(len(images), 64)  # the / 16 forgotten


def grids(images):
    return np.asarray(images, dtype="float32").reshape(len(images), 1, 8, 8) / 16.0


def grids_not_scaled(images):
    return np.asarray(images, dtype="float32").reshape(len(images), 1, 8, 8)


def grids_transposed(images):
    return grids(np.asarray(images).transpose(0, 2, 1))  # rows and columns swapped


def channels(images):
    return np.asarray(images, dtype="float32")


def channels_bgr(images):
    return np.ascontiguousarray(np.asarray(images, dtype="float32")[:, ::-1])  # BGR, not RGB


def rows(values):
    return np.asarray(values, dtype="float32")


class Scaler:
    \"\"\"The training rows' mean and scale, learned once and kept as the preparation's own state.\"\"\"

    def __init__(self, training_rows):
        found = np.asarray(training_rows, dtype="float64")
        self.mean, self.scale = found.mean(0), found.std(0)

    def __call__(self, values):
        return ((np.asarray(values, dtype="float64") - self.mean) / self.scale).astype("float32")


class Reversed(Scaler):
    def __call__(self, values):
        return super().__call__(np.asarray(values)[:, ::-1])  # the columns in another order


def refit(values):
    values = np.asarray(values, dtype="float64")
    return ((values - values.mean(0)) / (values.std(0) + 1e-12)).astype("float32")  # fitted on the call


def not_scaled(values):
    return np.asarray(values, dtype="float32")


def mlp(hidden=32, inputs=64, classes=10):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, classes))


def sigmoid_mlp(hidden=16, inputs=30):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, 1), nn.Sigmoid())


class CNN(nn.Module):
    def __init__(self, channels=8, colours=1, classes=10):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(colours, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Dropout(0.3), nn.Linear(4 * channels, classes),
        )

    def forward(self, x):
        return self.body(x)


class Calibrated(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp()
        self.temperature = 1.0

    def forward(self, x):
        return self.net(x) / self.temperature


class FunctionalDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp()

    def forward(self, x):
        hidden = F.dropout(self.net[1](self.net[0](x)), 0.3)  # without training=self.training
        return self.net[3](hidden)


class BatchStats(CNN):
    def forward(self, x):
        self.body[1].train()  # left in training mode: each request normalized by its own statistics
        return self.body(x)


class EndsInSoftmax(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp()

    def forward(self, x):
        return self.net(x).softmax(dim=1)


class Bag(nn.Module):
    def __init__(self, vocab=len(VOCAB), dim=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=0)
        self.out = nn.Linear(dim, 2)

    def forward(self, ids, mask=None):
        embedded = self.emb(ids)
        if mask is None:
            return self.out(embedded.mean(1))  # the mean over the padding too
        weights = mask.unsqueeze(-1).float()
        return self.out((embedded * weights).sum(1) / weights.sum(1).clamp(min=1))


class LastState(nn.Module):
    def __init__(self, vocab=len(VOCAB), dim=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=0)
        self.rnn = nn.GRU(dim, 16, batch_first=True)
        self.out = nn.Linear(16, 2)

    def forward(self, ids, mask=None):
        states, _ = self.rnn(self.emb(ids))
        return self.out(states[:, -1])  # the last position, through every padding before it


class Packed(LastState):
    def forward(self, ids, mask):
        lengths = mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(ids), lengths, batch_first=True, enforce_sorted=False
        )
        _, last = self.rnn(packed)
        return self.out(last[-1])


class Masked(nn.Module):
    def __init__(self, vocab=len(VOCAB), dim=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=0)
        layer = nn.TransformerEncoderLayer(dim, 2, 32, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.out = nn.Linear(dim, 2)

    def forward(self, ids, mask):
        hidden = self.enc(self.emb(ids), src_key_padding_mask=mask == 0)
        weights = mask.unsqueeze(-1).float()
        return self.out((hidden * weights).sum(1) / weights.sum(1).clamp(min=1))


class OneLogit(TorchPredictor[list[float], int]):
    def predict_proba(self, values):
        return self.forward(self.prepare(values)).softmax(dim=1).tolist()  # a softmax over one column

    def predict(self, values):
        return [int(np.argmax(row)) for row in self.predict_proba(values)]


class Progression(TorchPredictor[list[float], float]):
    def predict(self, values):
        return self.forward(self.prepare(values)).squeeze(1).tolist()  # standardized, as the loss saw it
"""

EVERY = {"determinism", "preparation", "round_trip", "outputs", "batch", "contract", "labels"}
DIGITS = LabelSchema.of(range(10))
SENTIMENT = LabelSchema.of(["neg", "pos"], threshold=0.5)
BINARY = LabelSchema.of([0, 1], threshold=0.5)


# -- the data and the trained models, shared by the cases ----------------------------------------------------


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    name = f"battery_{uuid.uuid4().hex[:8]}"
    folder = tmp_path_factory.mktemp("src")
    import_package(folder, name, {"models.py": MODELS})
    yield importlib.import_module(f"{name}.models")


def fit(network, loss, loader, epochs, lr=3e-3):
    torch.manual_seed(0)
    task = SupervisedTask(loss, optim=OptimConfig(lr=lr))
    Trainer(network, task, FitConfig(epochs=epochs, device="cpu", seed=0)).fit(loader)
    return network


@pytest.fixture(scope="module")
def digits(models):
    found = datasets.load_digits()
    order = numpy.random.default_rng(0).permutation(len(found.target))
    images, target = found.images[order].astype("float32"), found.target[order]
    flat = LabeledData(images, target, prepare=models.pixels, schema=DIGITS)
    grid = LabeledData(images, target, prepare=models.grids, schema=DIGITS)
    return {
        "images": images,
        "target": target,
        "flat": flat,
        "grid": grid,
        "mlp": fit(models.mlp(), nn.CrossEntropyLoss(), flat[:1200].loader(batch_size=64), 8),
        "cnn": fit(models.CNN(), nn.CrossEntropyLoss(), grid[:1200].loader(batch_size=64), 6),
    }


@pytest.fixture(scope="module")
def reviews(models):
    rng = random.Random(0)

    def sentence():
        label = rng.randint(0, 1)
        words = [rng.choice(models.NEUTRAL) for _ in range(rng.randint(4, 24))]
        for _ in range(rng.randint(1, 3)):
            words.insert(
                rng.randint(len(words) // 2, len(words)),
                rng.choice(models.NEGATIVE if label == 0 else models.POSITIVE),
            )
        words = [word.capitalize() if rng.random() < 0.4 else word for word in words]
        return " ".join(words), ("neg", "pos")[label]

    texts, labels = zip(*(sentence() for _ in range(700)), strict=True)
    texts, labels = list(texts), list(labels)
    right = LabeledData(texts, labels, prepare=models.tokenize, schema=SENTIMENT)
    left = LabeledData(texts, labels, prepare=models.tokenize_left, schema=SENTIMENT)
    loss = nn.CrossEntropyLoss()
    return {
        "texts": texts,
        "labels": labels,
        "right": right,
        "left": left,
        "bag": fit(models.Bag(), loss, right[:600].loader(batch_size=50), 12, lr=1e-2),
        "last_state": fit(models.LastState(), loss, left[:600].loader(batch_size=50), 6, lr=1e-2),
        "packed": fit(models.Packed(), loss, right[:600].loader(batch_size=50), 6, lr=1e-2),
        "transformer": fit(models.Masked(), loss, right[:600].loader(batch_size=50), 4, lr=3e-3),
    }


@pytest.fixture(scope="module")
def tabular(models):
    found = datasets.load_breast_cancer()
    order = numpy.random.default_rng(0).permutation(len(found.target))
    values, target = found.data[order], found.target[order]
    scaler = models.Scaler(values[:400])
    data = LabeledData(values, target, prepare=scaler, schema=BINARY)
    column = target.astype("float32")[:, None]
    one = LabeledData(values, target, prepare=scaler, schema=BINARY, targets=column)
    loss = nn.CrossEntropyLoss()
    return {
        "values": values,
        "target": target,
        "scaler": scaler,
        "data": data,
        "one": one,
        "two": fit(models.mlp(hidden=16, inputs=30, classes=2), loss, data[:400].loader(batch_size=64), 20),
        "one_logit": fit(
            models.mlp(hidden=16, inputs=30, classes=1),
            nn.BCEWithLogitsLoss(),
            one[:400].loader(batch_size=64),
            20,
        ),
        "sigmoid": fit(models.sigmoid_mlp(), nn.BCELoss(), one[:400].loader(batch_size=64), 20),
    }


def refused_by(network, folder, *, predictor=TorchClassifier, **save):
    with pytest.raises(ProofError) as caught:
        save_bundle(network, folder, predictor=predictor, **save)
    assert not folder.exists()
    return caught.value.proof


# -- impossible on the data's way: refused when the data is made ---------------------------------------------

TEXT_CASES = {
    # serving's preparation, against the one whose output training fed the network
    "lowercased in training, not in serving": ("tokenize_cased", "tokenize"),
    "cut at 40 words in training, 8 in serving": ("tokenize_cut", "tokenize"),
    "the attention mask left out (a mean over the padding)": ("tokenize_unmasked", "tokenize"),
    "a call sorted by length, and never put back in order": ("tokenize_sorted", "tokenize"),
    "trained with padding on the left, served with it on the right": ("tokenize", "tokenize_left"),
}


@pytest.mark.parametrize("case", sorted(TEXT_CASES))
def test_text_prepared_unlike_training_cannot_become_data(case, models, reviews) -> None:
    serving, training = TEXT_CASES[case]
    texts, labels = reviews["texts"][600:], reviews["labels"][600:]
    fed = getattr(models, training)(texts)
    with pytest.raises(ValueError, match="prepared is not what prepare gives for these inputs"):
        LabeledData(texts, labels, prepare=getattr(models, serving), schema=SENTIMENT, prepared=fed)


@pytest.mark.parametrize(
    ("serving", "network"),
    [
        ("pixels_not_scaled", "pixels"),  # the / 16 forgotten: 99.4% of the labels stay the same
        ("grids_not_scaled", "grids"),
        ("grids_transposed", "grids"),
    ],
)
def test_images_prepared_unlike_training_cannot_become_data(serving, network, models, digits) -> None:
    images, target = digits["images"][1200:], digits["target"][1200:]
    fed = getattr(models, network)(images)
    with pytest.raises(ValueError, match="prepared is not what prepare gives") as caught:
        LabeledData(images, target, prepare=getattr(models, serving), schema=DIGITS, prepared=fed)
    assert "Pass the function that made prepared" in str(caught.value)


def test_rgb_in_training_and_bgr_in_serving_cannot_become_data(models) -> None:
    images = numpy.random.default_rng(0).random((50, 3, 8, 8)).astype("float32")
    with pytest.raises(ValueError, match="prepared is not what prepare gives"):
        LabeledData(images, [0, 1] * 25, prepare=models.channels_bgr, schema=BINARY, prepared=images)


@pytest.mark.parametrize("serving", ["refit", "not_scaled", "reversed"])
def test_tabular_rows_prepared_unlike_training_cannot_become_data(serving, models, tabular) -> None:
    values, target = tabular["values"], tabular["target"]
    prepare = {
        "refit": models.refit,  # a scaler fitted on what it is given
        "not_scaled": models.not_scaled,  # the scaling forgotten
        "reversed": models.Reversed(values[:400]),  # the columns in another order
    }[serving]
    fed = tabular["scaler"](values)
    with pytest.raises(ValueError, match="prepared is not what prepare gives"):
        LabeledData(values, target, prepare=prepare, schema=BINARY, prepared=fed)


def test_classes_in_another_order_than_training_encoded_cannot_become_data(models, digits) -> None:
    by_training = ("3", "1", "4", "0", "5", "9", "2", "6", "8", "7")  # the column training gave each name
    names = [by_training[n] for n in digits["target"]]
    sorted_schema = LabelSchema.of(names)  # of sorts the names: not the order training gave them
    with pytest.raises(ValueError, match="targets does not encode the labels the way the schema does"):
        LabeledData(
            digits["images"], names, prepare=models.pixels, schema=sorted_schema, targets=digits["target"]
        )
    in_training_order = LabelSchema("categorical", by_training)  # written in training's order, it is fine
    LabeledData(
        digits["images"], names, prepare=models.pixels, schema=in_training_order, targets=digits["target"]
    )


# -- impossible since the network travels as it is -----------------------------------------------------------


def test_an_activation_swapped_after_the_network_was_made_travels_with_it(models, digits, tmp_path) -> None:
    network = models.mlp()
    network[1] = nn.GELU()  # not an argument of any function: nothing rebuilds a ReLU in its place
    fit(network, nn.CrossEntropyLoss(), digits["flat"][:1200].loader(batch_size=64), 2)
    bundle = save_bundle(network, tmp_path / "bundle", data=digits["flat"][1200:], predictor=TorchClassifier)
    served = load_trusted_predictor(bundle.root)
    assert isinstance(served.network[1], nn.GELU)
    images = digits["images"][1200:1300]
    with torch.inference_mode():
        trained = network.eval()(torch.as_tensor(models.pixels(images))).argmax(1).tolist()
    assert served.predict(images.tolist()) == trained


def test_a_temperature_set_after_training_travels_with_the_network(models, digits, tmp_path) -> None:
    network = models.Calibrated()
    network.net.load_state_dict(digits["mlp"].state_dict())
    network.temperature = 2.0
    bundle = save_bundle(network, tmp_path / "bundle", data=digits["flat"][1200:], predictor=TorchClassifier)
    served = load_trusted_predictor(bundle.root)
    assert served.network.temperature == 2.0
    images = digits["images"][1200:1210]
    with torch.inference_mode():
        logits = digits["mlp"].eval()(torch.as_tensor(models.pixels(images)))
    assert numpy.allclose(served.predict_proba(images.tolist()), (logits / 2.0).softmax(1).numpy(), atol=1e-6)


# -- still refused by a proof --------------------------------------------------------------------------------


def test_a_dropout_left_on_at_serving_is_refused_by_the_determinism_proof(models, digits, tmp_path) -> None:
    network = models.FunctionalDropout()
    network.net.load_state_dict(digits["mlp"].state_dict())
    assert refused_by(network, tmp_path / "bundle", data=digits["flat"][1200:]) == "determinism"


def test_a_batchnorm_left_in_training_mode_is_refused_by_the_batch_proof(models, digits, tmp_path) -> None:
    network = models.BatchStats()
    network.load_state_dict(digits["cnn"].state_dict())
    assert refused_by(network, tmp_path / "bundle", data=digits["grid"][1200:]) == "batch"


def test_a_last_state_read_through_left_padding_is_refused_by_the_batch_proof(reviews, tmp_path) -> None:
    # served as it was trained: still, how much padding comes before a text depends on the rest of its call
    assert refused_by(reviews["last_state"], tmp_path / "bundle", data=reviews["left"][600:]) == "batch"


def test_a_scaler_fitted_on_each_call_is_refused_by_the_batch_proof(models, tabular, tmp_path) -> None:
    data = LabeledData(tabular["values"], tabular["target"], prepare=models.refit, schema=BINARY)
    network = fit(
        models.mlp(hidden=16, inputs=30, classes=2),
        nn.CrossEntropyLoss(),
        data[:400].loader(batch_size=64),
        5,
    )
    assert refused_by(network, tmp_path / "bundle", data=data[400:]) == "batch"


def test_a_network_that_ends_in_a_softmax_read_as_logits_is_refused_by_the_outputs_proof(
    models, digits, tmp_path
) -> None:
    network = models.EndsInSoftmax()
    network.net.load_state_dict(digits["mlp"].state_dict())
    assert refused_by(network, tmp_path / "bundle", data=digits["flat"][1200:]) == "outputs"


def test_a_binary_network_that_ends_in_a_sigmoid_read_as_logits_is_refused_by_the_outputs_proof(
    tabular, tmp_path
) -> None:
    # A second sigmoid would put every probability between 0.5 and 0.73: every answer the positive class.
    assert refused_by(tabular["sigmoid"], tmp_path / "bundle", data=tabular["one"][400:]) == "outputs"


def test_a_binary_of_one_logit_with_a_softmax_over_it_breaks_the_contract(models, tabular, tmp_path) -> None:
    proof = refused_by(
        tabular["one_logit"], tmp_path / "bundle", data=tabular["one"][400:], predictor=models.OneLogit
    )
    assert proof == "contract"


def test_a_regression_served_in_the_units_of_its_standardized_target_is_refused_by_the_units_proof(
    models, tmp_path
) -> None:
    found = datasets.load_diabetes()
    values, target = found.data.astype("float32"), found.target
    mean, std = target[:330].mean(), target[:330].std()
    standardized = ((target - mean) / std).astype("float32")[:, None]
    data = LabeledData(values, target, prepare=models.rows, targets=standardized)
    network = fit(
        models.mlp(hidden=32, inputs=10, classes=1),
        nn.MSELoss(),
        data[:330].loader(batch_size=64),
        40,
        lr=1e-2,
    )
    assert refused_by(network, tmp_path / "bundle", data=data[330:], predictor=models.Progression) == "units"


# -- caught only where the bundle is served ------------------------------------------------------------------


def test_a_vocabulary_filled_into_a_global_at_run_time_is_caught_when_a_fresh_interpreter_loads_it(
    models, reviews, tmp_path
) -> None:
    """The training process holds the filled vocabulary; the bundle carries the module as it is on disk,
    with its vocabulary empty. In-process, the save cannot tell the two apart; a service can, and refuses
    at its first load, because the bundle no longer answers its own example."""
    models.fill_words(reviews["texts"][:600])
    try:
        data = LabeledData(
            reviews["texts"], reviews["labels"], prepare=models.tokenize_with_words, schema=SENTIMENT
        )
        network = fit(
            models.Bag(vocab=len(models.WORDS)), nn.CrossEntropyLoss(), data[:600].loader(batch_size=50), 4
        )
        bundle = save_bundle(network, tmp_path / "bundle", data=data[600:], predictor=TorchClassifier)
        assert EVERY <= set(bundle.proofs.passed)  # nothing in this process tells the two apart
        with pytest.raises(AssertionError, match="answered its example differently when it was written"):
            check_bundle_code(bundle.root)
    finally:
        for word in list(models.WORDS)[2:]:
            del models.WORDS[word]


# -- the controls: the same models, served right -------------------------------------------------------------


def test_the_controls_save_with_every_proof_passed(models, digits, reviews, tabular, tmp_path) -> None:
    controls = {
        "mlp": (digits["mlp"], digits["flat"][1200:]),
        "cnn with batchnorm": (digits["cnn"], digits["grid"][1200:]),
        "masked mean of embeddings": (reviews["bag"], reviews["right"][600:]),
        "transformer with a padding mask": (reviews["transformer"], reviews["right"][600:]),
        "gru over packed sequences": (reviews["packed"], reviews["right"][600:]),
        "tabular, scaled as in training": (tabular["two"], tabular["data"][400:]),
    }
    for name, (network, data) in controls.items():
        bundle = save_bundle(network, tmp_path / name.replace(" ", "-"), data=data, predictor=TorchClassifier)
        assert set(bundle.proofs.passed) == EVERY, name
        load_trusted_predictor(bundle.root)  # and every load answers the example as the bundle did
