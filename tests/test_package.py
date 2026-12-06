import importlib
import os
import subprocess
import sys
from importlib import metadata

import torchstack64


def test_the_package_knows_its_version() -> None:
    assert torchstack64.__version__ == metadata.version("torchstack64")


def test_the_package_uses_a_fallback_when_uninstalled(monkeypatch) -> None:
    def missing_version(_: str) -> str:
        raise metadata.PackageNotFoundError("torchstack64")

    with monkeypatch.context() as patch:
        patch.setattr(metadata, "version", missing_version)
        importlib.reload(torchstack64)
        assert torchstack64.__version__ == "0.0.0"

    importlib.reload(torchstack64)


def test_the_most_used_names_load_on_first_use() -> None:
    from torchstack64.artifacts import (
        BundlePredictor,
        LabelSchema,
        TorchClassifier,
        TorchPredictor,
        load_trusted_predictor,
        save_bundle,
    )
    from torchstack64.data import LabeledData, PreparedData
    from torchstack64.training import Trainer

    assert torchstack64.Trainer is Trainer
    assert torchstack64.LabeledData is LabeledData and torchstack64.LabelSchema is LabelSchema
    assert torchstack64.PreparedData is PreparedData and issubclass(LabeledData, PreparedData)
    assert torchstack64.save_bundle is save_bundle
    assert torchstack64.BundlePredictor is BundlePredictor
    assert torchstack64.TorchPredictor is TorchPredictor
    assert torchstack64.TorchClassifier is TorchClassifier and issubclass(TorchClassifier, TorchPredictor)
    assert torchstack64.load_trusted_predictor is load_trusted_predictor
    expected = {
        "Trainer",
        "FitConfig",
        "default_stack",
        "BundlePredictor",
        "TorchPredictor",
        "TorchClassifier",
        "LabeledData",
        "LabelSchema",
        "PreparedData",
        "save_bundle",
        "load_trusted_predictor",
        "core",
        "data",
        "artifacts",
    }
    assert expected <= set(dir(torchstack64))


def test_submodules_are_reachable_from_the_top() -> None:
    assert torchstack64.core.LOGGER_NAME == "torchstack64"
    assert torchstack64.core.TorchstackError


def test_an_unknown_name_is_an_attribute_error() -> None:
    try:
        torchstack64.NoSuchThing  # noqa: B018
    except AttributeError as error:
        assert "NoSuchThing" in str(error)
    else:
        raise AssertionError("expected an AttributeError")


def test_the_library_adds_one_handler_to_its_own_logger_and_touches_nothing_else() -> None:
    check = (
        "import logging\n"
        "root = logging.getLogger()\n"
        "before = (list(root.handlers), root.level)\n"
        "import torchstack64, torchstack64.artifacts, torchstack64.callbacks, torchstack64.utils\n"
        "assert (list(root.handlers), root.level) == before\n"
        "library = logging.getLogger('torchstack64')\n"
        "assert [h.get_name() for h in library.handlers] == ['torchstack64.fallback'], library.handlers\n"
        "assert library.propagate and library.level == logging.NOTSET\n"
    )
    env = {name: value for name, value in os.environ.items() if name != "TORCHSTACK64_LOG_LEVEL"}
    done = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
