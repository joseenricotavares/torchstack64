"""The contract (artifacts, the protocols in core, the metrics) imports with no heavy dependency installed.

A service that only reads a bundle and runs the model elsewhere must not need PyTorch. Each check runs
in a fresh interpreter where an import hook refuses the heavy libraries, as if they were not installed.
"""

import subprocess
import sys
import textwrap

HEAVY = [
    "torch",
    "sklearn",
    "matplotlib",
    "mlflow",
    "rich",
    "optuna",
    "huggingface_hub",
    "safetensors",
    "numpy",
    "torchtest2",
]

BLOCKER = textwrap.dedent(
    f"""
    import sys
    from importlib.abc import MetaPathFinder

    class Refuse(MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in {HEAVY!r}:
                raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
            return None

    sys.meta_path.insert(0, Refuse())
    """
)


def run_blocked(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", BLOCKER + textwrap.dedent(code)], capture_output=True, text=True, timeout=120
    )


def test_the_contract_imports_without_any_heavy_dependency() -> None:
    done = run_blocked(
        """
        import torchstack64, torchstack64.artifacts, torchstack64.core
        import torchstack64.metrics, torchstack64.devices
        import torchstack64.callbacks, torchstack64.utils
        from torchstack64.core import Evaluator, LabelSchema, Metric, Predictor, ProbabilisticPredictor
        from torchstack64.artifacts import ArtifactBundle, BundleFile
        from torchstack64.artifacts import BundlePredictor, TorchPredictor, as_source, load_trusted_predictor
        from torchstack64.artifacts import TorchClassifier
        from torchstack64.artifacts import LocalPathSource, ProofError, save_bundle
        import torchstack64.artifacts.bundle, torchstack64.artifacts.code, torchstack64.artifacts.proofs
        import torchstack64.artifacts.predictor, torchstack64.artifacts.saving
        from torchstack64.artifacts.proofs import Example
        assert torchstack64.save_bundle is save_bundle and torchstack64.LabelSchema is LabelSchema
        assert torchstack64.artifacts.LabelSchema is LabelSchema
        assert Example(inputs=[[0.5, 1.5], [2.0, 3.0]]).inputs == [[0.5, 1.5], [2.0, 3.0]]
        assert torchstack64.BundlePredictor is BundlePredictor
        assert torchstack64.current_device() == "cpu"
        heavy = sorted(n for n in sys.modules if n.split(".")[0] in {h!r})
        assert not heavy, heavy
        print("ok")
        """.replace("{h!r}", repr(HEAVY))
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_a_bundle_round_trips_without_any_heavy_dependency(tmp_path) -> None:
    done = run_blocked(
        f"""
        from torchstack64.artifacts import ArtifactBundle, BundleFile, LabelSchema
        root = {str(tmp_path / "bundle")!r}
        files = {{"config": BundleFile.json("config.json", {{"a": 1}})}}
        schema = LabelSchema("binary", (0, 1), threshold=0.5)
        ArtifactBundle.write(root, files=files, label_schema=schema)
        bundle = ArtifactBundle.read(root, verify=True)
        assert bundle.read_json("config") == {{"a": 1}}
        print("ok")
        """
    )
    assert done.returncode == 0, done.stderr


def test_a_bundle_with_its_own_code_is_served_without_any_heavy_dependency(tmp_path) -> None:
    package = tmp_path / "src" / "plain_project"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "serving.py").write_text(
        "class Predictor:\n"
        "    label_schema = None\n"
        "    @classmethod\n"
        "    def load(cls, bundle, device='cpu'):\n"
        "        return cls()\n"
        "    def predict(self, inputs):\n"
        "        return [len(x) for x in inputs]\n"
    )
    done = run_blocked(
        f"""
        from torchstack64.artifacts import ArtifactBundle, load_trusted_predictor
        from torchstack64.artifacts.code import BundleCode
        root = {str(tmp_path / "bundle")!r}
        code = BundleCode({str(package)!r})
        predictor = "plain_project.serving:Predictor.load"
        ArtifactBundle.write(root, files={{}}, code=code, predictor=predictor)
        predictor = load_trusted_predictor(root)
        assert predictor.predict(["ab", "c"]) == [2, 1]
        print("ok")
        """
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_a_bundle_saved_with_a_class_of_its_own_is_served_without_any_heavy_dependency(
    tmp_path, isolated_imports
) -> None:
    """Saving goes through `LabeledData`, which needs PyTorch, like training; serving what was saved needs
    nothing heavy at all."""
    import importlib

    import pytest

    pytest.importorskip("torch")
    from torchstack64 import LabeledData, save_bundle

    package = tmp_path / "src" / "light_project"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "serving.py").write_text(
        "from torchstack64.artifacts import BundlePredictor\n\n\n"
        "class Lengths(BundlePredictor[str, int]):\n"
        "    @classmethod\n"
        "    def pack(cls, model):\n"
        "        return {'config': {'offset': model}}\n\n"
        "    @classmethod\n"
        "    def unpack(cls, bundle, device):\n"
        "        predictor = cls()\n"
        "        predictor.offset = bundle.read_json('config')['offset']\n"
        "        return predictor\n\n"
        "    @classmethod\n"
        "    def trained_predict(cls, model, rows):\n"
        "        return [len(x) + model for x in rows]\n\n"
        "    def predict(self, inputs):\n"
        "        return [len(x) + self.offset for x in inputs]\n"
    )
    sys.path.insert(0, str(tmp_path / "src"))
    importlib.invalidate_caches()
    lengths = importlib.import_module("light_project.serving").Lengths
    texts = ["ab", "abc", "a", "abcd"]
    data = LabeledData(texts, [len(x) + 10 for x in texts], prepare=list, targets=[0.0] * 4)
    saved = save_bundle(
        10,
        tmp_path / "bundle",
        data=data,
        predictor=lengths,
    )
    assert {"determinism", "answers", "batch", "contract"} <= set(saved.proofs.passed)
    assert saved.manifest.requires == {"torchstack64": saved.manifest.created_with["torchstack64"]}
    done = run_blocked(
        f"""
        sys.path.insert(0, {str(tmp_path / "src")!r})
        from light_project.serving import Lengths
        from torchstack64.artifacts import load_trusted_predictor
        root = {str(tmp_path / "bundle")!r}
        assert Lengths.load(root).predict(["ab"]) == [12]  # the example is checked again
        assert load_trusted_predictor(root).predict(["abc"]) == [13]
        heavy = sorted(n for n in sys.modules if n.split(".")[0] in {HEAVY!r})
        assert not heavy, heavy
        print("ok")
        """
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_training_without_pytorch_explains_what_to_install() -> None:
    done = run_blocked(
        """
        for name in ("torchstack64.training", "torchstack64.data"):
            try:
                __import__(name)
            except ImportError as error:
                print(type(error).__name__, "|", error)
        """
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("MissingExtraError |")
    assert "pip install 'torchstack64[training]'" in done.stdout
    assert "pytorch.org" in done.stdout


def test_a_search_needs_the_trainer_and_optuna_and_nothing_else() -> None:
    """`training` imports without Optuna, and a search runs without MLflow or any callback of the library."""
    import pytest

    pytest.importorskip("torch")
    pytest.importorskip("optuna")
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import sys
                for name in ("mlflow", "rich", "matplotlib"):
                    sys.modules[name] = None  # importing it fails, as when it is not installed
                import torch
                from torch import nn
                from torchstack64 import FitConfig, SearchConfig, SupervisedTask, Tuner
                assert "optuna" not in sys.modules
                batches = [(torch.randn(8, 2), torch.randint(0, 2, (8,)))]
                space = {"model.out_features": [2, 3], "task.optim.lr": [1e-2, 1e-3]}
                search = SearchConfig(space=space, n_trials=3)
                task = SupervisedTask(nn.CrossEntropyLoss())
                build = lambda out_features: nn.Linear(2, out_features)
                tuner = Tuner(build, task, FitConfig(epochs=2), search)
                assert len(tuner.search(batches, batches).trials) == 3
                assert not [name for name in sys.modules if name.startswith("torchstack64.callbacks")]
                print("ok")
                """
            ),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_resolving_a_torch_device_without_pytorch_explains_what_to_install() -> None:
    done = run_blocked(
        """
        from torchstack64.devices import resolve_torch_device
        try:
            resolve_torch_device("cpu")
        except ImportError as error:
            print(type(error).__name__, "|", error)
        """
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("MissingExtraError |")
    assert "pip install 'torchstack64[training]'" in done.stdout


def test_a_metric_without_scikit_learn_explains_what_to_install() -> None:
    done = run_blocked(
        """
        from torchstack64.metrics import AccuracyMetric
        try:
            AccuracyMetric().compute([0, 1], [0, 1])
        except ImportError as error:
            print(error)
        """
    )
    assert "pip install 'torchstack64[metrics]'" in done.stdout, done.stderr
