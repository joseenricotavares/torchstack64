"""Stand-ins for the services and optional libraries the package talks to.

Each fake goes into `sys.modules`, which is where the library's lazy imports look first, so the tests
behave the same whether or not the real package is installed, and never touch the network or a
tracking server.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import torchstack64.core.logging as library_logging
from torchstack64.core import is_installed

# The modules that need an extra are left out of the run when it is missing, so `pip install -e .[dev]`
# alone still collects and runs the rest of the suite. CI installs every extra and runs them all.
NEEDS = {
    "torch": [
        "test_callbacks.py",
        "test_checkpoint.py",
        "test_config_and_monitor.py",
        "test_devices.py",
        "test_model_checks.py",
        "test_optim.py",
        "test_results.py",
        "test_runtime_and_task.py",
        "test_trainer.py",
        "test_utils.py",
    ],
    "sklearn": ["test_evaluation_and_tracking.py", "test_trainer.py", "test_config_and_monitor.py"],
    "numpy": ["test_runtime_and_task.py"],
    "torchtest2": ["test_model_checks.py"],
}
MISSING = [module for module in NEEDS if not is_installed(module)]
collect_ignore = sorted({name for module in MISSING for name in NEEDS[module]})


@pytest.fixture(autouse=True)
def _fresh_warnings() -> Iterator[None]:
    """Each test starts as a new process would: a warning given once per process is given again."""
    library_logging._said.clear()
    yield


class FakeMlflow(types.ModuleType):
    """Records what the library logs to MLflow."""

    def __init__(self) -> None:
        super().__init__("mlflow")
        self.calls: list[tuple[Any, ...]] = []
        self.run_active = False
        self.download_dir = Path("downloaded")
        self.artifacts = types.SimpleNamespace(download_artifacts=self._download_artifacts)

    def names(self) -> list[str]:
        return [call[0] for call in self.calls]

    def of(self, name: str) -> list[tuple[Any, ...]]:
        return [call for call in self.calls if call[0] == name]

    def active_run(self) -> object | None:
        if not self.run_active:
            return None
        return types.SimpleNamespace(info=types.SimpleNamespace(run_id="run-123"))

    @contextmanager
    def start_run(self, run_id: str | None = None) -> Iterator[None]:
        self.calls.append(("start_run", run_id))
        was_active, self.run_active = self.run_active, True
        try:
            yield
        finally:
            self.run_active = was_active
            self.calls.append(("end_run", run_id))

    def log_params(self, params: dict[str, Any], run_id: str | None = None) -> None:
        self.calls.append(("log_params", dict(params)))

    def set_tags(self, tags: dict[str, str]) -> None:
        self.calls.append(("set_tags", dict(tags)))

    def log_metrics(
        self, metrics: dict[str, float], step: int | None = None, run_id: str | None = None
    ) -> None:
        self.calls.append(("log_metrics", dict(metrics), step, run_id))

    def log_table(self, data: dict[str, list[Any]], artifact_file: str, run_id: str | None = None) -> None:
        self.calls.append(("log_table", {k: list(v) for k, v in data.items()}, artifact_file))

    def log_artifacts(
        self, local_dir: str, artifact_path: str | None = None, run_id: str | None = None
    ) -> None:
        # Snapshot the folder now: that is what a real upload would see before it is deleted.
        names = sorted(p.relative_to(local_dir).as_posix() for p in Path(local_dir).rglob("*") if p.is_file())
        self.calls.append(("log_artifacts", artifact_path, names, local_dir))

    def _download_artifacts(self, **kwargs: Any) -> str:
        self.calls.append(("download_artifacts", kwargs))
        return str(self.download_dir)


@pytest.fixture
def fake_mlflow(monkeypatch: pytest.MonkeyPatch) -> FakeMlflow:
    module = FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", module)
    return module


@pytest.fixture
def no_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes `import mlflow` fail, as if the extra were not installed."""
    monkeypatch.setitem(sys.modules, "mlflow", None)


@pytest.fixture(scope="module")
def mlflow_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """One SQLite store of the real MLflow for the module (creating one takes a few seconds), and the
    process's MLflow settings put back afterwards."""
    mlflow = pytest.importorskip("mlflow")
    folder = tmp_path_factory.mktemp("mlflow-store")
    previous = mlflow.get_tracking_uri()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
        patch.delenv("MLFLOW_EXPERIMENT_ID", raising=False)  # set_experiment writes it
        yield folder
        while mlflow.active_run() is not None:
            mlflow.end_run()
        mlflow.set_tracking_uri(previous)


@pytest.fixture
def mlflow(mlflow_store: Path, request: pytest.FixtureRequest) -> Iterator[Any]:
    """The real MLflow on the module's store, in an experiment of this test's own."""
    from torchstack64.utils import local_experiment

    module = sys.modules["mlflow"]
    local_experiment(request.node.name, mlflow_store)
    yield module
    while module.active_run() is not None:
        module.end_run()


class FakeTable:
    def __init__(self) -> None:
        self.rows: list[tuple[str, ...]] = []

    @classmethod
    def grid(cls, padding: object = 0) -> FakeTable:
        return cls()

    def add_column(self, **kwargs: object) -> None:
        pass

    def add_row(self, *cells: str) -> None:
        self.rows.append(cells)


class FakePanel:
    def __init__(self, renderable: FakeTable, title: str | None = None) -> None:
        self.renderable = renderable
        self.title = title


class FakeConsole:
    def __init__(self) -> None:
        self.printed: list[object] = []

    def print(self, renderable: object) -> None:
        self.printed.append(renderable)


class FakeLive:
    def __init__(self, console: FakeConsole, refresh_per_second: int, transient: bool = False) -> None:
        self.console = console
        self.transient = transient
        self.events: list[tuple[Any, ...]] = []

    def start(self) -> None:
        self.events.append(("start",))

    def update(self, renderable: object) -> None:
        self.events.append(("update", renderable))

    def stop(self) -> None:
        self.events.append(("stop",))


@pytest.fixture
def fake_rich(monkeypatch: pytest.MonkeyPatch) -> None:
    """The few `rich` classes the epoch panel uses, as recording stand-ins."""
    parts = {
        "rich": {},
        "rich.console": {"Console": FakeConsole},
        "rich.live": {"Live": FakeLive},
        "rich.panel": {"Panel": FakePanel},
        "rich.table": {"Table": FakeTable},
    }
    for name, attributes in parts.items():
        module = types.ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)


class FakeHub(types.ModuleType):
    def __init__(self, folder: Path) -> None:
        super().__init__("huggingface_hub")
        self.folder = folder
        self.calls: list[dict[str, Any]] = []

    def snapshot_download(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return str(self.folder)


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeHub:
    module = FakeHub(tmp_path / "hub-snapshot")
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return module


@pytest.fixture
def isolated_imports(tmp_path: Path) -> Iterator[None]:
    """A test that imports packages of its own, from its own folder, leaves none of them behind: the import
    path comes back as it was, and the modules loaded from the test's folder leave `sys.modules`. Only those:
    PyTorch, which the device check may import, cannot be imported twice in one process."""
    path = list(sys.path)
    yield
    sys.path[:] = path
    folder = tmp_path.resolve()
    for name, module in list(sys.modules.items()):
        where = getattr(module, "__file__", None)
        if where and Path(where).resolve().is_relative_to(folder):
            del sys.modules[name]


@pytest.fixture(autouse=True)
def clean_device_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test starts with the library's default device unset and no environment override."""
    from torchstack64 import devices

    monkeypatch.delenv(devices.selection.ENV_VAR, raising=False)
    devices.set_device(None)
    yield
    devices.set_device(None)


def import_package(folder: Path, name: str, files: dict[str, str]) -> types.ModuleType:
    """Writes a package of the given modules under `folder`, puts `folder` on the import path and imports
    the package: where a project keeps its predictor classes, which a bundle carries from there."""
    import importlib
    import textwrap

    package = folder / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    for relative, text in files.items():
        (package / relative).write_text(textwrap.dedent(text).lstrip("\n"))
    sys.path.insert(0, str(folder))
    importlib.invalidate_caches()
    return importlib.import_module(name)
