import functools
import io
import sys
import types

import pytest
import torch
from scripted_task import ScriptedTask
from torch import nn

from torchstack64 import LabeledData, save_bundle
from torchstack64.artifacts import ArtifactBundle, BundleFile, TorchClassifier
from torchstack64.callbacks import (
    Callback,
    Checkpointing,
    HistoryPlot,
    MLflowLogger,
    RichProgress,
    default_stack,
)
from torchstack64.core import NoActiveRunError
from torchstack64.metrics import AccuracyMetric
from torchstack64.training import FitConfig, FitStatus, Monitor, Trainer
from torchstack64.training.trainer.hooks import Hook

ONE = [0]


def zero_model() -> nn.Linear:
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    return model


def run(callbacks, val_losses=(0.5, 0.4), epochs=2, train=ONE, **config):
    trainer = Trainer(
        zero_model(), ScriptedTask(list(val_losses)), FitConfig(epochs=epochs, **config), callbacks
    )
    return trainer, trainer.fit(train, ONE)


# -- default_stack -----------------------------------------------------------------------------------


def test_the_default_stack_has_every_piece_in_order(fake_mlflow, fake_rich) -> None:
    stack = default_stack()
    assert [type(c) for c in stack] == [RichProgress, HistoryPlot, MLflowLogger]
    assert stack[1].log_to_mlflow == "auto" and stack[2].required is False
    assert default_stack(mlflow=True, progress=False, plot=False)[0].required is True


def test_without_mlflow_installed_auto_leaves_it_out(no_mlflow) -> None:
    stack = default_stack(progress=False)
    assert [type(c) for c in stack] == [HistoryPlot]
    assert default_stack(mlflow=False, progress=False, plot=False) == []
    with pytest.raises(ImportError, match=r"torchstack64\[mlflow\]"):
        default_stack(mlflow=True)


def test_checkpointing_joins_the_stack_only_when_asked(fake_mlflow, fake_rich, tmp_path) -> None:
    assert not any(isinstance(c, Checkpointing) for c in default_stack())
    stack = default_stack(checkpointing=tmp_path)
    assert [type(c) for c in stack] == [RichProgress, HistoryPlot, Checkpointing, MLflowLogger]
    assert stack[2].directory == tmp_path


def test_the_stack_takes_its_callbacks_already_configured(fake_mlflow, tmp_path) -> None:
    logger = MLflowLogger(log_every_n_steps=5)
    checkpoints = Checkpointing(tmp_path, every_n_epochs=3)
    stack = default_stack(mlflow=logger, progress=False, checkpointing=checkpoints)
    assert stack[1] is checkpoints and stack[2] is logger
    assert stack[0].log_to_mlflow is True  # the logger insists on a run, so the curves do too
    assert default_stack(mlflow=MLflowLogger(required=False), progress=False)[0].log_to_mlflow == "auto"


def test_the_stack_refuses_settings_it_would_ignore(fake_mlflow) -> None:
    with pytest.raises(TypeError, match="give params= and tags= to your MLflowLogger"):
        default_stack(mlflow=MLflowLogger(), mlflow_tags={"stage": "baseline"})
    with pytest.raises(TypeError, match="the folder to write in"):
        default_stack(checkpointing=True)


def test_a_default_stack_without_a_run_writes_nothing_anywhere(fake_mlflow, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    _, result = run(default_stack(progress=False))
    assert result.status is FitStatus.COMPLETED
    assert list(tmp_path.iterdir()) == []
    assert fake_mlflow.calls == []


# -- MLflowLogger ------------------------------------------------------------------------------------


def test_the_logger_fills_the_active_run(fake_mlflow, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    fake_mlflow.run_active = True
    logger = MLflowLogger(params={"hidden": 8}, tags={"stage": "baseline"}, log_every_n_steps=1)
    run([logger], train=[0, 0])

    params = fake_mlflow.of("log_params")[0][1]
    assert params["fit.epochs"] == 2 and params["fit.monitor.mode"] == "min"
    assert params["task"] == "ScriptedTask" and params["task.lr"] == 1.0 and params["hidden"] == 8
    assert params["runtime.device"] == "cpu" and params["model.parameters"] == 1
    tags = fake_mlflow.of("set_tags")
    assert tags[0][1]["stage"] == "baseline" and "torchstack64.version" in tags[0][1]
    assert tags[-1][1]["torchstack64.status"] == "completed"
    step_metrics = [c for c in fake_mlflow.of("log_metrics") if "step_train_loss" in c[1]]
    assert [c[2] for c in step_metrics] == [1, 2, 3, 4]
    epoch_metrics = [c for c in fake_mlflow.of("log_metrics") if "val_loss" in c[1]]
    assert [c[2] for c in epoch_metrics] == [1, 2] and "epoch_seconds" in epoch_metrics[0][1]
    summary = fake_mlflow.of("log_metrics")[-1][1]
    assert summary["best_epoch"] == 2.0 and summary["best_val_loss"] == pytest.approx(0.4)
    (table,) = fake_mlflow.of("log_table")
    assert table[2] == "predictions/best_validation.json" and table[1]["target"] == [0, 1]
    assert "start_run" not in fake_mlflow.names()  # the run is the notebook's
    assert list(tmp_path.iterdir()) == []


def test_the_bundle_is_written_in_a_temporary_folder_and_uploaded(fake_mlflow, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "README.md").write_text("the model card")  # a folder the old callback deleted
    fake_mlflow.run_active = True

    def write_bundle(model, folder):
        return ArtifactBundle.write(folder, files={"w": BundleFile.json("w.json", [1])})

    run([MLflowLogger(bundle=write_bundle)])

    (upload,) = fake_mlflow.of("log_artifacts")
    assert upload[1] == "model" and upload[2] == ["bundle.json", "w.json"]
    assert (tmp_path / "model" / "README.md").read_text() == "the model card"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model"]


def test_without_a_run_the_required_logger_refuses_and_the_optional_one_is_silent(fake_mlflow) -> None:
    with pytest.raises(NoActiveRunError, match="mlflow.start_run"):
        run([MLflowLogger()])
    run([MLflowLogger(required=False)])
    assert fake_mlflow.calls == []


def test_an_optional_logger_never_imports_mlflow(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    logger = MLflowLogger(required=False)
    run([logger])
    assert logger.active is False


def test_a_tracking_store_that_cannot_answer_counts_as_no_run(fake_mlflow, monkeypatch) -> None:
    def broken():
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(fake_mlflow, "active_run", broken)
    run([MLflowLogger(required=False)])
    assert fake_mlflow.calls == []


def test_refused_parameters_do_not_stop_the_fit(fake_mlflow, monkeypatch, caplog) -> None:
    def refuse(params, run_id=None):
        raise RuntimeError("Changing param values is not allowed")

    fake_mlflow.run_active = True
    monkeypatch.setattr(fake_mlflow, "log_params", refuse)
    _, result = run([MLflowLogger()])
    assert result.status is FitStatus.COMPLETED and "refused the fit's parameters" in caplog.text


def test_a_failed_fit_is_tagged_and_uploads_no_bundle(fake_mlflow) -> None:
    class Explode(Callback):
        def on_epoch_end(self, trainer, result) -> None:
            raise RuntimeError("boom")

    fake_mlflow.run_active = True
    written = []
    logger = MLflowLogger(bundle=lambda model, folder: written.append(folder))
    with pytest.raises(RuntimeError):
        run([Explode(), logger])
    assert fake_mlflow.of("set_tags")[-1][1]["torchstack64.status"] == "failed"
    assert written == [] and fake_mlflow.of("log_artifacts") == []
    with pytest.raises(ValueError):
        MLflowLogger(log_every_n_steps=0)


def test_the_logger_cuts_a_parameter_longer_than_mlflow_takes(fake_mlflow) -> None:
    fake_mlflow.run_active = True
    run([MLflowLogger(params={"long": "x" * 600, "short": "y"})])
    params = fake_mlflow.of("log_params")[0][1]
    assert len(params["long"]) == MLflowLogger.MAX_PARAM_LENGTH == 500 and params["long"].endswith("...")
    assert params["short"] == "y"


# -- RichProgress ------------------------------------------------------------------------------------


@pytest.mark.usefixtures("fake_rich")
def test_the_panel_shows_the_epoch_losses_best_patience_rate_and_time() -> None:
    progress = RichProgress()
    run([progress], val_losses=(0.5, 0.6), monitor=Monitor(AccuracyMetric(), "max"))
    rows = dict(progress.last_table.renderable.rows)
    assert progress.last_table.title == "Training Progress"
    assert rows["Epoch"] == "2/2" and rows["Val Loss"] == "0.6000"
    assert rows["val_accuracy"] == "1.0000" and rows["Best val_accuracy"] == "1.0000"
    assert rows["Best Epoch"] == "1" and rows["Patience"] == "1/5" and rows["LR"] == "1"
    assert rows["Time"].endswith("s")
    assert progress.live.events[0] == ("start",) and progress.live.events[-1] == ("stop",)
    assert progress.live.transient  # the live panel goes, and only the last one stays
    assert progress.console.printed == [progress.last_table]


@pytest.mark.usefixtures("fake_rich")
def test_an_improving_epoch_is_marked_and_nothing_prints_without_epochs() -> None:
    progress = RichProgress()
    run([progress], epochs=1, early_stopping_patience=None)
    rows = dict(progress.last_table.renderable.rows)
    assert rows["Best val_loss"] == "0.5000 ✓" and rows["Patience"] == "0/-"
    silent = RichProgress()
    silent.on_train_end(None, None)
    assert silent.console.printed == []
    assert RichProgress._format("n/a") == "n/a"


def test_the_step_bar_runs_with_the_real_rich() -> None:
    pytest.importorskip("rich")
    from rich.console import Console

    output = io.StringIO()
    progress = RichProgress(steps=True, every_n_steps=1, console=Console(file=output, width=100))
    _, result = run([progress], train=[0, 0, 0])
    assert result.optimization_steps == 6 and progress._bar is not None
    assert "Training Progress" in output.getvalue()


# -- HistoryPlot -------------------------------------------------------------------------------------


def test_the_plot_never_changes_the_backend_nor_writes_in_the_current_folder(tmp_path, monkeypatch) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    previous = matplotlib.get_backend()
    matplotlib.use("svg")
    try:
        import matplotlib.pyplot as plt

        figures = plt.get_fignums()
        plot = HistoryPlot(log_to_mlflow=False)
        run([plot], monitor=Monitor(AccuracyMetric(), "max"))
        assert matplotlib.get_backend() == "svg"
        assert plt.get_fignums() == figures
        assert list(tmp_path.iterdir()) == []
        assert plot.figure is not None
        labels = [line.get_label() for ax in plot.figure.axes for line in ax.get_lines()]
        assert labels == ["Train loss", "Validation loss", "val_accuracy"]
    finally:
        matplotlib.use(previous)


def test_the_plot_saves_where_asked_and_hands_the_figure_over(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    received = []
    run([HistoryPlot(save_dir=tmp_path / "plots", on_figure=received.append, log_to_mlflow=False)])
    assert sorted(p.name for p in (tmp_path / "plots").iterdir()) == ["history.csv", "training_curves.png"]
    assert len(received) == 1


def test_the_plot_is_logged_to_an_active_run(fake_mlflow) -> None:
    pytest.importorskip("matplotlib")
    fake_mlflow.run_active = True
    run([HistoryPlot()])
    (upload,) = fake_mlflow.of("log_artifacts")
    assert upload[1] == "plots" and upload[2] == ["history.csv", "training_curves.png"]


def test_the_plot_skips_mlflow_without_a_run(fake_mlflow, caplog) -> None:
    pytest.importorskip("matplotlib")
    run([HistoryPlot(log_to_mlflow=True)])
    assert fake_mlflow.of("log_artifacts") == [] and "no run is active" in caplog.text
    run([HistoryPlot(log_to_mlflow="auto")])
    assert fake_mlflow.calls == []


def test_the_plot_shows_as_an_image_in_a_notebook_and_not_in_a_script(monkeypatch) -> None:
    pytest.importorskip("matplotlib")
    ipython = pytest.importorskip("IPython")
    from IPython import display as ipython_display

    shown = []
    monkeypatch.setattr(ipython_display, "display", shown.append)
    run([HistoryPlot(log_to_mlflow=False)])  # a script, with no kernel
    assert shown == []
    run([HistoryPlot(log_to_mlflow=False, display=True)])
    monkeypatch.setattr(ipython, "get_ipython", lambda: types.SimpleNamespace(kernel=object()))
    run([HistoryPlot(log_to_mlflow=False)])  # a notebook's kernel
    run([HistoryPlot(log_to_mlflow=False, display=False)])
    assert len(shown) == 2
    assert all(image.data.startswith(b"\x89PNG") for image in shown)  # an image, even without pyplot


def test_the_plot_without_matplotlib_says_what_to_install(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match=r"torchstack64\[plots\]"):
        HistoryPlot()


def test_the_training_curves_draw_any_history() -> None:
    pytest.importorskip("matplotlib")
    from torchstack64.callbacks import training_curves

    figure = training_curves([{"train_loss": 1.0}, {"train_loss": 0.5}])
    assert [line.get_label() for line in figure.axes[0].get_lines()] == ["Train loss"]
    both = training_curves([{"train_loss": 1.0, "val_a": 0.1, "val_b": 0.2}])
    assert both.axes[1].get_ylabel() == "Metric"


def test_the_trainers_hooks_and_the_callback_base_name_the_same_methods() -> None:
    methods = {name for name in vars(Callback) if name.startswith("on_")}
    assert {hook.value for hook in Hook} == methods


# -- a bundle the logger cannot prove ----------------------------------------------------------------


class Epochs(Callback):
    def __init__(self) -> None:
        self.begun = 0

    def on_epoch_begin(self, trainer, epoch) -> None:
        self.begun += 1


def validation() -> LabeledData:
    return LabeledData([[0.0], [1.0]], [0.0, 1.0], prepare=torch.tensor, targets=[[0.0], [1.0]])


def test_a_save_that_cannot_prove_its_bundles_is_refused_before_the_first_epoch(fake_mlflow) -> None:
    fake_mlflow.run_active = True
    epochs = Epochs()
    with pytest.raises(
        ValueError,
        match=r"bundle=save_bundle cannot prove the bundles it writes: pass "
        r"bundle=functools.partial\(save_bundle, data=val, predictor=TorchClassifier\)",
    ):
        run([MLflowLogger(bundle=save_bundle), epochs])
    assert epochs.begun == 0  # refused at the start, not after the last epoch
    with pytest.raises(ValueError, match="data is the validation data training used: a LabeledData"):
        run([MLflowLogger(bundle=functools.partial(save_bundle, data=[[0.0], [1.0]]))])


def test_a_save_with_its_data_and_a_writer_of_ones_own_both_begin(fake_mlflow) -> None:
    writers = [
        functools.partial(save_bundle, data=validation(), predictor=TorchClassifier),
        functools.partial(functools.partial(save_bundle), data=validation(), predictor=TorchClassifier),
        lambda model, folder: None,  # a project's own writer is its own business
    ]
    for writer in writers:
        _, result = run([MLflowLogger(bundle=writer, required=False)])
        assert result.status is FitStatus.COMPLETED


def test_save_bundle_writes_the_fits_model_proved_and_the_logger_uploads_it(
    fake_mlflow, tmp_path, monkeypatch
) -> None:
    from torchstack64 import LabelSchema

    pytest.importorskip("safetensors")
    monkeypatch.chdir(tmp_path)
    fake_mlflow.run_active = True
    schema = LabelSchema.of(["no", "yes"], threshold=0.5)
    data = LabeledData(
        [[0.0], [1.0], [2.0], [3.0]], ["no", "yes", "yes", "yes"], prepare=torch.tensor, schema=schema
    )
    run([MLflowLogger(bundle=functools.partial(save_bundle, data=data, predictor=TorchClassifier))])
    (upload,) = fake_mlflow.of("log_artifacts")
    assert upload[1] == "model"
    assert {"bundle.json", "network.pt", "weights.safetensors", "prepare.pt", "reading.json"} <= set(
        upload[2]
    )
    assert "proofs/example.json" in upload[2]
    assert sorted(p.name for p in tmp_path.iterdir()) == []  # written in a temporary folder, then deleted
