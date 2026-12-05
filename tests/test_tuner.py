"""The search: one fit per trial, with the values the study proposed, against the real Optuna (studies in
memory, one on disk) and, for what a trial leaves in a tracker, the real MLflow."""

from __future__ import annotations

import logging
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
import torch
from scripted_task import ScriptedTask
from torch import nn

from torchstack64 import FitConfig, Monitor, OptimConfig, SearchConfig, SupervisedTask, Trainer, Tuner
from torchstack64.callbacks import Callback, HistoryPlot, MLflowLogger, default_stack
from torchstack64.core import MissingExtraError, NoActiveRunError
from torchstack64.metrics import AccuracyMetric
from torchstack64.training import FitStatus

optuna = pytest.importorskip("optuna")
optuna.logging.set_verbosity(optuna.logging.WARNING)
from optuna.distributions import FloatDistribution, IntDistribution  # noqa: E402

ONE = [0]
CONFIG = FitConfig(epochs=3, early_stopping_patience=None, seed=0)


def network(width: int = 1, *, bias: bool = False) -> nn.Module:
    return nn.Linear(1, width, bias=bias)


@dataclass
class Valley(ScriptedTask):
    """Every epoch, the validation loss is the script's plus how far `lr` is from 0.3: each trial has a score
    of its own, and the best `lr` is known."""

    val_losses: Any = (0.2, 0.0, 0.1)

    def validation_step(self, model, batch, ctx):
        step = super().validation_step(model, batch, ctx)
        return replace(step, loss=step.loss + abs(self.lr - 0.3))


class PruneTrials:
    """A pruner that gives up the trials whose numbers it is given, once they have reported `after` epochs."""

    def __init__(self, *numbers: int, after: int = 1) -> None:
        self.numbers, self.after = numbers, after

    def prune(self, study, trial) -> bool:
        return trial.number in self.numbers and len(trial.intermediate_values) >= self.after


class Heard(Callback):
    """What a callback hears of each fit: its parameters, its last epoch and how it ended."""

    def __init__(self) -> None:
        self.params: list[dict[str, Any]] = []
        self.epochs: list[int] = []
        self.statuses: list[str] = []

    def on_train_begin(self, trainer) -> None:
        self.params.append(dict(trainer.params))
        self.epochs.append(0)

    def on_epoch_end(self, trainer, result) -> None:
        self.epochs[-1] = result.epoch

    def on_train_end(self, trainer, result) -> None:
        self.statuses.append(result.status.value)


def tuner_over(*lrs: float, task=None, config=CONFIG, pruner=None, callbacks=()) -> tuple[Tuner, Any]:
    """A tuner of `lr`, and a study that tries these values in this order."""
    search = SearchConfig(space={"task.lr": FloatDistribution(0.0, 1.0)}, n_trials=len(lrs))
    study = optuna.create_study(pruner=pruner)
    for lr in lrs:
        study.enqueue_trial({"task.lr": lr})
    return Tuner(network, task or Valley(), config, search, callbacks), study


def states(study) -> list[str]:
    return [trial.state.name for trial in study.trials]


# -- the space ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Own:
    """A task of a project's own: fields of its own, a configuration inside it and a mapping."""

    optim: OptimConfig = OptimConfig(lr=1e-2)
    smoothing: float = 0.0
    weights: Mapping[str, float] = field(default_factory=lambda: {"main": 1.0, "aux": 0.5})


def test_a_name_reaches_the_network_the_task_and_the_loop_as_the_fit_records_it() -> None:
    values = {
        "model.width": 3,
        "task.optim.lr": 0.5,
        "task.smoothing": 0.1,
        "task.weights.aux": 0.25,
        "fit.accumulate": 2,
    }
    task = Own()
    tuner = Tuner(network, task, CONFIG, SearchConfig(space={name: [v] for name, v in values.items()}))
    trainer = tuner.build_trainer(values)
    assert trainer.model.out_features == 3
    assert trainer.task.optim == replace(task.optim, lr=0.5) and trainer.task.smoothing == 0.1
    assert trainer.task.weights == {"main": 1.0, "aux": 0.25}
    assert trainer.config == replace(CONFIG, accumulate=2)
    assert task == Own() and tuner.config is CONFIG  # the ones given are not touched


def test_a_list_is_options_and_a_distribution_a_range() -> None:
    space = {"model.width": IntDistribution(1, 4), "model.bias": [True, False], "task.lr": [0.1, 0.2]}
    study = Tuner(network, Valley(), CONFIG, SearchConfig(space=space, n_trials=8)).search(ONE, ONE)
    for trial in study.trials:
        assert trial.params["model.width"] in (1, 2, 3, 4)
        assert trial.params["model.bias"] in (True, False) and trial.params["task.lr"] in (0.1, 0.2)


@pytest.mark.parametrize(
    ("name", "values", "message"),
    [
        ("task.optim.learning_rate", [1e-3], r"the names under 'task' are .*task\.optim\.lr"),
        ("model.layers", [1, 2], r"the names under 'model' are model\.width, model\.bias"),
        ("fit.monitor.mode", ["min"], "the monitor scores the trials"),
        ("task.optim.warmup", FloatDistribution(0.0, 1.5), r"warmup is a share .* got 1\.5"),
        ("fit.accumulate", [1, 0], "accumulate must be at least 1"),
    ],
)
def test_a_wrong_name_or_range_is_refused_before_anything_trains(name, values, message) -> None:
    with pytest.raises(ValueError, match=message):
        Tuner(network, Own(), CONFIG, SearchConfig(space={name: values}))


def test_a_function_that_takes_any_argument_takes_any_name() -> None:
    def anything(**arguments: Any) -> nn.Module:
        return network(**arguments)

    tuner = Tuner(anything, Valley(), CONFIG, SearchConfig(space={"model.width": [2]}))
    assert tuner.build_trainer({"model.width": 2}).model.out_features == 2


def test_a_task_that_is_not_a_dataclass_has_no_names() -> None:
    class Plain:
        lr = 1.0

    with pytest.raises(ValueError, match="nothing is called 'task.lr'; the names under 'task' are none"):
        Tuner(network, Plain(), CONFIG, SearchConfig(space={"task.lr": [0.1]}))


def test_a_search_says_what_is_wrong_with_itself() -> None:
    with pytest.raises(ValueError, match="space is empty"):
        SearchConfig(space={})
    with pytest.raises(ValueError, match="n_trials must be at least 1"):
        SearchConfig(space={"task.lr": [1.0]}, n_trials=0)
    for name in ("lr", "task", "optim.lr", "task."):
        with pytest.raises(ValueError, match=r"starts with 'model\.', 'task\.' or 'fit\.'"):
            SearchConfig(space={name: [1.0]})
    with pytest.raises(ValueError, match="a list of options, or a distribution"):  # options, or the ends?
        SearchConfig(space={"model.dropout": (0.1, 0.5)})


def test_a_network_is_refused_where_its_class_belongs() -> None:
    with pytest.raises(TypeError, match=r"each trial needs new weights.*Pass the class, `Linear`"):
        Tuner(network(), Valley(), CONFIG, SearchConfig(space={"task.lr": [0.1]}))


def test_the_class_of_the_network_is_searched_like_a_function_that_builds_it() -> None:
    class Wide(nn.Module):
        def __init__(self, width: int = 1, *, bias: bool = False) -> None:
            super().__init__()
            self.layer = nn.Linear(1, width, bias=bias)

    space = {"model.width": [2, 3], "model.bias": [False], "task.lr": [0.3]}
    tuner = Tuner(Wide, Valley(), CONFIG, SearchConfig(space=space, n_trials=2))
    study = tuner.search(ONE, ONE)
    assert {trial.params["model.width"] for trial in study.trials} <= {2, 3}
    assert tuner.best_trainer is not None
    assert isinstance(tuner.best_trainer.model, Wide)
    assert tuner.best_trainer.model.layer.out_features == study.best_params["model.width"]

    values = {"model.in_features": 1, "model.out_features": 2}
    own = Tuner(nn.Linear, Valley(), CONFIG, SearchConfig(space={name: [v] for name, v in values.items()}))
    assert own.build_trainer(values).model.out_features == 2  # a class of the library's, too
    with pytest.raises(ValueError, match="nothing is called 'model.width'; the names under 'model' are"):
        Tuner(nn.Linear, Valley(), CONFIG, SearchConfig(space={"model.width": [3]}))


def test_without_optuna_the_search_says_what_to_install(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "optuna", None)
    monkeypatch.setitem(sys.modules, "optuna.distributions", None)
    with pytest.raises(MissingExtraError, match=r"torchstack64\[optuna\]"):
        SearchConfig(space={"task.lr": [0.1]})


# -- the trials -----------------------------------------------------------------------------------------


def test_each_trial_is_a_fit_and_the_study_keeps_how_it_went() -> None:
    heard = Heard()
    tuner, study = tuner_over(0.9, 0.4, 0.7, callbacks=[heard])
    assert tuner.search(ONE, ONE, study=study) is study is tuner.study
    assert [trial.value for trial in study.trials] == pytest.approx([0.6, 0.1, 0.4])
    assert study.best_params == {"task.lr": 0.4}
    assert study.best_trial.user_attrs == {
        "status": "completed",
        "best_epoch": 2,
        "epochs_run": 3,
        "stop_reason": None,
    }
    assert [params["trial.number"] for params in heard.params] == [0, 1, 2]
    assert [params["task.lr"] for params in heard.params] == [0.9, 0.4, 0.7]


def test_a_fit_records_the_arguments_its_trial_built_the_network_with() -> None:
    heard = Heard()
    space = {"model.width": [2], "task.lr": [0.5]}
    Tuner(network, Valley(), CONFIG, SearchConfig(space=space, n_trials=1), [heard]).search(ONE, ONE)
    assert heard.params[0]["model.width"] == 2 and heard.params[0]["model.class"] == "Linear"


def test_the_direction_is_the_monitors() -> None:
    space = SearchConfig(space={"task.lr": [0.1]}, n_trials=1)
    accuracy = replace(CONFIG, monitor=Monitor(AccuracyMetric(), "max"))
    assert Tuner(network, Valley(), CONFIG, space).search(ONE, ONE).direction.name == "MINIMIZE"
    study = Tuner(network, Valley(), accuracy, space).search(ONE, ONE)
    assert study.direction.name == "MAXIMIZE" and study.best_value == 1.0


def test_the_same_seed_gives_the_same_search() -> None:
    space = {"model.width": [1, 2, 3], "task.lr": FloatDistribution(0.0, 1.0)}
    runs = []
    for _ in range(2):
        tuner = Tuner(network, Valley(), CONFIG, SearchConfig(space=space, n_trials=12))
        study = tuner.search(ONE, ONE)
        assert tuner.best_trainer is not None
        runs.append(([(t.params, t.value) for t in study.trials], tuner.best_trainer.model.weight))
        torch.rand(3)  # what ran in between does not matter
    assert runs[0][0] == runs[1][0] and torch.equal(runs[0][1], runs[1][1])


def test_a_trial_the_study_gives_up_is_pruned_and_every_callback_hears_its_last_epoch(caplog) -> None:
    heard = Heard()
    tuner, study = tuner_over(0.9, 0.4, pruner=PruneTrials(0, after=2), callbacks=[heard])
    with caplog.at_level(logging.INFO, logger="torchstack64"):
        tuner.search(ONE, ONE, study=study)
    assert states(study) == ["PRUNED", "COMPLETE"]
    pruned = study.trials[0].user_attrs
    assert pruned["status"] == "pruned" and pruned["epochs_run"] == 2
    assert pruned["stop_reason"].startswith("pruned by Optuna at epoch 2 (val_loss=")
    assert heard.epochs == [2, 3] and heard.statuses == ["pruned", "completed"]
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_a_trial_that_stopped_early_at_the_epoch_it_would_be_pruned_counts() -> None:
    task = Valley(val_losses=(0.0, 0.5, 0.6, 0.7))
    config = replace(CONFIG, epochs=4, early_stopping_patience=2)
    tuner, study = tuner_over(0.4, task=task, config=config, pruner=PruneTrials(0, after=3))
    tuner.search(ONE, ONE, study=study)
    assert states(study) == ["COMPLETE"] and study.trials[0].value == pytest.approx(0.1)
    assert study.trials[0].user_attrs["status"] == "stopped_early"


def test_a_trial_that_diverged_fails_and_the_search_goes_on() -> None:
    @dataclass
    class Diverges(Valley):
        def validation_step(self, model, batch, ctx):
            step = super().validation_step(model, batch, ctx)
            return replace(step, loss=torch.tensor(math.nan)) if self.lr > 0.8 else step

    tuner, study = tuner_over(0.9, 0.4, task=Diverges())
    tuner.search(ONE, ONE, study=study)
    assert states(study) == ["FAIL", "COMPLETE"]
    assert study.trials[0].user_attrs["status"] == "stopped"
    assert tuner.best_trainer is not None and tuner.best_trainer.task.lr == 0.4


def test_a_task_that_keeps_something_starts_each_trial_without_it() -> None:
    task = Valley()
    tuner, study = tuner_over(0.4, 0.5, task=task)
    tuner.search(ONE, ONE, study=study)
    assert tuner.best_trainer is not None
    assert tuner.best_trainer.task.validations == 3 and task.validations == 0


# -- the best trial -------------------------------------------------------------------------------------


def test_the_best_trainer_is_a_finished_fit_that_training_again_repeats() -> None:
    tuner, study = tuner_over(0.9, 0.4, 0.7)
    tuner.search(ONE, ONE, study=study)
    best = tuner.best_trainer
    assert isinstance(best, Trainer) and best.state.status is FitStatus.COMPLETED
    assert best.best.epoch == 2 and best.best.score == pytest.approx(study.best_value)
    again = tuner.build_trainer(study.best_params)
    assert again.fit(ONE, ONE).best_score == study.best_value
    assert torch.equal(best.model.weight, again.model.weight)


def test_a_fit_of_the_best_trainer_after_the_search_is_not_a_trial() -> None:
    heard = Heard()
    tuner, study = tuner_over(0.4, callbacks=[heard])
    tuner.search(ONE, ONE, study=study)
    assert tuner.best_trainer.callbacks == [heard]
    assert "trial.number" not in tuner.best_trainer.fit(ONE, ONE).params


def test_the_winner_trains_longer_with_callbacks_of_its_own() -> None:
    heard = Heard()
    tuner, study = tuner_over(0.4, callbacks=[Heard()])
    tuner.search(ONE, ONE, study=study)
    final = tuner.build_trainer({**study.best_params, "fit.epochs": 7}, callbacks=[heard])
    assert final.fit(ONE, ONE).epochs_run == 7 and final.task.lr == 0.4
    assert final.callbacks == [heard]
    with pytest.raises(ValueError, match="starts with"):
        tuner.build_trainer({"epochs.fit": 7})


# -- the study ------------------------------------------------------------------------------------------


class StopAt(Callback):
    """The notebook's stop button, pressed in the middle of a trial."""

    def __init__(self, trial: int) -> None:
        self.trial = trial

    def on_epoch_end(self, trainer, result) -> None:
        if trainer.params["trial.number"] == self.trial:
            raise KeyboardInterrupt


def test_an_interrupted_search_keeps_what_it_found_and_goes_on_from_there() -> None:
    tuner, study = tuner_over(0.4, 0.9, 0.5, callbacks=[StopAt(2)])
    with pytest.raises(KeyboardInterrupt):
        tuner.search(ONE, ONE, study=study)
    assert tuner.study is study and states(study) == ["COMPLETE", "COMPLETE", "FAIL"]
    best = tuner.best_trainer
    assert best is not None and best.task.lr == 0.4
    study.enqueue_trial({"task.lr": 0.8})
    study.enqueue_trial({"task.lr": 0.31})
    tuner.search(ONE, ONE, study=tuner.study)
    assert len(study.trials) == 6
    assert tuner.best_trainer is not best and tuner.best_trainer.task.lr == 0.31


def test_a_new_search_forgets_the_best_trainer_of_the_last_one() -> None:
    tuner, study = tuner_over(0.31)
    tuner.search(ONE, ONE, study=study)
    worse = optuna.create_study()
    worse.enqueue_trial({"task.lr": 0.9})
    tuner.search(ONE, ONE, study=worse)
    assert tuner.study is worse and tuner.best_trainer.task.lr == 0.9


def test_a_study_on_disk_is_continued_by_another_process(tmp_path) -> None:
    url = f"sqlite:///{(tmp_path / 'search.db').as_posix()}"

    def another_process(lr: float) -> Tuner:
        study = optuna.create_study(study_name="valley", storage=url, load_if_exists=True)
        study.enqueue_trial({"task.lr": lr})
        tuner, _ = tuner_over(lr)
        tuner.search(ONE, ONE, study=study)
        return tuner

    assert another_process(0.31).best_trainer is not None
    second = another_process(0.9)
    assert len(second.study.trials) == 2 and second.study.best_params == {"task.lr": 0.31}
    assert second.best_trainer is None  # the best network was the other process's
    again = second.build_trainer(second.study.best_params).fit(ONE, ONE)
    assert again.best_score == pytest.approx(second.study.best_value)


def test_a_study_that_disagrees_with_the_monitor_runs_nothing() -> None:
    heard = Heard()
    tuner, _ = tuner_over(0.4, callbacks=[heard])
    with pytest.raises(ValueError, match="direction='minimize' alone; this one has maximize"):
        tuner.search(ONE, ONE, study=optuna.create_study(direction="maximize"))
    with pytest.raises(ValueError, match="this one has minimize, minimize"):
        tuner.search(ONE, ONE, study=optuna.create_study(directions=["minimize", "minimize"]))
    assert heard.epochs == [] and tuner.study is None


# -- what a trial leaves in MLflow -----------------------------------------------------------------------


def test_in_a_search_the_logger_gives_each_trial_a_run_inside_the_notebooks(mlflow) -> None:
    from torchstack64.utils import best_run, child_runs

    space = {"model.width": [2], "task.lr": FloatDistribution(0.0, 1.0)}
    search = SearchConfig(space=space, n_trials=3, pruner=PruneTrials(1))  # type: ignore[arg-type]
    tuner = Tuner(network, Valley(), CONFIG, search, [MLflowLogger(tags={"mine": "yes"})])
    with mlflow.start_run(run_name="search") as parent:
        study = tuner.search(ONE, ONE)
        assert mlflow.active_run().info.run_id == parent.info.run_id

    runs = child_runs(parent).set_index("params.trial.number").sort_index()
    assert list(runs["tags.mlflow.runName"]) == ["trial-0", "trial-1", "trial-2"]
    assert (runs["status"] == "FINISHED").all()  # a pruned trial is how a search goes, not a failure
    assert list(runs["tags.torchstack64.status"]) == ["completed", "pruned", "completed"]
    assert (runs["params.model.width"] == "2").all() and (runs["tags.mine"] == "yes").all()
    for trial in study.trials:
        assert float(runs.loc[str(trial.number), "params.task.lr"]) == pytest.approx(trial.params["task.lr"])
    best = best_run(parent, CONFIG.monitor)
    assert best.data.params["trial.number"] == str(study.best_trial.number)
    assert best.data.metrics["best_val_loss"] == pytest.approx(study.best_value)
    assert mlflow.get_run(parent.info.run_id).data.params == {}  # the search's own run stays the notebook's


def test_the_run_of_a_trial_says_whether_it_was_stopped_or_failed(mlflow) -> None:
    from torchstack64.utils import child_runs

    class Fails(Callback):
        def on_epoch_end(self, trainer, result) -> None:
            raise RuntimeError("the disk is full")

    for breaks, error, status in (
        (StopAt(0), KeyboardInterrupt, "KILLED"),
        (Fails(), RuntimeError, "FAILED"),
    ):
        tuner, study = tuner_over(0.4, callbacks=[breaks, MLflowLogger()])
        with mlflow.start_run() as parent:
            with pytest.raises(error):
                tuner.search(ONE, ONE, study=study)
            assert mlflow.active_run().info.run_id == parent.info.run_id
        assert list(child_runs(parent)["status"]) == [status]


def test_a_search_with_a_logger_and_no_run_stops_before_it_trains(mlflow) -> None:
    heard = Heard()
    tuner, study = tuner_over(0.4, 0.5, callbacks=[MLflowLogger(), heard])
    with pytest.raises(NoActiveRunError, match="mlflow.start_run"):
        tuner.search(ONE, ONE, study=study)
    assert len([t for t in study.trials if t.state.is_finished()]) == 1 and heard.epochs == []


def test_what_the_default_stack_logs_at_the_end_of_a_trial_is_in_the_trials_run(mlflow) -> None:
    from torchstack64.utils import child_runs

    stack = default_stack(progress=False)
    assert any(isinstance(callback, HistoryPlot) for callback in stack)
    tuner, study = tuner_over(0.4, 0.5, callbacks=stack)
    with mlflow.start_run() as parent:
        tuner.search(ONE, ONE, study=study)
    client = mlflow.MlflowClient()
    assert client.list_artifacts(parent.info.run_id) == []
    for run_id in child_runs(parent)["run_id"]:
        assert "plots" in [artifact.path for artifact in client.list_artifacts(run_id)]


# -- from the search to a service ------------------------------------------------------------------------


def test_the_best_network_is_saved_and_served_like_any_trained_one(tmp_path) -> None:
    from torchstack64 import LabeledData, LabelSchema, TorchClassifier, load_trusted_predictor, save_bundle

    torch.manual_seed(0)
    inputs = [[float(x), float(y)] for x, y in torch.randn(96, 2)]
    labels = ["above" if y > 1 else "right" if x > 0 else "left" for x, y in inputs]
    schema = LabelSchema.of(["left", "right", "above"])
    data = LabeledData(inputs, labels, prepare=torch.tensor, schema=schema)
    train, val = data[range(64)], data[range(64, 96)]
    task = SupervisedTask(nn.CrossEntropyLoss(), to_preds=lambda logits: logits.argmax(1))
    config = FitConfig(epochs=8, monitor=Monitor(AccuracyMetric(), "max"), seed=0)
    space = {"task.optim.lr": FloatDistribution(1e-2, 1e-1, log=True)}
    tuner = Tuner(lambda: nn.Linear(2, 3), task, config, SearchConfig(space=space, n_trials=3))
    study = tuner.search(train.loader(batch_size=16, shuffle=True), val.loader(batch_size=32))

    save_bundle(tuner.best_trainer.model, tmp_path / "best", data=val, predictor=TorchClassifier)
    served = load_trusted_predictor(tmp_path / "best").predict(val.inputs)
    right = sum(answer == label for answer, label in zip(served, val.labels, strict=True))
    assert right / len(served) == pytest.approx(study.best_value)
