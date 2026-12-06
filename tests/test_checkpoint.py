"""A fit stopped and resumed gives the same history as one that never stopped."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from torchstack64.callbacks import Callback, Checkpointing
from torchstack64.core import CheckpointError
from torchstack64.metrics import AccuracyMetric
from torchstack64.training import (
    BestCheckpoint,
    FitConfig,
    FitState,
    FitStatus,
    Monitor,
    OptimConfig,
    Predictions,
    SupervisedTask,
    Trainer,
    TrainingHistory,
)
from torchstack64.training.trainer.adapters import capture_callback_states, restore_callback_states


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 2))

    def forward(self, x):
        return self.body(x)


def loaders(generator_seed: int | None = None):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(64, 4, generator=generator)
    y = (x[:, 0] + x[:, 1] > 0).long()
    own = None if generator_seed is None else torch.Generator().manual_seed(generator_seed)
    train = DataLoader(
        TensorDataset(x[:48], y[:48]), batch_size=8, shuffle=True, generator=own
    )  # shuffles with the global RNG unless it was given a generator of its own
    val = DataLoader(TensorDataset(x[48:], y[48:]), batch_size=8)
    return train, val


def task():
    return SupervisedTask(
        nn.CrossEntropyLoss(), optim=OptimConfig(lr=0.05, warmup=0.2), to_preds=lambda z: z.argmax(1)
    )


def config(**kwargs):
    return FitConfig(
        epochs=4, seed=11, monitor=Monitor(AccuracyMetric(), "max"), early_stopping_patience=None, **kwargs
    )


class StopAfter(Callback):
    def __init__(self, epoch: int) -> None:
        self.epoch = epoch

    def on_epoch_end(self, trainer, result) -> None:
        if result.epoch == self.epoch:
            trainer.request_stop("simulated crash")


class Tally:
    """Not a `Callback`: it counts the epochs it heard and keeps the count as its state, so any object with
    the two methods is saved and restored."""

    def __init__(self, count: int = 0) -> None:
        self.count = count

    def on_epoch_end(self, trainer, result) -> None:
        self.count += 1

    def state_dict(self) -> dict:
        return {"count": self.count}

    def load_state_dict(self, state) -> None:
        self.count = state["count"]


def columns(history):
    return {name: history.column(name) for name in ("train_loss", "val_loss", "val_accuracy", "lr")}


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_a_resumed_fit_gives_the_same_history_as_an_uninterrupted_one(tmp_path, precision) -> None:
    train, val = loaders()
    torch.manual_seed(0)
    straight_tally = Tally()
    straight = Trainer(Net(), task(), config(precision=precision), [straight_tally]).fit(train, val)

    torch.manual_seed(0)
    first = Trainer(
        Net(), task(), config(precision=precision), [Tally(), Checkpointing(tmp_path), StopAfter(2)]
    )
    assert first.fit(train, val).epochs_run == 2
    assert Checkpointing.latest(tmp_path) == tmp_path / "last.pt"

    torch.manual_seed(123)  # a different initialization: the weights come from the file
    resumed_tally = Tally()
    second = Trainer(Net(), task(), config(precision=precision), [resumed_tally, Checkpointing(tmp_path)])
    resumed = second.fit(train, val, resume_from=Checkpointing.latest(tmp_path))

    assert resumed.epochs_run == 4 and resumed.optimization_steps == straight.optimization_steps
    assert resumed_tally.count == straight_tally.count == 4  # the first two epochs' count came from the file
    for name, values in columns(straight.history).items():
        assert columns(resumed.history)[name] == pytest.approx(values, abs=1e-6), name
    assert resumed.best_epoch == straight.best_epoch
    assert torch.equal(resumed.best_predictions.select(), straight.best_predictions.select())


def test_a_resumed_fit_continues_the_shuffle_of_a_loader_with_its_own_generator(tmp_path) -> None:
    train, val = loaders(generator_seed=5)
    torch.manual_seed(0)
    straight = Trainer(Net(), task(), config()).fit(train, val)

    train, val = loaders(generator_seed=5)
    torch.manual_seed(0)
    first = Trainer(Net(), task(), config(), [Checkpointing(tmp_path), StopAfter(2)])
    assert first.fit(train, val).epochs_run == 2

    train, val = loaders(generator_seed=5)  # a new process builds the loader again, at its first epoch
    torch.manual_seed(123)
    second = Trainer(Net(), task(), config(), [Checkpointing(tmp_path)])
    resumed = second.fit(train, val, resume_from=Checkpointing.latest(tmp_path))

    assert resumed.epochs_run == 4
    for name, values in columns(straight.history).items():
        assert columns(resumed.history)[name] == pytest.approx(values, abs=1e-6), name


def test_checkpointing_writes_every_n_epochs_and_when_stopping(tmp_path, monkeypatch) -> None:
    train, val = loaders()
    saves = []
    wrote = []
    real_save = Trainer.save_state

    def spy(trainer, path, *args, **kwargs):
        wrote.append(path)  # not the file's modification time: two saves can share one clock tick
        return real_save(trainer, path, *args, **kwargs)

    monkeypatch.setattr(Trainer, "save_state", spy)

    class Count(Checkpointing):
        def on_epoch_end(self, trainer, result) -> None:
            wrote.clear()
            super().on_epoch_end(trainer, result)
            if wrote:
                saves.append(result.epoch)

    six = FitConfig(epochs=6, early_stopping_patience=None)
    Trainer(Net(), task(), six, [StopAfter(4), Count(tmp_path, every_n_epochs=3)]).fit(train, val)
    assert saves == [3, 4]  # every third epoch, and the epoch where the fit was asked to stop
    assert Checkpointing.latest(tmp_path / "nothing") is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["last.pt"]
    with pytest.raises(ValueError):
        Checkpointing(tmp_path, every_n_epochs=0)


def test_a_state_from_another_model_is_refused(tmp_path) -> None:
    train, val = loaders()
    Trainer(Net(), task(), FitConfig(epochs=1), [Checkpointing(tmp_path)]).fit(train, val)
    with pytest.raises(CheckpointError, match="another model"):
        Trainer(nn.Linear(4, 2), task(), FitConfig(epochs=2)).fit(
            train, val, resume_from=tmp_path / "last.pt"
        )
    with pytest.raises(CheckpointError, match="no training state"):
        Trainer(Net(), task(), FitConfig(epochs=2)).fit(train, val, resume_from=tmp_path / "missing.pt")
    (tmp_path / "other.pt").write_bytes(b"")
    torch.save({"format": "something else"}, tmp_path / "other.pt")
    with pytest.raises(CheckpointError, match="not a torchstack64 training state"):
        Trainer(Net(), task(), FitConfig(epochs=2)).fit(train, val, resume_from=tmp_path / "other.pt")


def test_a_state_with_another_scheduler_setup_is_refused(tmp_path) -> None:
    train, val = loaders()
    Trainer(Net(), task(), FitConfig(epochs=1), [Checkpointing(tmp_path)]).fit(train, val)
    constant = SupervisedTask(nn.CrossEntropyLoss(), optim=OptimConfig(lr=0.05))
    with pytest.raises(CheckpointError, match="scheduler"):
        Trainer(Net(), constant, FitConfig(epochs=2)).fit(train, val, resume_from=tmp_path / "last.pt")


def test_a_fit_state_keeps_its_progress_and_not_its_stop_request() -> None:
    state = FitState(epoch=3, optimization_step=30, patience=2, seconds=5.0)
    state.history = TrainingHistory([{"val_loss": 0.9}, {"val_loss": 0.7}, {"val_loss": 0.8}])
    predictions = Predictions({"preds": torch.tensor([1, 0])}, targets=torch.tensor([1, 1]), ids=["a", "b"])
    state.best = BestCheckpoint(2, 0.7, {"w": torch.ones(2), "n": 4}, predictions)
    state.request_stop("enough", FitStatus.STOPPED)
    state.fail(RuntimeError("boom"))

    saved = state.state_dict(elapsed=1.5)
    assert saved["seconds"] == 6.5
    assert set(saved) == {"epoch", "optimization_step", "patience", "seconds", "history", "best"}

    restored = FitState()
    restored.load_state_dict(saved)
    assert (restored.epoch, restored.optimization_step, restored.patience, restored.seconds) == (
        3,
        30,
        2,
        6.5,
    )
    assert restored.history.column("val_loss") == [0.9, 0.7, 0.8]
    assert restored.best is not None and (restored.best.epoch, restored.best.score) == (2, 0.7)
    assert torch.equal(restored.best.state["w"], torch.ones(2)) and restored.best.state["n"] == 4
    assert restored.best.predictions is not None and restored.best.predictions.ids == ["a", "b"]
    assert restored.status is FitStatus.RUNNING and not restored.should_stop and restored.error is None

    empty = FitState()
    empty.load_state_dict(FitState().state_dict())
    assert empty.best is None and len(empty.history) == 0


def test_saving_needs_a_fit_in_progress(tmp_path) -> None:
    trainer = Trainer(Net(), task())
    with pytest.raises(CheckpointError, match="fit in progress"):
        trainer.save_state(tmp_path / "x.pt")
    (tmp_path / "x.pt").write_bytes(b"")
    with pytest.raises(CheckpointError, match="built its optimizer"):
        trainer.load_state(tmp_path / "x.pt")


def test_the_file_loads_with_weights_only(tmp_path) -> None:
    train, val = loaders()
    Trainer(Net(), task(), config(keep_best="device"), [Checkpointing(tmp_path)]).fit(train, val)
    payload = torch.load(tmp_path / "last.pt", weights_only=True)
    assert payload["format"] == "torchstack64.training-state" and payload["epoch"] == 4
    resumed = Trainer(Net(), task(), config(keep_best="device"))
    result = resumed.fit(train, val, resume_from=tmp_path / "last.pt")
    steps = payload["optimization_step"]
    assert result.epochs_run == 4 and result.optimization_steps == steps  # nothing left to run


def test_the_state_of_the_callbacks_that_have_one_is_captured_and_handed_back_to_its_place() -> None:
    states = capture_callback_states(Trainer(Net(), task(), callbacks=[StopAfter(1), Tally(3)]))
    assert states == {"1:Tally": {"count": 3}}  # keyed by place and class; StopAfter keeps no state

    same_place = Tally()
    restore_callback_states(Trainer(Net(), task(), callbacks=[StopAfter(1), same_place]), states)
    assert same_place.count == 3

    other_place = Tally()
    restore_callback_states(Trainer(Net(), task(), callbacks=[other_place, StopAfter(1)]), states)
    assert other_place.count == 0  # that state belongs to place 1, not to place 0
