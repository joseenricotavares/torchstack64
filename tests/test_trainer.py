"""The trainer's guarantees, each with its test."""

import logging
import math
from dataclasses import dataclass

import pytest
import torch
from scripted_task import ScriptedTask
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from torchstack64.callbacks import Callback
from torchstack64.metrics import AccuracyMetric
from torchstack64.training import (
    FitConfig,
    FitStatus,
    Monitor,
    OptimConfig,
    Optimization,
    Step,
    SupervisedTask,
    Trainer,
)

# epoch 1 = 0.5 (best), 2 = 0.4 (best), 3 = 0.45 (patience 1), 4 = 0.46 (patience 2: stop)
VAL_LOSSES = [0.5, 0.4, 0.45, 0.46, 0.99]
ONE_BATCH = [0]


def zero_model() -> nn.Linear:
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    return model


class Recording(Callback):
    def __init__(self) -> None:
        self.events: list = []

    def on_train_begin(self, trainer) -> None:
        self.events.append("train_begin")

    def on_epoch_begin(self, trainer, epoch) -> None:
        self.events.append(("epoch_begin", epoch))

    def on_train_batch_begin(self, trainer, batch, ctx) -> None:
        self.events.append(("batch", ctx.epoch, ctx.batch_index))

    def on_optimization_step_end(self, trainer, record) -> None:
        self.events.append(("step", record.optimization_step))

    def on_validation_begin(self, trainer) -> None:
        self.events.append("validation_begin")

    def on_validation_end(self, trainer, evaluation) -> None:
        self.events.append(("validation_end", round(evaluation.loss, 6)))

    def on_epoch_end(self, trainer, result) -> None:
        self.events.append(("epoch_end", result.epoch, result.improved, result.patience))

    def on_train_end(self, trainer, result) -> None:
        self.events.append(("train_end", result.status))


def fit(val_losses=VAL_LOSSES, callbacks=(), **config):
    config.setdefault("epochs", 5)
    config.setdefault("early_stopping_patience", 2)
    trainer = Trainer(zero_model(), ScriptedTask(val_losses), FitConfig(**config), callbacks)
    return trainer, trainer.fit(ONE_BATCH, ONE_BATCH)


def test_the_best_epoch_is_tracked_and_patience_stops_the_fit() -> None:
    trainer, result = fit()
    assert result.status is FitStatus.STOPPED_EARLY
    assert result.epochs_run == 4 and result.best_epoch == 2
    assert result.best_score == pytest.approx(0.4)  # losses are summed in float32 on the device
    assert "did not improve for 2 epochs" in result.stop_reason
    assert trainer.history.column("val_loss") == pytest.approx(VAL_LOSSES[:4])


def test_the_model_ends_with_the_best_epochs_weights_not_the_last() -> None:
    trainer, _ = fit()
    assert trainer.model.weight.item() == 2.0  # two steps of +1 when epoch 2 was the best; four ran


def test_every_callback_finds_the_best_epochs_weights_when_the_fit_ends() -> None:
    class Packing(Callback):
        def on_train_end(self, trainer, result) -> None:
            self.weight = trainer.model.weight.item()

    first, last = Packing(), Packing()
    fit(callbacks=[first, last])
    assert first.weight == last.weight == 2.0  # restored before any `on_train_end`, whatever the order


def test_without_validation_the_model_keeps_its_last_weights() -> None:
    trainer = Trainer(zero_model(), ScriptedTask([0.5]), FitConfig(epochs=2))
    result = trainer.fit([0, 0, 0])
    assert result.best_epoch is None and trainer.model.weight.item() == 6.0  # three steps of +1, twice


def test_the_eight_hooks_fire_in_order() -> None:
    recording = Recording()
    fit([0.5, 0.4], [recording], epochs=2)
    assert recording.events == [
        "train_begin",
        ("epoch_begin", 1),
        ("batch", 1, 0),
        ("step", 1),
        "validation_begin",
        ("validation_end", 0.5),
        ("epoch_end", 1, True, 0),
        ("epoch_begin", 2),
        ("batch", 2, 0),
        ("step", 2),
        "validation_begin",
        ("validation_end", 0.4),
        ("epoch_end", 2, True, 0),
        ("train_end", FitStatus.COMPLETED),
    ]


def test_a_callback_sees_each_training_batch_as_the_step_receives_it() -> None:
    seen_by_the_step: list = []

    class Recorded(SupervisedTask):
        def training_step(self, model, batch, ctx):
            seen_by_the_step.append(batch)
            return super().training_step(model, batch, ctx)

    class Batches(Callback):
        def __init__(self) -> None:
            self.batches: list = []

        def on_train_batch_begin(self, trainer, batch, ctx) -> None:
            assert ctx.training and batch[0].device == trainer.runtime.device
            self.batches.append(batch)

    x, y = torch.randn(10, 2), torch.randn(10, 1)
    batches = Batches()
    trainer = Trainer(nn.Linear(2, 1), Recorded(nn.MSELoss()), FitConfig(epochs=2), [batches])
    trainer.fit(DataLoader(TensorDataset(x, y), batch_size=4))
    assert len(batches.batches) == 6  # three batches per epoch, two epochs
    assert all(one is other for one, other in zip(batches.batches, seen_by_the_step, strict=True))


def test_every_epoch_runs_without_patience() -> None:
    _, result = fit([0.5, 0.6, 0.7], epochs=3, early_stopping_patience=None)
    assert result.status is FitStatus.COMPLETED and result.epochs_run == 3 and result.best_epoch == 1


def test_a_callback_can_stop_the_fit_by_asking() -> None:
    class StopAtTwo(Callback):
        def on_epoch_end(self, trainer, result) -> None:
            if result.epoch == 2:
                trainer.request_stop("enough")

    _, result = fit([0.5, 0.4, 0.3], [StopAtTwo()], epochs=3)
    assert result.status is FitStatus.STOPPED and result.stop_reason == "enough" and result.epochs_run == 2


def test_a_stop_asked_mid_epoch_ends_it_at_the_next_step_and_still_validates() -> None:
    class StopAtStepTwo(Callback):
        def on_optimization_step_end(self, trainer, record) -> None:
            if record.optimization_step == 2:
                trainer.request_stop("budget")

    trainer = Trainer(zero_model(), ScriptedTask([0.5]), FitConfig(epochs=3), [StopAtStepTwo()])
    result = trainer.fit([0, 0, 0, 0], ONE_BATCH)
    assert result.optimization_steps == 2 and result.epochs_run == 1 and result.best_epoch == 1


def test_a_failure_still_restores_the_best_weights_and_ends_the_callbacks() -> None:
    class Explode(Callback):
        def on_epoch_end(self, trainer, result) -> None:
            if result.epoch == 3:
                raise RuntimeError("out of memory")

    recording = Recording()
    trainer = Trainer(
        zero_model(), ScriptedTask([0.5, 0.4, 0.3]), FitConfig(epochs=5), [Explode(), recording]
    )
    with pytest.raises(RuntimeError, match="out of memory"):
        trainer.fit(ONE_BATCH, ONE_BATCH)
    assert recording.events[-1] == ("train_end", FitStatus.FAILED)
    assert trainer.model.weight.item() == 3.0  # epoch 3 was the best when it failed
    assert trainer.state.stop_reason == "RuntimeError: out of memory"
    assert trainer.optimization is None


def test_the_stop_button_is_an_interruption_not_a_failure() -> None:
    class Interrupt(Callback):
        def on_epoch_end(self, trainer, result) -> None:
            raise KeyboardInterrupt

    recording = Recording()
    with pytest.raises(KeyboardInterrupt):
        fit([0.5], [Interrupt(), recording])
    assert recording.events[-1] == ("train_end", FitStatus.INTERRUPTED)


def test_every_callback_ends_even_when_one_fails_and_the_error_comes_after() -> None:
    class FailAtEnd(Callback):
        def on_train_end(self, trainer, result) -> None:
            raise ValueError("plot failed")

    recording = Recording()
    with pytest.raises(ValueError, match="plot failed"):
        fit([0.5], [FailAtEnd(), recording], epochs=1)
    assert recording.events[-1] == ("train_end", FitStatus.COMPLETED)


def test_a_callback_failing_after_a_failed_fit_does_not_hide_the_fit_error(caplog) -> None:
    class Explode(Callback):
        def on_epoch_end(self, trainer, result) -> None:
            raise RuntimeError("the real problem")

        def on_train_end(self, trainer, result) -> None:
            raise ValueError("secondary")

    with pytest.raises(RuntimeError, match="the real problem"):
        fit([0.5], [Explode()])
    assert "secondary" in caplog.text


def test_every_fit_starts_clean_so_a_trainer_can_be_reused() -> None:
    trainer = Trainer(zero_model(), ScriptedTask(VAL_LOSSES), FitConfig(epochs=5, early_stopping_patience=2))
    first = trainer.fit(ONE_BATCH, ONE_BATCH)
    with torch.no_grad():
        trainer.model.weight.zero_()
    second = trainer.fit(ONE_BATCH, ONE_BATCH)
    assert first.history.entries[0]["val_loss"] == second.history.entries[0]["val_loss"]
    assert second.epochs_run == 4 and second.optimization_steps == 4 and second.best_epoch == 2


def test_the_optimizer_is_born_in_the_fit_and_freed_after() -> None:
    built = []

    class CountingTask(ScriptedTask):
        def configure_optimization(self, model, plan) -> Optimization:
            built.append(plan)
            return super().configure_optimization(model, plan)

    trainer = Trainer(zero_model(), CountingTask([0.5]), FitConfig(epochs=1))
    assert trainer.optimization is None and not built
    trainer.fit(ONE_BATCH, ONE_BATCH)
    trainer.fit(ONE_BATCH, ONE_BATCH)
    assert len(built) == 2 and trainer.optimization is None


def test_the_constructor_has_no_side_effect() -> None:
    class Watched(nn.Linear):
        moved = 0

        def to(self, *args, **kwargs):
            Watched.moved += 1
            return super().to(*args, **kwargs)

    trainer = Trainer(Watched(1, 1), ScriptedTask([0.5]), FitConfig(epochs=1))
    assert Watched.moved == 0 and trainer.runtime is None
    trainer.fit(ONE_BATCH, ONE_BATCH)
    assert Watched.moved == 1


def test_the_best_weights_wait_on_the_cpu() -> None:
    trainer, _ = fit([0.5], epochs=1)
    assert all(tensor.device.type == "cpu" for tensor in trainer.best.state.values())
    trainer, _ = fit([0.5], epochs=1, keep_best="device")
    assert trainer.best.state["weight"].device == trainer.model.weight.device


def test_a_metric_monitor_reads_the_predictions_and_targets() -> None:
    task = ScriptedTask([0.9, 0.1], preds=[0, 1, 1, 1], targets=[0, 1, 1, 0])
    trainer = Trainer(zero_model(), task, FitConfig(epochs=2, monitor=Monitor(AccuracyMetric(), "max")))
    result = trainer.fit(ONE_BATCH, ONE_BATCH)
    assert result.monitor == "val_accuracy" and result.best_score == 0.75
    assert result.best_epoch == 1  # the same accuracy at epoch 2 is not an improvement
    assert trainer.history.columns == ["epoch", "train_loss", "val_loss", "val_accuracy", "lr", "seconds"]


def test_a_monitored_value_that_is_not_a_number_stops_the_fit() -> None:
    _, result = fit([0.5, math.nan, 0.1], epochs=3)
    assert result.status is FitStatus.STOPPED and "not a finite number" in result.stop_reason
    assert result.best_epoch == 1


def test_without_validation_every_epoch_runs_and_the_last_weights_stay() -> None:
    trainer = Trainer(zero_model(), ScriptedTask([0.5]), FitConfig(epochs=3))
    result = trainer.fit(ONE_BATCH)
    assert result.status is FitStatus.COMPLETED and result.best_epoch is None
    assert trainer.model.weight.item() == 3.0
    assert "val_loss" not in trainer.history.columns


def make_data(n=24, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, generator=generator)
    y = (x[:, 0] > 0).long()
    return x, y


def test_accumulation_takes_one_step_per_group_with_the_true_mean_gradient() -> None:
    x, y = make_data(n=10)
    loader = DataLoader(TensorDataset(x, y), batch_size=2)  # 5 batches: groups of 2, 2 and 1

    class Grads(Callback):
        def __init__(self) -> None:
            self.steps = []

        def on_optimization_step_end(self, trainer, record) -> None:
            self.steps.append(record.batch_index)

    recorder = Grads()
    task = SupervisedTask(nn.CrossEntropyLoss(), optim=OptimConfig(lr=0.1, optimizer="sgd"))
    trainer = Trainer(nn.Linear(3, 2), task, FitConfig(epochs=1, accumulate=2), [recorder])
    assert trainer.fit(loader).optimization_steps == 3
    assert recorder.steps == [1, 3, 4]

    # One step over 4 examples in micro-batches of 2 equals one step over the batch of 4.
    torch.manual_seed(0)
    a, b = nn.Linear(3, 2), nn.Linear(3, 2)
    b.load_state_dict(a.state_dict())
    small = DataLoader(TensorDataset(x[:4], y[:4]), batch_size=2)
    big = DataLoader(TensorDataset(x[:4], y[:4]), batch_size=4)
    sgd = SupervisedTask(nn.CrossEntropyLoss(), optim=OptimConfig(lr=0.5, optimizer=torch.optim.SGD))
    Trainer(a, sgd, FitConfig(epochs=1, accumulate=2)).fit(small)
    Trainer(b, sgd, FitConfig(epochs=1)).fit(big)
    assert torch.allclose(a.weight, b.weight, atol=1e-6)


def test_the_scheduler_steps_once_per_optimization_step() -> None:
    x, y = make_data(n=8)
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    task = SupervisedTask(nn.CrossEntropyLoss(), optim=OptimConfig(lr=1.0, warmup=0.5))
    trainer = Trainer(nn.Linear(3, 2), task, FitConfig(epochs=2))
    result = trainer.fit(loader, loader)
    assert result.optimization_steps == 8
    assert trainer.history.column("lr")[-1] == pytest.approx(0.0)


def test_an_epoch_scheduler_and_a_plateau_scheduler_step_per_epoch() -> None:
    class Plateau(ScriptedTask):
        def configure_optimization(self, model, plan) -> Optimization:
            optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=0, factor=0.5)
            return Optimization(optimizer, scheduler, interval="epoch")

    trainer = Trainer(
        zero_model(), Plateau([0.5, 0.6, 0.7]), FitConfig(epochs=3, early_stopping_patience=None)
    )
    trainer.fit(ONE_BATCH, ONE_BATCH)
    assert trainer.history.column("lr") == [1.0, 1.0, 0.5]

    class Stepped(ScriptedTask):
        def configure_optimization(self, model, plan) -> Optimization:
            optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
            return Optimization(optimizer, torch.optim.lr_scheduler.StepLR(optimizer, 1, 0.1), "epoch")

    trainer = Trainer(zero_model(), Stepped([0.5, 0.4]), FitConfig(epochs=2))
    trainer.fit(ONE_BATCH, ONE_BATCH)
    assert trainer.history.column("lr") == pytest.approx([1.0, 0.1])


class TwoHeads(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(3, 4)
        self.main = nn.Linear(4, 1)
        self.aux = nn.Linear(4, 1)

    def forward(self, x):
        h = torch.relu(self.body(x))
        return {"main": self.main(h).squeeze(-1), "aux": self.aux(h).squeeze(-1)}


@dataclass
class TwoHeadTask:
    """Dict batches, two outputs, logs, ids: what the library must pass through untouched."""

    lr: float = 0.01

    def configure_optimization(self, model, plan):
        return torch.optim.Adam(model.parameters(), lr=self.lr)

    def training_step(self, model, batch, ctx):
        out = model(batch["x"])
        main = nn.functional.binary_cross_entropy_with_logits(out["main"], batch["y"])
        aux = nn.functional.mse_loss(out["aux"], batch["y"])
        return Step(loss=main + 0.1 * aux, logs={"main": main, "aux": aux})

    def validation_step(self, model, batch, ctx):
        out = model(batch["x"])
        loss = nn.functional.binary_cross_entropy_with_logits(out["main"], batch["y"])
        return Step(
            loss=loss,
            preds={"score": out["main"].sigmoid(), "aux": out["aux"]},
            targets=batch["y"].long(),
            ids=batch["post_id"],
            logs={"aux": nn.functional.mse_loss(out["aux"], batch["y"])},
        )


def dict_loader(n=12, batch_size=4):
    x, y = make_data(n)
    return [
        {
            "x": x[i : i + batch_size],
            "y": y[i : i + batch_size].float(),
            "post_id": [f"p{j}" for j in range(i, i + batch_size)],
        }
        for i in range(0, n, batch_size)
    ]


def test_dict_batches_several_outputs_ids_and_logs_pass_through() -> None:
    from torchstack64.metrics import F1Metric, Thresholded

    monitor = Monitor(Thresholded(F1Metric("binary")), "max", output="score")
    trainer = Trainer(TwoHeads(), TwoHeadTask(), FitConfig(epochs=2, monitor=monitor, seed=3))
    result = trainer.fit(dict_loader(), dict_loader())
    assert {"train_main", "train_aux", "val_aux", "val_f1_binary_at_0.5"} <= set(trainer.history.columns)
    predictions = result.best_predictions
    assert predictions.names == ["score", "aux"] and len(predictions) == 12
    assert predictions.ids[:2] == ["p0", "p1"]
    table = predictions.columns()
    assert list(table) == ["id", "target", "score", "aux"]


def test_evaluate_and_predict_work_outside_a_fit() -> None:
    x, y = make_data(n=8)
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    task = SupervisedTask(nn.CrossEntropyLoss(), to_preds=lambda z: z.argmax(1))
    trainer = Trainer(nn.Linear(3, 2), task, FitConfig(monitor=Monitor(AccuracyMetric(), "max")))
    evaluation = trainer.evaluate(loader)
    assert evaluation.loss > 0 and 0 <= evaluation.score <= 1 and len(evaluation.predictions) == 8
    unlabeled = DataLoader(TensorDataset(x), batch_size=4)
    predictions = trainer.predict(unlabeled)
    assert predictions.targets is None and predictions.select().shape == (8,)


def test_the_validation_loss_is_weighted_by_batch_size() -> None:
    @dataclass
    class Constant:
        lr: float = 0.0  # the weights never move, so every batch has the same loss

        def configure_optimization(self, model, plan):
            return torch.optim.SGD(model.parameters(), lr=self.lr)

        def training_step(self, model, batch, ctx):
            return model.weight.sum() * 0

        def validation_step(self, model, batch, ctx):
            return Step(loss=torch.tensor(float(len(batch))), targets=torch.zeros(len(batch)))

    trainer = Trainer(zero_model(), Constant(), FitConfig(epochs=1))
    result = trainer.fit(ONE_BATCH, [[0, 0, 0], [0]])  # losses 3 (3 examples) and 1 (1 example)
    assert result.history.column("val_loss") == [pytest.approx((3 * 3 + 1 * 1) / 4)]


def test_mistakes_in_a_task_are_explained() -> None:
    class NoLoss(ScriptedTask):
        def training_step(self, model, batch, ctx):
            return Step()

    with pytest.raises(ValueError, match="must return a loss"):
        Trainer(zero_model(), NoLoss([0.5]), FitConfig(epochs=1)).fit(ONE_BATCH)

    class NoTargets(ScriptedTask):
        def validation_step(self, model, batch, ctx):
            return Step(loss=torch.tensor(1.0))

    config = FitConfig(epochs=1, monitor=Monitor(AccuracyMetric(), "max"))
    with pytest.raises(ValueError, match="must return preds and targets"):
        Trainer(zero_model(), NoTargets([0.5]), config).fit(ONE_BATCH, ONE_BATCH)

    class NoValLoss(ScriptedTask):
        def validation_step(self, model, batch, ctx):
            return Step(preds=torch.ones(1), targets=torch.ones(1))

    with pytest.raises(ValueError, match="returned no loss"):
        Trainer(zero_model(), NoValLoss([0.5]), FitConfig(epochs=1)).fit(ONE_BATCH, ONE_BATCH)


def test_a_task_can_run_the_whole_epoch_itself() -> None:
    class OwnEpoch(ScriptedTask):
        def train_epoch(self, trainer, loader):
            total = 0.0
            for batch in loader:
                with trainer.runtime.autocast():
                    loss = self.training_step(trainer.model, trainer.runtime.to_device(batch), None)
                trainer.runtime.backward(loss)
                trainer.optimization_step(loss, logs={"extra": 1.0})
                total += loss.item()
            return total

    recording = Recording()
    trainer = Trainer(zero_model(), OwnEpoch([0.5, 0.4]), FitConfig(epochs=2), [recording])
    result = trainer.fit([0, 0], ONE_BATCH)
    assert result.optimization_steps == 4 and trainer.model.weight.item() == 4.0
    assert ("step", 4) in recording.events
    assert not any(
        event[0] == "batch" for event in recording.events if isinstance(event, tuple)
    )  # no batch passes
    assert trainer.history.column("train_extra") == [1.0, 1.0]


def test_the_fit_is_logged_at_its_start_and_end(caplog) -> None:
    caplog.set_level(logging.INFO, logger="torchstack64")
    fit([0.5], epochs=1)
    assert "fit started: Linear, 1 epochs" in caplog.text
    assert "fit completed after 1 epochs (1 optimization steps)" in caplog.text


def test_the_result_records_how_the_fit_was_set_up_without_any_tracker() -> None:
    x, y = make_data()
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    task = SupervisedTask(nn.CrossEntropyLoss(), optim=OptimConfig(lr=0.05, warmup=0.2))
    result = Trainer(nn.Linear(3, 2), task, FitConfig(epochs=1, device="cpu")).fit(loader)
    params = result.params
    assert params["task"] == "SupervisedTask" and params["task.optim.lr"] == 0.05
    assert params["task.optim.optimizer"] == "adamw" and params["task.optim.warmup"] == 0.2
    assert params["fit.epochs"] == 1 and params["runtime.device"] == "cpu" and params["model.parameters"] == 8


def test_a_task_that_is_not_a_dataclass_is_recorded_by_name_with_a_warning(caplog) -> None:
    class Plain:
        def configure_optimization(self, model, plan) -> Optimization:
            return Optimization(torch.optim.SGD(model.parameters(), lr=0.1))

        def training_step(self, model, batch, ctx):
            return model.weight.sum()

        def validation_step(self, model, batch, ctx) -> Step:
            return Step(loss=model.weight.sum())

    result = Trainer(zero_model(), Plain(), FitConfig(epochs=1)).fit(ONE_BATCH)
    Trainer(zero_model(), Plain(), FitConfig(epochs=1)).fit(ONE_BATCH)
    assert caplog.text.count("Plain is not a dataclass") == 1  # once per process, not once per fit
    assert result.params["task"].endswith("Plain")
    assert not any(name.startswith("task.") for name in result.params)


def test_bf16_and_fp16_train_on_the_cpu() -> None:
    x, y = make_data()
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    for precision in ("bf16", "fp16"):
        optim = OptimConfig(lr=0.05)
        task = SupervisedTask(nn.CrossEntropyLoss(), optim=optim, to_preds=lambda z: z.argmax(1))
        config = FitConfig(
            epochs=2, precision=precision, clip_grad_norm=1.0, monitor=Monitor(AccuracyMetric(), "max")
        )
        result = Trainer(nn.Linear(3, 2), task, config).fit(loader, loader)
        assert result.status is FitStatus.COMPLETED
        assert result.best_predictions.select().dtype == torch.int64


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_bf16_on_the_gpu_keeps_the_best_weights_on_the_cpu() -> None:
    x, y = make_data(n=64)
    loader = DataLoader(TensorDataset(x, y), batch_size=16)
    task = SupervisedTask(nn.CrossEntropyLoss(), to_preds=lambda z: z.argmax(1))
    config = FitConfig(epochs=2, precision="bf16", device="cuda", monitor=Monitor(AccuracyMetric(), "max"))
    trainer = Trainer(nn.Linear(3, 2), task, config)
    trainer.fit(loader, loader)
    assert trainer.model.weight.device.type == "cuda"
    assert all(t.device.type == "cpu" for t in trainer.best.state.values())
