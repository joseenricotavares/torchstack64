"""`ModelChecks`: torchtest2 on the first batch of a fit, through the library's log, for any task."""

import logging
import subprocess
import sys
from collections import namedtuple
from dataclasses import dataclass

import pytest

torchtest2 = pytest.importorskip("torchtest2")

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from torchstack64.callbacks import Checkpointing, ModelChecks, default_stack  # noqa: E402
from torchstack64.callbacks.model_checks import _first_rows  # noqa: E402
from torchstack64.core import MissingExtraError  # noqa: E402
from torchstack64.training import (  # noqa: E402
    FitConfig,
    FitStatus,
    OptimConfig,
    Step,
    SupervisedTask,
    Trainer,
    build_optimization,
)

LOGGER = "torchstack64.callbacks.model_checks"


def separable(rows: int = 256, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, 8, generator=generator)
    return x, (x[:, 0] + x[:, 1] > 0).long()


def loaders(batch_size: int = 64) -> tuple[DataLoader, DataLoader]:
    x, y = separable()
    train = DataLoader(
        TensorDataset(x[:192], y[:192]),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )
    return train, DataLoader(TensorDataset(x[192:], y[192:]), batch_size=64)


def healthy() -> nn.Module:
    return nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 2))


class Detached(nn.Module):
    """The graph is cut after the encoder: the encoder never learns."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU())
        self.head = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x).detach())


def task() -> SupervisedTask:
    return SupervisedTask(nn.CrossEntropyLoss(), OptimConfig(lr=1e-2))


def fit(network: nn.Module, checks: ModelChecks, *, task_=None, epochs: int = 2, callbacks=()):
    torch.manual_seed(0)
    trainer = Trainer(network, task_ or task(), FitConfig(epochs=epochs, seed=0), [checks, *callbacks])
    result = trainer.fit(*loaders())
    return trainer, result


def records(caplog, level: int) -> list[str]:
    return [
        record.getMessage() for record in caplog.records if record.name == LOGGER and record.levelno == level
    ]


@dataclass
class OwnTask:
    """A task of the user's own: no `loss_fn`, predictions made of an argmax."""

    predictions: bool = True

    def configure_optimization(self, model, plan):
        return torch.optim.AdamW(model.parameters(), lr=1e-2)

    def training_step(self, model, batch, ctx):
        return nn.functional.cross_entropy(model(batch[0]), batch[1])

    def validation_step(self, model, batch, ctx):
        outputs = model(batch[0])
        loss = nn.functional.cross_entropy(outputs, batch[1])
        if not self.predictions:
            return Step(loss=loss)
        return Step(loss=loss, preds=outputs.argmax(dim=1), targets=batch[1])


# -- what a fit shows ----------------------------------------------------------------------------------------


def test_a_healthy_network_shows_nothing_but_an_info_summary(caplog) -> None:
    caplog.set_level(logging.INFO, logger="torchstack64")
    checks = ModelChecks()
    fit(healthy(), checks)
    assert checks.report.ok and not checks.report.warnings
    assert records(caplog, logging.WARNING) == []
    (summary,) = records(caplog, logging.INFO)
    assert summary.startswith("model checks passed in ") and "left out" not in summary
    assert checks.seconds is not None and checks.seconds > 0


def test_the_checks_that_need_to_know_the_input_are_left_out_for_every_task() -> None:
    checks = ModelChecks()
    fit(healthy(), checks)
    assert checks.report["input_dependency"].status.name == "SKIP"
    assert checks.report["initial_loss"].status.name == "SKIP"


def test_a_cut_graph_is_one_warning_with_a_line_per_problem(caplog) -> None:
    caplog.set_level(logging.INFO, logger="torchstack64")
    checks = ModelChecks()
    fit(Detached(), checks)
    (warning,) = records(caplog, logging.WARNING)
    lines = warning.splitlines()
    assert lines[0].startswith("model checks found 2 failures")
    assert "`report`" in lines[0]
    assert any(line.startswith("  FAIL gradient_flow: ") and "encoder.0.weight" in line for line in lines)
    assert any(line.startswith("  FAIL params_change: ") for line in lines)
    assert {result.name for result in checks.report.failures} == {"gradient_flow", "params_change"}


def test_param_groups_that_leave_a_layer_out_are_named_in_the_library_s_words(caplog) -> None:
    class HeadOnly(SupervisedTask):
        def configure_optimization(self, model, plan):
            return build_optimization(self.optim, [{"params": model[3].parameters()}], plan)

    checks = ModelChecks()
    fit(healthy(), checks, task_=HeadOnly(nn.CrossEntropyLoss(), OptimConfig(lr=1e-2)))
    (warning,) = records(caplog, logging.WARNING)
    (coverage,) = [line for line in warning.splitlines() if "optimizer_coverage" in line]
    assert "0.weight" in coverage and "configure_optimization" in coverage
    assert "Was the optimizer created before" not in coverage


def test_skip_leaves_a_check_out() -> None:
    checks = ModelChecks(skip=("batch_independence",))
    fit(healthy(), checks)
    assert checks.report["batch_independence"].status.name == "SKIP"
    assert checks.report["input_dependency"].status.name == "SKIP"


# -- the fit is the same fit ---------------------------------------------------------------------------------


def test_a_fit_with_the_checks_is_the_same_fit_as_without_them() -> None:
    without = Trainer(_seeded(healthy), task(), FitConfig(epochs=4, seed=0))
    plain = without.fit(*loaders())
    checks = ModelChecks()
    checked = Trainer(_seeded(healthy), task(), FitConfig(epochs=4, seed=0), [checks])
    result = checked.fit(*loaders())
    assert checks.report is not None and len(result.history) == len(plain.history) == 4
    for column in ("train_loss", "val_loss"):
        assert checked.history.column(column) == without.history.column(column)
    for one, other in zip(checked.model.parameters(), without.model.parameters(), strict=True):
        assert torch.equal(one, other)


def _seeded(make):
    torch.manual_seed(0)
    return make()


def test_a_warm_up_that_starts_at_zero_is_checked_at_the_rate_it_rises_to(caplog) -> None:
    warm = SupervisedTask(nn.CrossEntropyLoss(), OptimConfig(lr=1e-2, warmup=0.5))
    checks = ModelChecks()
    without = Trainer(_seeded(healthy), warm, FitConfig(epochs=3, seed=0))
    without.fit(*loaders())
    checked = Trainer(_seeded(healthy), warm, FitConfig(epochs=3, seed=0), [checks])
    checked.fit(*loaders())
    assert checks.report["params_change"].status.name == "PASS"
    assert records(caplog, logging.WARNING) == []
    assert checked.history.column("lr") == without.history.column("lr")
    assert checked.history.column("train_loss") == without.history.column("train_loss")


def test_the_batch_is_cut_to_rows_and_the_long_batch_is_untouched() -> None:
    checks = ModelChecks(rows=16)
    fit(healthy(), checks)
    assert checks.report.info["batch size"] == 16


# -- any task ------------------------------------------------------------------------------------------------


class MaskedBag(nn.Module):
    """Token ids and a mask, fed as keyword arguments, as a tokenizer's output is."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(20, 8)
        self.head = nn.Linear(8, 2)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        vectors = self.embedding(ids) * mask.unsqueeze(-1)
        return self.head(vectors.sum(1) / mask.sum(1, keepdim=True))


def test_keyword_inputs_of_token_ids_and_a_mask_are_checked() -> None:
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(1, 20, (96, 6), generator=generator)
    mask = torch.ones(96, 6)
    mask[:, 4:] = 0  # the last two positions are padding
    labels = (ids[:, 0] > 10).long()
    batches = [
        ({"ids": ids[i : i + 32], "mask": mask[i : i + 32]}, labels[i : i + 32]) for i in range(0, 96, 32)
    ]
    checks = ModelChecks()
    torch.manual_seed(0)
    Trainer(MaskedBag(), task(), FitConfig(epochs=1, seed=0), [checks]).fit(batches)
    assert checks.report.ok
    for name in ("forward", "gradient_flow", "params_change", "batch_independence"):
        assert checks.report[name].status.name == "PASS"


def test_a_task_of_your_own_is_checked_through_its_steps(caplog) -> None:
    caplog.set_level(logging.INFO, logger="torchstack64")
    checks = ModelChecks()
    fit(healthy(), checks, task_=OwnTask())
    assert checks.report.ok
    assert checks.report["gradient_flow"].status.name == "PASS"
    (summary,) = records(caplog, logging.INFO)
    assert summary.startswith("model checks passed in ")

    broken = ModelChecks()
    fit(Detached(), broken, task_=OwnTask())
    assert {"gradient_flow", "params_change"} <= {result.name for result in broken.report.failures}


def test_a_task_without_predictions_is_checked_on_its_loss(caplog) -> None:
    caplog.set_level(logging.INFO, logger="torchstack64")
    checks = ModelChecks()
    fit(healthy(), checks, task_=OwnTask(predictions=False))
    assert checks.report["forward"].status.name == "PASS"
    assert checks.report["gradient_flow"].status.name == "PASS"
    assert "its loss stood in for the outputs" in records(caplog, logging.INFO)[0]


def test_a_task_that_runs_its_own_epoch_is_not_checked_and_says_why(caplog) -> None:
    @dataclass
    class WholeEpoch:
        def configure_optimization(self, model, plan):
            return torch.optim.SGD(model.parameters(), lr=0.1)

        def train_epoch(self, trainer, loader):
            for x, y in loader:
                loss = nn.functional.cross_entropy(trainer.model(x), y)
                loss.backward()
                trainer.optimization_step(loss)
            return float(loss.detach())

        def validation_step(self, model, batch, ctx):
            return Step(loss=nn.functional.cross_entropy(model(batch[0]), batch[1]))

    caplog.set_level(logging.INFO, logger="torchstack64")
    checks = ModelChecks()
    fit(healthy(), checks, task_=WholeEpoch())
    assert checks.report is None
    assert any("runs its own epoch" in message for message in records(caplog, logging.INFO))


# -- when it stays quiet -------------------------------------------------------------------------------------


def test_a_resumed_fit_is_not_checked_again(tmp_path, caplog) -> None:
    first = ModelChecks()
    fit(healthy(), first, epochs=2, callbacks=[Checkpointing(tmp_path)])
    assert first.report is not None
    caplog.set_level(logging.INFO, logger="torchstack64")
    again = ModelChecks()
    trainer = Trainer(healthy(), task(), FitConfig(epochs=3, seed=0), [again])
    trainer.fit(*loaders(), resume_from=Checkpointing.latest(tmp_path))
    assert again.report is None
    assert any("resumes after epoch 2" in message for message in records(caplog, logging.INFO))


def test_the_same_problems_are_warned_once_and_counted_after(caplog) -> None:
    caplog.set_level(logging.INFO, logger="torchstack64")
    checks = ModelChecks()
    fit(Detached(), checks)
    fit(Detached(), checks)
    fit(Detached(), checks)
    assert len(records(caplog, logging.WARNING)) == 1
    repeats = [message for message in records(caplog, logging.INFO) if "already reported" in message]
    assert repeats[-1].startswith("model checks: only problems already reported, in 2 earlier fit(s): ")


def test_stop_asks_the_fit_to_end_with_the_failures_as_the_reason() -> None:
    _, result = fit(Detached(), ModelChecks(stop=True), epochs=5)
    assert result.status is FitStatus.STOPPED
    assert result.stop_reason.startswith("model checks failed: ") and "gradient_flow" in result.stop_reason
    assert len(result.history) == 1


def test_a_failure_inside_torchtest2_never_breaks_the_fit(monkeypatch, caplog) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("something torchtest2 did not expect")

    monkeypatch.setattr(torchtest2, "check_model", broken)
    checks = ModelChecks()
    _, result = fit(healthy(), checks)
    assert result.status is FitStatus.COMPLETED and checks.report is None
    (warning,) = records(caplog, logging.WARNING)
    assert "could not run, and the fit goes on without them: RuntimeError: something" in warning


# -- making it -----------------------------------------------------------------------------------------------


def test_without_the_extra_it_is_refused_when_made_with_the_pip_line(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torchtest2", None)
    with pytest.raises(MissingExtraError, match=r"torchstack64\[checks\]"):
        ModelChecks()


@pytest.mark.parametrize(
    ("arguments", "error", "words"),
    [
        ({"rows": 1}, ValueError, "at least 2"),
        ({"rows": True}, ValueError, "at least 2"),
        ({"skip": "overfit_batch"}, TypeError, "as a tuple"),
        ({"skip": ("no_such_check",)}, ValueError, "no check named 'no_such_check'"),
        ({"stop": "yes"}, TypeError, "True or False"),
        ({"overfit_steps": -1}, ValueError, "0 or more"),
        ({"loss_fn": nn.MSELoss()}, TypeError, "sets loss_fn itself"),
    ],
)
def test_wrong_arguments_are_refused_when_made(arguments, error, words) -> None:
    with pytest.raises(error, match=words):
        ModelChecks(**arguments)


def test_other_options_reach_torchtest2() -> None:
    checks = ModelChecks(output_shape=(None, 3))
    fit(healthy(), checks)
    assert checks.report["output_shape"].status.name == "FAIL"


def test_default_stack_puts_the_checks_first_only_when_asked() -> None:
    quiet = {"progress": False, "plot": False, "mlflow": False}
    assert not any(isinstance(callback, ModelChecks) for callback in default_stack(**quiet))
    assert isinstance(default_stack(**quiet, checks=True)[0], ModelChecks)
    mine = ModelChecks(stop=True)
    assert default_stack(**quiet, checks=mine)[0] is mine
    with pytest.raises(TypeError, match="checks is True, False or a ModelChecks"):
        default_stack(**quiet, checks="yes")


def test_first_rows_keeps_the_structure_and_leaves_a_short_batch_alone() -> None:
    Pair = namedtuple("Pair", ["inputs", "targets"])
    batch = Pair({"ids": torch.zeros(10, 3), "mask": torch.ones(10, 3)}, torch.arange(10))
    cut = _first_rows(batch, 4)
    assert (
        isinstance(cut, Pair) and cut.inputs["ids"].shape == (4, 3) and cut.targets.tolist() == [0, 1, 2, 3]
    )
    short = (torch.zeros(3, 2), [torch.ones(3)])
    assert _first_rows(short, 4) is short


def test_importing_the_callbacks_does_not_import_torchtest2() -> None:
    code = "import sys, torchstack64.callbacks; assert 'torchtest2' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
