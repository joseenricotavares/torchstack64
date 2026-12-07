"""`ModelChecks`: torchtest2's checks on the first batch of a fit, before its first step.

They find what keeps a network from learning while it still costs a fraction of a second: a layer that gets
no gradient (never called, or behind a `.detach()`), parameters the optimizer leaves out, a sample that leaks
into the others, dropout that stays on in evaluation, a network that cannot learn even one batch. The bundle
proofs check the served model when it is saved; these check the training set-up when the fit begins, before
the fit is spent.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any

from torchstack64.callbacks.base import Callback
from torchstack64.core import require

if TYPE_CHECKING:
    from torchstack64.training.trainer import StepContext, Trainer

logger = logging.getLogger(__name__)

_PROBLEMS = ("WARN", "FAIL")
_SET_BY_THE_CALLBACK = frozenset(
    {"model", "inputs", "targets", "loss_fn", "optimizer", "forward_fn", "eval_forward_fn", "verbose"}
)
_COVERAGE_HINT = " Was the optimizer created before these layers were added/replaced?"
# Tasks currently do not provide the info required for these checks:
_LEFT_OUT = ("input_dependency", "initial_loss")
_WITHOUT_PREDICTIONS = (
    "left out: output_varies and batch_independence, because the task's validation_step returns no "
    "predictions: its loss stood in for the outputs"
)
_WHOLE_BATCH = (
    "the batch was checked whole: rows cuts only a batch of tensors that all have the same number of samples"
)
_IN_FLOAT32 = "checked in float32: the fit's float16 gradients need its scaler, which torchtest2 does not use"


class ModelChecks(Callback):
    """Runs torchtest2's checks once per fit, on the first training batch, and says only what is wrong.

    A healthy network shows nothing: the summary is an INFO record of the library's log, hidden unless you
    raise the verbosity. Problems are one WARNING record, a line per check that warned or failed, before the
    first step. The whole report stays in `report` (a torchtest2 `Report`: `report.ok`, `report.failures`,
    `report.to_dict()`).

    It works with any task, through the task's own `training_step` and `validation_step`: the batch goes to
    them as the trainer drew it, never split into inputs and targets, and nothing else is asked of the task.
    `input_dependency` and `initial_loss` are always left out, since a task says neither which part of a
    batch is the input nor which loss the network's raw output feeds. A task with `train_epoch` passes no
    batch through the trainer, and is not checked.

    The steps run under the fit's autocast, in its precision. In fp16 they run in float32 instead, since
    float16 gradients need the fit's scaler, which torchtest2 does not use; the summary says so.

    - `rows`: the batch is cut to its first `rows` samples, at least 2, which the batch checks need. Only a
      batch the cut can be sure of is cut: tensors, in dicts, lists, tuples and dataclasses, that all have the
      same length on the batch dimension. Any other batch (a graph, a list of targets per sample, ids) is
      checked whole, and the summary says so.
    - `skip`: names of checks to leave out (`torchtest2.CHECKS`).
    - `stop=True`: a failed check asks the fit to stop, with the names of the failures as the reason.
    - `overfit_steps`: the steps `overfit_batch` may take, the slowest check; `0` leaves it out.
    - Any other keyword goes to `torchtest2.check_model` as is: `output_shape=`, `output_range=`, `frozen=`,
      `batch_dim=` when the samples are not the first dimension (the cut follows it)...

    Some sound designs fail a check; `skip=` leaves it out:

    - `batch_independence`: a network that mixes the samples of a batch on purpose (a graph network whose
      batch is its nodes, attention across the batch, BatchNorm without running statistics).
    - `gradient_flow` and `params_change`: parameters that one batch does not train (the experts a mixture of
      experts routes nothing to, a head used only in evaluation, a branch the task picks by step: every
      check runs with the first batch's `ctx`).
    - `frozen_params`: a moving-average teacher (BYOL, DINO, MoCo, mean teacher) kept with
      `requires_grad=False` and updated by the task in `training_step`.
    - `eval_determinism`, a warning: inference that is random on purpose (Monte Carlo dropout, sampling).
    - `overfit_batch`, a warning: a loss whose floor is above a tenth of where it starts (label smoothing, a
      KL or regularization term). It is also the slowest check, up to `overfit_steps` passes over the
      batch: lower them for a large network.

    torchtest2 puts back the parameters, buffers, optimizer state, gradients, train/eval flags and random
    generators, so the fit starts where it would have without the checks. State that the model's own code
    keeps outside its `state_dict` (a count of forward calls, a queue in a plain attribute) is not put back,
    and moves on with every pass the checks make, up to a few hundred: keep it in buffers, as the best
    epoch, checkpoints and bundles need too.

    It runs again in every fit and every trial of a search; a fit whose problems were all reported before, by
    this callback, is an INFO record instead of a warning. A resumed fit is not checked again. If torchtest2
    itself fails, the fit goes on with a warning: the checks never break a training run.
    """

    def __init__(
        self,
        *,
        rows: int = 32,
        skip: Iterable[str] = (),
        stop: bool = False,
        overfit_steps: int = 200,
        **options: Any,
    ) -> None:
        torchtest2 = require("torchtest2", extra="checks", purpose="ModelChecks")
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 2:
            raise ValueError(
                f"rows is a number of samples, at least 2 (the batch checks compare two); got {rows!r}"
            )
        if isinstance(skip, str):
            raise TypeError(f"skip takes names of checks, as a tuple: skip=({skip!r},)")
        skipped = tuple(skip)
        unknown = [name for name in skipped if name not in torchtest2.CHECKS]
        if unknown:
            raise ValueError(
                f"no check named {', '.join(map(repr, unknown))}; the checks are {list(torchtest2.CHECKS)}"
            )
        if not isinstance(stop, bool):
            raise TypeError(f"stop is True or False; got {stop!r}")
        if isinstance(overfit_steps, bool) or not isinstance(overfit_steps, int) or overfit_steps < 0:
            raise ValueError(f"overfit_steps is a number of steps, 0 or more; got {overfit_steps!r}")
        reserved = sorted(set(options) & _SET_BY_THE_CALLBACK)
        if reserved:
            raise TypeError(
                f"ModelChecks sets {', '.join(reserved)} itself, from the trainer and its task; "
                "the other options of torchtest2.check_model are passed on"
            )
        self.rows = rows
        self.skip = skipped
        self.stop = stop
        self.overfit_steps = overfit_steps
        self.options = options
        self.report: Any = None
        self.seconds: float | None = None
        self._pending = False
        self._without_predictions = False
        self._notes: list[str] = []  # what the summary adds about how this fit was checked
        self._reported: set[tuple[str, str]] = set()  # each problem is warned about once per callback
        self._fits_with_problems = 0

    def __repr__(self) -> str:
        return f"ModelChecks(rows={self.rows}, skip={self.skip}, stop={self.stop})"

    def on_train_begin(self, trainer: Trainer[Any]) -> None:
        self.report, self.seconds, self._pending = None, None, False
        if callable(getattr(trainer.task, "train_epoch", None)):
            logger.info(
                "model checks skipped: the task runs its own epoch (train_epoch), "
                "so no batch passes through the trainer"
            )
            return
        if trainer.state.epoch > 0:
            logger.info(
                "model checks skipped: the fit resumes after epoch %d, "
                "and its set-up was checked when it began",
                trainer.state.epoch,
            )
            return
        self._pending = True

    def on_train_batch_begin(self, trainer: Trainer[Any], batch: Any, ctx: StepContext) -> None:
        if not self._pending:
            return
        self._pending = False
        import torchtest2

        try:
            arguments = self._arguments(trainer, batch, ctx)
            started = time.perf_counter()
            with _scheduled_rates(arguments["optimizer"]):
                report = torchtest2.check_model(trainer.model, **arguments)
            self.seconds = time.perf_counter() - started
        except Exception as error:
            logger.warning(
                "model checks could not run, and the fit goes on without them: %s: %s",
                type(error).__name__,
                error,
            )
            return
        self.report = report
        self._tell(report)
        failures = [result.name for result in report.failures]
        if self.stop and failures:
            trainer.request_stop("model checks failed: " + ", ".join(failures))

    # -- the bridge: how torchtest2 sees the trainer and its task ----------------------------------------

    def _arguments(self, trainer: Trainer[Any], batch: Any, ctx: StepContext) -> dict[str, Any]:
        """What `check_model` is given: the batch, the task's own steps in the fit's precision, the optimizer
        of this fit."""
        task, runtime = trainer.task, trainer.runtime
        assert runtime is not None  # set when the fit begins
        evaluating = dataclasses.replace(ctx, training=False)
        self._without_predictions = False
        self._notes = []
        inputs = _first_rows(batch, self.rows, self.options.get("batch_dim", 0))
        if inputs is None:
            inputs = batch
            self._notes.append(_WHOLE_BATCH)
        # torchtest2 runs the backward pass itself, without the fit's scaler: float16 is checked in float32
        precision: Callable[[], AbstractContextManager[Any]] = runtime.autocast
        if runtime.scaler is not None:
            precision = nullcontext
            self._notes.append(_IN_FLOAT32)

        def loss(model: Any, whole: Any, targets: Any) -> Any:
            with precision():
                # a task with train_epoch never gets here: on_train_begin leaves it unchecked
                return task.training_step(model, whole, ctx)  # type: ignore[union-attr]

        def outputs(model: Any, whole: Any) -> Any:
            with precision():
                step = task.validation_step(model, whole, evaluating)
            predictions = getattr(step, "preds", step)
            if predictions is None:  # a task that only reports a loss: the loss is what can be compared
                self._without_predictions = True
                return getattr(step, "loss", None)
            return predictions

        return {
            "inputs": inputs,
            "targets": None,
            "loss_fn": _loss_of,
            "forward_fn": loss,
            "eval_forward_fn": outputs,
            "optimizer": trainer.optimization.optimizer if trainer.optimization is not None else None,
            "overfit_steps": self.overfit_steps,
            "skip": [*self.skip, *(name for name in _LEFT_OUT if name not in self.skip)],
            **self.options,
        }

    # -- what is said ------------------------------------------------------------------------------------

    def _tell(self, report: Any) -> None:
        problems = [result for result in report.results if result.status.name in _PROBLEMS]
        took = f"{self.seconds:.2f} s"
        notes = [*self._notes, *([_WITHOUT_PREDICTIONS] if self._without_predictions else [])]
        if not problems:
            text = (
                f"model checks passed in {took}: {len(report.passed)} passed, {len(report.skipped)} skipped"
            )
            logger.info("; ".join([text, *notes]))
            return
        found = {(result.name, result.status.name) for result in problems}
        earlier = self._fits_with_problems
        self._fits_with_problems += 1
        if found <= self._reported:
            names = ", ".join(f"{result.name} {result.status.name}" for result in problems)
            logger.info(
                "model checks: only problems already reported, in %d earlier fit(s): %s", earlier, names
            )
            return
        self._reported |= found
        failed = {result.name for result in report.failures}
        counts = [
            _counted(number, word)
            for number, word in ((len(failed), "failure"), (len(problems) - len(failed), "warning"))
            if number
        ]
        lines = [
            f"model checks found {' and '.join(counts)} in {took} "
            "(the whole report is in this callback's `report`):"
        ]
        lines += [f"  {result.status.name} {result.name}: {_explained(result)}" for result in problems]
        lines += ["  " + note for note in notes]
        logger.warning("\n".join(lines))


def _explained(result: Any) -> str:
    """torchtest2's message, with what it means in this library where its own hint would mislead: the task
    builds the optimizer at the start of every fit, so it is never made before the layers."""
    message = str(result.message)
    if result.name == "optimizer_coverage" and message.endswith(_COVERAGE_HINT):
        message = message[: -len(_COVERAGE_HINT)] + (
            " The task builds the optimizer at the start of every fit: do the param groups its "
            "configure_optimization passes leave them out?"
        )
    return message


@contextmanager
def _scheduled_rates(optimizer: Any) -> Iterator[None]:
    """Gives each param group the rate its schedule starts from (`initial_lr`), and the fit's back after.

    A warm-up begins at a rate of zero: checked with it, every weight would "not change" after a step, and a
    healthy network would fail `params_change` and `overfit_batch`. The checks see the rate the warm-up rises
    to; the fit, its own rate as it was.
    """
    if optimizer is None:
        yield
        return
    rates = [group["lr"] for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group["lr"] = group.get("initial_lr", group["lr"])
    try:
        yield
    finally:  # the checks may have loaded the optimizer's state back: set the rates on its groups as they are
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = rate


class _Unsure(Exception):
    """A part of the batch that `_first_rows` cannot be sure how to cut."""


def _first_rows(value: Any, rows: int, dim: int | None = 0) -> Any:
    """`value` with every tensor cut to its first `rows` samples on `dim`, or `None` when the cut cannot be
    sure of the batch, which is then checked whole.

    The cut is sure of a batch of tensors, in the dicts, lists, tuples (named ones too) and dataclasses the
    trainer moves to the device, when every tensor that has the dimension `dim` has the same length there:
    that length is the number of samples. Anything else may hold the samples where the cut cannot see them,
    and cutting it would break the batch: a graph's edges would point at nodes cut away, and a list of
    targets per sample, of ids or of strings would keep its length. The structure is kept. A batch in which
    no tensor is longer than `rows`, or without a batch dimension (`dim=None`), comes back as it is: there is
    nothing to cut.
    """
    import torch

    if dim is None:
        return value
    axis = dim
    lengths: set[int] = set()
    unsure = False

    def measure(item: Any) -> None:
        nonlocal unsure
        if isinstance(item, torch.Tensor):
            if not item.ndim:  # a scalar holds no samples
                return
            if -item.ndim <= axis < item.ndim:
                lengths.add(int(item.shape[axis]))
            else:
                unsure = True
        elif item is not None:
            try:
                parts = _parts(item)
            except _Unsure:
                unsure = True
                return
            for part in parts:
                measure(part)

    def cut(item: Any) -> Any:
        if isinstance(item, torch.Tensor):
            return item.narrow(axis, 0, rows) if item.ndim else item
        if item is None:
            return None
        return _rebuilt(item, [cut(part) for part in _parts(item)])

    measure(value)
    if max(lengths, default=0) <= rows and (lengths or not unsure):
        return value  # short, or nothing in it holds samples
    if unsure or len(lengths) > 1:
        return None
    try:
        return cut(value)
    except _Unsure:
        return None


def _parts(item: Any) -> list[Any]:
    """The parts of a container the trainer walks, in order; `_Unsure` for any other value."""
    if dataclasses.is_dataclass(item) and not isinstance(item, type):
        return [getattr(item, field.name) for field in dataclasses.fields(item) if field.init]
    if isinstance(item, tuple | list):
        return list(item)
    if isinstance(item, Mapping):
        return list(item.values())
    raise _Unsure


def _rebuilt(item: Any, parts: list[Any]) -> Any:
    """`item` again, with `parts` in place of its own, rebuilt as the trainer rebuilt it on the device."""
    if dataclasses.is_dataclass(item) and not isinstance(item, type):
        names = [field.name for field in dataclasses.fields(item) if field.init]
        return dataclasses.replace(item, **dict(zip(names, parts, strict=True)))
    if isinstance(item, tuple):
        return type(item)(*parts) if hasattr(item, "_fields") else tuple(parts)
    if isinstance(item, list):
        return parts
    try:  # a mapping keeps its type, as a tokenizer's BatchEncoding does
        return type(item)(dict(zip(item.keys(), parts, strict=True)))
    except TypeError as error:
        raise _Unsure from error


def _loss_of(outputs: Any) -> Any:
    """The loss a `training_step` returned: the tensor itself, or a `Step`'s `loss`."""
    return getattr(outputs, "loss", outputs)


def _counted(number: int, word: str) -> str:
    return f"{number} {word}" if number == 1 else f"{number} {word}s"
