"""The trainer: runs a task on a model, epoch by epoch, and keeps the best epoch.

It owns everything that is the same for every model: putting the model and each batch on the device,
mixed precision, gradient accumulation and clipping, the optimizer and scheduler steps, validation,
choosing the best epoch, early stopping, the callbacks. It is meant to be used, not subclassed: what
differs between models lives in the task.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from torchstack64.core import CheckpointError
from torchstack64.training.config import FitConfig, Monitor, ParamValue
from torchstack64.training.results import (
    BestCheckpoint,
    EpochResult,
    Evaluation,
    FitResult,
    FitStatus,
    OptimizationStepRecord,
    Predictions,
    TrainingHistory,
)
from torchstack64.training.runtime import (
    Randomness,
    Runtime,
    Weights,
    seed_everything,
)
from torchstack64.training.trainer.adapters import (
    as_optimization,
    as_step,
    capture_callback_states,
    plan_for,
    restore_callback_states,
    run_params,
)
from torchstack64.training.trainer.contracts import FitPlan, Optimization, StepContext
from torchstack64.training.trainer.hooks import Hook, emit, emit_all
from torchstack64.training.trainer.meters import PredictionCollector, RunningMeans, batch_size_of
from torchstack64.training.trainer.state import FitState

if TYPE_CHECKING:
    from torchstack64.training.task import EpochTask, Task

logger = logging.getLogger(__name__)

STATE_FORMAT = "torchstack64.training-state"
STATE_VERSION = 1


class Trainer[BatchT]:
    """Runs `task` on `model` with `config`, calling `callbacks` along the way.

    Creating a trainer has no side effect: the model moves to the device, and the optimizer is built,
    when `fit()` starts. Every `fit()` starts from a clean state, so one trainer can run several folds
    or seeds in a row without anything leaking from one to the next.
    """

    def __init__(
        self,
        model: nn.Module,
        task: Task[BatchT] | EpochTask[BatchT],
        config: FitConfig | None = None,
        callbacks: Sequence[Any] = (),
    ) -> None:
        self.model = model
        self.task = task
        self.config = config if config is not None else FitConfig()
        self.callbacks = list(callbacks)
        self.runtime: Runtime | None = None
        self.plan: FitPlan | None = None
        self.optimization: Optimization | None = None
        self.params: dict[str, ParamValue] = {}  # how the running fit was set up; see `FitResult.params`
        self.state = FitState()
        self._train_logs = RunningMeans()
        self._group_loss: torch.Tensor | None = None
        self._group_count = 0
        self._last_logs: Mapping[str, torch.Tensor | float] = {}
        self._started = 0.0
        self._randomness = Randomness()  # the fit's generators, its loaders' own included

    def __repr__(self) -> str:
        return (
            f"Trainer(model={type(self.model).__name__}, task={type(self.task).__name__}, "
            f"callbacks={[type(c).__name__ for c in self.callbacks]})"
        )

    @property
    def monitor(self) -> Monitor:
        return self.config.monitor

    @property
    def history(self) -> TrainingHistory:
        return self.state.history

    @property
    def best(self) -> BestCheckpoint | None:
        return self.state.best

    @property
    def lr(self) -> float:
        """The largest learning rate among the optimizer's groups (the head's, if layers go slower)."""
        if self.optimization is None:
            return float("nan")
        return max(float(group["lr"]) for group in self.optimization.optimizer.param_groups)

    # -- fit -------------------------------------------------------------------------------------

    def fit(
        self,
        train: Iterable[BatchT],
        val: Iterable[BatchT] | None = None,
        *,
        resume_from: str | Path | None = None,
    ) -> FitResult:
        """Trains for `config.epochs` epochs, or until early stopping, and returns the `FitResult`.

        The model ends with the weights of the best epoch, not the last one, whatever way the fit ends
        (an exception and the notebook's stop button included). Without `val` there is no validation:
        every epoch runs, and the model keeps its last weights. `resume_from` continues a fit saved by
        `save_state` (the `Checkpointing` callback writes one).
        """
        cfg = self.config
        self.state = FitState()
        self._randomness = Randomness({"train": train} if val is None else {"train": train, "val": val})
        self._started = time.perf_counter()
        if cfg.seed is not None:
            seed_everything(cfg.seed)
        self.runtime = Runtime(cfg.device, cfg.precision)
        self.model.to(self.runtime.device)
        self.plan = plan_for(train, cfg.epochs, cfg.accumulate)
        self.optimization = as_optimization(self.task.configure_optimization(self.model, self.plan))
        self.params = run_params(self)
        callback_states: dict[str, Any] = {}
        if resume_from is not None:
            callback_states = self.load_state(resume_from)
        self.optimization.optimizer.zero_grad(set_to_none=True)
        self._log_start(val is not None, resume_from)
        try:
            emit(self, Hook.TRAIN_BEGIN)
            if callback_states:
                restore_callback_states(self, callback_states)
            for epoch in range(self.state.epoch + 1, cfg.epochs + 1):
                self._run_epoch(epoch, train, val)
                if self.state.should_stop:
                    break
            if self.state.status is FitStatus.RUNNING:
                self.state.status = FitStatus.COMPLETED
        except BaseException as error:
            self.state.fail(error)
            raise
        finally:
            result = self._finish()
        return result

    def _run_epoch(self, epoch: int, train: Iterable[BatchT], val: Iterable[BatchT] | None) -> None:
        self.state.epoch = epoch
        started = time.perf_counter()
        emit(self, Hook.EPOCH_BEGIN, epoch)
        train_loss, train_logs = self._train_epoch(train)
        evaluation = self._validate(val, notify=True) if val is not None else None
        result = self._close_epoch(epoch, train_loss, train_logs, evaluation, time.perf_counter() - started)
        self._step_scheduler("epoch", evaluation)
        emit(self, Hook.EPOCH_END, result)
        logger.debug(
            "epoch %d/%d: %s%s",
            epoch,
            self.config.epochs,
            ", ".join(f"{k}={v:.4g}" for k, v in result.metrics.items()),
            " (best)" if result.improved else "",
        )

    def _train_epoch(self, loader: Iterable[BatchT]) -> tuple[float, dict[str, float]]:
        assert self.runtime is not None and self.plan is not None
        self._train_logs = RunningMeans()
        self.model.train()
        train_epoch = getattr(self.task, "train_epoch", None)
        if callable(train_epoch):  # the task runs the epoch itself
            return float(train_epoch(self, loader)), self._train_logs.means()
        runtime = self.runtime
        total = torch.zeros((), device=runtime.device)
        seen = 0
        self._reset_group()
        for index, batch in enumerate(loader):
            divisor = self._micro_batches_in_group(index)
            ctx = StepContext(
                self.state.epoch, self.state.optimization_step, index, True, runtime.device, self.plan
            )
            batch = runtime.to_device(batch)
            emit(self, Hook.TRAIN_BATCH_BEGIN, batch, ctx)
            with runtime.autocast():
                step = as_step(self.task.training_step(self.model, batch, ctx))  # type: ignore[union-attr]
            if step.loss is None:
                raise ValueError("training_step must return a loss")
            runtime.backward(step.loss / divisor)
            loss = step.loss.detach().float()
            total += loss
            seen += 1
            self._train_logs.add(step.logs)
            self._accumulate(loss, step.logs)
            if self._group_count == divisor:
                self._take_optimization_step(index)
                if self.state.should_stop:
                    break
        if self._group_count:  # what is left when the loader's length is unknown
            self._take_optimization_step(seen - 1)
        return (total / max(seen, 1)).item(), self._train_logs.means()  # one wait for the GPU per epoch

    def _micro_batches_in_group(self, index: int) -> int:
        """How many micro-batches the group of `index` has: `accumulate`, except the epoch's last group,
        which may be shorter. Dividing each loss by its own group's size keeps the gradient of every
        optimization step a true mean, the last one included."""
        assert self.plan is not None
        accumulate = self.config.accumulate
        batches = self.plan.batches_per_epoch
        if accumulate == 1 or batches is None:
            return accumulate
        full = (batches // accumulate) * accumulate
        return accumulate if index < full else batches - full

    def _accumulate(self, loss: torch.Tensor, logs: Mapping[str, torch.Tensor | float]) -> None:
        self._group_loss = loss if self._group_loss is None else self._group_loss + loss
        self._group_count += 1
        self._last_logs = logs

    def _reset_group(self) -> None:
        self._group_loss = None
        self._group_count = 0
        self._last_logs = {}

    def _take_optimization_step(self, batch_index: int) -> None:
        loss = self._group_loss / self._group_count if self._group_loss is not None else None
        self.optimization_step(loss, batch_index=batch_index, logs=self._last_logs)

    def optimization_step(
        self,
        loss: torch.Tensor | None = None,
        *,
        batch_index: int = -1,
        logs: Mapping[str, torch.Tensor | float] | None = None,
    ) -> OptimizationStepRecord:
        """Clips, applies the gradients, zeroes them, steps a per-step scheduler, counts the optimization
        step and calls `on_optimization_step_end`. The trainer calls it; a task that runs its own epoch
        calls it too.

        From an `EpochTask`, `logs` are also averaged into the epoch's history.
        """
        assert self.runtime is not None and self.optimization is not None
        optimizer = self.optimization.optimizer
        grad_norm = self.runtime.clip(self.model.parameters(), self.config.clip_grad_norm, optimizer)
        stepped = self.runtime.step(optimizer)
        optimizer.zero_grad(set_to_none=True)
        if stepped:
            self._step_scheduler("step", None)
        self.state.optimization_step += 1
        if logs and self._group_count == 0:  # called by an EpochTask, not by the trainer's own loop
            self._train_logs.add(logs)
        record = OptimizationStepRecord(
            optimization_step=self.state.optimization_step,
            epoch=self.state.epoch,
            batch_index=batch_index,
            loss=loss.detach() if loss is not None else torch.full((), float("nan")),
            lr=self.lr,
            grad_norm=grad_norm,
            skipped=not stepped,
            logs=dict(logs or {}),
        )
        self._reset_group()
        emit(self, Hook.OPTIMIZATION_STEP_END, record)
        return record

    def _step_scheduler(self, interval: str, evaluation: Evaluation | None) -> None:
        opt = self.optimization
        if opt is None or opt.scheduler is None or opt.interval != interval:
            return
        if isinstance(opt.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if evaluation is not None and evaluation.score is not None:
                opt.scheduler.step(evaluation.score)
            return
        opt.scheduler.step()

    # -- validation, evaluation, prediction ------------------------------------------------------

    def _validate(self, loader: Iterable[BatchT], *, notify: bool, predict: bool = False) -> Evaluation:
        assert self.runtime is not None
        runtime = self.runtime
        model = self.model
        was_training = model.training
        model.eval()
        if notify:
            emit(self, Hook.VALIDATION_BEGIN)
        step_fn = getattr(self.task, "predict_step", None) if predict else None
        if not callable(step_fn):
            step_fn = self.task.validation_step
        collector = PredictionCollector()
        logs = RunningMeans()
        loss_sum = torch.zeros((), device=runtime.device)
        weight = 0
        try:
            with torch.inference_mode():
                for index, batch in enumerate(loader):
                    ctx = StepContext(
                        self.state.epoch,
                        self.state.optimization_step,
                        index,
                        False,
                        runtime.device,
                        self.plan,
                    )
                    batch = runtime.to_device(batch)
                    with runtime.autocast():
                        step = as_step(step_fn(model, batch, ctx))
                    count = batch_size_of(step.targets, step.preds)
                    if step.loss is not None:
                        loss_sum += step.loss.detach().float() * count
                        weight += count
                    collector.add(step.preds, step.targets, step.ids)
                    logs.add(step.logs)
        finally:
            model.train(was_training)
        predictions = collector.result()
        loss = (loss_sum / weight).item() if weight else None
        score = None if predict else self._score(loss, predictions)
        evaluation = Evaluation(loss=loss, predictions=predictions, score=score, logs=logs.means())
        if notify:
            emit(self, Hook.VALIDATION_END, evaluation)
        return evaluation

    def _score(self, loss: float | None, predictions: Predictions) -> float | None:
        monitor = self.monitor
        if monitor.watches_loss:
            if loss is None:
                raise ValueError(
                    "the monitor watches the validation loss, but validation_step returned no loss"
                )
            return loss
        if predictions.targets is None or not predictions.outputs:
            raise ValueError(
                f"the monitor computes {monitor.name}, so validation_step must return preds and targets"
            )
        y_pred = predictions.select(monitor.output).tolist()
        return monitor.score(loss, predictions.targets.tolist(), y_pred)

    def _prepare(self) -> Runtime:
        if self.runtime is None:
            self.runtime = Runtime(self.config.device, self.config.precision)
        self.model.to(self.runtime.device)
        return self.runtime

    def evaluate(self, loader: Iterable[BatchT]) -> Evaluation:
        """The loss, predictions and monitored value of `loader`, with `validation_step` (no callbacks)."""
        self._prepare()
        return self._validate(loader, notify=False)

    def predict(self, loader: Iterable[BatchT]) -> Predictions:
        """Predictions over any loader, with the task's `predict_step` if it has one, else
        `validation_step`. Batches without targets work when the task allows them."""
        self._prepare()
        return self._validate(loader, notify=False, predict=True).predictions

    def request_stop(self, reason: str) -> None:
        """Ends the fit: the current epoch stops at its next optimization step, is validated, and the fit
        returns. What a callback calls instead of raising."""
        if not self.state.should_stop:
            logger.info("stop requested: %s", reason)
        self.state.request_stop(reason)

    # -- saving and resuming a fit -----------------------------------------------------------------

    def save_state(self, path: str | Path) -> Path:
        """Writes the training state to `path`, atomically: a crash while writing leaves the previous file.

        A training state is everything the next epoch depends on: the weights, the optimizer's moments,
        the scheduler's position, the fp16 scaler, the history and the best epoch so far, the patience,
        every random generator (a data loader's own included), and the state of the callbacks that have
        one. `fit(resume_from=...)` continues from it, at an epoch boundary. It needs a fit in progress:
        call it from a callback, during `fit()`.

        The file is written by `torch.save` and read with `weights_only=True`: only tensors and plain
        Python values come back, so loading a state never runs code.
        """
        from torchstack64 import __version__

        if self.optimization is None or self.runtime is None:
            raise CheckpointError("save_state needs a fit in progress: call it from a callback, during fit()")
        optimization = self.optimization
        elapsed = time.perf_counter() - self._started if self._started else 0.0
        payload: dict[str, Any] = {
            "format": STATE_FORMAT,
            "version": STATE_VERSION,
            "torchstack64": __version__,
            "model_class": type(self.model).__qualname__,
            **self.state.state_dict(elapsed),
            "model": Weights(self.model).cpu_copy(),
            "optimizer": optimization.optimizer.state_dict(),
            "scheduler": optimization.scheduler.state_dict() if optimization.scheduler is not None else None,
            "runtime": self.runtime.state_dict(),
            "rng": self._randomness.state_dict(),
            "callbacks": capture_callback_states(self),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.partial")
        try:
            torch.save(payload, partial)
            os.replace(partial, path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        logger.debug(
            "training state saved to %s at epoch %d (optimization step %d)",
            path,
            self.state.epoch,
            self.state.optimization_step,
        )
        return path

    def load_state(self, path: str | Path) -> dict[str, Any]:
        """Restores what `save_state` wrote, into a fit that has just built its optimizer.

        `fit(resume_from=...)` calls it. It returns the callbacks' states, which the trainer hands back
        to them once they have begun.
        """
        path = Path(path)
        if not path.is_file():
            raise CheckpointError(f"no training state at {path}", path=str(path))
        if self.optimization is None or self.runtime is None:
            raise CheckpointError(
                "load_state needs a fit that has built its optimizer; use fit(resume_from=...)"
            )
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format") != STATE_FORMAT:
            raise CheckpointError(f"{path} is not a torchstack64 training state", path=str(path))
        if payload.get("version") != STATE_VERSION:
            raise CheckpointError(
                f"{path} has training-state version {payload.get('version')}, not {STATE_VERSION}"
            )
        try:
            self.model.load_state_dict(payload["model"])
            self.optimization.optimizer.load_state_dict(payload["optimizer"])
        except (RuntimeError, ValueError, KeyError) as error:
            raise CheckpointError(
                f"{path} was saved from another model or optimizer ({payload.get('model_class')}): {error}",
                path=str(path),
            ) from error
        scheduler = self.optimization.scheduler
        if (scheduler is None) != (payload["scheduler"] is None):
            raise CheckpointError(f"{path} and this task disagree on having a learning-rate scheduler")
        if scheduler is not None:
            scheduler.load_state_dict(payload["scheduler"])
        self.runtime.load_state_dict(payload["runtime"])
        self.state.load_state_dict(
            payload, device=self.runtime.device if self.config.keep_best == "device" else None
        )
        self._randomness.load_state_dict(payload["rng"])
        logger.info("training state loaded from %s: resuming after epoch %d", path, self.state.epoch)
        return dict(payload.get("callbacks") or {})

    # -- the end of an epoch, and of the fit -------------------------------------------------------

    def _close_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_logs: Mapping[str, float],
        evaluation: Evaluation | None,
        seconds: float,
    ) -> EpochResult:
        monitor = self.monitor
        metrics: dict[str, float] = {"train_loss": train_loss}
        metrics.update({f"train_{name}": value for name, value in train_logs.items()})
        improved = False
        if evaluation is not None:
            if evaluation.loss is not None:
                metrics["val_loss"] = evaluation.loss
            metrics.update({f"val_{name}": value for name, value in evaluation.logs.items()})
            if evaluation.score is not None:
                metrics[monitor.name] = evaluation.score
            improved = self._judge(epoch, evaluation)
        metrics["lr"] = self.lr
        self.state.history.entries.append({"epoch": float(epoch), **metrics, "seconds": seconds})
        return EpochResult(
            epoch=epoch,
            metrics=metrics,
            improved=improved,
            patience=self.state.patience,
            best=self.state.best,
            seconds=seconds,
        )

    def _judge(self, epoch: int, evaluation: Evaluation) -> bool:
        monitor = self.monitor
        best = self.state.best
        score = evaluation.score
        if score is None or score != score or score in (float("inf"), float("-inf")):
            self.request_stop(f"{monitor.name} is not a finite number ({score}): the training diverged")
            return False
        if monitor.improved(score, best.score if best is not None else None):
            kept = Weights(self.model)
            weights = kept.cpu_copy() if self.config.keep_best == "cpu" else kept.device_copy()
            self.state.best = BestCheckpoint(epoch, score, weights, evaluation.predictions)
            self.state.patience = 0
            return True
        self.state.patience += 1
        patience = self.config.early_stopping_patience
        if patience is not None and self.state.patience >= patience:
            self.state.request_stop(
                f"{monitor.name} did not improve for {patience} epochs", FitStatus.STOPPED_EARLY
            )
        return False

    def _finish(self) -> FitResult:
        failed = self.state.status in (FitStatus.FAILED, FitStatus.INTERRUPTED)
        if self.state.best is not None:
            try:
                self.model.load_state_dict(self.state.best.state)
            except Exception:
                if not failed:
                    raise
                logger.exception("could not restore the best epoch's weights after the fit failed")
        self.optimization = None  # the optimizer's state (two copies of the weights with Adam) is freed
        seconds = self.state.seconds + time.perf_counter() - self._started
        result = self.state.result(self.monitor.name, seconds, self.params)
        errors = emit_all(self, Hook.TRAIN_END, result)
        self._log_end(result)
        if errors:
            if failed:
                for error in errors:
                    logger.error("a callback failed in on_train_end: %r", error, exc_info=error)
            else:
                raise errors[0]
        return result

    # -- logging -----------------------------------------------------------------------------------

    def _log_start(self, validates: bool, resume_from: str | Path | None) -> None:
        if not logger.isEnabledFor(logging.INFO):
            return
        assert self.runtime is not None and self.plan is not None
        total, trainable = Weights(self.model).count()
        logger.info(
            "fit started%s: %s, %d epochs, %s optimization steps per epoch, %s, %s, accumulate %d, "
            "%s parameters (%s trainable), %s, %d callbacks",
            f" from epoch {self.state.epoch} ({resume_from})" if resume_from is not None else "",
            type(self.model).__name__,
            self.config.epochs,
            self.plan.optimization_steps_per_epoch
            if self.plan.optimization_steps_per_epoch is not None
            else "unknown",
            self.runtime.device,
            self.runtime.precision,
            self.config.accumulate,
            f"{total:,}",
            f"{trainable:,}",
            f"monitoring {self.monitor.name}" if validates else "no validation",
            len(self.callbacks),
        )

    def _log_end(self, result: FitResult) -> None:
        best = (
            f"best epoch {result.best_epoch} with {result.monitor}={result.best_score:.4g}"
            if result.best_epoch is not None and result.best_score is not None
            else "no best epoch"
        )
        level = logging.ERROR if result.status is FitStatus.FAILED else logging.INFO
        logger.log(
            level,
            "fit %s after %d epochs (%d optimization steps) in %.1fs; %s%s",
            result.status.value,
            result.epochs_run,
            result.optimization_steps,
            result.seconds,
            best,
            f"; {result.stop_reason}" if result.stop_reason else "",
        )
