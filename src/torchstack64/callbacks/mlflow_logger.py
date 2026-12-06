from __future__ import annotations

import logging
import math
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from torchstack64.callbacks.base import Callback
from torchstack64.core import NoActiveRunError, require

if TYPE_CHECKING:
    from torch import nn

    from torchstack64.artifacts import ArtifactBundle
    from torchstack64.training.results import EpochResult, FitResult, OptimizationStepRecord
    from torchstack64.training.trainer import Trainer

logger = logging.getLogger(__name__)

BundleWriter = Callable[["nn.Module", Path], "ArtifactBundle | None"]
ParamValue = str | int | float | bool


class MLflowLogger(Callback):
    """Logs a fit to the MLflow run that is already active. The notebook decides how runs are organized (one
    per arm, nested under a parent), and this logger fills whichever run is active when the fit begins.

    The trials of a `Tuner` are the one exception: the tuner starts those fits, so the notebook cannot open
    a run for each. The logger opens it, `trial-<number>`, nested under the active one, and closes it when the
    fit ends. Put the logger after the callbacks that log to MLflow themselves, such as `HistoryPlot`, as
    `default_stack` does, or what they log at the end of a trial goes to the outer run.

    What it logs:

    - parameters: the fit's own (`trainer.params`, the same as `FitResult.params`: the `FitConfig`, the
      task's fields, the device and precision actually used, the model's class and parameter counts),
      and `params` (a dict or a dataclass of yours);
    - tags: `tags`, the torchstack64 version, and at the end the fit's status and why it stopped;
    - metrics: every column of each epoch (step = epoch), and every `log_every_n_steps` optimization steps
      the training loss, the learning rate and the gradient norm (step = optimization step);
    - at the end: the fit's duration, the best epoch and its score, the best epoch's validation
      predictions as a table, and, if `bundle` is given, the bundle it writes from the final model (not for
      a fit that failed, was interrupted or was pruned). Without `bundle`, no weights are kept.

    `bundle(model, folder)` writes the bundle in a temporary folder, which is uploaded and then deleted:
    nothing is written in the current directory. `save_bundle` with the validation data and the predictor
    class is such a function
    (`MLflowLogger(bundle=functools.partial(save_bundle, data=val, predictor=TorchClassifier))`), and its
    bundle loads back with `load_trusted_predictor(f"runs:/{run_id}/model")`. A `save_bundle` given
    without what it needs to prove the bundle is refused when the fit begins, not after its last epoch.
    Without an active run, `required=True` (the default when you add it yourself) raises;
    `required=False` makes it silent.
    """

    MAX_PARAM_LENGTH = 500  # a longer parameter value is cut, with "..." at its end

    def __init__(
        self,
        *,
        params: Mapping[str, Any] | Any = None,
        tags: Mapping[str, str] | None = None,
        log_every_n_steps: int | None = None,
        bundle: BundleWriter | None = None,
        artifact_path: str = "model",
        log_predictions: bool = True,
        predictions_file: str = "predictions/best_validation.json",
        required: bool = True,
    ) -> None:
        if log_every_n_steps is not None and log_every_n_steps < 1:
            raise ValueError("log_every_n_steps must be at least 1, or None")
        self._module = require("mlflow", extra="mlflow", purpose="MLflowLogger") if required else None
        self.params = params
        self.tags = dict(tags or {})
        self.log_every_n_steps = log_every_n_steps
        self.bundle = bundle
        self.artifact_path = artifact_path
        self.log_predictions = log_predictions
        self.predictions_file = predictions_file
        self.required = required
        self.active = False
        self.run_id: str | None = None
        self._opened = False  # the active run is one this logger opened, for a trial

    @property
    def _mlflow(self) -> Any:
        return self._module if self._module is not None else sys.modules.get("mlflow")

    def _active_run(self) -> Any:
        if self._mlflow is None:
            return None
        try:
            return self._mlflow.active_run()
        except Exception:  # a tracking store that cannot be reached counts as no run
            logger.debug("could not ask MLflow for the active run", exc_info=True)
            return None

    def on_train_begin(self, trainer: Trainer[Any]) -> None:
        self._refuse_a_bundle_it_cannot_prove()
        run = self._active_run()
        self.active = run is not None
        if not self.active:
            if self.required:
                raise NoActiveRunError(
                    "MLflowLogger needs an active MLflow run: open one with `with mlflow.start_run():`, "
                    "or pass required=False to log nothing without one"
                )
            logger.debug("no active MLflow run: nothing is logged for this fit")
            return
        trial = trainer.params.get("trial.number")  # the tuner says so in the parameters of its fits
        self._opened = trial is not None
        if self._opened:
            run = self._mlflow.start_run(run_name=f"trial-{trial}", nested=True)
        self.run_id = getattr(getattr(run, "info", None), "run_id", None)
        self._log_params(self._collect_params(trainer))
        from torchstack64 import __version__

        self._mlflow.set_tags({"torchstack64.version": __version__, **self.tags})

    def _refuse_a_bundle_it_cannot_prove(self) -> None:
        """A `save_bundle` without the validation data would fail after the whole fit, at its end; it is
        refused here instead, before the first epoch. A writer of a project's own is not checked."""
        if self.bundle is None:
            return
        from torchstack64.artifacts import missing_evidence  # here: callbacks import without it

        problem = missing_evidence(self.bundle)
        if problem is not None:
            raise ValueError(problem)

    def _collect_params(self, trainer: Trainer[Any]) -> dict[str, ParamValue]:
        """The fit's parameters, as the trainer recorded them, and `params`, each cut to MLflow's limit."""
        params = dict(trainer.params)
        if self.params is not None:
            from torchstack64.training.config import flatten_params  # here: callbacks import without torch

            params.update(flatten_params(self.params))
        return {name: self._cut(value) for name, value in params.items()}

    @classmethod
    def _cut(cls, value: ParamValue) -> ParamValue:
        """MLflow refuses a parameter longer than its limit: a longer one is cut, ending with "..."."""
        limit = cls.MAX_PARAM_LENGTH
        if isinstance(value, str) and len(value) > limit:
            return value[: limit - 3] + "..."
        return value

    def _log_params(self, params: Mapping[str, Any]) -> None:
        try:
            self._mlflow.log_params(dict(params))
        except Exception as error:  # e.g. a second fit in the same run with other values
            logger.warning("MLflow refused the fit's parameters (%s); metrics are still logged", error)

    def on_optimization_step_end(self, trainer: Trainer[Any], record: OptimizationStepRecord) -> None:
        number = record.optimization_step
        if not self.active or self.log_every_n_steps is None or number % self.log_every_n_steps:
            return
        metrics = {"step_train_loss": float(record.loss.item()), "step_lr": record.lr}
        if record.grad_norm is not None:
            metrics["step_grad_norm"] = float(record.grad_norm.item())
        self._mlflow.log_metrics(_finite(metrics), step=number)

    def on_epoch_end(self, trainer: Trainer[Any], result: EpochResult) -> None:
        if not self.active:
            return
        metrics = dict(result.metrics)
        metrics["epoch_seconds"] = result.seconds
        self._mlflow.log_metrics(_finite(metrics), step=result.epoch)

    def on_train_end(self, trainer: Trainer[Any], result: FitResult) -> None:
        if not self.active:
            return
        self.active = False
        try:
            self._log_end(trainer, result)
        finally:
            if self._opened:  # a pruned trial is how a search goes, not a failure
                status = {"failed": "FAILED", "interrupted": "KILLED"}.get(result.status.value, "FINISHED")
                self._mlflow.end_run(status)

    def _log_end(self, trainer: Trainer[Any], result: FitResult) -> None:
        from torchstack64.training.results import FitStatus

        mlflow = self._mlflow
        mlflow.set_tags(
            {"torchstack64.status": result.status.value, "torchstack64.stop_reason": result.stop_reason or ""}
        )
        summary = {"fit_seconds": result.seconds, "epochs_run": float(result.epochs_run)}
        if result.best_epoch is not None and result.best_score is not None:
            summary["best_epoch"] = float(result.best_epoch)
            summary[f"best_{result.monitor}"] = result.best_score
        mlflow.log_metrics(_finite(summary))
        if self.log_predictions and result.best_predictions is not None and len(result.best_predictions):
            mlflow.log_table(data=result.best_predictions.columns(), artifact_file=self.predictions_file)
        unserved = (FitStatus.FAILED, FitStatus.INTERRUPTED, FitStatus.PRUNED)
        if self.bundle is not None and result.status not in unserved:
            self._log_bundle(trainer)

    def _log_bundle(self, trainer: Trainer[Any]) -> None:
        assert self.bundle is not None
        with tempfile.TemporaryDirectory(prefix="torchstack64-bundle-", ignore_cleanup_errors=True) as folder:
            target = Path(folder) / "bundle"
            started = time.perf_counter()
            written = self.bundle(trainer.model, target)
            root = written.root if written is not None and hasattr(written, "root") else target
            self._mlflow.log_artifacts(str(root), artifact_path=self.artifact_path)
            logger.info(
                "bundle logged to MLflow under %r in %.1fs", self.artifact_path, time.perf_counter() - started
            )


def _finite(metrics: Mapping[str, float]) -> dict[str, float]:
    """MLflow stores NaN, but a NaN column only hides the rest of a chart: those values are left out."""
    return {name: float(value) for name, value in metrics.items() if math.isfinite(float(value))}
