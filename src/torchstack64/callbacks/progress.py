"""A live panel of the fit, in the terminal or in a notebook's output, with Rich."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchstack64.callbacks.base import Callback
from torchstack64.core import require

if TYPE_CHECKING:
    from torchstack64.training.results import EpochResult, FitResult, OptimizationStepRecord
    from torchstack64.training.trainer import Trainer


class RichProgress(Callback):
    """Shows, after each epoch, the losses, the monitored value, the best epoch, the patience, the
    learning rate and the epoch's duration. With `steps=True` it also shows a bar of the optimization steps
    inside the epoch, reading the loss only every `every_n_steps` steps (each read waits for the GPU).
    When the fit ends, the live panel goes and the last one is printed, once, in a terminal and in a notebook.
    """

    def __init__(
        self,
        *,
        steps: bool = False,
        every_n_steps: int = 10,
        refresh_per_second: int = 4,
        console: Any = None,
    ) -> None:
        require("rich", extra="progress", purpose="RichProgress")
        from rich.console import Console

        self.console = console if console is not None else Console()
        self.steps = steps
        self.every_n_steps = max(1, every_n_steps)
        self.refresh_per_second = refresh_per_second
        self.live: Any = None
        self.last_table: Any = None
        self._bar: Any = None
        self._task_id: Any = None
        self._first_optimization_step = 0

    def on_train_begin(self, trainer: Trainer[Any]) -> None:
        from rich.live import Live

        if self.steps:
            from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

            self._bar = Progress(
                TextColumn("{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn("loss {task.fields[loss]}"),
                TimeElapsedColumn(),
            )
            self._task_id = self._bar.add_task("epoch", total=None, loss="-")
        # Transient: kept, the live panel would stay above the one printed at the end (in a notebook, as a
        # widget that a saved notebook cannot show).
        self.live = Live(console=self.console, refresh_per_second=self.refresh_per_second, transient=True)
        self.live.start()

    def on_epoch_begin(self, trainer: Trainer[Any], epoch: int) -> None:
        if self._bar is None:
            return
        self._first_optimization_step = trainer.state.optimization_step
        total = trainer.plan.optimization_steps_per_epoch if trainer.plan is not None else None
        self._bar.reset(
            self._task_id, total=total, description=f"epoch {epoch}/{trainer.config.epochs}", loss="-"
        )
        self._render()

    def on_optimization_step_end(self, trainer: Trainer[Any], record: OptimizationStepRecord) -> None:
        if self._bar is None or record.optimization_step % self.every_n_steps:
            return
        self._bar.update(
            self._task_id,
            completed=record.optimization_step - self._first_optimization_step,
            loss=f"{record.loss.item():.4f}",
        )
        self._render()

    def on_epoch_end(self, trainer: Trainer[Any], result: EpochResult) -> None:
        self.last_table = self._build_table(trainer, result)
        self._render()

    def on_train_end(self, trainer: Trainer[Any], result: FitResult) -> None:
        if self.live is not None:
            self.live.stop()
        if self.last_table is not None:
            self.console.print(self.last_table)

    def _render(self) -> None:
        if self.live is None:
            return
        if self._bar is not None:
            from rich.console import Group

            parts = [part for part in (self.last_table, self._bar) if part is not None]
            self.live.update(Group(*parts))
        elif self.last_table is not None:
            self.live.update(self.last_table)

    @staticmethod
    def _format(value: object) -> str:
        try:
            return f"{float(value):.4f}"  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return str(value)

    def _build_table(self, trainer: Trainer[Any], result: EpochResult) -> Any:
        from rich.panel import Panel
        from rich.table import Table

        name = trainer.config.monitor.name
        metrics = result.metrics
        best = result.best
        best_score = self._format(best.score) if best is not None else "n/a"
        if result.improved:
            best_score += " ✓"
        patience = trainer.config.early_stopping_patience
        table = Table.grid(padding=(0, 2))
        table.add_column(style="cyan")
        table.add_column(justify="right")
        table.add_row("Epoch", f"{result.epoch}/{trainer.config.epochs}")
        table.add_row("Train Loss", self._format(metrics.get("train_loss", "n/a")))
        if "val_loss" in metrics:
            table.add_row("Val Loss", self._format(metrics["val_loss"]))
        if name != "val_loss" and name in metrics:
            table.add_row(name, self._format(metrics[name]))
        table.add_row(f"Best {name}", best_score)
        table.add_row("Best Epoch", str(best.epoch) if best is not None else "n/a")
        table.add_row("Patience", f"{result.patience}/{patience if patience is not None else '-'}")
        table.add_row("LR", f"{metrics.get('lr', float('nan')):.3g}")
        table.add_row("Time", f"{result.seconds:.1f}s")
        return Panel(table, title="Training Progress")
