"""Saves the training state every few epochs, so a long fit can be resumed after a crash or a restart."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from torchstack64.callbacks.base import Callback

if TYPE_CHECKING:
    from torchstack64.training.results import EpochResult
    from torchstack64.training.trainer import Trainer


class Checkpointing(Callback):
    """Writes `directory/last.pt` every `every_n_epochs` epochs and when the fit stops early.

    Resume with `trainer.fit(train, val, resume_from=Checkpointing.latest(directory))`: when there is no
    file yet, `latest` returns `None` and the fit starts from the beginning.
    """

    def __init__(self, directory: str | Path, *, every_n_epochs: int = 1, filename: str = "last.pt") -> None:
        if every_n_epochs < 1:
            raise ValueError("every_n_epochs must be at least 1")
        self.directory = Path(directory)
        self.every_n_epochs = every_n_epochs
        self.filename = filename

    @property
    def path(self) -> Path:
        return self.directory / self.filename

    @staticmethod
    def latest(directory: str | Path, filename: str = "last.pt") -> Path | None:
        path = Path(directory) / filename
        return path if path.is_file() else None

    def on_epoch_end(self, trainer: Trainer[Any], result: EpochResult) -> None:
        if result.epoch % self.every_n_epochs == 0 or trainer.state.should_stop:
            trainer.save_state(self.path)
