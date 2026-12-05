"""The switches for the library's log, for a notebook or a script that configures no logging of its own.

They change the `torchstack64` logger that `torchstack64.core.logging` sets up, and nothing else: an
application that configures logging needs none of them.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TextIO

from torchstack64.core import DEFAULT_FORMAT, LOGGER_NAME, LogLevel, log_level

_console: logging.Handler | None = None
_levels = (logging.NOTSET, logging.NOTSET)  # the level enable_console() found, and the one it set


class _CurrentStderr(logging.StreamHandler[TextIO]):
    """Writes each record to the `sys.stderr` of that moment: a notebook replaces it as it goes."""

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stderr
        super().emit(record)


def set_verbosity(level: LogLevel | int) -> None:
    """Shows the library's records from `level` up, as `TORCHSTACK64_LOG_LEVEL` does when the library is
    imported: `set_verbosity("INFO")` shows each fit's start and end, `"DEBUG"` every epoch.
    `logging.NOTSET` gives the choice back to the root logger. A name is read in any case."""
    logging.getLogger(LOGGER_NAME).setLevel(log_level(level))


@contextmanager
def quiet(level: LogLevel | int = logging.WARNING) -> Iterator[None]:
    """Shows only the library's records from `level` up inside the block, then puts the level back:
    a loop of fits without two lines per fit, warnings and errors still shown."""
    number = log_level(level)  # a wrong level fails here, before the block changes anything
    logger = logging.getLogger(LOGGER_NAME)
    previous = logger.level
    logger.setLevel(number)
    try:
        yield
    finally:
        logger.setLevel(previous)


def enable_console(
    level: LogLevel | int = logging.INFO, *, stream: TextIO | None = None, fmt: str = DEFAULT_FORMAT
) -> logging.Handler:
    """Prints the library's records from `level` up in `fmt`, on stderr unless `stream` is given.

    `set_verbosity` alone already shows them on stderr; this is for another stream or format. While this
    handler is on, the library's own stderr handler stays silent, so no line is printed twice. Calling
    it again replaces the handler instead of adding a second one, so a notebook cell can run twice.
    Records still propagate to the root logger, so an application's own handlers keep receiving them.
    `disable_console()` undoes it, the level included.
    """
    global _console, _levels
    number = log_level(level)  # a wrong level fails here, before the console in use is removed
    logger = logging.getLogger(LOGGER_NAME)
    disable_console()
    handler = logging.StreamHandler(stream) if stream is not None else _CurrentStderr()
    handler.setFormatter(logging.Formatter(fmt))
    logger.addHandler(handler)
    _console, _levels = handler, (logger.level, number)
    logger.setLevel(number)
    return handler


def disable_console() -> None:
    """Undoes `enable_console()`, if it is on: its handler goes, the library's stderr handler takes over
    again, and the level is the one it found. A level chosen since, with `set_verbosity`, stays."""
    global _console
    if _console is None:
        return
    logger = logging.getLogger(LOGGER_NAME)
    logger.removeHandler(_console)
    _console.close()
    _console = None
    found, chosen = _levels
    if logger.level == chosen:
        logger.setLevel(found)
