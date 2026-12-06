"""The library's logging policy, in force from `import torchstack64` on.

Every module logs to `logging.getLogger(__name__)`, so every record goes through the `torchstack64` logger,
and everything the library warns about is one of those records: one place decides what is shown.

The level is the root logger's (WARNING unless the application changes it), or the one
`TORCHSTACK64_LOG_LEVEL` names, read when the library is imported. `torchstack64.utils` has the switches
a notebook uses: `set_verbosity`, `quiet` and `enable_console`.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Literal, get_args

LOGGER_NAME = "torchstack64"
ENV_VAR = "TORCHSTACK64_LOG_LEVEL"
DEFAULT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

_LEVELS: tuple[str, ...] = get_args(LogLevel)
_FALLBACK_NAME = "torchstack64.fallback"
_said: set[tuple[str, str]] = set()


def log_level(value: str | int) -> int:
    """The number of a level given by its name, in any case, or by its number.

    The names are the standard library's, the aliases it still accepts (`"WARN"`) and those a program
    registered with `logging.addLevelName` included. An unknown name raises `ValueError` listing the
    valid ones, before anything changes.
    """
    if isinstance(value, int):
        return value
    if not isinstance(value, str):
        raise TypeError(f"a log level is a name or a number, not {type(value).__name__}")
    number = logging.getLevelNamesMapping().get(value.strip().upper())
    if number is None:
        raise ValueError(f"{value!r} is not a log level; use one of {', '.join(_LEVELS)}, or a number")
    return number


class _Fallback(logging.Handler):
    """Writes to stderr the records that no other handler would receive."""

    def __init__(self) -> None:
        super().__init__()
        self.set_name(_FALLBACK_NAME)
        self.setFormatter(logging.Formatter(DEFAULT_FORMAT))

    def handle(self, record: logging.LogRecord) -> bool:
        if self._others_receive(record):
            return False
        return bool(super().handle(record))

    def emit(self, record: logging.LogRecord) -> None:
        stream = sys.stderr  # looked up for each record: a notebook replaces it, and pythonw has none
        if stream is None:
            return
        try:
            stream.write(self.format(record) + "\n")
            stream.flush()
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)

    def _others_receive(self, record: logging.LogRecord) -> bool:
        logger: logging.Logger | None = logging.getLogger(record.name)
        while logger is not None:
            if any(handler is not self for handler in logger.handlers):
                return True
            logger = logger.parent if logger.propagate else None
        return False


def configure_logging() -> None:
    """Puts the policy in place. `import torchstack64` calls it; calling it again changes nothing."""
    logger = logging.getLogger(LOGGER_NAME)
    if any(handler.get_name() == _FALLBACK_NAME for handler in logger.handlers):
        return
    logger.addHandler(_Fallback())
    level = os.environ.get(ENV_VAR, "").strip()
    if not level:
        return
    try:
        logger.setLevel(log_level(level))
    except ValueError:  # importing the library must not fail over a log level
        logger.warning(
            "%s=%r is not a level, so it is ignored; use one of %s", ENV_VAR, level, ", ".join(_LEVELS)
        )


def warn_once(logger: logging.Logger, message: str, *args: object) -> None:
    """Logs `message % args` at WARNING the first time this process meets it.

    For a warning about the setup, which every fit of a loop would repeat word for word. A warning about
    one event (one bundle written, one fit resumed) goes through `logger.warning` each time. A warning
    hidden by the level (inside `quiet("ERROR")`, say) is not counted as given.
    """
    if not logger.isEnabledFor(logging.WARNING):
        return
    key = (logger.name, message % args if args else message)
    if key in _said:
        return
    _said.add(key)
    logger.warning(message, *args, stacklevel=2)
