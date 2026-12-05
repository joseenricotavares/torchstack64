import io
import logging
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator

import pytest

import torchstack64.core.logging as library_logging
import torchstack64.utils as tslog
from torchstack64.core import (
    BundleError,
    BundleExistsError,
    BundleIntegrityError,
    BundleNotFoundError,
    MissingExtraError,
    ProofError,
    TorchstackError,
    TrustRequiredError,
    UnknownArtifactError,
    configure_logging,
    is_installed,
    log_level,
    require,
    warn_once,
)


def run_fresh(code: str, *, level: str | None = None) -> subprocess.CompletedProcess[str]:
    """Runs `code` in a new interpreter, where nothing configured logging, as in a plain script.

    Inside pytest the root logger already has pytest's own handlers, so the library's stderr handler
    is silent there by design; only a process of its own shows what a script or a notebook would.
    """
    env = {name: value for name, value in os.environ.items() if name != "TORCHSTACK64_LOG_LEVEL"}
    if level is not None:
        env["TORCHSTACK64_LOG_LEVEL"] = level
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, env=env, timeout=120
    )


def test_every_error_keeps_free_context_and_its_built_in_meaning() -> None:
    error = TorchstackError("boom", path="x", count=3)
    assert error.context == {"path": "x", "count": 3}
    assert isinstance(BundleNotFoundError("m"), FileNotFoundError)
    assert isinstance(BundleExistsError("m"), FileExistsError)
    assert isinstance(UnknownArtifactError("w", ["a"], "/r"), ValueError)


def test_a_bundle_that_needs_trust_is_a_bundle_error_with_the_message_it_was_given() -> None:
    error = TrustRequiredError("trust it, or bring the code", root="/r")
    assert isinstance(error, BundleError)
    assert str(error) == "trust it, or bring the code"
    assert error.context == {"root": "/r"}


def test_errors_list_what_would_be_valid() -> None:
    artifact = UnknownArtifactError("mystery", ["zeta", "alpha"], "/r")
    assert artifact.known == ["alpha", "zeta"]
    assert "mystery" in str(artifact) and "alpha" in str(artifact)
    integrity = BundleIntegrityError("bad", missing=["a"], changed=["b"])
    assert integrity.missing == ["a"] and integrity.changed == ["b"] and integrity.unexpected == []


def test_a_refused_proof_is_a_bundle_error_that_names_the_proof_and_the_example() -> None:
    error = ProofError("the batch changes the answers", proof="batch", example=5, device="cpu")
    assert isinstance(error, BundleError)
    assert error.proof == "batch" and error.example == 5
    assert error.context == {"proof": "batch", "example": 5, "device": "cpu"}
    assert ProofError("no example needed", proof="rebuild").example is None


def test_a_missing_extra_names_the_pip_line(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "rich", None)
    with pytest.raises(MissingExtraError) as caught:
        require("rich", extra="progress", purpose="RichProgress")
    assert isinstance(caught.value, ImportError)
    assert caught.value.name == "rich"
    assert "pip install 'torchstack64[progress]'" in str(caught.value)
    assert "RichProgress needs" in str(caught.value)


def test_a_broken_install_keeps_its_own_error(monkeypatch) -> None:
    def broken(name: str):
        raise ModuleNotFoundError("No module named 'some_dependency'", name="some_dependency")

    monkeypatch.setattr("importlib.import_module", broken)
    with pytest.raises(ModuleNotFoundError) as caught:
        require("rich", extra="progress")
    assert not isinstance(caught.value, MissingExtraError)


def test_is_installed_does_not_import(monkeypatch) -> None:
    assert is_installed("json")
    assert not is_installed("surely_not_a_module_name_here")
    monkeypatch.setitem(sys.modules, "rich", None)
    assert not is_installed("rich")


def test_the_console_handler_prints_library_records_once_however_often_enabled() -> None:
    stream = io.StringIO()
    try:
        tslog.enable_console("INFO", stream=stream)
        tslog.enable_console("INFO", stream=stream)
        logging.getLogger("torchstack64.training.trainer").info("hello")
        logging.getLogger("torchstack64.artifacts").debug("hidden")
        assert stream.getvalue().count("hello") == 1
        assert "hidden" not in stream.getvalue()
        tslog.set_verbosity("DEBUG")
        logging.getLogger("torchstack64.artifacts").debug("now shown")
        assert "now shown" in stream.getvalue()
    finally:
        tslog.disable_console()
        tslog.set_verbosity(logging.NOTSET)
    logging.getLogger("torchstack64").info("after")
    assert "after" not in stream.getvalue()


def test_disabling_the_console_puts_back_the_level_it_found_unless_it_was_changed_since() -> None:
    logger = logging.getLogger("torchstack64")
    try:
        tslog.set_verbosity("ERROR")
        tslog.enable_console("INFO", stream=io.StringIO())
        tslog.enable_console("DEBUG", stream=io.StringIO())  # a cell that ran twice
        assert logger.level == logging.DEBUG
        tslog.disable_console()
        assert logger.level == logging.ERROR
        tslog.disable_console()  # nothing left to undo
        assert logger.level == logging.ERROR

        tslog.enable_console("INFO", stream=io.StringIO())
        tslog.set_verbosity("DEBUG")
        tslog.disable_console()
        assert logger.level == logging.DEBUG
    finally:
        tslog.disable_console()
        tslog.set_verbosity(logging.NOTSET)


def test_the_console_follows_a_stderr_replaced_after_it_was_enabled(monkeypatch) -> None:
    first, second = io.StringIO(), io.StringIO()
    log = logging.getLogger("torchstack64.training.trainer")
    try:
        monkeypatch.setattr(sys, "stderr", first)
        tslog.enable_console("INFO")
        log.info("one")
        monkeypatch.setattr(sys, "stderr", second)
        log.info("two")
    finally:
        tslog.disable_console()
    assert "one" in first.getvalue() and "two" not in first.getvalue()
    assert "two" in second.getvalue()


def test_quiet_hides_the_info_lines_of_a_block_and_puts_the_level_back() -> None:
    stream = io.StringIO()
    try:
        tslog.enable_console("INFO", stream=stream)
        with tslog.quiet():
            logging.getLogger("torchstack64.training.trainer").info("fit started")
            logging.getLogger("torchstack64.training.trainer").warning("something gave way")
        logging.getLogger("torchstack64.training.trainer").info("after the block")
        assert "fit started" not in stream.getvalue()
        assert "something gave way" in stream.getvalue() and "after the block" in stream.getvalue()
        with pytest.raises(RuntimeError), tslog.quiet("ERROR"):
            raise RuntimeError("the level comes back even so")
        assert logging.getLogger("torchstack64").level == logging.INFO
    finally:
        tslog.disable_console()
        tslog.set_verbosity(logging.NOTSET)


def test_with_nothing_configured_warnings_reach_stderr_with_their_level_and_logger() -> None:
    done = run_fresh(
        """
        import logging, torchstack64
        log = logging.getLogger("torchstack64.callbacks.mlflow_logger")
        log.info("an info line")
        log.warning("a warning line")
        log.error("an error line")
        """
    )
    assert done.returncode == 0, done.stderr
    assert "WARNING torchstack64.callbacks.mlflow_logger: a warning line" in done.stderr
    assert "ERROR   torchstack64.callbacks.mlflow_logger: an error line" in done.stderr
    assert "an info line" not in done.stderr and done.stdout == ""


def test_the_environment_variable_sets_the_level_and_a_wrong_value_is_reported() -> None:
    shown = run_fresh(
        'import logging, torchstack64; logging.getLogger("torchstack64.training").info("fit started")',
        level="info",
    )
    assert "INFO    torchstack64.training: fit started" in shown.stderr
    wrong = run_fresh(
        'import logging, torchstack64; logging.getLogger("torchstack64.training").info("fit started")',
        level="loud",
    )
    assert wrong.returncode == 0, wrong.stderr
    assert "TORCHSTACK64_LOG_LEVEL='loud' is not a level, so it is ignored" in wrong.stderr
    assert "fit started" not in wrong.stderr


def test_an_application_that_configures_logging_after_the_import_gets_each_record_once() -> None:
    done = run_fresh(
        """
        import logging, torchstack64
        logging.basicConfig(format="APP %(levelname)s %(name)s: %(message)s")
        logging.getLogger("torchstack64.artifacts.loading").warning("once")
        """
    )
    assert done.stderr.count("once") == 1
    assert "APP WARNING torchstack64.artifacts.loading: once" in done.stderr


def test_the_console_helper_takes_over_and_hands_back_without_printing_twice() -> None:
    done = run_fresh(
        """
        import io, logging, torchstack64.utils
        log = logging.getLogger("torchstack64.training.trainer")
        stream = io.StringIO()
        torchstack64.utils.enable_console("INFO", stream=stream)
        log.warning("to the helper's stream")
        torchstack64.utils.disable_console()
        log.warning("back on stderr")
        print(stream.getvalue().strip())
        """
    )
    assert done.returncode == 0, done.stderr
    assert "to the helper's stream" in done.stdout and "to the helper's stream" not in done.stderr
    assert "back on stderr" in done.stderr and "back on stderr" not in done.stdout


def test_the_policy_is_set_once_and_finds_stderr_at_each_record() -> None:
    done = run_fresh(
        """
        import contextlib, importlib, io, logging, sys
        import torchstack64, torchstack64.core.logging as policy
        policy.configure_logging()
        importlib.reload(policy).configure_logging()
        assert len(logging.getLogger("torchstack64").handlers) == 1
        log = logging.getLogger("torchstack64.artifacts")
        replaced = io.StringIO()
        with contextlib.redirect_stderr(replaced):  # what a notebook does to sys.stderr
            log.warning("to the replaced stderr")
        assert replaced.getvalue().count("to the replaced stderr") == 1, replaced.getvalue()
        sys.stderr = None  # pythonw, or a service that closed it
        log.warning("nowhere to go")
        print("ok")
        """
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_the_fallback_writes_only_what_no_other_handler_receives(capsys, monkeypatch) -> None:
    handler = library_logging._Fallback()
    alone = logging.getLogger("torchstack64.tests.alone")
    monkeypatch.setattr(alone, "propagate", False)  # cut off from the root, where pytest keeps its handlers
    record = alone.makeRecord(
        alone.name, logging.WARNING, __file__, 1, "nobody else hears %s", ("this",), None
    )
    assert handler.handle(record)
    assert "WARNING torchstack64.tests.alone: nobody else hears this" in capsys.readouterr().err
    heard = logging.getLogger("torchstack64.tests.heard")  # reaches the root, where pytest listens
    assert not handler.handle(heard.makeRecord(heard.name, logging.WARNING, __file__, 1, "heard", (), None))
    assert capsys.readouterr().err == ""

    class Broken(io.StringIO):
        def write(self, text: str) -> int:
            raise OSError("the stream is gone")

    monkeypatch.setattr(logging, "raiseExceptions", False)
    monkeypatch.setattr(sys, "stderr", Broken())
    handler.handle(record)  # a stream that fails is handed to logging's own handleError, not raised
    monkeypatch.setattr(sys, "stderr", None)
    handler.handle(record)  # no stderr at all: nothing to write to, and no error


@pytest.fixture
def bare_library_logger(monkeypatch) -> Iterator[logging.Logger]:
    """The `torchstack64` logger without its handler and its level, both put back afterwards."""
    logger = logging.getLogger("torchstack64")
    handlers, level = list(logger.handlers), logger.level
    for handler in handlers:
        logger.removeHandler(handler)
    monkeypatch.delenv("TORCHSTACK64_LOG_LEVEL", raising=False)
    yield logger
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    for handler in handlers:
        logger.addHandler(handler)
    logger.setLevel(level)


def test_the_policy_reads_the_level_once_and_reports_a_wrong_one(
    bare_library_logger, monkeypatch, caplog
) -> None:
    monkeypatch.setenv("TORCHSTACK64_LOG_LEVEL", " debug ")
    configure_logging()
    configure_logging()
    assert bare_library_logger.level == logging.DEBUG
    assert [handler.get_name() for handler in bare_library_logger.handlers] == ["torchstack64.fallback"]

    bare_library_logger.handlers.clear()
    bare_library_logger.setLevel(logging.NOTSET)
    monkeypatch.setenv("TORCHSTACK64_LOG_LEVEL", "loud")
    configure_logging()
    assert bare_library_logger.level == logging.NOTSET
    assert "TORCHSTACK64_LOG_LEVEL='loud' is not a level, so it is ignored" in caplog.text


def test_a_warning_given_once_is_not_spent_while_the_level_hides_it(caplog) -> None:
    log = logging.getLogger("torchstack64.training.task")
    with tslog.quiet("ERROR"):
        warn_once(log, "%s is not a dataclass", "Plain")
    assert "Plain is not a dataclass" not in caplog.text
    warn_once(log, "%s is not a dataclass", "Plain")
    warn_once(log, "%s is not a dataclass", "Plain")
    warn_once(log, "%s is not a dataclass", "Other")
    assert caplog.text.count("Plain is not a dataclass") == 1
    assert caplog.text.count("Other is not a dataclass") == 1


def test_a_level_is_a_name_in_any_case_or_a_number() -> None:
    assert log_level("info") == log_level(" INFO ") == log_level(logging.INFO) == logging.INFO
    assert log_level("warn") == logging.WARNING  # the standard library's old alias still works
    assert log_level(5) == 5
    with pytest.raises(ValueError, match="'loud' is not a log level; use one of DEBUG, INFO, WARNING"):
        log_level("loud")
    with pytest.raises(TypeError, match="not float"):
        log_level(2.5)  # type: ignore[arg-type]


def test_the_switches_read_a_level_in_any_case_and_refuse_a_wrong_one_before_changing_anything() -> None:
    logger = logging.getLogger("torchstack64")
    stream = io.StringIO()
    try:
        tslog.set_verbosity("debug")  # type: ignore[arg-type]
        assert logger.level == logging.DEBUG
        with tslog.quiet("error"):  # type: ignore[arg-type]
            assert logger.level == logging.ERROR
        assert logger.level == logging.DEBUG
        console = tslog.enable_console("info", stream=stream)  # type: ignore[arg-type]
        assert logger.level == logging.INFO
        with pytest.raises(ValueError, match="'loud' is not a log level"):
            tslog.enable_console("loud")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="'loud' is not a log level"), tslog.quiet("loud"):  # type: ignore[arg-type]
            pass
        with pytest.raises(ValueError, match="'loud' is not a log level"):
            tslog.set_verbosity("loud")  # type: ignore[arg-type]
        assert console in logger.handlers and logger.level == logging.INFO  # nothing changed
    finally:
        tslog.disable_console()
        tslog.set_verbosity(logging.NOTSET)
