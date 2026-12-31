"""
Messages of Minuit2 and iminuit.

Every message is a record of the logger "iminuit". A handler of this logger shows those
records on stdout that :attr:`iminuit.Minuit.print_level` asks for.
"""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "iminuit._core", "typing"}

import logging
import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager, suppress
from typing import Any

from iminuit._core import MnPrint

# index is the verbosity in Minuit2: error, warn, info, debug, trace
_LEVELS = (logging.ERROR, logging.WARNING, logging.INFO, logging.DEBUG, 5)
_LABELS = "EWIDT"


class _State(threading.local):
    print_level = 0


class _StdoutHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        text = getattr(record, "stdout", None)
        # Use the current stdout, it can be redirected, and None without a terminal
        if text is not None and sys.stdout is not None:
            # Go on if stdout is a closed pipe. One write per message keeps the lines of
            # threads whole.
            with suppress(OSError):
                sys.stdout.write(text)


_state = _State()
_stdout_handler = _StdoutHandler()

logger = logging.getLogger("iminuit")
logger.addHandler(_stdout_handler)
# Good fits send many messages, also warnings, for example in minos(). So programs that
# configure logging for other reasons have to ask for them.
if logger.level == logging.NOTSET:
    logger.setLevel(logging.ERROR)


@contextmanager
def _TemporaryPrintLevel(level: int) -> Generator[None]:
    saved = _state.print_level, MnPrint.global_level
    _state.print_level = level
    # Minuit2 creates only messages up to this level, so do not ask for more than needed.
    # The level is thread-local, so set it in the thread that runs the algorithm. C++
    # objects read it when they are constructed.
    if logger.isEnabledFor(logging.WARNING):
        level = max(level, sum(map(logger.isEnabledFor, _LEVELS)) - 1)
    MnPrint.global_level = max(level, 0)
    try:
        yield
    finally:
        _state.print_level, MnPrint.global_level = saved


def _log(level: int, message: Any, scope: str, stdout: str | None) -> None:
    # stdout is the text for _StdoutHandler, or None if the user did not ask for it
    enabled = logger.isEnabledFor(level)
    if not enabled and stdout is None:
        return
    record = logger.makeRecord(
        logger.name, level, "iminuit", 0, message, (), None, scope
    )
    record.stdout = stdout
    if enabled:
        logger.handle(record)
    elif _stdout_handler in logger.handlers and logger.filter(record):
        # print_level asks for more than the logger, so do not send it to other handlers
        _stdout_handler.handle(record)


def _message(verbosity: int, text: str) -> None:
    # called from C++ for each message, text starts with the name of the C++ class
    shown = verbosity <= _state.print_level
    _log(
        _LEVELS[verbosity],
        text,
        text.partition(" ")[0],
        f"{_LABELS[verbosity]} {text}\n" if shown else None,
    )
