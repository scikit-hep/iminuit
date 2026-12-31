"""
Messages of Minuit2 and iminuit.

Every message goes to the logger "iminuit". It is also printed if the user asked for
that with :attr:`iminuit.Minuit.print_level`.
"""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "iminuit._core"}

import logging
import threading
from collections.abc import Generator
from contextlib import contextmanager, suppress

from iminuit._core import MnPrint

logger = logging.getLogger("iminuit")
# Good fits send many messages, also warnings, for example in minos(). So programs that
# configure logging for other reasons have to ask for them.
if logger.level == logging.NOTSET:
    logger.setLevel(logging.ERROR)

# index is the verbosity in Minuit2: error, warn, info, debug, trace
_LEVELS = (logging.ERROR, logging.WARNING, logging.INFO, logging.DEBUG, 5)
_LABELS = "EWIDT"


class _State(threading.local):
    print_level = 0


_state = _State()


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


def _message(verbosity: int, text: str) -> None:
    # called from C++ for each message, text starts with the name of the C++ class
    if _state.print_level > 0 and verbosity <= _state.print_level:
        # Go on if stdout is a closed pipe. One write per message, so that threads do not
        # write into the lines of each other.
        with suppress(OSError):
            print(f"{_LABELS[verbosity]} {text}\n", end="")
    level = _LEVELS[verbosity]
    if logger.isEnabledFor(level):
        scope = text.partition(" ")[0]
        logger.handle(
            logger.makeRecord(logger.name, level, "Minuit2", 0, text, (), None, scope)
        )
