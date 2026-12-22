"""Deprecated module, use the function :func:`iminuit.minimize` instead."""

__lazy_modules__ = {"iminuit._minimize", "typing"}

import sys
import types
import warnings
from typing import Any

from iminuit._minimize import minimize

__all__ = ["minimize"]

warnings.warn(
    "the iminuit.minimize module is deprecated, "
    "use the function iminuit.minimize instead",
    FutureWarning,
    stacklevel=2,
)


class _CallableModule(types.ModuleType):
    # The import system binds this module to iminuit.minimize, replacing the function.
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return minimize(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableModule
