import contextlib
import sys

import pytest
from unittest.mock import patch, MagicMock


@pytest.fixture
def mock_ipython():
    with patch("IPython.get_ipython") as mock_get_ipython:
        mock_shell = MagicMock()

        def has_trait(name):
            return True

        mock_shell.has_trait.side_effect = has_trait
        mock_get_ipython.return_value = mock_shell
        yield


@pytest.fixture
def debug():
    from iminuit._core import MnPrint

    prev = MnPrint.global_level
    MnPrint.global_level = 3
    MnPrint.show_prefix_stack(True)
    yield
    MnPrint.global_level = prev
    MnPrint.show_prefix_stack(False)


@contextlib.contextmanager
def _hide_modules(*modules, reload=()):
    if isinstance(reload, str):
        reload = (reload,)
    not_loaded = [name for name in reload if name not in sys.modules]
    with pytest.MonkeyPatch.context() as mp:
        # Python refuses to import a module that is None in sys.modules and raises
        # ModuleNotFoundError. MonkeyPatch undoes all changes when the block ends.
        for name in tuple(sys.modules):
            if any(name == m or name.startswith(m + ".") for m in modules):
                mp.setitem(sys.modules, name, None)
        for m in modules:
            mp.setitem(sys.modules, m, None)
        # Forget the modules to reload, also as attribute of their parent package,
        # which is where `from package import module` looks first.
        for name in reload:
            mp.delitem(sys.modules, name, raising=False)
            parent, _, child = name.rpartition(".")
            if parent in sys.modules:
                mp.delattr(sys.modules[parent], child, raising=False)
        try:
            yield
        finally:
            # a module that was first imported inside the block must not stay
            for name in not_loaded:
                sys.modules.pop(name, None)
                parent, _, child = name.rpartition(".")
                if parent in sys.modules:
                    with contextlib.suppress(AttributeError):
                        delattr(sys.modules[parent], child)


@pytest.fixture
def hide_modules():
    """
    Return a context manager that hides modules as if they were not installed.

    Use it as ``with hide_modules("numba", reload="iminuit.cost"):``. Importing a
    hidden module raises ModuleNotFoundError inside the block. Modules listed in
    ``reload`` are imported afresh there. Afterwards everything is as before.
    """
    return _hide_modules
