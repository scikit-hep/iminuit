import contextlib
import sys
from unittest.mock import MagicMock, patch

import pytest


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


class _Plot:
    def __init__(self):
        self.n = 0
        self.raises = False

    def __call__(self, args):
        self.n += 1
        if self.raises:
            raise ValueError("foo")

    @contextlib.contextmanager
    def assert_call(self, n=1):
        self.n = 0
        yield
        assert self.n == n


class _TraceArgs:
    nargs = 0

    def __call__(self, par):
        self.nargs = len(par)


class _RaisingCost:
    raises = False

    def visualize(self, args):
        pass

    def __call__(self, a, b):
        if self.raises:
            raise ValueError("foo")
        return a**2 + b**2


@pytest.fixture
def plot():
    """Return a plot function that counts its calls."""
    return _Plot()


@pytest.fixture
def trace_args():
    """Return a plot function that records the number of parameters."""
    return _TraceArgs()


@pytest.fixture
def raising_cost():
    """Return a cost function that raises when its ``raises`` attribute is set."""
    return _RaisingCost()


@pytest.fixture
def visualized_cost(plot):
    """Return a cost function whose visualize method calls the ``plot`` fixture."""

    class Cost:
        def visualize(self, args):
            return plot(args)

        def __call__(self, a, b):
            return (a - 100) ** 2 + (b + 100) ** 2

    return Cost()
