import os
import pytest
import subprocess
import sys
from iminuit import Minuit
from numpy.testing import assert_allclose
import contextlib

mpl = pytest.importorskip("matplotlib")
plt = pytest.importorskip("matplotlib.pyplot")
ipywidgets = pytest.importorskip("ipywidgets")

mpl.use("Agg")


def test_import_without_warnings():
    # a fresh interpreter, because the module is cached after the first import
    env = dict(os.environ, MPLBACKEND="Agg")
    code = "import iminuit.ipywidget"
    subprocess.run([sys.executable, "-W", "error", "-c", code], check=True, env=env)


def test_interactive_ipywidgets(mock_ipython):
    pytest.importorskip("scipy")

    def cost(a, b):
        return a**2 + b**2

    class Plot:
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

    plot = Plot()

    m = Minuit(cost, 1, 1)

    with pytest.raises(AttributeError, match="no visualize method"):
        m.interactive(raise_on_exception=True)

    with plot.assert_call():
        out1 = m.interactive(plot)
    assert isinstance(out1, ipywidgets.HBox)

    # manipulate state to also check this code
    ui = out1.children[1]
    header, parameters = ui.children
    fit_button, update_button, reset_button, algo_select = header.children
    with plot.assert_call():
        fit_button.click()
    assert_allclose(m.values, (0, 0), atol=1e-5)
    with plot.assert_call():
        reset_button.click()
    assert_allclose(m.values, (1, 1), atol=1e-5)

    algo_select.value = "Scipy"
    with plot.assert_call():
        fit_button.click()

    algo_select.value = "Simplex"
    with plot.assert_call():
        fit_button.click()

    update_button.value = False
    # the first slider move after a fit or reset must already take effect
    with plot.assert_call():
        parameters.children[0].slider.value = 0.5
    assert_allclose(m.values, (0.5, 0), atol=1e-5)
    with plot.assert_call():
        reset_button.click()
    assert_allclose(m.values, (1, 1), atol=1e-5)
    with plot.assert_call():
        parameters.children[0].slider.value = 0.5
    assert_allclose(m.values, (0.5, 1), atol=1e-5)
    parameters.children[0].fix.value = True
    with plot.assert_call():
        parameters.children[0].fit.value = True

    class Cost:
        def visualize(self, args):
            return plot(args)

        def __call__(self, a, b):
            return (a - 100) ** 2 + (b + 100) ** 2

    c = Cost()
    m = Minuit(c, 0, 0)
    with plot.assert_call():
        out = m.interactive(raise_on_exception=True)

    # this should modify slider range
    ui = out.children[1]
    header, parameters = ui.children
    fit_button, update_button, reset_button, algo_select = header.children
    assert parameters.children[0].slider.max == 1
    assert parameters.children[1].slider.min == -1
    assert m.limits[0] == (-float("inf"), float("inf"))
    parameters.children[0].children[1].value = -200
    parameters.children[0].children[3].value = 200
    assert m.limits[0] == (-200, 200)
    with plot.assert_call():
        fit_button.click()
    assert_allclose(m.values, (100, -100), atol=1e-3)
    # this should trigger an exception
    plot.raises = True
    with plot.assert_call():
        fit_button.click()


@pytest.mark.parametrize(
    "value,limits,expected",
    [
        (0.17, (0.16, 1.04), (0.16, 1.04)),  # was (0.2, 1.0)
        (1.2, (0, 1.4), (0, 1.4)),  # was (0, 1.0)
        (100, (96, 104), (96, 104)),  # was (100, 100)
        (3, (None, 4.5), (0, 4.5)),  # was (0, 4.0)
        (123, (None, None), (0, 300)),  # was (0, 200), the slider ends at 246
        (-0.7, (None, None), (-2, 0)),  # was (-1, 0), the slider starts at -1.4
        (1e308, (None, None), (0, sys.float_info.max)),
    ],
)
def test_interactive_ipywidgets_range_boxes(mock_ipython, value, limits, expected):
    # see item 45 in #1192
    m = Minuit(lambda x: x, value)
    m.limits[0] = limits
    out = m.interactive(lambda args: None)
    _, _, parameters = _ipywidgets_controls(out)
    _, tmin, slider, tmax = parameters[0].children[:4]
    assert (tmin.value, tmax.value) == expected
    # the boxes must not exclude a value that the slider can take
    assert tmin.value <= slider.min <= value <= slider.max <= tmax.value


def test_interactive_ipywidgets_raises(mock_ipython):
    def raiser(args):
        raise ValueError

    m = Minuit(lambda x, y: 0, 0, 1)

    # by default do not raise
    m.interactive(raiser)

    with pytest.raises(ValueError):
        m.interactive(raiser, raise_on_exception=True)


def test_interactive_ipywidgets_with_array_func(mock_ipython):
    def cost(par):
        return par[0] ** 2 + (par[1] / 2) ** 2

    class TraceArgs:
        nargs = 0

        def __call__(self, par):
            self.nargs = len(par)

    trace_args = TraceArgs()
    m = Minuit(cost, (1, 2))

    m.interactive(trace_args)
    assert trace_args.nargs > 0


def test_interactive_ipywidgets_redraw_clears_figure(mock_ipython):
    # see item 47 in #1192
    def plot(args):
        plt.plot(args)

    other, ax = plt.subplots()
    ax.plot([1, 2])
    m = Minuit(lambda a, b: a**2 + b**2, 1, 1)
    out = m.interactive(plot)
    figure = plt.gcf()
    assert figure is not other
    _, _, parameters = _ipywidgets_controls(out)
    for value in (0.5, 0.6):
        plt.figure(other.number)
        parameters[0].slider.value = value
        assert plt.gcf() is figure
    assert other.axes == [ax]
    assert_allclose(ax.lines[0].get_ydata(), [1, 2])
    # the Agg backend keeps the figure, it must not collect the previous draws
    assert len(plt.gca().lines) == 1
    assert [t.get_text() for t in plt.gca().texts] == ["FCN = 1.360"]
    plt.close(other)
    plt.close(figure)


def _ipywidgets_controls(out):
    ui = out.children[1]
    header, parameters = ui.children
    fit_button, _update_button, reset_button, _algo_select = header.children
    return fit_button, reset_button, parameters.children


def test_interactive_ipywidgets_fixed_restored_on_error(mock_ipython):
    class Cost:
        raises = False

        def visualize(self, args):
            pass

        def __call__(self, a, b):
            if self.raises:
                raise ValueError("foo")
            return a**2 + b**2

    c = Cost()
    m = Minuit(c, 1, 1)
    out = m.interactive(raise_on_exception=True)
    _, _, parameters = _ipywidgets_controls(out)

    c.raises = True
    with pytest.raises(ValueError):
        parameters[1].fit.value = True
    assert list(m.fixed) == [False, False]


def test_interactive_ipywidgets_reset_fixed(mock_ipython):
    def cost(a, b):
        return a**2 + b**2

    def plot(args):
        pass

    m = Minuit(cost, 1, 1)
    out = m.interactive(plot)
    fit_button, reset_button, parameters = _ipywidgets_controls(out)

    # before any fit
    parameters[0].fix.value = True
    assert list(m.fixed) == [True, False]
    reset_button.click()
    assert list(m.fixed) == [False, False]
    assert parameters[0].fix.value is False

    # after a fit
    parameters[0].fix.value = True
    fit_button.click()
    assert_allclose(m.values, (1, 0), atol=1e-5)
    reset_button.click()
    assert list(m.fixed) == [False, False]
    assert parameters[0].fix.value is False
    assert_allclose(m.values, (1, 1), atol=1e-5)

    # fit toggle must not survive reset and must not trigger a fit
    parameters[1].fit.value = True
    assert_allclose(m.values[1], 0, atol=1e-5)
    reset_button.click()
    assert parameters[1].fit.value is False
    assert parameters[1].slider.disabled is False
    assert_allclose(m.values, (1, 1), atol=1e-5)
