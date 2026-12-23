import pytest

from iminuit import cost

pytest.importorskip("matplotlib.pyplot")


def test_visualize(hide_modules):
    import iminuit

    c = cost.LeastSquares([1, 2], [3, 4], 1, lambda x, a: a * x)

    s = iminuit.Minuit(c, 1).migrad()._repr_html_()
    assert "<svg" in s

    with hide_modules("matplotlib", reload="iminuit"):
        s = iminuit.Minuit(c, 1).migrad()._repr_html_()
        assert "<svg" not in s
