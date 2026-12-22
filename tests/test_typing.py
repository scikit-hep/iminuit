"""Typical user code. The mypy pre-commit hook checks this file, too."""

from importlib.resources import files

import numpy as np
import pytest

from iminuit import Minuit
from iminuit.cost import ExtendedUnbinnedNLL, LeastSquares, NormalConstraint


def line(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return a + b * x


def line_grad(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.array([np.ones_like(x), x])


def loss(r: np.ndarray) -> np.ndarray:
    return r


def density(x: np.ndarray, n: float) -> tuple[float, np.ndarray]:
    return n, np.full_like(x, n)


def density_grad(x: np.ndarray, n: float) -> tuple[np.ndarray, np.ndarray]:
    return np.ones(1), np.ones((1, len(x)))


def paraboloid(x: float, y: float) -> float:
    return (x - 1) ** 2 + (y - 2) ** 2


def paraboloid_grad(x: float, y: float) -> np.ndarray:
    return np.array([2 * (x - 1), 2 * (y - 2)])


def test_py_typed() -> None:
    # mypy ignores the type hints of an installed package without this marker
    assert files("iminuit").joinpath("py.typed").is_file()


def test_minuit() -> None:
    m = Minuit(paraboloid, x=0, y=0, grad=paraboloid_grad)
    m.values = 0.5
    m.errors = 0.1
    m.fixed = False
    assert m.migrad().valid
    m.profile("x", bound=(0, 1))
    m.mnprofile("x", bound=(0, 1), size=2)


def test_least_squares() -> None:
    x = np.linspace(0, 1, 10)
    c = LeastSquares(x, line(x, 1, 2), 0.1, line, loss=loss, grad=line_grad)
    assert Minuit(c, a=0, b=0).migrad().valid


def test_least_squares_properties() -> None:
    c = LeastSquares([1, 2], [1, 2], 0.1, line)
    # any array-like can be assigned, but the result is always an array
    c.x = [2, 3]
    c.y = (3, 4)
    c.yerror = 0.2
    assert c.x.shape == c.y.shape == c.yerror.shape == (2,)
    c.loss = "soft_l1"
    c.loss = loss
    assert c.npar == 2
    assert c.model(c.x, 1, 2).tolist() == [5, 7]


def test_normal_constraint_properties() -> None:
    c = NormalConstraint(("a", "b"), [1, 2], [1, 1])
    c.value = [2, 3]
    c.covariance = [[1, 0.5], [0.5, 1]]
    assert c.value.shape == (2,)
    assert c.covariance.shape == (2, 2)


def test_correlation() -> None:
    m = Minuit(paraboloid, x=0, y=0).migrad()
    assert m.covariance is not None
    corr = m.covariance.correlation()
    # indexing can return a number or an array
    value: float = corr["x", "x"]
    row: np.ndarray = corr["x"]
    assert value == row[0] == pytest.approx(1)
    assert len(corr.to_table()) == 2


def test_extended_unbinned_nll() -> None:
    x = np.linspace(0, 1, 10)
    c = ExtendedUnbinnedNLL(x, density, grad=density_grad)
    m = Minuit(c, n=1)
    m.limits["n"] = (0, None)
    assert m.migrad().valid


def test_visualize() -> None:
    pytest.importorskip("matplotlib")
    c = LeastSquares([1, 2], [1, 2], 0.1, lambda x, a: x * 10**a)
    c.visualize(np.array([0.5]))
    c.visualize(-1)
