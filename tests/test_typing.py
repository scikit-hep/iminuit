"""
Typical user code.

The pre-commit hooks also run the type checkers on this file, to make sure that the
type hints accept ordinary use of the library.
"""

from importlib.resources import files

import numpy as np

from iminuit import Minuit
from iminuit.cost import LeastSquares, NormalConstraint, UnbinnedNLL


def line(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return a + b * x


def line_grad(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.array([np.ones_like(x), x])


def paraboloid(x: float, y: float) -> float:
    return (x - 1) ** 2 + (y - 2) ** 2


def paraboloid_grad(x: float, y: float) -> np.ndarray:
    return np.array([2 * (x - 1), 2 * (y - 2)])


def test_py_typed() -> None:
    # without this marker, type checkers ignore all type hints in the package
    assert files("iminuit").joinpath("py.typed").is_file()


def test_cost_function() -> None:
    m = Minuit(paraboloid, x=0, y=0, grad=paraboloid_grad)
    m.migrad().hesse().minos("x", cl=0.9)
    valid: bool = m.valid
    assert valid
    assert m.fmin is not None
    fval: float = m.fmin.fval
    assert fval < 1e-3


def test_array_cost_function() -> None:
    def fcn(p: np.ndarray) -> float:
        return float(np.sum(p**2))

    assert Minuit(fcn, (1, 2), name=("a", "b")).migrad().valid


def test_model() -> None:
    x = np.linspace(0, 1, 10)
    c = LeastSquares(x, line(x, 1, 2), 0.1, line, grad=line_grad)
    c.mask = x > 0.5
    LeastSquares(x, x, 0.1, lambda x, a: a * x, loss=lambda z: z)
    UnbinnedNLL(x, lambda x, a: a * x)
    total = c + NormalConstraint("a", 1, 0.1)
    assert Minuit(total, a=0, b=0).migrad().valid


def test_parameter_views() -> None:
    m = Minuit(paraboloid, x=0, y=0)
    m.values = 0.5
    m.values = (0.1, 0.2)
    m.values["x"] = 0.3
    m.errors = 0.1
    m.limits = (0, None)
    m.limits = [(0, 1), (None, None)]
    m.limits["x"] = (0, 2)
    m.fixed = False
    m.fixed["y"] = True
    assert list(m.values) == [0.3, 0.2]
    assert list(m.fixed) == [False, True]


def test_bound() -> None:
    m = Minuit(paraboloid, x=0, y=0).migrad()
    m.profile("x", bound=(0, 1))
    m.mnprofile("x", bound=(0, 1), size=2)
    m.contour("x", "y", bound=((0, 1), (0, 1)), size=2)
