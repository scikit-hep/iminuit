# type:ignore
import copy
import logging
import sys
import warnings
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from math import erfc, log, sqrt
from threading import Lock

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from pytest import approx

from iminuit import Minuit
from iminuit.minuit import _cl_to_errordef
from iminuit.typing import Annotated
from iminuit.util import Param
from iminuit.warnings import ErrordefAlreadySetWarning, IMinuitWarning


def test_version():
    import iminuit

    assert iminuit.__version__


def func0(x, y):  # values = (2.0, 5.0), errors = (2.0, 1.0)
    return (x - 2.0) ** 2 / 4.0 + np.exp((y - 5.0) ** 2) + 10


def func0_grad(x, y):
    dfdx = (x - 2.0) / 2.0
    dfdy = 2.0 * (y - 5.0) * np.exp((y - 5.0) ** 2)
    return [dfdx, dfdy]


def func0_g2(x, y):
    df2_dxdx = 1 / 2.0
    df2_dydy = ((2 * y - 10.0) * (2.0 * y - 10.0) + 2.0) * np.exp((y - 5.0) ** 2)
    return [df2_dxdx, df2_dydy]


def func0_hessian(x, y):
    df2_dxdx, df2_dydy = func0_g2(x, y)
    return [[df2_dxdx, 0], [0, df2_dydy]]


class Func1:
    errordef = 4

    def __call__(self, x, y):
        return func0(x, y) * 4


class Func2:
    errordef = 4

    def __init__(self):
        self.func_code = Namespace(co_varnames=("x", "y"), co_argcount=2)

    def __call__(self, *arg):
        return func0(arg[0], arg[1]) * 4


def func4(x, y, z):
    return 0.2 * (x - 2.0) ** 2 + 0.1 * (y - 5.0) ** 2 + 0.25 * (z - 7.0) ** 2 + 10


def func4_grad(x, y, z):
    dfdx = 0.4 * (x - 2.0)
    dfdy = 0.2 * (y - 5.0)
    dfdz = 0.5 * (z - 7.0)
    return dfdx, dfdy, dfdz


def func5(x, long_variable_name_really_long_why_does_it_has_to_be_this_long, z):
    return (
        (x - 1) ** 2
        + long_variable_name_really_long_why_does_it_has_to_be_this_long**2
        + (z + 1) ** 2
    )


def func5_grad(x, long_variable_name_really_long_why_does_it_has_to_be_this_long, z):
    dfdx = 2 * (x - 1)
    dfdy = 2 * long_variable_name_really_long_why_does_it_has_to_be_this_long
    dfdz = 2 * (z + 1)
    return dfdx, dfdy, dfdz


def func6(x, m, s, a):
    return a / ((x - m) ** 2 + s**2)


class Correlated:
    def __init__(self):
        sx = 2
        sy = 1
        corr = 0.5
        cov = (sx**2, corr * sx * sy), (corr * sx * sy, sy**2)
        self.cinv = np.linalg.inv(cov)

    def __call__(self, x):
        return np.dot(x.T, np.dot(self.cinv, x))


def func_np(x):  # test numpy support
    return np.sum((x - 1) ** 2)


def func_np_grad(x):  # test numpy support
    return 2 * (x - 1)


def func_np_hessian(x):  # test numpy support
    return 2 * np.eye(len(x))


data_y = [
    0.552,
    0.735,
    0.846,
    0.875,
    1.059,
    1.675,
    1.622,
    2.928,
    3.372,
    2.377,
    4.307,
    2.784,
    3.328,
    2.143,
    1.402,
    1.44,
    1.313,
    1.682,
    0.886,
    0.0,
    0.266,
    0.3,
]
data_x = list(range(len(data_y)))


def func_test_helper(f, grad=None, g2=None, hessian=None, errordef=None):
    m = Minuit(f, x=0, y=0, grad=grad, g2=g2, hessian=hessian)
    if errordef:
        m.errordef = errordef
    m.migrad()
    val = m.values
    assert_allclose(val["x"], 2.0, rtol=2e-3)
    assert_allclose(val["y"], 5.0, rtol=2e-3)
    assert_allclose(m.fval, 11.0 * m.errordef, rtol=1e-3)
    assert m.valid
    assert m.accurate
    m.hesse()
    err = m.errors
    assert_allclose(err["x"], 2.0, rtol=1e-3)
    assert_allclose(err["y"], 1.0, rtol=1e-3)
    m.errors = (1, 2)
    assert_allclose(err["x"], 1.0, rtol=1e-3)
    assert_allclose(err["y"], 2.0, rtol=1e-3)
    return m


@pytest.mark.parametrize("sigma", (8.0, 9.0))
def test_mncontour_large_sigma(sigma):
    pytest.importorskip("scipy.stats")
    level = -2 * log(erfc(sigma / sqrt(2)))

    m = Minuit(lambda x, y: x**2 + y**2, 0, 0)
    m.migrad()
    pts = m.mncontour("x", "y", cl=sigma, size=16)

    assert pts.shape == (17, 2)
    assert_allclose(np.sum(pts**2, axis=1), level, rtol=2e-5)


def test_contour_level_subnormal_tail():
    pytest.importorskip("scipy.stats")
    # 2 * P(N(0, 1) > 40) is too small to represent in double precision.
    assert _cl_to_errordef(40, 2, 0.68) == approx(1607.8305896663878)


def test_mncontour_interpolated_1():
    m = Minuit(func0, 1, 1)
    m.migrad()

    # interpolated < size is ignored
    pts = m.mncontour("x", "y", size=20, interpolated=10)
    assert len(pts) == 21


def test_mncontour_interpolated_2():
    pytest.importorskip("scipy.interpolate")

    m = Minuit(func0, 1, 1)
    m.migrad()

    pts = m.mncontour("x", "y", size=20, interpolated=200)
    assert len(pts) == 200


@pytest.mark.parametrize("bound", (0.75, 1.5))
def test_mncontour_interpolated_limits(bound):
    pytest.importorskip("scipy.interpolate")

    # A unit circle around (0, 3), with the contour axes swapped.
    m = Minuit(lambda x, y: x**2 + (y - 3) ** 2, 0, 3)
    m.limits = [(-bound, bound), (3 - bound, 3 + bound)]
    m.migrad()
    cl = -np.expm1(-0.5)
    if bound < 1:
        with pytest.warns(IMinuitWarning, match="linear interpolation"):
            pts = m.mncontour("y", "x", cl=cl, size=16, interpolated=33)
        assert np.all(np.abs(pts - [3, 0]) <= bound)
        assert_allclose(pts[1::2], (pts[:-1:2] + pts[2::2]) / 2, atol=1e-14)
    else:
        pts = m.mncontour("y", "x", cl=cl, size=16, interpolated=33)
        # Replacing a feasible cubic by straight segments would miss by 0.019.
        assert_allclose(np.linalg.norm(pts - [3, 0], axis=1), 1, atol=1e-3)
    assert pts.shape == (33, 2)
    assert_equal(pts[0], pts[-1])


def test_mncontour_interpolated_limit_rounding():
    pytest.importorskip("scipy.interpolate")

    # The upper-limit point can be reconstructed as -1 + (-0.1 - -1),
    # which rounds outside the allowed interval.
    m = Minuit(lambda x, y: (x + 1) ** 2 + y**2, -1, 0)
    m.limits["x"] = (-1.9, -0.1)
    m.migrad()
    cl = -np.expm1(-0.5)

    with pytest.warns(IMinuitWarning, match="linear interpolation"):
        pts = m.mncontour("x", "y", cl=cl, size=10, interpolated=50)

    assert pts.shape == (50, 2)
    assert np.all((pts[:, 0] >= -1.9) & (pts[:, 0] <= -0.1))


def test_mncontour_infeasible_points(monkeypatch):
    pytest.importorskip("scipy.interpolate")
    m = Minuit(lambda x, y: x**2 + y**2, 0, 0)
    m.limits = (-1, 1)
    m.migrad()
    pts = [(-1, 0), (0, -1), (2, 0), (0, 1)]
    monkeypatch.setattr(Minuit, "_experimental_mncontour", lambda *args: pts)
    with pytest.raises(RuntimeError, match="outside parameter limits"):
        m.mncontour("x", "y", size=4, interpolated=21, experimental=True)


def test_func0():
    m1 = func_test_helper(func0)
    m2 = func_test_helper(func0, grad=func0_grad)
    m3 = func_test_helper(func0, grad=func0_grad, g2=func0_g2)
    m4 = func_test_helper(func0, grad=func0_grad, hessian=func0_hessian)
    m5 = func_test_helper(func0, grad=func0_grad, g2=func0_g2, hessian=func0_hessian)

    assert m1.ngrad == 0
    assert m1.ng2 == 0
    assert m1.nhessian == 0
    assert m2.ngrad > 0
    assert m2.ng2 == 0
    assert m2.nhessian == 0
    # check that providing gradient reduces number of function calls
    assert m2.nfcn < m1.nfcn
    assert m3.ngrad > 0
    assert m3.ng2 > 0
    assert f"Ng2 = {m3.ng2}" in str(m3.fmin)
    assert m3.nhessian == 0
    # check that providing gradient and g2 further reduces number of function calls
    assert m3.nfcn < m2.nfcn
    assert m4.ngrad > 0
    assert m4.ng2 == 0
    assert m4.nhessian > 0
    # check that providing gradient and hessian further reduces number of function calls
    assert m4.nfcn < m2.nfcn
    # This convex quadratic uses the Hessian without a separate G2 call.
    assert m5.ngrad == m4.ngrad
    assert m5.ng2 == 0
    assert m5.nhessian == m4.nhessian
    assert m5.nfcn == m4.nfcn


@pytest.mark.filterwarnings("error::iminuit.warnings.IMinuitWarning")
def test_g2_used_when_hessian_provided():
    def cost(x, y):
        return x**4 - x**2 + y**2

    def grad(x, y):
        return (4 * x**3 - 2 * x, 2 * y)

    g2_calls = []

    def g2(x, y):
        g2_calls.append((x, y))
        return (12 * x**2 - 2, 2.0)

    def hessian(x, y):
        return ((12 * x**2 - 2, 0.0), (0.0, 2.0))

    # Start with negative curvature to exercise the G2 line search.
    m = Minuit(cost, 0.1, 1.0, grad=grad, g2=g2, hessian=hessian)
    m.migrad()

    assert m.valid
    assert m.fval == pytest.approx(-0.25, abs=1e-4)
    assert m.ng2 > 0
    assert m.nhessian > 0
    assert g2_calls
    assert len(g2_calls) == m.ng2


def test_hessian_without_g2():
    # https://github.com/scikit-hep/iminuit/issues/1250
    def cost(x, y):
        return x**4 - x**2 + y**2

    def grad(x, y):
        return (4 * x**3 - 2 * x, 2 * y)

    def hessian(x, y):
        return ((12 * x**2 - 2, 0.0), (0.0, 2.0))

    # Start with negative curvature, where Minuit2 needs second derivatives.
    m = Minuit(cost, 0.1, 1.0, grad=grad, hessian=hessian)
    m.migrad()

    assert m.valid
    assert m.fval == pytest.approx(-0.25, abs=1e-4)
    assert m.nhessian > 0


def test_lambda():
    func_test_helper(lambda x, y: func0(x, y))


def test_Func1():
    func_test_helper(Func1())


def test_Func2():
    func_test_helper(Func2())


def test_no_signature():
    def no_signature(*args):
        x, y = args
        return (x - 1) ** 2 + (y - 2) ** 2

    m = Minuit(no_signature, 3, 4)
    assert m.values == (3, 4)
    assert m.parameters == ("x0", "x1")

    m = Minuit(no_signature, x=1, y=2, name=("x", "y"))
    assert m.values == (1, 2)
    m.migrad()
    val = m.values
    assert_allclose((val["x"], val["y"], m.fval), (1, 2, 0), atol=1e-8)
    assert m.valid

    with pytest.raises(RuntimeError):
        Minuit(no_signature, x=1)

    with pytest.raises(RuntimeError):
        Minuit(no_signature, x=1, y=2)


def test_use_array_call():
    inf = float("infinity")
    m = Minuit(
        func_np,
        (1, 1),
        name=("a", "b"),
    )
    m.fixed = False
    m.errors = 1
    m.limits = (0, inf)
    m.migrad()
    assert m.parameters == ("a", "b")
    assert_allclose(m.values, (1, 1))
    m.hesse()
    c = m.covariance
    assert_allclose((c[("a", "a")], c[("b", "b")]), (1, 1))
    with pytest.raises(RuntimeError):
        Minuit(lambda *args: 0, [1, 2], name=["a", "b", "c"])


def test_release_with_none():
    m = Minuit(func0, x=0, y=0)
    m.fixed = (True, False)
    assert m.fixed == (True, False)
    m.fixed = None
    assert m.fixed == (False, False)


def test_parameters():
    m = Minuit(lambda a, b: 0, a=1, b=1)
    assert m.parameters == ("a", "b")
    assert m.pos2var == ("a", "b")
    assert m.var2pos["a"] == 0
    assert m.var2pos["b"] == 1


def test_covariance():
    m = Minuit(func0, x=0, y=0)
    assert m.covariance is None
    m.migrad()
    c = m.covariance
    assert_allclose((c["x", "x"], c["y", "y"]), (4, 1), rtol=1e-4)
    assert_allclose((c[0, 0], c[1, 1]), (4, 1), rtol=1e-4)

    expected = [[4.0, 0.0], [0.0, 1.0]]
    assert_allclose(c, expected, atol=1e-4)
    assert isinstance(c, np.ndarray)
    assert c.shape == (2, 2)

    c = c.correlation()
    expected = [[1.0, 0.0], [0.0, 1.0]]
    assert_allclose(c, expected, atol=1e-4)
    assert c["x", "x"] == approx(1.0)


@pytest.mark.parametrize("fixed", (None, "x", "y", "z"))
def test_covariance_correlated_with_fixed(fixed):
    hess = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, -1.0], [0.5, -1.0, 2.0]])

    def fcn(x, y, z):
        v = np.array([x, y, z])
        return 0.5 * v @ hess @ v

    m = Minuit(fcn, x=0.1, y=0.2, z=0.3)
    free = [i for i, name in enumerate(m.parameters) if name != fixed]
    if fixed:
        m.fixed[fixed] = True
    m.migrad()
    m.hesse()

    expected = np.zeros((3, 3))
    ix = np.ix_(free, free)
    expected[ix] = 2 * np.linalg.inv(hess[ix])
    assert_allclose(m.covariance, expected, atol=1e-4)
    assert m.covariance["x", "z"] == m.covariance[0, 2]


def test_array_func_1():
    m = Minuit(func_np, (2, 1))
    m.errors = (1, 1)
    assert m.parameters == ("x0", "x1")
    assert m.values == (2, 1)
    assert m.errors == (1, 1)
    m.migrad()
    assert_allclose(m.values, (1, 1), rtol=1e-2)
    c = m.covariance
    assert_allclose(np.diag(c), (1, 1), rtol=1e-2)


def test_array_func_2():
    m = Minuit(func_np, (2, 1), grad=func_np_grad, name=("a", "b"))
    m.fixed = (False, True)
    m.errors = (0.5, 0.5)
    m.limits = ((0, 2), (-np.inf, np.inf))
    assert m.values == (2, 1)
    assert m.errors == (0.5, 0.5)
    assert m.fixed == (False, True)
    assert m.limits["a"] == (0, 2)
    m.migrad()
    assert m.fmin.ngrad > 0
    assert_allclose(m.values, (1, 1), rtol=1e-2)
    c = m.covariance
    assert_allclose(c, ((1, 0), (0, 0)), rtol=1e-2)
    m.minos()
    assert len(m.merrors) == 1
    assert m.merrors[0].lower == approx(-1, abs=1e-2)
    assert m.merrors[0].name == "a"


def test_array_func_3():
    m = Minuit(
        func_np, (2, 1), grad=func_np_grad, hessian=func_np_hessian, name=("a", "b")
    )
    m.fixed = (False, True)
    m.errors = (0.5, 0.5)
    m.limits = ((0, 2), (-np.inf, np.inf))
    assert m.values == (2, 1)
    assert m.errors == (0.5, 0.5)
    assert m.fixed == (False, True)
    assert m.limits["a"] == (0, 2)
    m.migrad()
    assert m.fmin.ngrad > 0
    assert m.fmin.nhessian > 0
    assert_allclose(m.values, (1, 1), rtol=1e-2)
    c = m.covariance
    assert_allclose(c, ((1, 0), (0, 0)), rtol=1e-2)
    m.minos()
    assert len(m.merrors) == 1
    assert m.merrors[0].lower == approx(-1, abs=1e-2)
    assert m.merrors[0].name == "a"


def test_wrong_use_of_array_init():
    m = Minuit(lambda a, b: a**2 + b**2, (1, 2))
    with pytest.raises(TypeError):
        m.migrad()


@pytest.mark.parametrize(
    "wrap",
    [lambda v: np.array(v), lambda v: np.array([v]), lambda v: np.float64(v)],
    ids=["0d", "1d", "float64"],
)
def test_cost_returns_size_one_array(wrap):
    # cost functions that return a numpy scalar or a size-1 array (0-d or
    # shape (1,)) must be accepted; numpy >= 2 no longer converts size-1
    # arrays via float(), which used to silently break such functions.
    m = Minuit(lambda x, y: wrap(x**2 + (y - 1) ** 2), x=1, y=0)
    m.migrad()
    assert m.valid
    assert_allclose(m.values, (0, 1), atol=1e-3)


def test_cost_returns_wrong_size_array():
    m = Minuit(lambda x: np.array([x, x]), x=1)
    with pytest.raises(RuntimeError, match="must return a scalar"):
        m.migrad()


def test_reset():
    m = Minuit(func0, x=0, y=0)
    m.migrad()
    n = m.nfcn
    m.migrad()
    assert m.nfcn > n
    m.reset()
    m.migrad()
    assert m.nfcn == n

    m = Minuit(func0, grad=func0_grad, x=0, y=0)
    m.migrad()
    n = m.nfcn
    k = m.ngrad
    m.migrad()
    assert m.nfcn > n
    assert m.ngrad > k
    m.reset()
    m.migrad()
    assert m.nfcn == n
    assert m.ngrad == k


def test_typo():
    with pytest.raises(RuntimeError):
        Minuit(lambda x: 0, y=1)

    m = Minuit(lambda x: 0, x=0)
    with pytest.raises(KeyError):
        m.errors["y"] = 1
    with pytest.raises(KeyError):
        m.limits["y"] = (0, 1)


def test_initial_guesses():
    m = Minuit(lambda x: 0, x=0)
    assert m.values["x"] == 0
    assert m.errors["x"] == 0.1
    m = Minuit(lambda x: 0, x=1)
    assert m.values["x"] == 1
    assert m.errors["x"] == 1e-2


@pytest.mark.parametrize("grad", (None, func0_grad))
def test_fixed(grad):
    m = Minuit(func0, grad=grad, x=0, y=0)
    assert m.npar == 2
    assert m.nfit == 2
    m.migrad()
    m.minos()
    assert_allclose(m.values, (2, 5), rtol=2e-3)
    assert_allclose(m.errors, (2, 1), rtol=1e-4)
    assert_allclose(m.covariance, ((4, 0), (0, 1)), atol=1e-4)

    m = Minuit(func0, grad=grad, x=0, y=10)
    assert not m.fixed["y"]
    m.fixed["y"] = True
    assert m.fixed["y"]
    assert m.npar == 2
    assert m.nfit == 1
    m.migrad()
    assert_allclose(m.values, (2, 10), rtol=1e-2)
    assert_allclose(m.fval, func0(2, 10))
    assert m.fixed == [False, True]
    assert_allclose(m.covariance, [[4, 0], [0, 0]], atol=3e-4 if grad is None else 3e-2)

    assert not m.fixed["x"]
    assert m.fixed["y"]
    m.fixed["x"] = True
    m.fixed["y"] = False
    assert m.npar == 2
    assert m.nfit == 1
    m.migrad()
    m.hesse()
    assert_allclose(m.values, (2, 5), rtol=1e-2)
    assert_allclose(m.covariance, [[0, 0], [0, 1]], atol=1e-4)

    with pytest.raises(KeyError):
        m.fixed["a"]

    # fix by setting limits
    m = Minuit(func0, x=0, y=10.0)
    m.limits["y"] = (10, 10)
    assert m.fixed["y"]
    assert m.npar == 2
    assert m.nfit == 1

    # initial value out of range is forced in range
    m = Minuit(func0, x=0, y=20.0)
    m.limits["y"] = (10, 10)
    assert m.fixed["y"]
    assert m.values["y"] == 10
    assert m.npar == 2
    assert m.nfit == 1

    m.fixed = True
    assert m.fixed == [True, True]
    m.fixed[1:] = False
    assert m.fixed == [True, False]
    assert m.fixed[:1] == [True]


def test_fixto():
    m = Minuit(func0, x=0, y=0)
    assert np.all(~m.fixed)
    m.fixto(0, 1)
    assert m.fixed[0]
    assert m.values[0] == 1
    m.fixto([0, 1], 0)
    assert np.all(m.fixed)
    assert m.values == [0, 0]
    m.fixed = False
    assert np.all(~m.fixed)
    m.fixto(slice(0, 2), [1, 2])
    assert np.all(m.fixed)
    assert_equal(m.values, [1, 2])
    m.fixed = False
    assert np.all(~m.fixed)
    m.fixto(..., [2, 3])
    assert np.all(m.fixed)
    assert_equal(m.values, [2, 3])
    with pytest.raises(ValueError, match="length of argument"):
        m.fixto([1], [1, 2])


def test_fixto_iterator():
    m = Minuit(func0, x=0, y=0)
    m.fixto(["x", "y"], iter([1.0, 2.0]))
    assert np.all(m.fixed)
    assert_equal(m.values, [1, 2])


@pytest.mark.parametrize("grad", (None, func0_grad))
def test_minos(grad):
    m = Minuit(func0, grad=grad, x=0, y=0)
    m.migrad()
    m.minos()
    assert len(m.merrors) == 2
    assert m.merrors["x"].lower == approx(-m.errors["x"], abs=4e-3)
    assert m.merrors["x"].upper == approx(m.errors["x"], abs=4e-3)
    assert m.merrors[1].lower == m.merrors["y"].lower
    assert m.merrors[-1].upper == m.merrors["y"].upper


@pytest.mark.parametrize("cl", (0.68, 0.90, 1, 1.5, 2))
@pytest.mark.parametrize("k", (10, 1000))
@pytest.mark.parametrize("limit", (False, True))
def test_minos_cl(cl, k, limit):
    opt = pytest.importorskip("scipy.optimize")
    stats = pytest.importorskip("scipy.stats")

    def nll(lambd):
        return lambd - k * np.log(lambd)

    # find location of min + up by hand
    def crossing(x):
        return nll(k + x) - (nll(k) + up)

    if cl >= 1:
        bound = cl * k**0.5
        up = 0.5 * cl**2
    else:
        bound = (stats.chi2(1).ppf(cl) * k) ** 0.5
        up = 0.5 * stats.chi2(1).ppf(cl)
    bound *= 1.5
    upper = opt.root_scalar(crossing, bracket=(0, bound)).root
    lower = opt.root_scalar(crossing, bracket=(-bound, 0)).root

    m = Minuit(nll, lambd=k)
    m.limits["lambd"] = (0, None) if limit else None
    m.errordef = Minuit.LIKELIHOOD
    m.migrad()
    assert m.valid
    assert m.accurate
    m.minos(cl=cl)
    assert m.values["lambd"] == approx(k)
    assert m.errors["lambd"] == approx(k**0.5, abs=2e-3 if limit else None)
    assert m.merrors["lambd"].lower == approx(lower, rel=1e-3)
    assert m.merrors["lambd"].upper == approx(upper, rel=1e-3)
    assert m.merrors[0].lower == m.merrors["lambd"].lower
    assert m.merrors[-1].upper == m.merrors["lambd"].upper

    with pytest.raises(KeyError):
        m.merrors["xy"]
    with pytest.raises(KeyError):
        m.merrors["z"]
    with pytest.raises(IndexError):
        m.merrors[1]
    with pytest.raises(IndexError):
        m.merrors[-2]


def test_minos_some_fix():
    m = Minuit(func0, x=0, y=0)
    m.fixed["x"] = True
    m.migrad()
    m.minos()
    assert "x" not in m.merrors
    me = m.merrors["y"]
    assert me.name == "y"
    assert me.lower == approx(-0.83, abs=1e-2)
    assert me.upper == approx(0.83, abs=1e-2)


@pytest.mark.parametrize("grad", (None, func0_grad))
def test_minos_single(grad):
    m = Minuit(func0, grad=grad, x=0, y=0)

    m.strategy = 0
    m.migrad()
    ngrad_before_minos = m.ngrad
    m.minos("x")
    ngrad_minos = m.ngrad - ngrad_before_minos
    if grad is None:
        assert ngrad_minos == 0
    else:
        assert ngrad_minos > 0
    assert len(m.merrors) == 1
    me = m.merrors["x"]
    assert me.name == "x"
    assert me.lower == approx(-2, rel=2e-3)
    assert me.upper == approx(2, rel=2e-3)


@pytest.mark.parametrize("kwargs", ({"g2": func0_g2}, {"hessian": func0_hessian}))
def test_minos_updates_fmin_counters(kwargs):
    # see item 40 in #1192
    m = Minuit(func0, grad=func0_grad, x=0, y=0, **kwargs)
    m.migrad()
    n = m.ng2 + m.nhessian
    m.minos()
    assert m.ng2 + m.nhessian > n  # Minos calls the second derivatives
    assert m.fmin.nfcn == m.nfcn
    assert m.fmin.ngrad == m.ngrad
    assert m.fmin.ng2 == m.ng2
    assert m.fmin.nhessian == m.nhessian


def test_minos_single_fixed():
    m = Minuit(func0, x=0, y=0)
    m.fixed["x"] = True
    m.migrad()
    m.minos(1)
    assert len(m.merrors) == 1
    me = m.merrors["y"]
    assert me.name == "y"
    assert me.lower == approx(-0.83, abs=1e-2)


def test_minos_single_fixed_raising():
    m = Minuit(func0, x=0, y=0)
    m.fixed["x"] = True
    m.migrad()
    with pytest.warns(RuntimeWarning):
        m.minos("x")
    assert len(m.merrors) == 0
    assert m.fixed["x"]
    m.minos()
    assert len(m.merrors) == 1
    assert "y" in m.merrors


@pytest.mark.parametrize("migrad", (False, True))
def test_minos_all_fixed(migrad):
    # see item 40 in #1192
    m = Minuit(func0, x=0, y=0)
    if migrad:
        m.migrad()
    m.fixed = True
    with pytest.warns(
        IMinuitWarning, match="Minos called with all parameters fixed"
    ) as w:
        assert m.minos() is m
    assert len(w) == 1
    assert len(m.merrors) == 0


def test_minos_single_no_migrad():
    m = Minuit(func0, x=0, y=0)
    with pytest.raises(RuntimeError):
        m.minos("x")


def test_minos_single_nonsense_variable():
    m = Minuit(func0, x=0, y=0)
    m.migrad()
    with pytest.raises(ValueError):
        m.minos("nonsense")


def test_minos_with_bad_fmin():
    m = Minuit(lambda x: 0, x=0)
    m.migrad()
    with pytest.raises(RuntimeError):
        m.minos()


def test_minos_bad_index():
    m = Minuit(func0, 1, 1)
    m.migrad()
    with pytest.raises(ValueError):
        m.minos(2)


@pytest.mark.parametrize("grad", (None, func5_grad))
def test_fixing_long_variable_name(grad):
    m = Minuit(
        func5,
        grad=grad,
        long_variable_name_really_long_why_does_it_has_to_be_this_long=2,
        x=0,
        z=0,
    )
    m.fixed["long_variable_name_really_long_why_does_it_has_to_be_this_long"] = True
    m.migrad()
    assert_allclose(m.values, [1, 2, -1], atol=1e-3)


def test_initial_value():
    m = Minuit(func0, x=1.0, y=2.0)
    assert_allclose(m.values[0], 1.0)
    assert_allclose(m.values[1], 2.0)
    assert_allclose(m.values["x"], 1.0)
    assert_allclose(m.values["y"], 2.0)

    m = Minuit(func0, 1.0, 2.0)
    assert_allclose(m.values[0], 1.0)
    assert_allclose(m.values[1], 2.0)
    assert_allclose(m.values["x"], 1.0)
    assert_allclose(m.values["y"], 2.0)

    m = Minuit(func0, (1.0, 2.0))
    assert_allclose(m.values[0], 1.0)
    assert_allclose(m.values[1], 2.0)
    assert_allclose(m.values["x"], 1.0)
    assert_allclose(m.values["y"], 2.0)

    with pytest.raises(RuntimeError):
        Minuit(func0, 1, y=2)

    with pytest.raises(RuntimeError):
        Minuit(func0)


@pytest.mark.parametrize(
    "args,kwargs,name",
    (
        (("a", 1), {}, "x"),
        ((1, "a"), {}, "y"),
        ((), {"x": "a", "y": 1}, "x"),
        (([1, "a"],), {}, "y"),
        ((1, None), {}, "y"),
    ),
)
def test_initial_value_is_not_a_number(args, kwargs, name):
    # see item 40 in #1192
    with pytest.raises(TypeError, match=f"start value of parameter '{name}' is not"):
        Minuit(func0, *args, **kwargs)


@pytest.mark.parametrize("grad", (None, func0_grad))
@pytest.mark.parametrize("cl", (None, 0.5, 0.9, 1, 1.5, 2))
@pytest.mark.parametrize("experimental", (False, True))
def test_mncontour(grad, cl, experimental):
    stats = pytest.importorskip("scipy.stats")

    m = Minuit(func0, grad=grad, x=1.0, y=2.0)
    m.migrad()
    ctr = m.mncontour("x", "y", size=30, cl=cl, experimental=experimental)

    if cl is None:
        cl = 0.68
    elif cl >= 1:
        cl = stats.chi2(1).cdf(cl**2)
    factor = stats.chi2(2).ppf(cl)
    cl2 = stats.chi2(1).cdf(factor)
    assert len(ctr) == 31
    assert len(ctr[0]) == 2

    m.minos("x", "y", cl=cl2)

    xm = m.merrors["x"]
    ym = m.merrors["y"]
    cmin = np.min(ctr, axis=0)
    cmax = np.max(ctr, axis=0)

    x, y = m.values
    assert_allclose((x + xm.lower, y + ym.lower), cmin, atol=1e-2)
    assert_allclose((x + xm.upper, y + ym.upper), cmax, atol=1e-2)


def test_mncontour_experimental_real_dtype():
    # np.linalg.eig returns complex dtype even for symmetric input on
    # numpy >= 2.5; the covariance block here is symmetric, so eigh
    # (real dtype) must be used instead
    pytest.importorskip("scipy.optimize")

    m = Minuit(func0, x=1.0, y=2.0)
    m.migrad()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pts = m.mncontour("x", "y", size=10, experimental=True)
    pts = np.asarray(pts)
    assert pts.dtype.kind == "f"
    assert np.all(np.isfinite(pts))


@pytest.mark.parametrize("experimental", (False, True))
def test_mncontour_limits(experimental):
    pytest.importorskip("scipy.optimize")

    def cost(x, y):
        return x**2 + y**2

    m = Minuit(cost, x=0.5, y=0.5)
    m.limits = (0, 2)
    m.migrad()
    cont = m.mncontour(0, 1, size=30, experimental=experimental)

    assert np.all(cont[:, 0] >= 0)
    assert np.all(cont[:, 1] >= 0)


def test_mncontour_partial():
    # the confidence region contains the whole allowed region
    m = Minuit(lambda x, y: x**2 + y**2, 0, 0)
    m.limits = (-0.25, 0.25)
    m.migrad()
    with pytest.warns(IMinuitWarning, match="found 4 of 16 points .* x and y"):
        pts = m.mncontour("x", "y", size=16)
    assert pts.shape == (5, 2)
    assert_equal(pts[0], pts[-1])
    assert_allclose(np.max(np.abs(pts), axis=1), 0.25)


@pytest.mark.parametrize("interpolated", (0, 200))
def test_mncontour_without_points(interpolated):
    # the cost never reaches the level of the contour
    m = Minuit(lambda x, y: 1 - np.exp(-(x**2) - y**2), 0, 0)
    m.migrad()
    with pytest.warns(IMinuitWarning, match="found 0 of 16 points"):
        pts = m.mncontour("x", "y", size=16, interpolated=interpolated)
    assert pts.shape == (0, 2)


def test_mncontour_no_fmin():
    m = Minuit(func0, x=0, y=0)

    with pytest.raises(RuntimeError):
        # fails, because this is not a minimum
        m.mncontour("x", "y")

    # succeeds
    m.values = (2, 5)
    # use 0, 1 instead of "x", "y"
    c = m.mncontour(0, 1, size=10)

    # compute reference to compare with
    m2 = Minuit(func0, x=0, y=0)
    m2.migrad()
    c2 = m2.mncontour("x", "y", size=10)

    # The two contours can sample different points between their extrema.
    assert_allclose(c.min(axis=0), c2.min(axis=0), atol=1e-2)
    assert_allclose(c.max(axis=0), c2.max(axis=0), atol=1e-2)


def test_mncontour_experimental_after_simplex():
    pytest.importorskip("scipy.optimize")

    m = Minuit(func0, x=0, y=0)
    m.simplex()
    assert m.covariance is None
    c = m.mncontour("x", "y", size=10, experimental=True)
    assert m.covariance is not None

    # same minimum, contour from Minuit2's MnContours
    c2 = m.mncontour("x", "y", size=10)
    assert_allclose(c.min(axis=0), c2.min(axis=0), atol=1e-2)
    assert_allclose(c.max(axis=0), c2.max(axis=0), atol=1e-2)


@pytest.mark.parametrize("algorithm", ("simplex", "scan"))
def test_mncontour_after_minimizer_without_covariance(algorithm):
    m = Minuit(func0, x=1.5, y=5.2)
    m.throw_nan = True
    getattr(m, algorithm)()
    assert m.valid
    assert m.covariance is None
    c = m.mncontour("x", "y", size=10)
    assert m.covariance is not None

    # simplex and scan stop near the minimum, the contour is the same
    m2 = Minuit(func0, x=1.5, y=5.2)
    m2.migrad()
    c2 = m2.mncontour("x", "y", size=10)
    assert_allclose(c.min(axis=0), c2.min(axis=0), atol=0.1)
    assert_allclose(c.max(axis=0), c2.max(axis=0), atol=0.1)


def test_mncontour_with_fixed_var():
    m = Minuit(func0, x=0, y=0)
    m.fixed["x"] = True
    m.migrad()
    with pytest.raises(ValueError):
        m.mncontour("x", "y")


@pytest.mark.parametrize("experimental", (False, True))
def test_mncontour_array_func(experimental):
    stats = pytest.importorskip("scipy.stats")

    m = Minuit(Correlated(), (0, 0), name=("x", "y"))
    m.migrad()

    cl = stats.chi2(2).cdf(1)
    ctr = m.mncontour("x", "y", size=30, cl=cl, experimental=experimental)
    assert len(ctr) == 31
    assert len(ctr[0]) == 2

    m.minos("x", "y")
    x, y = m.values
    xm = m.merrors["x"]
    ym = m.merrors["y"]
    cmin = np.min(ctr, axis=0)
    cmax = np.max(ctr, axis=0)
    assert_allclose((x + xm.lower, y + ym.lower), cmin, atol=1e-2)
    assert_allclose((x + xm.upper, y + ym.upper), cmax, atol=1e-2)


@pytest.mark.parametrize("grad", (None, func0_grad))
def test_contour(grad):
    m = Minuit(func0, grad=grad, x=1.0, y=2.0)
    m.migrad()
    x, y, v = m.contour("x", "y")
    X, Y = np.meshgrid(x, y)
    assert_allclose(func0(X, Y), v.T)


def test_contour_separate_size():
    m = Minuit(func0, x=1.0, y=2.0)
    m.migrad()
    x, y, v = m.contour("x", "y", size=(10, 20))
    assert len(x) == 10
    assert len(y) == 20
    X, Y = np.meshgrid(x, y)
    assert_allclose(func0(X, Y), v.T)


def test_contour_grid():
    m = Minuit(func0, x=1.0, y=2.0)
    m.migrad()
    x, y, v = m.contour("x", "y", grid=(np.linspace(0, 2, 10), np.linspace(0, 4, 20)))
    assert len(x) == 10
    assert len(y) == 20
    X, Y = np.meshgrid(x, y)
    assert_allclose(func0(X, Y), v.T)


def test_contour_bad_grid():
    m = Minuit(func0, x=1.0, y=2.0)
    m.migrad()
    with pytest.raises(ValueError):
        m.contour("x", "y", grid=([1, 2, 3], [[1, 2, 3]]))

    with pytest.raises(ValueError):
        m.contour("x", "y", grid=([1, 2, 3],))

    with pytest.raises(ValueError):
        m.contour("x", "y", grid=([1, 2, 3], [1, 2], [3, 4]))

    with pytest.raises(ValueError):
        m.contour("x", "y", grid=(10, [1, 2, 3]))


@pytest.mark.parametrize("grad", (None, func0_grad))
def test_profile(grad):
    m = Minuit(func0, grad=grad, x=1.0, y=2.0)
    m.migrad()

    y, v = m.profile("y", subtract_min=False)
    assert_allclose(func0(m.values[0], y), v)

    v2 = m.profile("y", subtract_min=True)[1]
    assert np.min(v2) == 0
    assert_allclose(v - np.min(v), v2)


def test_profile_grid():
    m = Minuit(func0, x=1.0, y=2.0)
    m.migrad()
    y, v = m.profile("y", grid=np.linspace(0, 4, 15))
    assert len(y) == 15
    assert y[0] == 0
    assert y[-1] == 4
    assert_allclose(func0(m.values[0], y), v)


def test_profile_bad_grid():
    m = Minuit(func0, x=1.0, y=2.0)
    m.migrad()
    with pytest.raises(ValueError):
        m.profile("y", grid=[[1, 2, 3]])

    with pytest.raises(ValueError):
        m.profile("y", grid=10)


@pytest.mark.parametrize("grad", (None, func0_grad))
def test_mnprofile(grad):
    m = Minuit(func0, grad=grad, x=1.0, y=2.0)
    m.migrad()

    with pytest.raises(ValueError):
        m.mnprofile("foo")

    y, v, _ = m.mnprofile("y", size=10, subtract_min=False)
    m2 = Minuit(func0, grad=grad, x=1.0, y=2.0)
    m2.fixed[1] = True
    v2 = []
    for yi in y:
        m2.values = (m.values[0], yi)
        m2.migrad()
        v2.append(m2.fval)

    assert_allclose(v, v2)

    # use 1 instead of "y"
    y, v3, _ = m.mnprofile(1, size=10, subtract_min=True)
    assert np.min(v3) == 0
    assert_allclose(v - np.min(v), v3)


def test_mnprofile_grid():
    m = Minuit(func0, x=1.0, y=2.0)
    m.migrad()
    y, v, _ = m.mnprofile("y", grid=np.linspace(0, 4, 15))
    assert len(y) == 15
    assert y[0] == 0
    assert y[-1] == 4
    m2 = Minuit(func0, x=1.0, y=2.0)
    m2.fixed[1] = True
    v2 = []
    for yi in y:
        m2.values = (m.values[0], yi)
        m2.migrad()
        v2.append(m2.fval)
    assert_allclose(v, v2)


def test_mnprofile_bad_grid():
    m = Minuit(func0, x=1.0, y=2.0)
    m.migrad()
    with pytest.raises(ValueError):
        m.mnprofile("y", grid=10)
    with pytest.raises(ValueError):
        m.mnprofile("y", grid=[[10, 20]])


def test_normalize_key_negative_and_numpy_int():
    m = Minuit(func0, x=0, y=0)
    m.migrad()

    # negative index
    x, _y, _ = m.mnprofile(-1, size=3)
    x2, _y2, _ = m.mnprofile(1, size=3)
    assert_allclose(x, x2)

    # numpy integer index
    x3, _y3, _ = m.mnprofile(np.int64(0), size=3)
    x4, _y4, _ = m.mnprofile(0, size=3)
    assert_allclose(x3, x4)

    # out-of-range index gives a clear error mentioning the correct max
    with pytest.raises(ValueError, match="out of range"):
        m.mnprofile(2)
    with pytest.raises(ValueError, match="out of range"):
        m.mnprofile(-3)

    # a key that is neither a string nor index-able is reported as unknown
    with pytest.raises(ValueError, match="unknown parameter 1.5"):
        m.mnprofile(1.5)


def test_contour_subtract():
    m = Minuit(func0, x=1.0, y=2.0)
    m.migrad()
    v = m.contour("x", "y", subtract_min=False)[2]
    # use 0 and 1 instead "x", "y"
    v2 = m.contour(0, 1, subtract_min=True)[2]
    assert np.min(v2) == 0
    assert_allclose(v - np.min(v), v2)


def test_profile_array_func():
    m = Minuit(Correlated(), (0, 0), name=("x", "y"))
    m.migrad()
    a = m.profile("y")
    b = m.profile(1)
    assert_equal(a, b)


def test_mnprofile_array_func():
    m = Minuit(Correlated(), (0, 0), name=("x", "y"))
    m.migrad()
    a = m.mnprofile("y")
    b = m.mnprofile(1)
    assert_equal(a, b)


def test_mnprofile_bad_func():
    m = Minuit(lambda x, y: 0, 0, 0)
    with pytest.warns(IMinuitWarning):
        m.mnprofile("x")


def test_fmin_uninitialized():
    m = Minuit(func0, x=0, y=0)
    assert m.fmin is None
    assert m.fval is None


def test_reverse_limit():
    # issue 94
    def f(x, y, z):
        return (x - 2) ** 2 + (y - 3) ** 2 + (z - 4) ** 2

    with pytest.raises(ValueError):
        m = Minuit(f, x=0, y=0, z=0)
        m.limits["x"] = (3.0, 2.0)


@pytest.mark.parametrize("bad", [(3, 1), (1, 2, 3), 1])
def test_rejected_limit_keeps_old_limit(bad):
    m = Minuit(lambda x: x**2, x=1)
    m.limits["x"] = (-3, 3)
    with pytest.raises((ValueError, TypeError)):
        m.limits["x"] = bad
    assert m.limits["x"] == (-3, 3)


@pytest.fixture
def minuit():
    m = Minuit(func0, x=0, y=0)
    m.migrad()
    m.hesse()
    m.minos()
    return m


def test_limits_none_removes_all_limits():
    # see item 25 in #1192
    m = Minuit(lambda x, y: x**2 + y**2, x=1, y=2)
    m.limits = (0, 5)
    m.limits = None
    assert m.limits == [(-np.inf, np.inf), (-np.inf, np.inf)]

    m.limits = (0, 5)
    m.limits[:] = None
    assert m.limits == [(-np.inf, np.inf), (-np.inf, np.inf)]

    m.limits = (0, 5)
    m.limits["x", "y"] = None
    assert m.limits == [(-np.inf, np.inf), (-np.inf, np.inf)]


def test_fcn():
    m = Minuit(func0, x=0, y=0)
    v = m.fcn([2.0, 5.0])
    assert v == func0(2.0, 5.0)


def test_grad():
    m = Minuit(func0, grad=func0_grad, x=0, y=0)
    v = m.fcn([2.0, 5.0])
    g = m.grad([2.0, 5.0])
    assert v == func0(2.0, 5.0)
    assert_equal(g, func0_grad(2.0, 5.0))


def test_g2_and_hessian():
    m = Minuit(func0, grad=func0_grad, g2=func0_g2, x=0, y=0)
    assert m.g2 is func0_g2
    assert_equal(m.g2(2.0, 5.0), func0_g2(2.0, 5.0))

    m = Minuit(func0, grad=func0_grad, hessian=func0_hessian, x=0, y=0)
    assert m.hessian is func0_hessian
    assert_equal(m.hessian(2.0, 5.0), func0_hessian(2.0, 5.0))

    m = Minuit(func0, x=0, y=0)
    assert m.g2 is None
    assert m.hessian is None


def test_values(minuit):
    expected = [2.0, 5.0]
    assert len(minuit.values) == 2
    assert_allclose(minuit.values, expected, atol=4e-3)
    minuit.values = expected
    assert minuit.values == expected
    assert minuit.values[-1] == 5
    assert minuit.values[0] == 2
    assert minuit.values[1] == 5
    assert minuit.values["x"] == 2
    assert minuit.values["y"] == 5
    assert minuit.values[:1] == [2]
    minuit.values[1:] = [3]
    assert minuit.values[:] == [2, 3]
    assert minuit.values[-1] == 3
    minuit.values = 7
    assert minuit.values[:] == [7, 7]
    with pytest.raises(KeyError):
        minuit.values["z"]
    with pytest.raises(IndexError):
        minuit.values[3]
    with pytest.raises(IndexError):
        minuit.values[-10] = 1
    with pytest.raises(ValueError):
        minuit.values[:] = [2]


def test_fmin():
    m = Minuit(lambda x, s: (x * s) ** 2, x=1, s=1)
    m.fixed["s"] = True
    m.migrad()
    fm1 = m.fmin
    assert fm1.is_valid

    m.values["s"] = np.nan

    m.migrad()
    fm2 = m.fmin

    assert fm2 != fm1
    assert not fm2.is_valid


def test_chi2_fit():
    def chi2(x, y):
        return (x - 1) ** 2 + ((y - 2) / 3) ** 2

    m = Minuit(chi2, x=0, y=0)
    m.migrad()
    assert_allclose(m.values, (1, 2))
    assert_allclose(m.errors, (1, 3))


def test_likelihood():
    # normal distributed
    # fmt: off
    z = np.array([-0.44712856, 1.2245077 , 0.40349164, 0.59357852, -1.09491185,
                  0.16938243, 0.74055645, -0.9537006 , -0.26621851, 0.03261455,
                  -1.37311732, 0.31515939, 0.84616065, -0.85951594, 0.35054598,
                  -1.31228341, -0.03869551, -1.61577235, 1.12141771, 0.40890054,
                  -0.02461696, -0.77516162, 1.27375593, 1.96710175, -1.85798186,
                  1.23616403, 1.62765075, 0.3380117 , -1.19926803, 0.86334532,
                  -0.1809203 , -0.60392063, -1.23005814, 0.5505375 , 0.79280687,
                  -0.62353073, 0.52057634, -1.14434139, 0.80186103, 0.0465673 ,
                  -0.18656977, -0.10174587, 0.86888616, 0.75041164, 0.52946532,
                  0.13770121, 0.07782113, 0.61838026, 0.23249456, 0.68255141,
                  -0.31011677, -2.43483776, 1.0388246 , 2.18697965, 0.44136444,
                  -0.10015523, -0.13644474, -0.11905419, 0.01740941, -1.12201873,
                  -0.51709446, -0.99702683, 0.24879916, -0.29664115, 0.49521132,
                  -0.17470316, 0.98633519, 0.2135339 , 2.19069973, -1.89636092,
                  -0.64691669, 0.90148689, 2.52832571, -0.24863478, 0.04366899,
                  -0.22631424, 1.33145711, -0.28730786, 0.68006984, -0.3198016 ,
                  -1.27255876, 0.31354772, 0.50318481, 1.29322588, -0.11044703,
                  -0.61736206, 0.5627611 , 0.24073709, 0.28066508, -0.0731127 ,
                  1.16033857, 0.36949272, 1.90465871, 1.1110567 , 0.6590498 ,
                 -1.62743834, 0.60231928, 0.4202822 , 0.81095167, 1.04444209])
    # fmt: on

    data = 2 * z + 1

    def nll(mu, sigma):
        z = (data - mu) / sigma
        logp = -0.5 * z**2 - np.log(sigma)
        return -np.sum(logp)

    m = Minuit(nll, mu=0, sigma=1)
    m.errordef = Minuit.LIKELIHOOD
    m.limits["sigma"] = (0, None)
    m.migrad()

    mu = np.mean(data)
    sigma = np.std(data)
    assert_allclose(m.values, (mu, sigma), rtol=5e-3)
    s_mu = sigma / len(data) ** 0.5
    assert_allclose(m.errors, (s_mu, 0.12047), rtol=1e-1)


def test_oneside():
    # Solution: x=2., y=5.
    m = Minuit(func0, x=0, y=0)
    m.limits["x"] = (None, 9)
    m.migrad()
    assert_allclose(m.values, (2, 5), atol=2e-2)
    m.values["x"] = 0
    m.limits["x"] = (None, 1)
    m.migrad()
    assert_allclose(m.values, (1, 5), atol=1e-3)
    m.values = (5, 0)
    m.limits["x"] = (3, None)
    m.migrad()
    assert_allclose(m.values, (3, 5), atol=1e-1)


def test_oneside_outside():
    m = Minuit(func0, x=5, y=0)
    m.limits["x"] = (None, 1)
    assert m.values["x"] == 1
    m.limits["x"] = (2, None)
    assert m.values["x"] == 2


def test_migrad_ncall():
    class Func:
        nfcn = 0

        def __call__(self, x):
            self.nfcn += 1
            return np.exp(x**2)

    # check that counting is accurate
    fcn = Func()
    m = Minuit(fcn, x=3)
    m.migrad()
    assert m.nfcn == fcn.nfcn
    fcn.nfcn = 0
    m.reset()
    m.migrad()
    assert m.nfcn == fcn.nfcn

    ncalls_without_limit = m.nfcn
    # check that ncall argument limits function calls in migrad
    # note1: Minuit only checks the ncall counter in units of one iteration
    # step, therefore the call counter is in general not equal to ncall.
    # note2: If you pass ncall=0, Minuit uses a heuristic value that depends
    # on the number of parameters.
    m.reset()
    m.migrad(ncall=1)
    assert m.nfcn < ncalls_without_limit


@pytest.mark.parametrize("arg", (1, np.array([1.0, 2.0])))
def test_ngrad(arg):
    class Func:
        ngrad = 0

        def __call__(self, x):
            return np.sum(x**2)

        def grad(self, x):
            self.ngrad += 1
            if np.ndim(x) == 1:
                return 2 * x
            return [2 * x]

    # check that counting is accurate
    fcn = Func()
    m = Minuit(fcn, arg)
    m.migrad()
    assert m.ngrad > 0
    assert m.ngrad == fcn.ngrad
    fcn.ngrad = 0
    m.reset()
    m.migrad()
    assert m.ngrad == fcn.ngrad

    # HESSE ignores analytical gradient
    before = m.ngrad
    m.hesse()
    assert m.ngrad == before

    m.reset()
    m.migrad()
    m2 = Minuit(lambda x: fcn(x), arg)
    m2.migrad()
    assert m.ngrad > 0
    assert m2.ngrad == 0
    # apparently this is not always the case:
    # assert m2.nfcn > m.nfcn


def test_errordef():
    m = Minuit(lambda x: x**2, 0)
    m.errordef = 4
    assert m.errordef == 4
    m.migrad()
    m.hesse()
    assert_allclose(m.errors["x"], 2)
    m.errordef = 1
    m.hesse()
    assert_allclose(m.errors["x"], 1)
    with pytest.raises(ValueError):
        m.errordef = 0


def test_errordef_updates_covariance():
    m = Minuit(lambda x: x**2, 0)
    m.migrad()
    assert_allclose(m.covariance[0, 0], 1)
    m.errordef = 0.5
    assert_allclose(m.errors["x"] ** 2, 0.5)
    assert_allclose(m.covariance[0, 0], 0.5)
    assert m.fmin.errordef == 0.5


def test_errordef_clears_merrors():
    m = Minuit(func0, x=0, y=0)
    m.migrad()
    m.minos()
    assert len(m.merrors) == 2
    m.errordef = 1  # unchanged
    assert len(m.merrors) == 2
    m.errordef = 4
    assert len(m.merrors) == 0
    assert m.params[0].merror is None
    m.minos()
    assert m.merrors["x"].upper == approx(4, abs=1e-2)


def test_print_level():
    m1 = Minuit(lambda x: x**2, x=1)
    m2 = Minuit(lambda x: x**2, x=1)
    assert m1.print_level == 0
    m1.print_level = 1
    assert m1.print_level == 1
    assert m2.print_level == 0

    with pytest.raises(TypeError):
        m1.print_level = "1"


PRINT_LEVEL_METHODS = {
    "migrad": lambda m: m.migrad(),
    "simplex": lambda m: m.simplex(),
    "scan": lambda m: m.scan(ncall=10),
    "hesse": lambda m: m.hesse(),
    "minos": lambda m: m.minos(),
    "mnprofile": lambda m: m.mnprofile("x", size=2),
    "mncontour": lambda m: m.mncontour("x", "y", size=4),
}


@pytest.mark.parametrize("method", PRINT_LEVEL_METHODS)
@pytest.mark.parametrize(
    "in_thread",
    (
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                sys.platform == "emscripten", reason="no threads in Pyodide"
            ),
        ),
    ),
)
def test_print_level_output(method, in_thread, capfd):
    from concurrent.futures import ThreadPoolExecutor

    from iminuit._core import MnPrint

    def run(level):
        m = Minuit(lambda x, y: (x - 1) ** 2 + (y - 2) ** 2, x=0, y=0)
        m.errors = 1
        if method in ("minos", "mnprofile", "mncontour"):
            m.migrad()
        capfd.readouterr()
        m.print_level = level
        call = PRINT_LEVEL_METHODS[method]
        if in_thread:
            with ThreadPoolExecutor(1) as executor:
                executor.submit(call, m).result()
        else:
            call(m)
        captured = capfd.readouterr()
        return captured.out + captured.err

    prev = MnPrint.global_level
    assert run(4) != ""
    assert MnPrint.global_level == prev
    assert run(0) == ""


def test_print_writes_whole_lines(monkeypatch):
    # with free-threaded Python, other threads can print between two writes
    writes = []
    m = Minuit(lambda x: x**2, x=1)
    m.print_level = 2
    with monkeypatch.context() as ctx:
        ctx.setattr(sys, "stdout", Namespace(write=writes.append))
        m.migrad()
    lines = [text for text in writes if text]
    assert len(lines) > 0
    for line in lines:
        assert line[:2] in ("E ", "W ", "I ")
        assert line[-1] == "\n"


class FailingStdout:
    """Raise when a certain text is written, like Ctrl-C or a closed pipe can do."""

    def __init__(self, text, error):
        self.text = text
        self.error = error
        self.failed = False

    def write(self, s):
        if self.text in s:
            self.failed = True
            raise self.error


@pytest.mark.parametrize(
    "text",
    (
        "Start iterating",
        # logged from destructors in Minuit2, where an exception terminated Python
        "Evaluated function and gradient",
        "Done after",
        "Stop iterating after",
    ),
)
def test_print_fails(text, monkeypatch):
    m = Minuit(lambda x, y: (x - 1) ** 2 + (y - 2) ** 2, x=0, y=0)
    m.print_level = 2
    with monkeypatch.context() as ctx:
        ctx.setattr(sys, "stdout", FailingStdout(text, BrokenPipeError))
        m.migrad()
        assert sys.stdout.failed
    assert m.valid

    # Ctrl-C is not lost
    m.reset()
    with monkeypatch.context() as ctx:
        ctx.setattr(sys, "stdout", FailingStdout(text, KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            m.migrad()
        assert sys.stdout.failed
    m.print_level = 0
    m.migrad()  # and not raised again
    assert m.valid


def test_print_fails_after_cost_function_raised(monkeypatch):
    def cost(x):
        if m.nfcn > 10:
            raise ValueError("from cost")
        return x**2

    m = Minuit(cost, x=1)
    m.print_level = 2
    with monkeypatch.context() as ctx:
        ctx.setattr(sys, "stdout", FailingStdout("Stop iterating", BrokenPipeError))
        with pytest.raises(ValueError, match="from cost"):
            m.migrad()
        assert sys.stdout.failed


@pytest.mark.parametrize("method", PRINT_LEVEL_METHODS)
def test_logging(method, caplog, capfd):
    m = Minuit(lambda x, y: (x - 1) ** 2 + (y - 2) ** 2, x=0, y=0)
    m.errors = 1
    if method in ("minos", "mnprofile", "mncontour"):
        m.migrad()
    with caplog.at_level(1, logger="iminuit"):
        PRINT_LEVEL_METHODS[method](m)
    assert {r.name for r in caplog.records} == {"iminuit"}
    levels = {r.levelno for r in caplog.records}
    assert logging.DEBUG in levels
    assert levels <= {5, logging.DEBUG, logging.INFO, logging.WARNING}
    for r in caplog.records:
        assert r.getMessage().startswith(r.funcName)
    # print_level is 0
    assert capfd.readouterr() == ("", "")

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="iminuit"):
        PRINT_LEVEL_METHODS[method](m)
    assert caplog.records == []


@pytest.mark.parametrize("level", ("DEBUG", "WARNING", "ERROR", "CRITICAL"))
@pytest.mark.parametrize("print_level", (-1, 0, 1, 2))
def test_logging_and_print_level(level, print_level, capfd, caplog):
    from iminuit._core import MnPrint

    def cost(x):
        for method in ("error", "warn", "info", "debug"):
            getattr(MnPrint("Foo", 4), method)("bar")
        return x**2

    m = Minuit(cost, x=1)
    m.print_level = print_level
    with caplog.at_level(level, logger="iminuit"):
        m.hesse()

    # print_level alone decides what is on stdout, and nothing is there twice
    lines = [x for x in capfd.readouterr().out.splitlines() if "Foo" in x]
    expected = [f"{label} Foo bar" for label in "EWI"[: print_level + 1]]
    assert lines[: print_level + 1] == expected
    assert set(lines) == set(expected)

    # the level of the logger alone decides what other handlers get
    levels = {r.levelno for r in caplog.records if r.funcName == "Foo"}
    all_levels = (logging.ERROR, logging.WARNING, logging.INFO, logging.DEBUG)
    assert levels == {x for x in all_levels if x >= getattr(logging, level)}


def test_logging_default_level(caplog):
    from iminuit._core import MnPrint

    levels = []

    def cost(x):
        levels.append(MnPrint.global_level)
        MnPrint("Foo", 4).warn("bar")
        return x**2

    m = Minuit(cost, x=1)
    with caplog.at_level(logging.DEBUG):  # of the root logger
        m.migrad()
    assert caplog.records == []
    # C++ does not create messages that nobody wants
    assert set(levels) == {0}


def test_print_level_without_stdout_handler(monkeypatch, capfd):
    monkeypatch.setattr(logging.getLogger("iminuit"), "handlers", [])
    m = Minuit(lambda x: x**2, x=1)
    m.print_level = 2
    m.migrad()
    assert capfd.readouterr() == ("", "")


def test_print_level_redirect():
    m = Minuit(lambda x: x**2, x=1)
    m.print_level = 2
    with redirect_stdout(StringIO()) as out:
        m.migrad()
    assert out.getvalue().startswith("I MnSeedGenerator")


def test_print_level_stdout_raises(monkeypatch):
    m = Minuit(lambda x: x**2, x=1)
    m.print_level = 2
    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    with monkeypatch.context() as ctx:
        ctx.setattr(sys, "stdout", FailingStdout("Start iterating", ValueError))
        m.migrad()
    assert m.valid
    assert [u.exc_type for u in unraisable] == [ValueError]


@pytest.mark.parametrize("text", ("Start iterating", "Stop iterating after"))
def test_logging_filter_raises(text, caplog, monkeypatch):
    def cost(x):
        return x**2

    def fail(record):
        if text in record.getMessage():
            raise error
        return True

    logger = logging.getLogger("iminuit")
    logger.addFilter(fail)
    try:
        with caplog.at_level(logging.INFO, logger="iminuit"):
            m = Minuit(cost, x=1)
            error = KeyboardInterrupt
            with pytest.raises(KeyboardInterrupt):
                m.migrad()

            m.reset()
            error = ValueError
            unraisable = []
            monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
            m.migrad()
            assert m.valid
            assert [u.exc_type for u in unraisable] == [ValueError]
    finally:
        logger.removeFilter(fail)


PRINT_LEVEL_GRID_METHODS = {
    "profile": lambda m: m.profile("x", bound=(-1, 1), size=3),
    "contour": lambda m: m.contour("x", "y", bound=((-1, 1), (0, 1)), size=3),
    "scan": lambda m: m.scan(ncall=9),
}


@pytest.mark.parametrize("method", PRINT_LEVEL_GRID_METHODS)
def test_print_level_nan_warning(method, capfd):
    # NaN is far from the best point, so in scan() only the grid part can hit it
    def fcn(x, y):
        return np.nan if x < -0.5 else (x - 1) ** 2 + y**2

    def run(level):
        m = Minuit(fcn, x=0, y=0)
        m.errors = 1
        m.print_level = level
        capfd.readouterr()
        PRINT_LEVEL_GRID_METHODS[method](m)
        captured = capfd.readouterr()
        return captured.out + captured.err

    assert "result is NaN" in run(1)
    assert run(0) == ""


@pytest.mark.parametrize("method", PRINT_LEVEL_GRID_METHODS)
def test_print_level_restored_if_grid_raises(method, monkeypatch):
    from iminuit._core import MnPrint

    monkeypatch.setattr(logging.getLogger("iminuit"), "disabled", True)

    levels = []

    def failing(x, y):
        levels.append(MnPrint.global_level)
        raise ZeroDivisionError

    prev = MnPrint.global_level
    m = Minuit(failing, x=0, y=0)
    m.errors = 1
    m.print_level = prev + 1
    with pytest.raises(ZeroDivisionError):
        PRINT_LEVEL_GRID_METHODS[method](m)
    assert levels == [prev + 1]
    assert MnPrint.global_level == prev


def test_print_level_nan_warning_scipy_jacobian(capfd):
    opt = pytest.importorskip("scipy.optimize")

    # without a Jacobian in the result, scipy() computes it with extra FCN calls
    def method(fun, x0, args, **kwargs):
        return opt.OptimizeResult(x=x0, fun=fun(x0), nfev=1, success=True)

    def run(level):
        m = Minuit(lambda x: np.nan if x > 0 else x**2, x=0)
        m.strategy = 0  # no Hesse, which also calls FCN
        m.print_level = level
        capfd.readouterr()
        m.scipy(method=method)
        captured = capfd.readouterr()
        return captured.out + captured.err

    assert "result is NaN" in run(1)
    assert run(0) == ""


def test_print_level_nested_and_exception(monkeypatch):
    from iminuit._core import MnPrint

    monkeypatch.setattr(logging.getLogger("iminuit"), "disabled", True)

    levels = []

    def inner(y):
        levels.append(("inner", MnPrint.global_level))
        return y**2

    def outer(x):
        m = Minuit(inner, y=1)
        m.print_level = 0
        m.migrad()
        levels.append(("outer", MnPrint.global_level))
        return x**2

    m = Minuit(outer, x=1)
    m.print_level = 1
    m.migrad()
    assert set(levels) == {("inner", 0), ("outer", 1)}

    def failing(x):
        raise ZeroDivisionError

    prev = MnPrint.global_level
    m = Minuit(failing, x=1)
    m.print_level = prev + 1
    with pytest.raises(ZeroDivisionError):
        m.migrad()
    assert MnPrint.global_level == prev


def test_print_level_pickle():
    import pickle

    m = Minuit(func0, x=1, y=2)
    m.print_level = 1
    assert pickle.loads(pickle.dumps(m)).print_level == 1

    # pickles from older versions have no print level
    _, state = m.__reduce_ex__(2)[2]
    del state["_print_level"]
    m2 = Minuit.__new__(Minuit)
    m2.__setstate__((None, state))
    assert m2.print_level == 0


def test_params():
    m = Minuit(func0, x=1, y=2)
    m.errors = (3, 4)
    m.fixed["x"] = True
    m.limits["y"] = (None, 10)

    # these are the initial param states
    expected = (
        Param(0, "x", 1.0, 3.0, None, False, True, None, None),
        Param(1, "y", 2.0, 4.0, None, False, False, None, 10),
    )
    assert m.params == expected

    m.migrad()
    m.minos()
    assert m.init_params == expected

    # The MINOS endpoints satisfy exp((y - 5)**2) - 1 == 1.
    y_merror = np.sqrt(np.log(2.0))
    expected = [
        Namespace(number=0, name="x", value=1.0, error=3.0, merror=None),
        Namespace(
            number=1, name="y", value=5.0, error=1.0, merror=(-y_merror, y_merror)
        ),
    ]

    params = m.params
    for i, exp in enumerate(expected):
        p = params[i]
        assert p.number == exp.number
        assert p.name == exp.name
        assert p.value == approx(exp.value, rel=1e-2)
        assert p.error == approx(exp.error, rel=1e-2)
        if exp.merror is None:
            assert p.merror is None
        else:
            assert p.merror == approx(exp.merror, rel=1e-2)


def test_non_analytical_function():
    class Func:
        i = 0

        def __call__(self, a):
            self.i += 1
            return self.i % 3

    m = Minuit(Func(), 0)
    m.migrad()
    assert not m.fmin.is_valid
    assert m.fmin.is_above_max_edm


def test_non_invertible():
    m = Minuit(lambda x, y: 0, 1, 2)
    m.strategy = 0
    m.migrad()
    assert m.fmin.is_valid
    with pytest.warns(IMinuitWarning, match="Hesse invalidated the previous minimum"):
        m.hesse()
    assert not m.fmin.is_valid
    assert m.covariance is None


def test_function_without_local_minimum():
    m = Minuit(lambda a: -a, 0)
    m.migrad()
    assert not m.fmin.is_valid
    assert m.fmin.is_above_max_edm


def test_function_with_maximum():
    def func(a):
        return -(a**2)

    m = Minuit(func, a=0)
    m.migrad()
    assert not m.fmin.is_valid


def test_perfect_correlation():
    def func(a, b):
        return (a - b) ** 2

    m = Minuit(func, a=1, b=2)
    m.migrad()
    assert m.fmin.is_valid
    assert not m.fmin.has_accurate_covar
    assert not m.fmin.has_posdef_covar
    assert m.fmin.has_made_posdef_covar


def test_modify_param_state():
    m = Minuit(func0, x=1, y=2)
    m.errors["y"] = 1
    m.fixed["y"] = True
    m.migrad()
    assert_allclose(m.values, [2, 2], atol=1e-4)
    assert_allclose(m.errors, [2, 1], atol=1e-4)
    m.fixed["y"] = False
    m.values["x"] = 1
    m.errors["x"] = 1
    assert_allclose(m.values, [1, 2], atol=1e-4)
    assert_allclose(m.errors, [1, 1], atol=1e-4)
    m.migrad()
    assert_allclose(m.values, [2, 5], atol=1e-3)
    assert_allclose(m.errors, [2, 1], atol=1e-3)
    m.values["y"] = 6
    m.hesse()
    assert_allclose(m.values, [2, 6], atol=1e-3)
    assert_allclose(m.errors, [2, 0.35], atol=1e-3)


def test_view_lifetime():
    m = Minuit(func0, x=1, y=2)
    val = m.values
    del m
    val["x"] = 3  # should not segfault
    assert val["x"] == 3


def test_hesse_without_migrad():
    m = Minuit(lambda x: x**2 + x**4, x=0)
    m.errordef = 0.5
    # second derivative: 12 x^2 + 2
    m.hesse()
    assert m.errors["x"] == approx(0.5**0.5, abs=1e-4)
    m.values["x"] = 1
    m.hesse()
    assert m.errors["x"] == approx((1.0 / 14.0) ** 0.5, abs=1e-4)
    assert m.fmin

    m = Minuit(lambda x: 0, 0)
    m.hesse()
    assert not m.accurate
    assert m.fmin.hesse_failed


def test_hesse_without_migrad_nonzero_fval():
    # f(x) at the start value is not zero, Hesse needs a proper step size
    m = Minuit(lambda x: (x - 1) ** 2, x=0)
    m.errordef = Minuit.LEAST_SQUARES
    m.hesse()
    assert not m.fmin.hesse_failed
    assert m.covariance is not None
    assert m.errors["x"] == approx(1.0, abs=1e-4)
    assert m.fmin.nfcn > 0


def test_hesse_after_modifying_values():
    m = Minuit(lambda x, y: (x - 1) ** 2 + (y - 2) ** 2, x=0, y=0)
    m.errordef = Minuit.LEAST_SQUARES
    m.migrad()
    m.values["x"] = 0
    m.hesse()
    assert not m.fmin.hesse_failed
    assert m.covariance is not None
    assert m.errors["x"] == approx(1.0, abs=1e-4)
    assert m.errors["y"] == approx(1.0, abs=1e-4)


def test_hesse_warns_when_invalidation_follows_a_valid_fit():
    m = Minuit(lambda x, y: x**2, x=0, y=0)
    m.strategy = 0
    m.migrad()
    assert m.valid

    with pytest.warns(IMinuitWarning, match="Hesse invalidated the previous minimum"):
        assert m.hesse() is m
    assert not m.valid
    assert m.fmin.hesse_failed

    # An already-invalid minimum should not trigger another warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", IMinuitWarning)
        m.hesse()


@pytest.mark.parametrize("modified", (False, True))
def test_hesse_does_not_warn_about_invalidation_when_reseeding(modified):
    m = Minuit(lambda x, y: x**2, x=0, y=0)
    m.strategy = 0
    if modified:
        m.migrad()
        assert m.valid
        m.values["y"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", IMinuitWarning)
        m.hesse()
    assert m.fmin.hesse_failed


def test_hesse_with_no_free_parameters_only_warns_about_fixed_parameters():
    m = Minuit(lambda x: x**2, x=0)
    m.migrad()
    m.fixed["x"] = True
    with pytest.warns(
        IMinuitWarning, match="Hesse called with all parameters fixed"
    ) as w:
        m.hesse()
    assert len(w) == 1


def test_scipy_implicit_hesse_does_not_warn_about_invalidation():
    pytest.importorskip("scipy.optimize")
    m = Minuit(lambda x, y: x**2, x=0, y=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", IMinuitWarning)
        m.scipy(method="BFGS")
    assert not m.valid
    assert m.fmin.hesse_failed


def test_fmin_time_accumulates():
    m = Minuit(lambda x: x**2, x=1)
    m.migrad()
    t1 = m.fmin.time
    assert t1 > 0
    m.hesse()
    assert m.fmin.time >= t1


def test_edm_goal():
    m = Minuit(func0, x=0, y=0)
    m.migrad()
    assert m.fmin.edm_goal == approx(0.0002)
    m.hesse()
    assert m.fmin.edm_goal == approx(0.0002)


def throwing(x):
    raise RuntimeError("user message")


def divide_by_zero(x):
    return 1 / 0


def returning_nan(x):
    return np.nan


def returning_garbage(x):
    return "foo"


@pytest.mark.parametrize(
    "func,expected",
    [
        (throwing, RuntimeError("user message")),
        (divide_by_zero, ZeroDivisionError("division by zero")),
        (returning_nan, RuntimeError("result is NaN")),
        (returning_garbage, RuntimeError("Unable to cast Python instance")),
    ],
)
def test_bad_functions(func, expected):
    m = Minuit(func, x=1)
    m.throw_nan = True
    with pytest.raises(type(expected)) as excinfo:
        m.migrad()
    assert str(expected) in str(excinfo.value)


def test_throw_nan():
    m = Minuit(returning_nan, x=1)
    assert not m.throw_nan
    m.migrad()
    m.throw_nan = True
    with pytest.raises(RuntimeError):
        m.migrad()
    assert m.throw_nan


def returning_nan_array(x):
    return np.array([1, np.nan])


def returning_garbage_array(x):
    return np.array([1, "foo"])


def returning_noniterable(x):
    return 0


@pytest.mark.parametrize(
    "func,expected",
    [
        (throwing, RuntimeError("user message")),
        (divide_by_zero, ZeroDivisionError("division by zero")),
        (returning_nan_array, RuntimeError("result is NaN")),
        (returning_garbage_array, RuntimeError("Unable to cast Python instance")),
        (returning_noniterable, RuntimeError()),
    ],
)
def test_bad_functions_np(func, expected):
    m = Minuit(lambda x: np.dot(x, x), (1, 1), grad=func)
    m.throw_nan = True
    with pytest.raises(type(expected)) as excinfo:
        m.migrad()
    assert str(expected) in str(excinfo.value)


@pytest.mark.parametrize("sign", (-1, 1))
def test_parameter_at_limit(sign):
    m = Minuit(lambda x: (x - sign * 1.2) ** 2, x=0)
    m.limits["x"] = (-1, 1)
    m.migrad()
    assert m.values["x"] == approx(sign * 1.0, abs=1e-3)
    assert m.fmin.has_parameters_at_limit

    m = Minuit(lambda x: (x - sign * 1.2) ** 2, x=0)
    m.migrad()
    assert m.values["x"] == approx(sign * 1.2, abs=1e-3)
    assert not m.fmin.has_parameters_at_limit


@pytest.mark.parametrize("iterate,valid", ((1, False), (5, True)))
def test_inaccurate_fcn(iterate, valid):
    def f(x):
        return abs(x) ** 10 + 1e6

    m = Minuit(f, x=2)
    m.migrad(iterate=iterate)
    assert m.valid == valid


def test_migrad_iterate():
    m = Minuit(lambda x: 0, x=2)
    with pytest.raises(ValueError):
        m.migrad(iterate=0)


def test_precision():
    def fcn(x):
        return np.exp(x * x + 1)

    m = Minuit(fcn, x=-1)
    assert m.precision is None

    m.precision = 0.1
    assert m.precision == 0.1
    m.migrad()
    fm1 = m.fmin
    m.reset()
    m.precision = 1e-9
    m.migrad()
    fm2 = m.fmin
    assert fm2.edm < fm1.edm

    with pytest.raises(ValueError):
        m.precision = -1.0

    fcn.precision = 0.1
    fm3 = Minuit(fcn, x=-1).migrad().fmin
    assert fm3.edm == fm1.edm


def test_minos_with_precision_float32():
    sample = np.random.default_rng(3).normal(1, 2, size=200)

    def fit(dtype, precision):
        data = sample.astype(dtype)

        def nll(mu, sigma):
            sigma = dtype(sigma)
            z = (data - dtype(mu)) / sigma
            return dtype(0.5) * np.sum(z * z) + dtype(len(data)) * np.log(sigma)

        m = Minuit(nll, mu=0.5, sigma=1.5)
        m.errordef = Minuit.LIKELIHOOD
        m.limits["sigma"] = (0.1, None)
        m.precision = precision
        m.migrad().minos()
        return m

    ref = fit(np.float64, None)
    m = fit(np.float32, 1e-7)
    for name in m.parameters:
        actual = m.merrors[name]
        expected = ref.merrors[name]
        assert actual.is_valid and expected.is_valid
        assert_allclose(
            (actual.lower, actual.upper), (expected.lower, expected.upper), rtol=0.05
        )


def test_hesse_with_precision():
    def cost(x, y):
        # single precision rounds the result to multiples of about 6e-5
        return float(np.float32(1000 + (10 * (x - 1)) ** 2 + (20 * (y - 2)) ** 2))

    m = Minuit(cost, x=1, y=2)
    m.errordef = 1
    m.precision = 1e-7
    m.hesse()
    assert_allclose(m.errors, (0.1, 0.05), rtol=1e-2)


@pytest.mark.parametrize("grad", (None, func0_grad))
def test_scan(grad):
    m = Minuit(func0, x=0, y=0, grad=grad)
    m.errors[0] = 10
    m.limits[1] = (-10, 10)
    m.scan(ncall=99)
    assert m.fmin.nfcn == approx(99, rel=0.2)
    if grad is None:
        assert m.valid
    assert_allclose(m.values, (2, 5), atol=0.6)


def test_scan_with_fixed_par():
    m = Minuit(func0, x=3, y=0)
    m.fixed["x"] = True
    m.limits[1] = (-10, 10)
    m.scan()
    assert m.valid
    assert_allclose(m.values, (3, 5), atol=0.1)
    assert m.errors[1] == approx(1, abs=8e-3)

    m = Minuit(func0, x=5, y=4)
    m.fixed["y"] = True
    m.limits[0] = (0, 10)
    m.scan()
    assert m.valid
    assert_allclose(m.values, (2, 4), atol=0.1)
    assert m.errors[0] == approx(2, abs=1e-1)


@pytest.mark.parametrize("grad", (None, func0_grad))
def test_simplex(grad):
    m = Minuit(func0, x=0, y=0, grad=grad)
    m.tol = 2e-4  # must decrease tolerance to get same accuracy as Migrad
    m.simplex()
    assert m.valid
    assert_allclose(m.values, (2, 5), atol=5e-3)

    m2 = Minuit(func0, x=0, y=0, grad=grad)
    m2.precision = 0.001
    m2.simplex()
    assert m2.fval != m.fval

    m3 = Minuit(func0, x=0, y=0, grad=grad)
    m3.simplex(ncall=10)
    assert 10 <= m3.fmin.nfcn < 15
    assert m3.fval > m.fval


def test_simplex_with_fixed_par_and_limits():
    m = Minuit(func0, x=3, y=0)
    m.tol = 2e-4  # must decrease tolerance to get same accuracy as Migrad
    m.fixed["x"] = True
    m.limits[1] = (-10, 10)
    m.simplex()
    assert m.valid
    assert_allclose(m.values, (3, 5), atol=2e-3)

    m = Minuit(func0, x=5, y=4)
    m.tol = 2e-4  # must decrease tolerance to get same accuracy as Migrad
    m.fixed["y"] = True
    m.limits[0] = (0, 10)
    m.simplex()
    assert m.valid
    assert_allclose(m.values, (2, 4), atol=3e-3)


def test_tolerance():
    m = Minuit(func0, x=0, y=0)
    assert m.tol == 0.1
    m.migrad()
    assert m.valid
    edm = m.fmin.edm
    m.tol = 0
    m.reset()
    m.migrad()
    assert m.fmin.edm < edm
    m.reset()
    m.tol = None
    assert m.tol == 0.1
    m.reset()
    m.migrad()
    assert m.fmin.edm == edm


def test_bad_tolerance():
    m = Minuit(func0, x=0, y=0)

    with pytest.raises(ValueError):
        m.tol = -1


def test_cfunc():
    nb = pytest.importorskip("numba")

    c_sig = nb.types.double(nb.types.uintc, nb.types.CPointer(nb.types.double))

    @nb.cfunc(c_sig)
    def fcn(n, x):
        x = nb.carray(x, (n,))
        r = 0.0
        for i in range(n):
            r += (x[i] - i) ** 2
        return r

    m = Minuit(fcn, (1, 2, 3))
    m.migrad()
    assert_allclose(m.values, (0, 1, 2), atol=1e-8)


def test_cfunc_throw_nan():
    nb = pytest.importorskip("numba")

    c_sig = nb.types.double(nb.types.uintc, nb.types.CPointer(nb.types.double))

    @nb.cfunc(c_sig)
    def fcn(n, x):
        return np.nan

    m = Minuit(fcn, (1, 2))
    assert m._fcn._cfcn is True
    m.migrad()
    assert m.nfcn > 0

    m.reset()
    m.throw_nan = True
    with pytest.raises(RuntimeError, match="result is NaN"):
        m.migrad()
    assert m.nfcn > 0


@pytest.mark.parametrize("cl", (0.5, None, 0.9))
@pytest.mark.parametrize("experimental", (False, True))
def test_confidence_level(cl, experimental):
    stats = pytest.importorskip("scipy.stats")
    mpath = pytest.importorskip("matplotlib.path")

    cov = ((1.0, 0.5), (0.5, 4.0))
    truth = (1.0, 2.0)
    d = stats.multivariate_normal(truth, cov)

    def nll(par):
        return -np.log(d.pdf(par))

    nll.errordef = 0.5

    cl_ref = 0.68 if cl is None else cl

    m = Minuit(nll, (0.0, 0.0))
    m.migrad()

    n = 10000
    r = d.rvs(n, random_state=1)

    # check that mncontour indeed contains fraction of random points equal to CL
    pts = m.mncontour("x0", "x1", cl=cl, experimental=experimental)
    p = mpath.Path(pts)
    cl2 = np.sum(p.contains_points(r)) / n
    assert cl2 == approx(cl_ref, abs=0.01)

    # check that minos interval  indeed contains fraction of random points equal to CL
    m.minos(cl=cl)
    for ipar, (v, me) in enumerate(zip(m.values, m.merrors.values(), strict=True)):
        a = v + me.lower
        b = v + me.upper
        cl2 = np.sum((a < r[:, ipar]) & (r[:, ipar] < b)) / n
        assert cl2 == approx(cl_ref, abs=0.01)


def test_repr():
    m = Minuit(func0, 0, 0)
    assert repr(m) == f"{m.params!r}"

    m.migrad()
    assert repr(m) == f"{m.fmin!r}\n{m.params!r}\n{m.covariance!r}"

    m.minos()
    assert repr(m) == f"{m.fmin!r}\n{m.params!r}\n{m.merrors!r}\n{m.covariance!r}"


@pytest.mark.parametrize("grad", (None, func0_grad))
def test_pickle(grad):
    import pickle

    m = Minuit(func0, x=1, y=1, grad=grad)
    m.fixed[1] = True
    m.limits[0] = 0, 10
    m.migrad()

    pkl = pickle.dumps(m)
    m2 = pickle.loads(pkl)

    assert id(m2) != id(m)
    # check correct linking of views
    assert id(m2.values._minuit) == id(m2)
    assert id(m2.errors._minuit) == id(m2)
    assert id(m2.limits._minuit) == id(m2)
    assert id(m2.fixed._minuit) == id(m2)

    assert m2.init_params == m.init_params
    assert m2.params == m.params
    assert m2.fmin == m.fmin
    assert_equal(m2.covariance, m.covariance)

    m.fixed = False
    m2.fixed = False
    m.migrad()
    m.minos()

    m2.migrad()
    m2.minos()

    assert m2.merrors == m.merrors

    assert m2.fmin.fval == m.fmin.fval
    assert m2.fmin.edm == m.fmin.edm
    assert m2.fmin.nfcn == m.fmin.nfcn
    assert m2.fmin.ngrad == m.fmin.ngrad


def func_simple(x, y):
    return (x - 1) ** 2 + (y - 2) ** 2


@pytest.mark.parametrize("with_g2", (False, True))
def test_pickle_function_minimum_with_analytical_gradient(with_g2):
    # see item 23 in #1192
    import pickle

    def fcn(x, y):
        return (x - 1) ** 2 + (y - 2) ** 2

    def grad(x, y):
        return 2 * (x - 1), 2 * (y - 2)

    def g2(x, y):
        return 2.0, 2.0

    m = Minuit(fcn, x=0, y=0, grad=grad, g2=g2 if with_g2 else None)
    m.migrad()
    fm = m.fmin._src
    assert pickle.loads(pickle.dumps(fm)) == fm


@pytest.mark.parametrize("fitted", (False, True))
def test_shallow_copy_owns_fit_state(fitted):
    class Cost:
        def __call__(self, x, y):
            return func_simple(x, y)

        def __deepcopy__(self, memo):
            raise AssertionError("the user-supplied objective is shared")

    cost = Cost()
    m = Minuit(cost, 0, 0)
    if fitted:
        m.migrad().minos()
    m2 = copy.copy(m)

    assert m2.fcn._fcn is cost
    assert m2.nfcn == m.nfcn
    if fitted:
        assert m2._last_state is m2.fmin._src.state
        assert m2.fmin is not m.fmin
        assert m2.covariance is not m.covariance
        assert m2.merrors is not m.merrors
        m2.errordef = 2
        assert m.errordef == 1

    m2.values["x"] = -2
    m2.errors["y"] = 0.5
    m2.fixed["y"] = True
    m2.limits["x"] = (-3, 3)
    assert m2.values["x"] == -2
    assert m2.errors["y"] == 0.5
    assert m2.fixed["y"]
    assert m2.limits["x"] == (-3, 3)
    assert m.values["x"] == approx(1 if fitted else 0)
    assert m.errors["y"] == approx(1 if fitted else 0.1)
    assert not m.fixed["y"]
    assert m.limits["x"] == (-np.inf, np.inf)

    n = m.nfcn
    m2.migrad()
    assert m.nfcn == n


def test_shallow_copy_keeps_subclass_attributes():
    class Subclass(Minuit):
        __slots__ = ("__dict__", "lock")

    m = Subclass(func_simple, 0, 0)
    m.lock = Lock()
    m.extra = []
    m2 = copy.copy(m)

    assert type(m2) is Subclass
    assert m2.lock is m.lock
    assert m2.extra is m.extra
    m2.values["x"] = 5
    assert m.values["x"] == 0


@pytest.mark.parametrize("copy_fn", ("pickle", "deepcopy", "copy"))
def test_pickle_reuses_minimum(copy_fn):
    import pickle

    m = Minuit(func_simple, x=0, y=0)
    m.migrad()

    if copy_fn == "pickle":
        m2 = pickle.loads(pickle.dumps(m))
    elif copy_fn == "deepcopy":
        m2 = copy.deepcopy(m)
    else:
        m2 = copy.copy(m)

    # the copy must see its own minimum state, not an equal-but-distinct copy
    assert m2._last_state is m2._fmin._src.state

    n1 = m.fmin.nfcn
    n2 = m2.fmin.nfcn

    m.hesse()
    m2.hesse()

    # hesse must not restart the minimization on the copy
    assert m2.fmin.algorithm == "Migrad"
    assert m2.fmin.nfcn - n2 == m.fmin.nfcn - n1

    # modifying the copy still does not change the stored minimum
    m2.values["x"] = 3
    assert m2._last_state is not m2._fmin._src.state
    assert m2._fmin._src.state[0].value == approx(1, abs=1e-3)


def test_minos_new_min():
    xref = [1.0]
    m = Minuit(lambda x: (x - xref[0]) ** 2, x=0)
    m.migrad()
    assert m.values[0] == approx(xref[0], abs=1e-3)
    m.minos()
    assert m.merrors["x"].lower == approx(-1, abs=1e-2)
    assert m.merrors["x"].upper == approx(1, abs=1e-2)
    xref[0] = 1.1
    m.minos()
    # values are not updated...
    assert m.values[0] == approx(1.0, abs=1e-3)  # should be 1.1
    # ...but interval is correct
    assert m.merrors["x"].lower == approx(-0.9, abs=1e-2)
    assert m.merrors["x"].upper == approx(1.1, abs=1e-2)


@pytest.mark.parametrize("algorithm", ("migrad", "simplex", "scan"))
def test_minos_cleared_by_new_minimization(algorithm):
    m = Minuit(func0, x=0, y=0)
    m.migrad()
    m.minos()
    assert len(m.merrors) == 2
    assert m.params[0].merror is not None
    m.values = (5, 5)
    getattr(m, algorithm)()
    assert len(m.merrors) == 0
    assert m.params[0].merror is None


@pytest.mark.parametrize("algorithm", ("simplex", "scan"))
def test_minos_after_minimizer_without_covariance(algorithm):
    m = Minuit(func0, x=1.5, y=5.2)
    m.throw_nan = True
    getattr(m, algorithm)()
    assert m.valid
    assert m.covariance is None
    m.minos()
    assert m.covariance is not None

    # simplex and scan stop near the minimum, the interval is the same
    half_width_y = np.log(2) ** 0.5
    expected = {"x": (0, 4), "y": (5 - half_width_y, 5 + half_width_y)}
    for name, (lower, upper) in expected.items():
        me = m.merrors[name]
        assert me.is_valid
        assert m.values[name] + me.lower == approx(lower, abs=0.1)
        assert m.values[name] + me.upper == approx(upper, abs=0.1)


def test_minos_without_migrad():
    m = Minuit(lambda x, y: (x - 1) ** 2 + (y / 2) ** 2, 1.001, 0.001)
    m.minos()
    me = m.merrors["x"]
    assert me.is_valid
    assert me.lower == approx(-1, abs=5e-3)
    assert me.upper == approx(1, abs=5e-3)
    me = m.merrors["y"]
    assert me.is_valid
    assert me.lower == approx(-2, abs=5e-3)
    assert me.upper == approx(2, abs=5e-3)


def test_missing_ndata():
    m = Minuit(lambda a: a, 1)
    assert_equal(m.ndof, np.nan)


def test_call_limit_reached_in_hesse():
    m = Minuit(lambda x: ((x - 1.2) ** 4).sum(), np.ones(10) * 10)
    m.migrad(ncall=200)
    assert m.fmin.has_reached_call_limit
    assert m.fmin.nfcn < 205


def test_hesse_uses_current_tol_and_errordef():
    # see item 19 in #1192
    m = Minuit(lambda x, y: (x - 1) ** 2 + (y - 2) ** 2, x=0, y=0)
    m.migrad()
    goal = m.fmin.edm_goal
    m.hesse()
    assert m.fmin.edm_goal == goal

    m.tol /= 100
    m.hesse()
    assert m.fmin.edm_goal == approx(goal / 100)

    m.errordef = 0.5
    m.hesse()
    assert m.fmin.edm_goal == approx(goal / 200)


def test_hesse_keeps_edm_goal_of_simplex():
    m = Minuit(lambda x, y: (x - 1) ** 2 + (y - 2) ** 2, x=0, y=0)
    m.simplex()
    goal = m.fmin.edm_goal
    m.hesse()
    assert m.fmin.edm_goal == goal


def test_bad_cl():
    m = Minuit(func0, 1, 1)
    m.migrad()

    for cl in (0, -1):
        with pytest.raises(ValueError):
            m.minos(cl=cl)

        with pytest.raises(ValueError):
            m.mncontour("x", "y", cl=cl)


@pytest.mark.parametrize("bad", (0, -0.5))
def test_rejected_error_is_replaced_like_initial_error(bad):
    # see item 26 in #1192
    m = Minuit(lambda x, y: x**2 + y**2, x=100, y=0)
    initial = tuple(m.errors)
    assert initial == (1.0, 0.1)
    m.errors = (5, 5)
    with pytest.warns(IMinuitWarning, match="Assigned errors must be positive"):
        m.errors["x"] = bad
    with pytest.warns(IMinuitWarning, match="Assigned errors must be positive"):
        m.errors["y"] = bad
    assert tuple(m.errors) == initial


def test_negative_errors():
    m = Minuit(func0, -1, -1)
    assert np.all(np.array(m.errors) > 0)
    with pytest.warns():
        m.errors[0] = -1
    assert m.errors[0] > 0
    with pytest.warns():
        m.errors = -2
    assert np.all(np.array(m.errors) > 0)
    m.errors = 10
    assert_allclose(m.errors, 10)
    m.errors = (1, 2)
    assert_allclose(m.errors, (1, 2))


def test_visualize():
    m = Minuit(func0, 1, 1)
    m.migrad()
    with pytest.raises(AttributeError):
        m.visualize()

    kwargs = {}

    func0.visualize = lambda args, **kw: kwargs.update(kw)
    m.visualize(foo="bar")

    assert kwargs == {"foo": "bar"}

    del func0.visualize


def test_annotated_cost_function():
    def cost(a, b: Annotated[float, 0.1:1]):
        return a**2 + b**2

    m = Minuit(cost, 0.5, 0.5)
    assert m.limits[0] == (-np.inf, np.inf)
    assert m.limits[1] == (0.1, 1.0)
    m.migrad()
    assert_allclose(m.values, (0, 0.1), atol=1e-2)

    m2 = Minuit(cost, 0.5, 0.5, name=("x", "y"))
    assert m2.limits["x"] == (-np.inf, np.inf)
    assert m2.limits["y"] == (0.1, 1.0)
    m2.migrad()
    assert_allclose(m2.values, (0, 0.1), atol=1e-2)


@pytest.mark.parametrize("name", (("x",), ("x", "y", "z")))
def test_annotated_cost_function_wrong_number_of_names(name):
    def cost(a, b: Annotated[float, 0.1:1]):
        return a**2 + b**2

    with pytest.raises(ValueError, match=f"2 parameter.*fit has {len(name)}"):
        Minuit(cost, *np.ones(len(name)), name=name)


def test_annotated_cost_function_with_array_argument():
    def cost(x: Annotated[np.ndarray, 0.1:1]):
        return np.sum(x**2)

    # the limits cannot be assigned if the array has more than one element
    with pytest.raises(ValueError, match="1 parameter.*fit has 2"):
        Minuit(cost, (0.5, 0.5))

    assert Minuit(cost, (0.5,)).limits[0] == (0.1, 1)


@pytest.mark.parametrize("option", ["grad", "g2", "hessian"])
def test_enforced_derivative(option):
    with pytest.raises(ValueError, match="enforced"):
        Minuit(func0, 0, 0, **{option: True})


@pytest.mark.parametrize(
    "option, kind", [("grad", "gradient"), ("g2", "g2"), ("hessian", "hessian")]
)
def test_bad_derivative(option, kind):
    with pytest.raises(
        ValueError, match=f"provided {kind} function is not a CostVector"
    ):
        Minuit(func0, 0, 0, **{option: "foo"})


def test_second_derivative_switches():
    def cost(x, y):
        return func0(x, y)

    cost.g2 = func0_g2
    cost.hessian = func0_hessian
    m = Minuit(cost, 0, 0, g2=True, hessian=False)
    assert m.g2 is func0_g2
    assert m.hessian is None

    m = Minuit(cost, 0, 0, g2=False, hessian=True)
    assert m.g2 is None
    assert m.hessian is func0_hessian


def test_errordef_already_set_warning():
    def cost(a, b):
        return a**2 + b**2

    cost.errordef = 1

    m = Minuit(cost, 0, 0)
    m.hesse()
    assert_allclose(m.errors, [1, 1])

    with pytest.warns(ErrordefAlreadySetWarning):
        m.errordef = 4

    # check that cost.errordef value is still overridden
    m.hesse()
    assert_allclose(m.errors, [2, 2])


def test_mnprofile_bad_cost():
    def fn(a, b):
        if b > 0:
            return a**2
        return (a - 0.1) ** 2

    m = Minuit(fn, 1, 2)
    # test iterative fitting with custom precision
    # m.precision = 1e-18
    m.migrad()
    with pytest.warns(IMinuitWarning, match="MIGRAD fails to converge"):
        m.mnprofile("a")


def test_migrad_iterative_with_precision():
    def fn(a, b):
        return 0

    m1 = Minuit(fn, 1, 2)
    m1.precision = 1e-7
    m1.migrad(iterate=5)

    m2 = Minuit(fn, 1, 2)
    m2.precision = 1e-7
    m2.migrad(iterate=1)

    assert m2.fmin.nfcn < m1.fmin.nfcn


def test_mncontour_experimental_per_param_limits():
    pytest.importorskip("scipy.optimize")

    def cost(x, y):
        return x**2 + y**2

    m = Minuit(cost, x=0.5, y=0.5)
    m.limits["x"] = (-0.3, 5)
    m.limits["y"] = (-5, 0.3)
    m.migrad()

    cont = m.mncontour(0, 1, size=30, experimental=True)
    # regression: y was clamped with the limits of x
    assert np.all(cont[:, 0] >= -0.3 - 1e-9)
    assert np.all(cont[:, 1] <= 0.3 + 1e-9)

    with pytest.warns(IMinuitWarning, match="of 30 points"):
        cont0 = m.mncontour(0, 1, size=30, experimental=False)
    assert np.all(cont0[:, 0] >= -0.3 - 1e-9)
    assert np.all(cont0[:, 1] <= 0.3 + 1e-9)


def test_fixto_does_not_mutate_fmin():
    # fixto after migrad must not mutate the (immutable) FunctionMinimum state
    m = Minuit(func0, x=0, y=0)
    m.migrad()
    values_before = [p.value for p in m.fmin._src.state]

    # before fixto, _last_state is a reference to the FunctionMinimum's state
    assert not m._fmin_does_not_exist_or_last_state_was_modified()

    m.fixto("x", 1.0)

    # the stored FunctionMinimum must be unchanged
    values_after = [p.value for p in m.fmin._src.state]
    assert values_after == values_before
    assert values_before[0] != 1.0

    # fixto modified _last_state, so the next hesse must rebuild from a seed
    assert m._fmin_does_not_exist_or_last_state_was_modified()


@pytest.mark.parametrize(
    "attr,value",
    (
        ("values", 1.0),
        ("errors", 3.0),
        ("fixed", True),
        ("limits", (-10, 10)),
    ),
)
def test_modification_does_not_mutate_fmin(attr, value):
    m = Minuit(func0, x=0, y=0)
    m.migrad()

    # _last_state is a reference to the FunctionMinimum state until it is modified
    assert m._last_state is m._fmin._src.state
    fmin = m.fmin
    state_before = [(p.value, p.error, p.is_fixed) for p in m._fmin._src.state]

    getattr(m, attr)["x"] = value

    assert m._last_state is not m._fmin._src.state
    assert m.fmin is fmin
    assert [(p.value, p.error, p.is_fixed) for p in m._fmin._src.state] == state_before


def test_scan_does_not_mutate_init_state():
    m = Minuit(func0, x=0, y=0)
    m.limits = (-10, 10)
    init_params = m.init_params
    m.scan(ncall=20)
    assert m.init_params == init_params
    assert m.values != [p.value for p in init_params]


def test_reset_resets_all_counters():
    m = Minuit(func0, grad=func0_grad, x=0, y=0)
    m.migrad()
    # all four FCN counters are reset, including _ng2 and _nhessian which
    # reset() previously left untouched
    m._fcn._ng2 = 7
    m._fcn._nhessian = 3
    assert m._fcn._nfcn > 0
    assert m._fcn._ngrad > 0
    m.reset()
    assert m._fcn._nfcn == 0
    assert m._fcn._ngrad == 0
    assert m._fcn._ng2 == 0
    assert m._fcn._nhessian == 0


def test_scan_all_fixed():
    m = Minuit(func0, x=1, y=2)
    m.fixed = True
    with pytest.raises(RuntimeError, match="all parameters are fixed"):
        m.scan()


def test_scan_many_free_params():
    # with many free parameters, the old code computed nstep == 1 (degenerate);
    # the scan should still vary every parameter and find the minimum
    def cost(*par):
        return sum((p - i) ** 2 for i, p in enumerate(par))

    n = 5
    m = Minuit(cost, *([0.0] * n), name=[f"p{i}" for i in range(n)])
    m.limits = (-5, 5)
    m.scan(ncall=20)
    assert_allclose(m.values, range(n), atol=1.0)
