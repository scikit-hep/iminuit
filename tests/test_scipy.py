from collections import Counter

import numpy as np
import pytest
from numpy.testing import assert_allclose

from iminuit import Minuit, cost
from iminuit.testing import rosenbrock, rosenbrock_grad

scopt = pytest.importorskip("scipy.optimize")


def fcn(a, b):
    return a**2 + ((b - 1) / 2.0) ** 2 + 3


def grad(a, b):
    return 2 * a, b - 1


def hess(a, b):
    return [[2, 0], [0, 0.5]]


def hessp(a, b, v):
    return np.dot(hess(a, b), v)


@pytest.mark.parametrize("array_call", (False, True))
@pytest.mark.parametrize("fixed", (False, True))
@pytest.mark.parametrize(
    "method",
    (
        "Nelder-Mead",
        "Powell",
        "CG",
        "BFGS",
        "Newton-CG",
        "L-BFGS-B",
        "TNC",
        "COBYLA",
        "SLSQP",
        "trust-constr",
        "dogleg",
        "trust-ncg",
        "trust-exact",
        "trust-krylov",
    ),
)
def test_scipy_method(array_call, fixed, method):
    fn = (lambda par: fcn(*par)) if array_call else fcn

    gr = None
    he = None
    hep = None
    if method in (
        "Newton-CG",
        "trust-constr",
        "dogleg",
        "trust-ncg",
        "trust-exact",
        "trust-krylov",
    ):
        gr = (lambda par: grad(*par)) if array_call else grad
    if method in ("Newton-CG", "dogleg", "trust-ncg", "trust-exact", "trust-krylov"):
        he = (lambda par: hess(*par)) if array_call else hess
    if method in ("Newton-CG", "trust-ncg", "trust-krylov", "trust-constr"):
        hep = (lambda par, v: hessp(*par, v)) if array_call else hessp

    if array_call:
        m = Minuit(fn, (1, 2), grad=gr)
    else:
        m = Minuit(fn, a=1, b=2, grad=gr)

    m.fixed[0] = fixed

    m.scipy(method=method, hess=he)
    assert m.valid
    if fixed:
        assert_allclose(m.values, [1, 1], atol=1e-3)
        assert_allclose(m.errors[1], 2, rtol=1e-2)
    else:
        assert_allclose(m.values, [0, 1], atol=1e-3)
        assert_allclose(m.errors, [1, 2], rtol=1e-2)

    if hep:
        m.scipy(method=method, hessp=hep)
        assert m.valid
        if fixed:
            assert_allclose(m.values, [1, 1], atol=1e-3)
            assert_allclose(m.errors[1], 2, rtol=1e-2)
        else:
            assert_allclose(m.values, [0, 1], atol=1e-3)
            assert_allclose(m.errors, [1, 2], rtol=1e-2)


@pytest.mark.parametrize("stra", (0, 1))
@pytest.mark.parametrize("grad", (None, grad))
def test_scipy_unbounded(stra, grad):
    m = Minuit(fcn, a=1, b=2, grad=grad)
    m.strategy = stra
    m.scipy()
    assert m.valid
    assert m.accurate == (stra == 1)
    assert_allclose(m.values, [0, 1], atol=1e-3)
    if stra == 1:
        assert_allclose(m.errors, [1, 2], atol=3e-2)
    if grad:
        assert m.fmin.ngrad > 0
    else:
        assert m.fmin.ngrad == 0


@pytest.mark.parametrize("stra", (0, 1))
@pytest.mark.parametrize("grad", (None, grad))
@pytest.mark.parametrize(
    "lower,upper",
    (
        (-0.1, None),
        (0, None),
        (0.1, None),
        (None, -0.1),
        (None, 0),
        (None, 0.1),
        (-0.1, 0.1),
    ),
)
def test_scipy_bounded(stra, grad, lower, upper):
    m = Minuit(fcn, a=1, b=2, grad=grad)
    m.limits["a"] = (lower, upper)
    m.strategy = stra
    m.scipy()
    if stra == 1:
        assert m.valid
        assert m.accurate
    lower = -np.inf if lower is None else lower
    upper = np.inf if upper is None else upper
    assert_allclose(m.values, [np.clip(0, lower, upper), 1], atol=1e-3)
    if stra == 1:
        assert_allclose(m.errors[1], 2, atol=3e-2)
    if grad:
        assert m.fmin.ngrad > 0
    else:
        assert m.fmin.ngrad == 0


def test_scipy_bounded_edm():
    m = Minuit(lambda x: 0.5 * x**2, x=0.08, grad=lambda x: [x])
    m.limits["x"] = (-10, 10)
    m.strategy = 0  # inspect the SciPy minimum before Hesse runs
    # Stop at the initial point, where the L-BFGS-B inverse Hessian is exact.
    m.scipy(method="L-BFGS-B", options={"gtol": 0.1})
    assert_allclose(m.fmin.edm, m.fval)
    assert not m.valid


@pytest.mark.parametrize("grad", (None, grad))
def test_scipy_fixed(grad):
    m = Minuit(fcn, a=1, b=2, grad=grad)
    m.fixed["a"] = True
    m.scipy()
    assert m.valid
    assert_allclose(m.values, [1, 1], atol=1e-3)
    assert_allclose(m.errors, [0.01, 2], atol=3e-2)
    if grad:
        assert m.fmin.ngrad > 0
    else:
        assert m.fmin.ngrad == 0


@pytest.mark.parametrize("method", (None, "L-BFGS-B", "SLSQP", "trust-constr"))
@pytest.mark.parametrize("limits", (False, True))
@pytest.mark.parametrize("second", ({}, {"hess": hess}, {"hessp": hessp}))
def test_scipy_all_fixed(method, limits, second, recwarn):
    m = Minuit(fcn, a=1, b=2)
    m.fixed = True
    if limits:
        m.limits = (0, 3)
    m.scipy(method=method, **second)
    assert len(recwarn) == 0
    assert m.valid
    assert m.fval == fcn(1, 2)
    assert_allclose(m.values, [1, 2])
    assert m.nfcn == 1
    assert m.nhessian == 0


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("strategy", [0, 1])
def test_scipy_count_probes(fixed, strategy):
    calls = []

    def f(y, x):
        calls.append((y, x))
        return y**2 + (x - 0.6) ** 2

    m = Minuit(f, 0, 0.8)
    m.fixed["y"] = fixed
    m.strategy = strategy
    m.scipy(method="Nelder-Mead")
    assert m.nfcn == len(calls)
    assert m.fmin.nfcn == len(calls)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("use_hessp", [False, True])
@pytest.mark.parametrize("method", ["TNC", "Newton-CG", "trust-ncg", "trust-constr"])
def test_scipy_count_derivatives(method, use_hessp, fixed):
    calls = Counter()

    def count(name, f):
        def counted(*args):
            calls[name] += 1
            return f(*args)

        return counted

    kwargs = {}
    if method != "TNC":
        if use_hessp:
            kwargs["hessp"] = count("hessian", hessp)
        else:
            kwargs["hess"] = count("hessian", hess)

    m = Minuit(count("fcn", fcn), 1, 2, grad=count("grad", grad), name=("a", "b"))
    m.fixed[0] = fixed
    m.scipy(method=method, **kwargs)
    assert calls["grad"] > 0
    assert (calls["hessian"] > 0) == (method != "TNC")
    assert (m.nfcn, m.ngrad, m.nhessian) == (
        calls["fcn"],
        calls["grad"],
        calls["hessian"],
    )
    assert (m.fmin.nfcn, m.fmin.ngrad, m.fmin.nhessian) == (
        m.nfcn,
        m.ngrad,
        m.nhessian,
    )


def test_scipy_count_calls_before_exception():
    n = 0

    def f(x):
        nonlocal n
        n += 1
        if n == 5:
            raise RuntimeError("stop")
        return x**2

    m = Minuit(f, 1)
    with pytest.raises(RuntimeError, match="stop"):
        m.scipy()
    assert m.nfcn == n


@pytest.mark.parametrize("fixed", [False, True])
def test_scipy_new_array_for_each_call(fixed):
    # SciPy can call the function from several threads
    pars = []

    def f(par):
        pars.append(par)
        return fcn(*par)

    m = Minuit(f, (1, 2))
    m.fixed[0] = fixed
    m.scipy()
    assert len({id(par) for par in pars}) == len(pars)


def test_scipy_cfunc():
    nb = pytest.importorskip("numba")

    @nb.cfunc(nb.types.double(nb.types.uint32, nb.types.CPointer(nb.types.double)))
    def f(n, par):
        x = nb.carray(par, (n,))
        return np.sum((x - 1) ** 2)

    m = Minuit(f, (2, 3))
    m.scipy()
    assert m.valid
    assert m.nfcn > 0
    assert_allclose(m.values, 1, atol=1e-5)


def test_scipy_throw_nan():
    calls = []

    def f(x):
        calls.append(x)
        return x**2 if len(calls) < 5 else np.nan

    m = Minuit(f, 1)
    m.throw_nan = True
    with pytest.raises(RuntimeError, match="result is NaN"):
        m.scipy()
    assert m.nfcn == len(calls) == 5


@pytest.mark.parametrize("step", [0.1, 1e-20])
def test_scipy_probe_respects_limit(step):
    calls = []

    def f(p):
        x = p[0]
        calls.append(x)
        assert 0 <= x <= 1
        return (x - 2) ** 2

    m = Minuit(f, [0.8])
    m.limits[0] = (0, 1)
    m.errors[0] = step
    m.strategy = 0
    m.scipy(method="Nelder-Mead")
    assert_allclose(m.values[0], 1, atol=1e-5)
    assert calls[-1] < max(calls)
    assert m.nfcn == len(calls)


def test_scipy_clears_merrors():
    m = Minuit(fcn, a=1, b=2)
    m.migrad()
    m.minos()
    assert len(m.merrors) == 2
    m.values = (5, 5)
    m.scipy()
    assert len(m.merrors) == 0
    assert m.params[0].merror is None


@pytest.mark.parametrize("stra", (0, 1))
@pytest.mark.parametrize("grad", (None, grad))
def test_scipy_errordef(stra, grad):
    m = Minuit(fcn, a=1, b=2, grad=grad)
    m.errordef = 4
    m.strategy = stra
    m.scipy()
    assert m.valid
    assert_allclose(m.values, [0, 1], atol=1e-3)
    assert_allclose(m.errors, [2, 4], rtol=0.3)
    if grad:
        assert m.fmin.ngrad > 0
    else:
        assert m.fmin.ngrad == 0


@pytest.mark.parametrize("stra", (0, 1))
@pytest.mark.parametrize("grad", (None, rosenbrock_grad))
def test_scipy_ncall(stra, grad):
    m = Minuit(rosenbrock, x=2, y=2, grad=grad)
    m.strategy = stra
    m.scipy()
    assert m.valid
    nfcn = m.fmin.nfcn
    m.reset()
    m.scipy(ncall=1)
    assert m.fmin.nfcn < nfcn
    assert not m.valid


@pytest.mark.parametrize("lb", (0, 0.1))
@pytest.mark.parametrize("fixed", (False, True))
def test_scipy_constraints_1(lb, fixed):
    def fcn(a, x, y):
        return a + x**2 + y**2

    m = Minuit(fcn, a=3, x=1, y=2)
    m.fixed["a"] = fixed
    con_a = scopt.NonlinearConstraint(lambda a, x, y: a, lb, np.inf)
    con_x = scopt.NonlinearConstraint(lambda a, x, y: x, lb, np.inf)
    con_y = scopt.NonlinearConstraint(lambda a, x, y: y, lb, np.inf)
    m.scipy(constraints=[con_a, con_x, con_y])
    assert m.valid == (lb == 0 and fixed)
    if fixed:
        assert_allclose(m.values, [3, lb, lb], atol=1e-3)
    else:
        assert_allclose(m.values, [lb, lb, lb], atol=1e-3)
    assert m.accurate


@pytest.mark.parametrize("fixed", (False, True))
def test_scipy_nonlinear_constraint_array_call(fixed):
    m = Minuit(lambda par: np.sum(par**2), (1, 2))
    m.fixed[0] = fixed
    con = scopt.NonlinearConstraint(lambda par: par[0] + par[1], 3, np.inf)
    m.scipy(constraints=con)
    assert_allclose(m.values, [1, 2] if fixed else [1.5, 1.5], atol=1e-3)


def test_scipy_nonlinear_constraint_not_mutated():
    def fcn(a, x, y):
        return a + x**2 + y**2

    def confun(a, x, y):
        return a

    nc = scopt.NonlinearConstraint(confun, 0, np.inf)
    fun_before = nc.fun

    m = Minuit(fcn, a=3, x=1, y=2)
    m.scipy(constraints=[nc])
    assert_allclose(m.values, [0, 0, 0], atol=1e-3)
    assert nc.fun is fun_before

    # a second call fails if fun is double-wrapped, because the wrapper expects
    # the original positional signature
    m2 = Minuit(fcn, a=3, x=1, y=2)
    m2.scipy(constraints=[nc])
    assert_allclose(m2.values, [0, 0, 0], atol=1e-3)
    assert nc.fun is fun_before


@pytest.mark.parametrize("fixed", (False, True))
def test_scipy_constraints_2(fixed):
    def fcn(x, y):
        return x**2 + y**2

    m = Minuit(fcn, x=1, y=2)
    m.fixed["x"] = fixed
    con = scopt.LinearConstraint([1, 1], 0.1, np.inf)
    m.scipy(method="COBYLA", constraints=con)
    assert m.valid == fixed
    if fixed:
        assert_allclose(m.values, [1, 0.0], atol=1e-3)
        assert_allclose(m.errors[1], 1, atol=1e-3)
    else:
        assert_allclose(m.values, [0.05, 0.05], atol=1e-3)
        assert_allclose(m.errors, [1, 1], atol=1e-3)


def test_bad_constraint():
    m = Minuit(fcn, a=1, b=2)
    with pytest.raises(ValueError):
        m.scipy(constraints={})
    with pytest.raises(ValueError):
        m.scipy(constraints=[{}])


def test_logging(caplog):
    m = Minuit(fcn, a=1, b=2)
    with caplog.at_level("INFO", logger="iminuit"):
        m.scipy()
    assert [r.funcName for r in caplog.records if "nfev" in r.getMessage()] == ["scipy"]


def test_high_print_level(capsys):
    m = Minuit(fcn, a=1, b=2)
    m.scipy()
    assert capsys.readouterr()[0] == ""
    m.reset()
    m.print_level = 1
    m.scipy()
    m.print_level = 0
    assert capsys.readouterr()[0] != ""


def test_on_modified_state():
    m = Minuit(fcn, a=1, b=2)
    m.scipy()
    assert m.valid
    assert_allclose(m.values, [0, 1], atol=1e-3)
    m.fixed[1] = True  # modify latest state
    m.values = 1, 2
    m.scipy()  # used to fail
    assert m.valid
    assert_allclose(m.values, [0, 2], atol=1e-3)


def test_options():
    # simple example of uniform pdf with bounds on b to show tolerance
    # can be improved with options
    def density(x, b):
        return b, np.full_like(x, b)

    # with empty data, b=0
    c = cost.ExtendedUnbinnedNLL([], density)

    # Minimize with scipy's Powell and store the value of b
    m = Minuit(c, b=0)
    m.limits["b"] = (0, None)

    m.scipy(method="Powell")
    b_without_options = m.values["b"]

    # try using scipy options to show it is better
    c = cost.ExtendedUnbinnedNLL([], density)

    m = Minuit(c, b=0)
    m.limits["b"] = (0, None)

    m.scipy(method="Powell", options={"xtol": 1e-10, "ftol": 1e-10})
    b_with_options = m.values["b"]

    assert b_without_options > b_with_options


def test_options_not_modified():
    m = Minuit(fcn, a=1, b=2)
    opts = {"disp": False}
    m.scipy(options=opts)
    assert m.valid
    assert opts == {"disp": False}


def test_ncall_counts_only_current_run():
    def rosen3(x):
        return sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)

    m = Minuit(rosen3, np.zeros(3))
    m.errordef = 1
    m.migrad()
    nfcn_before = m.nfcn
    assert nfcn_before > 100
    m.strategy = 0
    m.values = (0.9, 0.9, 0.9)
    m.scipy(ncall=100)
    assert m.valid
    assert not m.fmin.has_reached_call_limit
    assert m.fmin.nfcn == m.nfcn
    assert m.fmin.nfcn > nfcn_before


def test_covariance_updated_with_strategy_0():
    m = Minuit(fcn, a=1, b=2)
    m.migrad()
    cov1 = np.array(m.covariance)
    m.strategy = 0
    m.values = (5, 5)
    m.scipy()
    assert m._last_state.has_covariance
    assert not np.array_equal(np.array(m.covariance), cov1)
