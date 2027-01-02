from __future__ import annotations

import pickle
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from numpy.typing import NDArray

from iminuit import Minuit
from iminuit.cost import (
    BinnedNLL,
    Constant,
    CostSum,
    ExtendedBinnedNLL,
    ExtendedUnbinnedNLL,
    LeastSquares,
    NormalConstraint,
    PerformanceWarning,
    Template,
    UnbinnedNLL,
    multinomial_chi2,
    poisson_chi2,
    template_chi2_da,
)
from iminuit.typing import Annotated, Gt, Lt
from iminuit.util import describe


def norm_logpdf(x, mu, sigma):
    z = (x - mu) / sigma
    return -0.5 * (np.log(2 * np.pi) + z**2) - np.log(sigma)


def norm_pdf(x, mu, sigma):
    return np.exp(norm_logpdf(x, mu, sigma))


def norm_cdf(x, mu, sigma):
    from math import erf

    z = (x - mu) / (np.sqrt(2) * sigma)

    return (1 + np.vectorize(erf)(z)) * 0.5


def mvnorm(mux, muy, sx, sy):
    stats = pytest.importorskip("scipy.stats")

    # This used to be stats.multivariate_normal, but it's cdf
    # is computed with a different algorithm since scipy 1.16.0
    # and that broke our tests. There is no closed-form solution for
    # the cdf of a bivariate normal distribution, so it's not a good
    # test function anyway.
    # Issue: https://github.com/scipy/scipy/issues/23469
    # Potentially related: https://github.com/scipy/scipy/issues/23413
    class mvnorm:
        @staticmethod
        def cdf(x_y):
            x, y = x_y.T
            return stats.norm(mux, sx).cdf(x) * stats.norm(muy, sy).cdf(y)

        @staticmethod
        def pdf(x_y):
            x, y = x_y.T
            return stats.norm(mux, sx).pdf(x) * stats.norm(muy, sy).pdf(y)

        @staticmethod
        def rvs(size=None, random_state=None):
            if random_state is None:
                random_state = np.random.default_rng()
            return np.transpose(
                [
                    stats.norm(mux, sx).rvs(size=size, random_state=random_state),
                    stats.norm(muy, sy).rvs(size=size, random_state=random_state),
                ]
            )

    return mvnorm


def expon_cdf(x, a):
    with np.errstate(over="ignore"):
        return -np.expm1(-x / a)


def expon_cdf_grad(x, a):
    return np.array([-np.exp(-x / a) * x / a**2])


def scaled_expon_cdf(x, n, a):
    with np.errstate(over="ignore"):
        return n * -np.expm1(-x / a)


def scaled_expon_cdf_grad(x, n, a):
    return np.vstack((expon_cdf(x, a), n * expon_cdf_grad(x, a)))


def numerical_cost_gradient(fcn):
    jacobi = pytest.importorskip("jacobi").jacobi
    return lambda *args: jacobi(lambda p: fcn(*p), args)[0]


def numerical_model_gradient(fcn):
    jacobi = pytest.importorskip("jacobi").jacobi
    return lambda x, *args: jacobi(lambda p: fcn(x, *p), args)[0].T


def numerical_extended_model_gradient(fcn):
    jacobi = pytest.importorskip("jacobi").jacobi

    def fn(x, *args):
        fint = jacobi(lambda p: fcn(x, *p)[0], args)[0]
        f = jacobi(lambda p: fcn(x, *p)[1], args)[0].T
        return fint, f

    return fn


class Estimate(NamedTuple):
    """Maximum-likelihood estimate for the normal sample."""

    n: int  # number of events
    mu: float
    sigma: float


class Unbinned(NamedTuple):
    x: NDArray
    mle: Estimate


class Binned(NamedTuple):
    n: NDArray
    xe: NDArray
    mle: Estimate


@pytest.fixture
def unbinned():
    rng = np.random.default_rng(1)
    x = rng.normal(size=1000)
    return Unbinned(x, Estimate(len(x), np.mean(x), np.std(x, ddof=1)))


@pytest.fixture
def binned(unbinned):
    n, xe = np.histogram(unbinned.x, bins=50, range=(-3, 3))
    assert np.sum(n == 0) > 0
    return Binned(n, xe, unbinned.mle)


def logpdf(x, mu, sigma):
    return norm_logpdf(x, mu, sigma)


def pdf(x, mu, sigma):
    return norm_pdf(x, mu, sigma)


def pdf_nosig(x, *par):
    return norm_pdf(x, *par)


def annotated_pdf(x, mu, sigma: Annotated[float, 0 : np.inf]):
    return norm_pdf(x, mu, sigma)


def cdf(x, mu, sigma):
    return norm_cdf(x, mu, sigma)


def cdf_nosig(x, *par):
    return norm_cdf(x, *par)


def scaled_cdf(x, n, mu, sigma):
    return n * norm_cdf(x, mu, sigma)


def scaled_cdf_nosig(x, *par):
    return par[0] * norm_cdf(x, *par[1:])


def line(x, a, b):
    return a + b * x


def line_nosig(x, *par):
    return par[0] + par[1] * x


def test_norm_logpdf():
    norm = pytest.importorskip("scipy.stats").norm
    x = np.linspace(-3, 3)
    assert_allclose(norm_logpdf(x, 3, 2), norm.logpdf(x, 3, 2))


def test_norm_pdf():
    norm = pytest.importorskip("scipy.stats").norm
    x = np.linspace(-3, 3)
    assert_allclose(norm_pdf(x, 3, 2), norm.pdf(x, 3, 2))


def test_norm_cdf():
    norm = pytest.importorskip("scipy.stats").norm
    x = np.linspace(-3, 3)
    assert_allclose(norm_cdf(x, 3, 2), norm.cdf(x, 3, 2))


def test_describe():
    c = Constant(2.5)
    assert describe(c, annotations=True) == {}

    c = NormalConstraint("foo", 1.5, 0.1)
    assert describe(c, annotations=True) == {"foo": None}

    def model(
        x, foo: Annotated[float, Gt(1), Lt(2)], bar: float, baz: Annotated[float, 0:]
    ):
        return x

    assert describe(model, annotations=True) == {
        "x": None,
        "foo": (1, 2),
        "bar": None,
        "baz": (0, np.inf),
    }

    c = UnbinnedNLL([], model)
    assert describe(c, annotations=True) == {
        "foo": (1, 2),
        "bar": None,
        "baz": (0, np.inf),
    }

    c = BinnedNLL([], [1], model)
    assert describe(c, annotations=True) == {
        "foo": (1, 2),
        "bar": None,
        "baz": (0, np.inf),
    }


def test_Constant_1():
    c = Constant(2.5)
    assert c.value == 2.5
    assert c.ndata == 0
    assert c.has_grad
    assert_equal(c.grad(), [])


def test_Constant_2():
    c = NormalConstraint(("a", "b"), (1, 2), (3, 4)) + Constant(10.2)
    assert_allclose(c(1, 2), 10.2)
    assert_allclose(c(4, 2), 10.2 + 1)


def test_Constant_3():
    c = NormalConstraint(("a", "b"), (1, 2), (3, 4)) + Constant(10.2)
    ref = numerical_cost_gradient(c)
    assert c.has_grad
    assert_allclose(c.grad(1, 2), ref(1, 2))
    assert_allclose(c.grad(2, 3), ref(2, 3))
    assert_allclose(c.grad(-1, -2), ref(-1, -2))


@pytest.mark.parametrize("verbose", (0, 1))
@pytest.mark.parametrize("model", (logpdf, pdf))
@pytest.mark.parametrize("use_grad", (False, True))
def test_UnbinnedNLL(unbinned, verbose, model, use_grad):
    cost = UnbinnedNLL(
        unbinned.x,
        model,
        verbose=verbose,
        log=model is logpdf,
        grad=numerical_model_gradient(model),
    )
    assert cost.ndata == np.inf

    if use_grad:
        ref = numerical_cost_gradient(cost)
        assert_allclose(cost.grad(1, 2), ref(1, 2), rtol=1e-3)
        assert_allclose(cost.grad(-1, 3), ref(-1, 3), rtol=1e-3)

    m = Minuit(cost, mu=0, sigma=1, grad=use_grad)
    m.limits["sigma"] = (0, None)
    m.migrad()
    assert m.valid
    assert_allclose(m.values, (unbinned.mle.mu, unbinned.mle.sigma), atol=1e-3)
    assert m.errors["mu"] == pytest.approx(1000**-0.5, rel=0.05)

    if use_grad:
        assert m.ngrad > 0
    else:
        assert m.ngrad == 0

    assert_equal(m.fmin.reduced_chi2, np.nan)

    if use_grad and verbose == 0:
        fi = cost.fisher_information(*m.values)
        cov = cost.covariance(*m.values)
        assert_allclose(cov, np.linalg.inv(fi))
        assert_allclose(np.diag(cov) ** 0.5, m.errors, rtol=5e-2)
        rho1 = m.covariance.correlation()[0, 1]
        rho2 = cov[0, 1] / (cov[0, 0] * cov[1, 1]) ** 0.5
        assert_allclose(rho1, rho2, atol=0.01)


def test_UnbinnedNLL_name(unbinned):
    cost = UnbinnedNLL(unbinned.x, pdf_nosig, name=("mu", "sigma"))
    assert cost.ndata == np.inf

    m = Minuit(cost, mu=0, sigma=1)
    assert m.parameters == ("mu", "sigma")
    m.limits["sigma"] = (0, None)
    m.migrad()
    assert m.valid


def test_UnbinnedNLL_rename(unbinned):
    cost = UnbinnedNLL(unbinned.x, annotated_pdf, name=("m", "s"))
    m = Minuit(cost, m=0, s=1)
    assert m.limits["m"] == (-np.inf, np.inf)
    assert m.limits["s"] == (0, np.inf)
    assert m.parameters == ("m", "s")
    m.migrad()
    assert m.valid


def test_UnbinnedNLL_name_bad():
    with pytest.raises(
        ValueError, match="length of name does not match number of model parameters"
    ):
        UnbinnedNLL([1, 2, 3], pdf, name=("mu", "sigma", "foo"))


def test_model_without_signature():
    def model(*args):
        x, a, b = args
        return a + b * x

    x = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="cannot detect the parameters of the model"):
        LeastSquares(x, 1 + 2 * x, 1, model)

    with pytest.raises(ValueError, match="cannot detect the parameters of the model"):
        Template(x[1:], x, (model,))

    # it works if the names are given
    c = LeastSquares(x, 1 + 2 * x, 1, model, name=("a", "b"))
    m = Minuit(c, a=0, b=0)
    m.migrad()
    assert_allclose(m.values, (1, 2), atol=1e-3)


@pytest.mark.parametrize("use_grad", (False, True))
def test_UnbinnedNLL_2D(use_grad):
    def model(x_y, mux, muy, sx, sy):
        return mvnorm(mux, muy, sx, sy).pdf(x_y.T)

    truth = 0.1, 0.2, 0.3, 0.4
    x, y = mvnorm(*truth).rvs(size=100, random_state=1).T

    cost = UnbinnedNLL((x, y), model, grad=numerical_model_gradient(model))
    m = Minuit(cost, *truth, grad=use_grad)
    m.limits["sx", "sy"] = (0, None)
    m.migrad()
    assert m.valid

    if use_grad:
        assert m.ngrad > 0

        ref = numerical_cost_gradient(cost)
        assert_allclose(cost.grad(*m.values), ref(*m.values), rtol=0.01)
    else:
        assert m.ngrad == 0

    assert_allclose(m.values, truth, atol=0.2)


@pytest.mark.parametrize("use_grad", (False, True))
def test_UnbinnedNLL_mask(use_grad):
    c = UnbinnedNLL(
        [1, np.nan, 2],
        lambda x, a: x + a**2,
        grad=lambda x, a: np.ones_like(x) * 2 * a,
    )
    assert c.mask is None

    assert np.isnan(c(0))
    c.mask = np.arange(3) != 1
    assert_equal(c.mask, (True, False, True))
    assert not np.isnan(c(0))

    assert_allclose(c.grad(0), [0])

    ref = numerical_cost_gradient(c)
    assert_allclose(c.grad(1), ref(1), atol=1e-3)


@pytest.mark.parametrize("log", (False, True))
def test_UnbinnedNLL_properties(log):
    c = UnbinnedNLL([1, 2], norm_logpdf if log else norm_pdf, log=log)

    x = np.linspace(0, 1)
    expected = norm_pdf(x, 1, 2)
    assert_allclose(c.pdf(x, 1, 2), expected)

    expected *= len(c.data)
    assert_allclose(c.scaled_pdf(x, 1, 2), expected)

    with pytest.raises(AttributeError):
        c.pdf = None

    with pytest.raises(AttributeError):
        c.scaled_pdf = None

    assert_equal(c.data, [1, 2])
    c.data = [2, 3]
    assert_equal(c.data, [2, 3])
    with pytest.raises(ValueError):
        c.data = [1, 2, 3]
    assert c.verbose == 0
    c.verbose = 1
    assert c.verbose == 1


@pytest.mark.parametrize("Cost", (UnbinnedNLL, ExtendedUnbinnedNLL))
@pytest.mark.parametrize("log", (False, True))
@pytest.mark.parametrize("order", ("C", "F"))
@pytest.mark.parametrize(
    "mask",
    (
        [True, False, True, False, True],
        [4, 0, 2],
        [4, 0, 4],
        [-1, 0, 2],
        [1, 0],
        np.array([], dtype=int),
    ),
)
def test_UnbinnedNLL_multidimensional_mask(Cost, log, order, mask):
    data = np.array([[0, 1, 3, 4, 6], [2, 1, -1, 3, 5]], dtype=float, order=order)

    def pdf(x, a, b):
        assert x.flags[order]
        lp = -0.5 * ((x[0] - a) ** 2 + (x[1] - b) ** 2) - np.log(2 * np.pi)
        return lp if log else np.exp(lp)

    def pdf_grad(x, a, b):
        assert x.flags[order]
        g = np.array([x[0] - a, x[1] - b])
        return g if log else g * pdf(x, a, b)

    def scaled_pdf(x, a, b, n):
        return n, pdf(x, a, b) + np.log(n) if log else n * pdf(x, a, b)

    def scaled_pdf_grad(x, a, b, n):
        g = pdf_grad(x, a, b)
        if log:
            g = np.vstack((g, np.full(g.shape[1], 1 / n)))
        else:
            g = np.vstack((n * g, pdf(x, a, b)))
        return np.array([0, 0, 1]), g

    if Cost is UnbinnedNLL:
        c = Cost(data, pdf, log=log, grad=pdf_grad)
        args = (1, 2)
    else:
        c = Cost(data, scaled_pdf, log=log, grad=scaled_pdf_grad)
        args = (1, 2, 8)

    unmasked = c(*args)
    c.mask = mask
    selected = data[:, mask]
    npoints = selected.shape[1]
    delta = selected - np.array([[1], [2]])
    expected = np.sum(delta**2) + 2 * npoints * np.log(2 * np.pi)
    expected_grad = -2 * np.sum(delta, axis=1)
    if Cost is ExtendedUnbinnedNLL:
        expected += 2 * (8 - npoints * np.log(8))
        expected_grad = np.append(expected_grad, 2 * (1 - npoints / 8))
    assert_allclose(c(*args), expected)
    with np.errstate(divide="raise", invalid="raise"):
        assert_allclose(c.grad(*args), expected_grad, atol=1e-12)
        if not npoints:
            assert_equal(c.fisher_information(*args), np.zeros((c.npar, c.npar)))
    c.mask = None
    assert_allclose(c(*args), unmasked)
    assert_equal(c.data, data)


def test_UnbinnedNLL_scaled_pdf_2D():
    # for multivariate data of shape (D, N) the scale must be the number of
    # data points N, not D * N
    def model(x_y, mux, muy, sx, sy):
        return mvnorm(mux, muy, sx, sy).pdf(x_y.T)

    truth = 0.1, 0.2, 0.3, 0.4
    x, y = mvnorm(*truth).rvs(size=15, random_state=1).T
    c = UnbinnedNLL((x, y), model)

    assert c.data.shape == (2, 15)
    expected = 15 * model(c.data, *truth)
    assert_allclose(c.scaled_pdf(c.data, *truth), expected)


@pytest.mark.parametrize("log", (False, True))
def test_UnbinnedNLL_visualize(log):
    pytest.importorskip("matplotlib")
    c = UnbinnedNLL([1, 2], norm_logpdf if log else norm_pdf, log=log)
    # auto-sampling
    c.visualize((1, 2))
    # linear spacing
    c.visualize((1, 2), model_points=10)
    # linear spacing and different binning
    c.visualize((1, 2), model_points=10, bins=20)
    # trigger log-spacing
    c = UnbinnedNLL([1, 100, 1000], norm_logpdf if log else norm_pdf, log=log)
    c.visualize((1, 2), model_points=10)
    c.visualize((1, 2), model_points=10, bins=20)
    # manual spacing
    c.visualize((1, 2), model_points=np.linspace(1, 1000))


def test_UnbinnedNLL_visualize_mask():
    # see item 40 in #1192: only the data selected by the mask is drawn
    plt = pytest.importorskip("matplotlib.pyplot")
    x = np.linspace(0, 1, 100)
    c = UnbinnedNLL(x, norm_pdf)
    c.mask = x < 0.5
    plt.figure()
    c.visualize((0.5, 1))
    cx, n = plt.gca().lines[0].get_data()
    plt.close("all")
    assert np.sum(n) == 50
    assert np.max(cx) < 0.5

    c.mask = x < 0
    with pytest.raises(ValueError, match="model_points"):
        c.visualize((0.5, 1))
    c.visualize((0.5, 1), model_points=x)
    _, n = plt.gca().lines[0].get_data()
    plt.close("all")
    assert np.sum(n) == 0


def test_UnbinnedNLL_visualize_2D():
    pytest.importorskip("matplotlib")

    def model(x_y, mux, muy, sx, sy):
        return mvnorm(mux, muy, sx, sy).pdf(x_y.T)

    truth = 0.1, 0.2, 0.3, 0.4
    x, y = mvnorm(*truth).rvs(size=10, random_state=1).T

    c = UnbinnedNLL((x, y), model)

    with pytest.raises(ValueError, match="not implemented for multi-dimensional"):
        c.visualize(truth)


def test_UnbinnedNLL_pickle():
    c = UnbinnedNLL([1, 2], norm_pdf)
    b = pickle.dumps(c)
    c2 = pickle.loads(b)
    assert_equal(c.data, c2.data)


def test_UnbinnedNLL_annotated():
    c = UnbinnedNLL([], annotated_pdf)
    m = Minuit(c, mu=1, sigma=1.5)
    assert m.limits[0] == (-np.inf, np.inf)
    assert m.limits[1] == (0, np.inf)


@pytest.mark.parametrize("reverse", (False, True))
def test_CostSum_annotated(reverse):
    nll = UnbinnedNLL([], annotated_pdf)
    nc = NormalConstraint("sigma", 1.0, 0.1)
    c = nc + nll if reverse else nll + nc

    assert describe(c, annotations=True) == {"mu": None, "sigma": (0, np.inf)}

    m = Minuit(c, mu=0, sigma=1)
    assert m.limits["sigma"] == (0, np.inf)


@pytest.mark.parametrize("verbose", (0, 1))
@pytest.mark.parametrize("model", (logpdf, pdf))
@pytest.mark.parametrize("use_grad", (False, True))
def test_ExtendedUnbinnedNLL(unbinned, verbose, model, use_grad):
    log = model is logpdf

    def density(x, n, mu, sigma):
        if log:
            return n, np.log(n) + logpdf(x, mu, sigma)
        return n, n * pdf(x, mu, sigma)

    cost = ExtendedUnbinnedNLL(
        unbinned.x,
        density,
        verbose=verbose,
        log=log,
        grad=numerical_extended_model_gradient(density),
    )
    assert cost.ndata == np.inf

    m = Minuit(cost, n=len(unbinned.x), mu=0, sigma=1, grad=use_grad)
    m.limits["n"] = (0, None)
    m.limits["sigma"] = (0, None)
    m.migrad()
    assert m.valid
    assert_allclose(m.values, unbinned.mle, atol=1e-3)
    assert m.errors["mu"] == pytest.approx(1000**-0.5, rel=0.05)

    assert_equal(m.fmin.reduced_chi2, np.nan)

    if use_grad:
        assert m.ngrad > 0
    else:
        assert m.ngrad == 0

    if use_grad and verbose == 0:
        fi = cost.fisher_information(*m.values)
        cov = cost.covariance(*m.values)
        assert_allclose(cov, np.linalg.inv(fi))
        assert_allclose(np.diag(cov) ** 0.5, m.errors, rtol=5e-2)


@pytest.mark.parametrize("log", (False, True))
def test_ExtendedUnbinnedNLL_poisson_information(log):
    # Uniform density on [0, 1] with expected count n.
    def model(x, n):
        return n, np.full_like(x, np.log(n) if log else n)

    def grad(x, n):
        return np.array([1.0]), np.full((1, len(x)), 1 / n if log else 1)

    c = ExtendedUnbinnedNLL([0.1, 0.3, 0.7, 0.9], model, grad=grad, log=log)
    assert_allclose(c.fisher_information(4), [[0.25]])
    assert_allclose(c.covariance(4), [[4]])
    assert_allclose(c.grad(4), [0])
    assert_allclose(c.grad(8), [1])


@pytest.mark.parametrize("dtype", (np.int8, np.float32))
def test_ExtendedUnbinnedNLL_score_precision(dtype):
    # Two constant intensities on (-1, 0) and (0, 1), with opposite log slopes.
    def model(x, t):
        return 200 * np.cosh(t), np.log(100) + t * np.sign(x)

    def grad(x, t):
        return np.array([200 * np.sinh(t)]), np.array([np.sign(x)], dtype=dtype)

    x = np.linspace(-0.995, 0.995, 200)
    c = ExtendedUnbinnedNLL(x, model, grad=grad, log=True)
    info = c.fisher_information(0.0)
    assert_equal(info, [[200]])
    assert info.dtype == np.float64
    assert_allclose(c.covariance(0.0), [[1 / 200]])


@pytest.mark.parametrize("cls", (UnbinnedNLL, ExtendedUnbinnedNLL))
def test_unbinned_grad_with_tiny_positive_density(cls):
    x = np.array([np.finfo(float).tiny])

    def pdf(x, a):
        return a * x

    def grad(x, a):
        return x[None, :]

    if cls is ExtendedUnbinnedNLL:
        c = cls(
            x, lambda x, a: (a, pdf(x, a)), grad=lambda x, a: (np.ones(1), grad(x, a))
        )
    else:
        c = cls(x, pdf, grad=grad)

    # The value protects log(0) by adding the smallest positive normal float.
    # Gradients and Fisher scores must differentiate the same expression.
    expected_grad = 1 if cls is ExtendedUnbinnedNLL else -1
    assert_allclose(c.grad(1.0), [expected_grad])
    assert_allclose(c.fisher_information(1.0), [[0.25]])
    assert_allclose(c.covariance(1.0), [[4]])


@pytest.mark.parametrize("cls", (UnbinnedNLL, ExtendedUnbinnedNLL))
def test_unbinned_grad_with_zero_density(cls):
    # The density of the outlier underflows to zero and must not give NaN.
    x = np.append(np.linspace(-2, 2, 101), 50.0)

    def pdf(x, mu):
        return np.exp(-0.5 * (x - mu) ** 2) / np.sqrt(2 * np.pi)

    def grad(x, mu):
        return ((x - mu) * pdf(x, mu))[None]

    if cls is ExtendedUnbinnedNLL:
        n = len(x)
        c = cls(
            x,
            lambda x, mu: (n, n * pdf(x, mu)),
            grad=lambda x, mu: (np.zeros(1), n * grad(x, mu)),
        )
    else:
        c = cls(x, pdf, grad=grad)
    assert_allclose(c.grad(0.5), numerical_cost_gradient(c)(0.5), rtol=1e-6)
    m = Minuit(c, 0.5).migrad()
    assert m.valid
    assert m.values[0] == pytest.approx(0, abs=1e-3)


def test_ExtendedUnbinnedNLL_name(unbinned):

    cost = ExtendedUnbinnedNLL(
        unbinned.x,
        lambda x, *par: (par[0], pdf(x, *par[1:])),
        name=("n", "mu", "sigma"),
    )
    assert cost.ndata == np.inf

    m = Minuit(cost, n=len(unbinned.x), mu=0, sigma=1)
    assert m.parameters == ("n", "mu", "sigma")
    m.limits["n"] = (0, None)
    m.limits["sigma"] = (0, None)
    m.migrad()
    assert m.valid


@pytest.mark.parametrize("use_grad", (False, True))
def test_ExtendedUnbinnedNLL_2D(use_grad):
    def model(x_y, n, mux, muy, sx, sy):
        return n, n * mvnorm(mux, muy, sx, sy).pdf(x_y.T)

    truth = 100.0, 0.1, 0.2, 0.3, 0.4
    x, y = mvnorm(*truth[1:]).rvs(size=int(truth[0]), random_state=1).T

    cost = ExtendedUnbinnedNLL(
        (x, y), model, grad=numerical_extended_model_gradient(model)
    )

    m = Minuit(cost, *truth, grad=use_grad)
    m.limits["n", "sx", "sy"] = (0, None)
    m.migrad()
    assert m.valid

    assert_allclose(m.values, truth, atol=0.5)

    if use_grad:
        assert m.ngrad > 0

        ref = numerical_cost_gradient(cost)
        assert_allclose(cost.grad(*m.values), ref(*m.values), rtol=0.01)
    else:
        assert m.ngrad == 0


def test_ExtendedUnbinnedNLL_mask():
    def model(x, a):
        return 1, x + a

    c = ExtendedUnbinnedNLL(
        [1, np.nan, 2], model, grad=numerical_extended_model_gradient(model)
    )
    assert c.ndata == np.inf

    assert np.isnan(c(0))
    c.mask = np.arange(3) != 1
    assert not np.isnan(c(0))
    assert c.ndata == np.inf

    ref = numerical_cost_gradient(c)
    assert_allclose(c.grad(0), ref(0))
    assert_allclose(c.grad(1.5), ref(1.5))


@pytest.mark.parametrize("log", (False, True))
def test_ExtendedUnbinnedNLL_properties(log):
    def log_model(x, s, mu, sigma):
        return s, np.log(s) + norm_logpdf(x, mu, sigma)

    def model(x, s, mu, sigma):
        n, y = log_model(x, s, mu, sigma)
        return n, np.exp(y)

    c = ExtendedUnbinnedNLL([1, 2, 3], log_model if log else model, log=log)

    x = np.linspace(0, 1)

    scale, expected = model(x, 1, 2, 3)
    assert_allclose(c.scaled_pdf(x, 1, 2, 3), expected)

    expected /= scale
    assert_allclose(c.pdf(x, 1, 2, 3), expected)

    with pytest.raises(AttributeError):
        c.scaled_pdf = None

    with pytest.raises(AttributeError):
        c.pdf = None


@pytest.mark.parametrize("log", (False, True))
def test_ExtendedUnbinnedNLL_visualize(log):
    pytest.importorskip("matplotlib")

    def log_model(x, s, mu, sigma):
        return s, np.log(s) + norm_logpdf(x, mu, sigma)

    def model(x, s, mu, sigma):
        return s, s * norm_pdf(x, mu, sigma)

    c = ExtendedUnbinnedNLL(
        [1, 2, 3],
        log_model if log else model,
        log=log,
    )

    c.visualize((1, 2, 3))


def test_ExtendedUnbinnedNLL_visualize_2D():
    pytest.importorskip("matplotlib")

    def model(x_y, n, mux, muy, sx, sy):
        return n * 100, n * 100 * mvnorm(mux, muy, sx, sy).pdf(x_y.T)

    truth = 1.0, 0.1, 0.2, 0.3, 0.4
    x, y = mvnorm(*truth[1:]).rvs(size=int(truth[0] * 100)).T

    c = ExtendedUnbinnedNLL((x, y), model)

    with pytest.raises(ValueError, match="not implemented for multi-dimensional"):
        c.visualize(truth)


def test_ExtendedUnbinnedNLL_pickle():
    c = ExtendedUnbinnedNLL([1, 2], norm_pdf)
    b = pickle.dumps(c)
    c2 = pickle.loads(b)
    assert_equal(c.data, c2.data)


@pytest.mark.parametrize("verbose", (0, 1))
@pytest.mark.parametrize("use_grad", (False, True))
def test_BinnedNLL(binned, verbose, use_grad):
    mle = binned.mle
    cost = BinnedNLL(
        binned.n, binned.xe, cdf, verbose=verbose, grad=numerical_model_gradient(cdf)
    )
    assert cost.ndata == len(binned.n) - 1

    if use_grad:
        ref = numerical_cost_gradient(cost)
        assert_allclose(cost.grad(mle.mu, mle.sigma), ref(mle.mu, mle.sigma))
        assert_allclose(cost.grad(-1, 2), ref(-1, 2))

    m = Minuit(cost, mu=0, sigma=1, grad=use_grad)
    m.limits["sigma"] = (0, None)
    m.migrad()
    assert m.valid
    # binning loses information compared to unbinned case
    assert_allclose(m.values, (mle.mu, mle.sigma), rtol=0.15)
    assert m.errors["mu"] == pytest.approx(1000**-0.5, rel=0.05)
    assert m.ndof == len(binned.n) - 3

    assert_allclose(m.fmin.reduced_chi2, 1, atol=0.15)

    if use_grad:
        assert m.ngrad > 0
    else:
        assert m.ngrad == 0


def test_BinnedNLL_pulls(binned):
    cost = BinnedNLL(binned.n, binned.xe, cdf)
    m = Minuit(cost, mu=0, sigma=1)
    m.limits["sigma"] = (0, None)
    m.migrad()
    pulls = cost.pulls(m.values)
    assert np.nanmean(pulls) == pytest.approx(0, abs=0.05)
    assert np.nanvar(pulls) == pytest.approx(1, abs=0.2)


def test_BinnedNLL_pulls_mask():
    # masked bins must produce NaN pulls for both boolean and index masks
    n = np.array([5, 1000, 50, 1])
    xe = [0, 1, 2, 3, 4]
    c = BinnedNLL(n, xe, expon_cdf)
    args = (1.0,)

    full = c.pulls(args)
    assert not np.any(np.isnan(full))

    # boolean mask: masked bin is NaN, the rest finite
    c.mask = np.array([True, True, False, True])
    p = c.pulls(args)
    assert np.isnan(p[2])
    assert not np.any(np.isnan(p[[0, 1, 3]]))

    # index mask selecting the same bins must give identical pulls;
    # bitwise NOT of an index array would poison the wrong bins
    c.mask = np.array([0, 1, 3])
    p2 = c.pulls(args)
    assert np.isnan(p2[2])
    assert_allclose(p2[[0, 1, 3]], p[[0, 1, 3]])

    # a zero-count bin has zero error and must give NaN in addition to the mask
    c = BinnedNLL([5, 0, 50, 1], xe, expon_cdf)
    c.mask = np.array([True, True, False, True])
    p = c.pulls(args)
    assert np.isnan(p[1])
    assert np.isnan(p[2])
    assert not np.any(np.isnan(p[[0, 3]]))


@pytest.mark.parametrize("use_grad", (False, True))
def test_BinnedNLL_weighted(use_grad):
    xe = np.array([0, 0.2, 0.4, 0.8, 1.5, 10])
    p = np.diff(expon_cdf(xe, 1))
    n = p * 1000
    c = BinnedNLL(n, xe, expon_cdf)

    assert_equal(c.data, n)
    m1 = Minuit(c, 1)
    m1.migrad()
    assert m1.values[0] == pytest.approx(1, rel=1e-2)

    # variance * 4 = (sigma * 2)^2, constructed so that
    # fitted parameter has twice the uncertainty
    w = np.transpose((n, 4 * n))
    c = BinnedNLL(w, xe, expon_cdf, grad=numerical_model_gradient(expon_cdf))
    assert_equal(c.data, w)

    if use_grad:
        ref = numerical_cost_gradient(c)
        assert_allclose(c.grad(*m1.values), ref(*m1.values))
        assert_allclose(c.grad(12), ref(12))

    m2 = Minuit(c, 1, grad=use_grad)
    m2.migrad()
    assert m2.valid
    assert m2.values[0] == pytest.approx(1, rel=1e-2)
    assert m2.errors[0] == pytest.approx(2 * m1.errors[0], rel=1e-2)

    if use_grad:
        assert m2.ngrad > 0
    else:
        assert m2.ngrad == 0


@pytest.mark.parametrize("use_grad", (False, True))
def test_BinnedNLL_negative_weights(use_grad):
    n = [48.57881659, 7.39393075, -1.6026582, 2.56719152, 1.03007896]
    vn = [242.13921373, 46.13228182, 15.26273872, 6.26334277, 1.52360132]
    xe = [0.0, 1.41453733, 2.82907465, 4.24361198, 5.6581493, 7.07268663]

    w = np.transpose((n, vn))
    c = BinnedNLL(w, xe, expon_cdf, grad=expon_cdf_grad)

    if use_grad:
        ref = numerical_cost_gradient(c)
        assert_allclose(c.grad(1), ref(1))
        assert_allclose(c.grad(12), ref(12))

    m2 = Minuit(c, 1, grad=use_grad)
    m2.limits = (0, None)
    m2.migrad()
    assert m2.valid
    assert m2.values[0] == pytest.approx(1.3, abs=0.05)

    if use_grad:
        assert m2.ngrad > 0
    else:
        assert m2.ngrad == 0


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("Cost", (BinnedNLL, ExtendedBinnedNLL))
def test_BinnedNLL_weighted_without_entries(Cost):
    # see item 40 in #1192: without filled bins there is no median scale factor
    xe = np.array([0.0, 1.0, 2.0, 3.0])
    expected = Cost(np.zeros(3), xe, expon_cdf)(1.0)
    assert Cost(np.zeros((3, 2)), xe, expon_cdf)(1.0) == expected

    # the same happens if the mask selects only empty bins
    c = Cost([(4.0, 8.0), (0.0, 0.0), (0.0, 0.0)], xe, expon_cdf)
    c.mask = [False, True, True]
    assert np.isfinite(c(1.0))


def test_BinnedNLL_grad_with_zero_prediction():
    # the expected counts underflow to zero in the tail bins
    n = [48, 7, 0, 0, 0]
    xe = np.array([0.0, 1.41453733, 2.82907465, 4.24361198, 5.6581493, 7.07268663])
    c = BinnedNLL(n, xe, expon_cdf, grad=numerical_model_gradient(expon_cdf))

    ref = numerical_cost_gradient(c)
    for a in (0.1, 1):
        assert_allclose(c.grad(a), ref(a))


@pytest.mark.parametrize("weighted", (False, True))
@pytest.mark.parametrize("Cost", (BinnedNLL, ExtendedBinnedNLL))
def test_BinnedNLL_point_derivatives_with_zero_prediction(Cost, weighted):
    # the prediction underflows to zero in the tail bins, one of them has entries
    n = np.array([48.0, 7.0, 0.0, 1.0, 0.0])
    xe = np.array([0.0, 1.41453733, 2.82907465, 4.24361198, 5.6581493, 7.07268663])
    c = Cost(
        np.transpose((n, 2 * n)) if weighted else n,
        xe,
        expon_cdf,
        grad=numerical_model_gradient(expon_cdf),
    )
    for a in (0.01, 1):
        mu, g = c._points_and_grad((a,))
        first, second = c._point_derivatives(mu)
        assert_allclose(g @ first, c.grad(a), rtol=1e-12)
        ma = mu > 0
        assert np.all(ma) == (a == 1)
        ref = np.zeros(5)
        ref[ma] = 2 / mu[ma]
        assert_allclose(second, ref)


def test_BinnedNLL_grad_with_tiny_selected_probability():
    def cdf(x, a):
        return np.where(x < 3, 1e-175 * (x + a * x**2), 1.0)

    def grad(x, a):
        return np.array([np.where(x < 3, 1e-175 * x**2, 0.0)])

    c = BinnedNLL([1, 4, 9], np.arange(4), cdf, grad=grad)
    c.mask = [True, True, False]
    ref = numerical_cost_gradient(c)
    with np.errstate(invalid="raise"):
        assert_allclose(c.grad(0.3), ref(0.3), rtol=1e-6)


def test_BinnedNLL_name(binned):
    cost = BinnedNLL(binned.n, binned.xe, cdf_nosig, name=("mu", "sigma"))
    assert cost.ndata == len(binned.n) - 1

    m = Minuit(cost, mu=0, sigma=1)
    m.limits["sigma"] = (0, None)
    m.migrad()
    assert m.valid
    assert m.parameters == ("mu", "sigma")


def test_BinnedNLL_bad_input_1():
    with pytest.raises(ValueError):
        BinnedNLL([1], [1], lambda x, a: 0)


def test_BinnedNLL_bad_input_2():
    with pytest.raises(ValueError):
        BinnedNLL([[[1]]], [1], lambda x, a: 0)


def test_BinnedNLL_bad_input_3():
    with pytest.raises(ValueError):
        BinnedNLL([[1, 2, 3]], [1], lambda x, a: 0)


def test_BinnedNLL_bad_input_4():
    with pytest.raises(ValueError, match="n must either have same dimension as xe"):
        BinnedNLL([[1, 2, 3]], [1, 2], lambda x, a: 0)


def test_BinnedNLL_bad_input_5():
    with pytest.raises(ValueError, match="incompatible shapes along dimension 1"):
        BinnedNLL([[1], [2]], ([0, 1, 2], [0, 1, 2]), lambda x, a: 0)


def test_BinnedNLL_bad_input_6():
    with pytest.raises(
        ValueError, match="not supported for multidimensional histograms"
    ):
        BinnedNLL([[1]], [[1, 2], [3, 4]], lambda x, a: 0, use_pdf="numerical")


def test_BinnedNLL_bad_input_7():
    with pytest.raises(ValueError, match="xe must be iterable"):
        BinnedNLL([0, 1], 0, lambda x, a: 0)


def test_BinnedNLL_bad_input_8():
    with pytest.raises(ValueError, match="use_pdf and grad cannot be used together"):
        BinnedNLL(
            [0, 1], [1, 2, 3], lambda x, a: 0, grad=lambda x, a: [1], use_pdf="numeric"
        )


def test_BinnedNLL_ndof_zero():
    c = BinnedNLL([2, 1], [0, 1, 2], lambda x, scale: expon_cdf(x, scale))
    m = Minuit(c, scale=1)
    m.migrad()
    assert c.ndata == m.nfit
    assert np.isnan(m.fmin.reduced_chi2)

    # without any bin, the number does not become negative
    c.mask = [False, False]
    assert c.ndata == 0


@pytest.mark.parametrize("weighted", (False, True))
@pytest.mark.parametrize("masked", (False, True))
def test_BinnedNLL_ndof_matches_ExtendedBinnedNLL(weighted, masked):
    # A fit of the shape and a fit of shape and yield have the same minimum, so they
    # must also have the same number of degrees of freedom.
    n = np.array([55.0, 24.0, 15.0, 4.0, 3.0])
    xe = np.arange(6.0)
    data = np.stack([n, 0.5 * n], axis=-1) if weighted else n

    def shape(x, tau):
        return expon_cdf(x, tau) / expon_cdf(xe[-1], tau)

    def density(x, s, tau):
        return s * shape(x, tau)

    c1 = BinnedNLL(data, xe, shape)
    c2 = ExtendedBinnedNLL(data, xe, density)
    if masked:
        c1.mask = c2.mask = np.arange(5) != 1

    m1 = Minuit(c1, tau=1)
    m2 = Minuit(c2, s=100, tau=1)
    m1.limits["tau"] = m2.limits["tau"] = (0.1, 10)
    m2.limits["s"] = (0, None)
    # converge tightly, so that the two minima can be compared
    m1.tol = m2.tol = 1e-3
    m1.migrad()
    m2.migrad()
    assert m1.valid
    assert m2.valid

    assert_allclose(m1.values["tau"], m2.values["tau"], rtol=1e-3)
    assert_allclose(m1.fval, m2.fval, atol=1e-3)
    assert m1.ndof == m2.ndof == (2 if masked else 3)
    assert_allclose(m1.fmin.reduced_chi2, m2.fmin.reduced_chi2, atol=1e-3)


@pytest.mark.parametrize("use_grad", (False, True))
def test_BinnedNLL_2D(use_grad):
    norm = pytest.importorskip("scipy.stats").norm
    truth = (0.1, 0.2, 0.3, 0.4)
    x, y = mvnorm(*truth).rvs(size=1000, random_state=1).T

    w, xe, ye = np.histogram2d(x, y, bins=(20, 50))

    def model(xy, mux, muy, sx, sy):
        return mvnorm(mux, muy, sx, sy).cdf(xy.T)

    def model_grad(xy, mux, muy, sx, sy):
        x, y = xy
        zx = (x - mux) / sx
        zy = (y - muy) / sy
        dx = -norm.pdf(zx) * norm.cdf(zy) / sx
        dy = -norm.pdf(zy) * norm.cdf(zx) / sy
        return np.array([dx, dy, zx * dx, zy * dy])

    cost = BinnedNLL(w, (xe, ye), model, grad=model_grad)
    assert cost.ndata == np.prod(w.shape) - 1

    if use_grad:
        ref = numerical_cost_gradient(cost)
        assert_allclose(cost.grad(*truth), ref(*truth), rtol=1e-6)

    m = Minuit(cost, *truth, grad=use_grad)
    m.limits["sx", "sy"] = (0, None)
    m.migrad()
    assert m.valid
    assert_allclose(m.values, truth, atol=0.05)

    if use_grad:
        assert m.ngrad > 0
    else:
        assert m.ngrad == 0

    assert cost.ndata == np.prod(w.shape) - 1
    w2 = w.copy()
    w2[1, 1] += 1
    cost.n = w2
    assert cost(*m.values) > m.fval


def test_BinnedNLL_2D_with_zero_bins():
    truth = (0.1, 0.2, 0.3, 0.4)
    x, y = mvnorm(*truth).rvs(size=1000, random_state=1).T

    w, xe, ye = np.histogram2d(x, y, bins=(50, 100), range=((-5, 5), (-5, 5)))
    assert np.mean(w == 0) > 0.25

    def model(xy, mux, muy, sx, sy):
        return mvnorm(mux, muy, sx, sy).cdf(xy.T)

    cost = BinnedNLL(w, (xe, ye), model)
    m = Minuit(cost, *truth)
    m.limits["sx", "sy"] = (0, None)
    m.migrad()
    assert m.valid
    assert_allclose(m.values, truth, atol=0.05)


def test_BinnedNLL_mask():
    c = BinnedNLL(
        [5, 1000, 1], [0, 1, 2, 3], expon_cdf, grad=numerical_model_gradient(expon_cdf)
    )
    assert c.ndata == 2

    ref = numerical_cost_gradient(c)
    assert_allclose(c.grad(2), ref(2))

    c_unmasked = c(1)
    c.mask = np.arange(3) != 1
    assert c(1) < c_unmasked
    assert c.ndata == 1

    ref = numerical_cost_gradient(c)
    assert_allclose(c.grad(2), ref(2))


def test_BinnedNLL_inplace_edit():
    # in-place edits of the counts must be visible without calling a setter
    def cdf(x, a):
        return x**a

    def grad(x, a):
        return (x**a * np.log(x + 1e-300))[np.newaxis]

    c = BinnedNLL([1, 1], [0, 0.5, 1], cdf, grad=grad)
    assert c(1) == pytest.approx(0)
    c.n[:] = 2
    assert_allclose(c.prediction([1]), [2, 2])
    assert c(1) == pytest.approx(0)
    assert_allclose(c.grad(1), numerical_cost_gradient(c)(1.0), atol=1e-6)


def test_BinnedNLL_mask_grad_multipar():
    # regression test: the masked gradient renormalization correction must be
    # per-parameter; with >=2 parameters a scalar correction is wrong
    pytest.importorskip("jacobi")
    xe = np.linspace(-2, 2, 6)
    n = np.diff(norm_cdf(xe, 0.1, 1.2)) * 1000
    c = BinnedNLL(n, xe, norm_cdf, grad=numerical_model_gradient(norm_cdf))
    c.mask = np.arange(len(n)) != 2

    ref = numerical_cost_gradient(c)
    # evaluate away from the truth so the gradient is clearly non-zero
    for args in [(0.0, 1.0), (0.3, 0.8), (-0.2, 1.5)]:
        g = c.grad(*args)
        assert np.linalg.norm(g) > 1.0
        assert_allclose(g, ref(*args), rtol=1e-3)


def test_BinnedNLL_2D_mask_grad():
    # regression test: with a multi-dimensional histogram, the mask selects along
    # the first axis only, so the correction must sum over the remaining axes too
    pytest.importorskip("jacobi")
    truth = (0.1, 0.2, 0.9, 1.1)
    x, y = mvnorm(*truth).rvs(size=1000, random_state=1).T
    w, xe, ye = np.histogram2d(x, y, bins=(6, 5))

    def model(xy, mux, muy, sx, sy):
        return mvnorm(mux, muy, sx, sy).cdf(xy.T)

    c = BinnedNLL(w, (xe, ye), model, grad=numerical_model_gradient(model))
    c.mask = np.arange(len(w)) != 2

    ref = numerical_cost_gradient(c)
    args = (0.0, 0.1, 1.0, 1.0)
    g = c.grad(*args)
    assert np.linalg.norm(g) > 1.0
    assert_allclose(g, ref(*args), rtol=1e-3)


def test_BinnedNLL_properties():
    def cdf(x, a, b):
        return 0

    c = BinnedNLL([1], [1, 2], cdf)
    assert c.cdf is cdf
    with pytest.raises(AttributeError):
        c.cdf = None
    assert_equal(c.n, [1])
    assert_equal(c.xe, [1, 2])
    c.n = [2]
    assert_equal(c.n, [2])
    with pytest.raises(ValueError):
        c.n = [1, 2]


def test_BinnedNLL_visualize():
    pytest.importorskip("matplotlib")

    c = BinnedNLL([1, 2], [1, 2, 3], expon_cdf)

    c.visualize((1,))

    c.mask = np.array([False, True])
    c.visualize((1,))


def test_BinnedNLL_visualize_2D():
    pytest.importorskip("matplotlib")

    truth = (0.1, 0.2, 0.3, 0.4)
    x, y = mvnorm(*truth).rvs(size=10, random_state=1).T
    w, xe, ye = np.histogram2d(x, y, bins=(50, 100), range=((-5, 5), (-5, 5)))

    def model(xy, mux, muy, sx, sy):
        return mvnorm(mux, muy, sx, sy).cdf(xy.T)

    c = BinnedNLL(w, (xe, ye), model)

    c.visualize(truth)


def test_BinnedNLL_pickle():
    c = BinnedNLL([1], [1, 2], expon_cdf)
    b = pickle.dumps(c)
    c2 = pickle.loads(b)
    assert_equal(c.data, c2.data)


@pytest.mark.parametrize("use_pdf", ["approximate", "numerical"])
def test_BinnedNLL_with_pdf(use_pdf):
    if use_pdf == "numerical":
        pytest.importorskip("scipy")

    xe = np.array([0, 0.1, 0.2, 0.3])
    n = [1, 2, 3]
    c = BinnedNLL(n, xe, norm_pdf, use_pdf=use_pdf)

    par = [0.05, 1]
    ref = np.diff(norm_cdf(xe, *par)) * np.sum(n)
    assert_allclose(c.prediction(par), ref, rtol=1e-3)


def test_BinnedNLL_use_pdf_bad_value():
    with pytest.raises(ValueError):
        BinnedNLL([1, 2], [1, 2, 3], norm_pdf, use_pdf="foo")


@pytest.mark.parametrize("use_pdf", ["approximate", "numerical"])
def test_BinnedNLL_with_pdf_3D(use_pdf):
    xe = (np.array([0, 0.1]), np.array([0.1, 0.3, 0.4]), np.array([0, 0.1, 0.2, 0.3]))
    n = [[[1, 2, 3], [3, 4, 5]]]

    def pdf(r, mx, my, mz, sx, sy, sz):
        x, y, z = r
        return norm_pdf(x, mx, sx) * norm_pdf(y, my, sy) * norm_pdf(z, mz, sz)

    def cdf(r, mx, my, mz, sx, sy, sz):
        x, y, z = r
        return norm_cdf(x, mx, sx) * norm_cdf(y, my, sy) * norm_cdf(z, mz, sz)

    if use_pdf == "numerical":
        with pytest.raises(
            ValueError,
            match=(
                'use_pdf="numerical" is not supported for multidimensional histograms'
            ),
        ):
            BinnedNLL(n, xe, pdf, use_pdf=use_pdf)
    else:
        c1 = BinnedNLL(n, xe, pdf, use_pdf=use_pdf)
        c2 = BinnedNLL(n, xe, cdf)

        par = [0, 1, 2, 3, 4, 5]
        assert_allclose(c1.prediction(par), c2.prediction(par), rtol=1e-3)


@pytest.mark.parametrize("cost", (BinnedNLL, ExtendedBinnedNLL))
def test_binned_cost_with_pdf_approximate_2D(cost):
    # the pdf must receive points with shape (D, N), like the cdf; a non-square
    # histogram checks that the bin axes are not swapped
    xe = np.linspace(-1, 1, 21)
    ye = np.linspace(-1, 1, 11)
    n = np.ones((20, 10))
    scale = 1 if cost is BinnedNLL else np.sum(n)

    def cdf(xy, mux, muy):
        return scale * mvnorm(mux, muy, 0.2, 0.5).cdf(xy.T)

    def pdf(xy, mux, muy):
        assert xy.shape == (2, 200)
        return scale * mvnorm(mux, muy, 0.2, 0.5).pdf(xy.T)

    c1 = cost(n, (xe, ye), pdf, use_pdf="approximate")
    c2 = cost(n, (xe, ye), cdf)

    par = (0.1, -0.2)
    mu1 = c1.prediction(par)
    mu2 = c2.prediction(par)
    assert mu1.shape == (20, 10)
    assert_allclose(mu1, mu2, atol=0.02 * np.max(mu2))


@pytest.mark.parametrize("verbose", (0, 1))
@pytest.mark.parametrize("use_grad", (False, True))
def test_ExtendedBinnedNLL(binned, verbose, use_grad):
    mle = binned.mle
    cost = ExtendedBinnedNLL(
        binned.n,
        binned.xe,
        scaled_cdf,
        verbose=verbose,
        grad=numerical_model_gradient(scaled_cdf),
    )
    assert cost.ndata == len(binned.n)

    if use_grad:
        ref = numerical_cost_gradient(cost)
        assert_allclose(cost.grad(*mle), ref(*mle))

    m = Minuit(cost, n=mle.n, mu=0, sigma=1, grad=use_grad)
    m.limits["n"] = (0, None)
    m.limits["sigma"] = (0, None)
    m.migrad()
    assert m.valid
    # binning loses information compared to unbinned case
    assert_allclose(m.values, mle, rtol=0.15)
    assert m.errors["mu"] == pytest.approx(1000**-0.5, rel=0.05)
    assert m.ndof == len(binned.n) - 3

    assert_allclose(m.fmin.reduced_chi2, 1, 0.1)

    if use_grad:
        assert m.ngrad > 0
    else:
        assert m.ngrad == 0


def test_ExtendedBinnedNLL_name(binned):
    cost = ExtendedBinnedNLL(
        binned.n, binned.xe, scaled_cdf_nosig, name=("n", "mu", "sigma")
    )
    assert cost.ndata == len(binned.n)

    m = Minuit(cost, n=binned.mle.n, mu=0, sigma=1)
    m.limits["sigma"] = (0, None)
    m.migrad()
    assert m.valid
    assert m.parameters == ("n", "mu", "sigma")


@pytest.mark.parametrize("use_grad", (False, True))
def test_ExtendedBinnedNLL_weighted(use_grad):
    xe = np.array([0, 1, 10])
    n = np.diff(expon_cdf(xe, 1))
    m1 = Minuit(ExtendedBinnedNLL(n, xe, expon_cdf), 1)
    m1.migrad()
    assert_allclose(m1.values, (1,), rtol=1e-2)

    w = np.transpose((n, 4 * n))
    c = ExtendedBinnedNLL(w, xe, expon_cdf, grad=numerical_model_gradient(expon_cdf))
    if use_grad:
        ref = numerical_cost_gradient(c)
        assert_allclose(c.grad(1), ref(1), atol=1e-14)
        assert_allclose(c.grad(12), ref(12))
    m2 = Minuit(c, 1.1, grad=use_grad)
    m2.migrad()
    assert m2.valid
    assert_allclose(m2.values, (1,), rtol=1e-2)

    assert m2.errors[0] == pytest.approx(2 * m1.errors[0], rel=1e-2)

    if use_grad:
        assert m2.ngrad > 0
    else:
        assert m2.ngrad == 0


@pytest.mark.parametrize("use_grad", (False, True))
def test_ExtendedBinnedNLL_negative_weights(use_grad):
    n = [48.57881659, 7.39393075, -1.6026582, 2.56719152, 1.03007896]
    vn = [242.13921373, 46.13228182, 15.26273872, 6.26334277, 1.52360132]
    xe = [0.0, 1.41453733, 2.82907465, 4.24361198, 5.6581493, 7.07268663]

    w = np.transpose((n, vn))
    c = ExtendedBinnedNLL(w, xe, scaled_expon_cdf, grad=scaled_expon_cdf_grad)

    if use_grad:
        ref = numerical_cost_gradient(c)
        # the prediction underflows to zero in the tail bins, which makes the
        # numerical reference gradient inaccurate
        assert_allclose(c.grad(1, 0.1), ref(1, 0.1), rtol=1e-4)
        assert_allclose(c.grad(1, 1), ref(1, 1))
        assert_allclose(c.grad(2, 12), ref(2, 12))

    m2 = Minuit(c, 50, 1, grad=use_grad)
    m2.limits = (0, None)
    m2.migrad()
    assert m2.valid
    assert m2.values[0] == pytest.approx(65, abs=1)
    assert m2.values[1] == pytest.approx(1.3, abs=0.05)

    if use_grad:
        assert m2.ngrad > 0
    else:
        assert m2.ngrad == 0


def test_ExtendedBinnedNLL_bad_input():
    with pytest.raises(ValueError):
        ExtendedBinnedNLL([1], [1], lambda x, a: 0)


@pytest.mark.parametrize("use_grad", (False, True))
def test_ExtendedBinnedNLL_2D(use_grad):
    truth = (1.0, 0.1, 0.2, 0.3, 0.4)
    x, y = mvnorm(*truth[1:]).rvs(size=int(truth[0] * 100), random_state=1).T

    w, xe, ye = np.histogram2d(x, y, bins=(10, 20))

    def model(xy, n, mux, muy, sx, sy):
        return n * 100 * mvnorm(mux, muy, sx, sy).cdf(np.transpose(xy))

    cost = ExtendedBinnedNLL(w, (xe, ye), model, grad=numerical_model_gradient(model))
    assert cost.ndata == np.prod(w.shape)

    if use_grad:
        ref = numerical_cost_gradient(cost)
        assert_allclose(cost.grad(*truth), ref(*truth))

    m = Minuit(cost, *truth, grad=use_grad)
    m.limits["n", "sx", "sy"] = (0, None)
    m.migrad()
    assert m.valid
    assert_allclose(m.values, truth, atol=0.1)

    if use_grad:
        assert m.ngrad > 0
    else:
        assert m.ngrad == 0


def test_ExtendedBinnedNLL_3D():
    norm = pytest.importorskip("scipy.stats").norm

    truth = (1.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7)
    n = int(truth[0] * 10000)
    x, y = mvnorm(*truth[1:-2]).rvs(size=n).T
    z = norm(truth[-2], truth[-1]).rvs(size=n)

    w, edges = np.histogramdd((x, y, z), bins=(5, 10, 20))

    def model(xyz, n, mux, muy, sx, sy, muz, sz):
        *xy, z = xyz
        return (
            n
            * 10000
            * mvnorm(mux, muy, sx, sy).cdf(np.transpose(xy))
            * norm(muz, sz).cdf(z)
        )

    cost = ExtendedBinnedNLL(w, edges, model)
    assert cost.ndata == np.prod(w.shape)
    m = Minuit(cost, *truth)
    m.limits["n", "sx", "sy", "sz"] = (0, None)
    m.migrad()
    assert m.valid
    assert_allclose(m.values, truth, atol=0.05)


def test_ExtendedBinnedNLL_mask():
    c = ExtendedBinnedNLL(
        [1, 1000, 2], [0, 1, 2, 3], expon_cdf, grad=numerical_model_gradient(expon_cdf)
    )
    assert c.ndata == 3

    c_unmasked = c(2)
    c.mask = np.arange(3) != 1
    assert c(2) < c_unmasked
    assert c.ndata == 2

    ref = numerical_cost_gradient(c)
    assert_allclose(c.grad(2), ref(2))


def test_ExtendedBinnedNLL_properties():
    def cdf(x, a):
        return 0

    c = ExtendedBinnedNLL([1], [1, 2], cdf)
    assert c.scaled_cdf is cdf


def test_ExtendedBinnedNLL_visualize():
    pytest.importorskip("matplotlib")

    def model(x, s, slope):
        return s * expon_cdf(x, slope)

    c = ExtendedBinnedNLL([1], [1, 2], model)
    c.visualize((1, 2))


def test_ExtendedBinnedNLL_visualize_2D():
    pytest.importorskip("matplotlib")

    truth = (1.0, 0.1, 0.2, 0.3, 0.4)
    x, y = mvnorm(*truth[1:]).rvs(size=int(truth[0] * 1000), random_state=1).T

    w, xe, ye = np.histogram2d(x, y, bins=(10, 20))

    def model(xy, n, mux, muy, sx, sy):
        return n * 1000 * mvnorm(mux, muy, sx, sy).cdf(np.transpose(xy))

    c = ExtendedBinnedNLL(w, (xe, ye), model)

    c.visualize(truth)


def test_ExtendedBinnedNLL_pickle():
    c = ExtendedBinnedNLL([1], [1, 2], expon_cdf)
    c2 = pickle.loads(pickle.dumps(c))
    assert isinstance(c2, ExtendedBinnedNLL)
    assert_equal(c.data, c2.data)
    assert c2(1) == pytest.approx(c(1))


def test_ExtendedBinnedNLL_weighted_pulls():
    rng = np.random.default_rng(1)
    xe = np.linspace(0, 5, 500)
    p = np.diff(expon_cdf(xe, 2))
    m = p * 100000
    n = rng.poisson(m * 4) / 4
    nvar = m * 4 / 4**2
    w = np.transpose((n, nvar))
    c = ExtendedBinnedNLL(w, xe, lambda x, n, s: n * expon_cdf(x, s))
    m = Minuit(c, np.sum(n), 2)
    m.limits["n"] = (0.1, None)
    m.limits["s"] = (0.1, None)
    m.migrad()
    assert m.valid
    pulls = c.pulls(m.values)
    assert np.nanmean(pulls) == pytest.approx(0, abs=0.1)
    assert np.nanvar(pulls) == pytest.approx(1, abs=0.2)


@pytest.mark.parametrize("weighted", (False, True))
def test_ExtendedBinnedNLL_2D_mask_pulls_and_ndata(weighted):
    # a boolean mask of a 2D histogram has the shape of the histogram
    xe = np.linspace(-2, 2, 5)
    ye = np.linspace(-2, 2, 4)
    n = np.arange(1.0, 13.0).reshape(4, 3)
    data = np.stack([n, 0.5 * n], axis=-1) if weighted else n

    def model(xy, s):
        x, y = xy
        return s / ((1 + np.exp(-x)) * (1 + np.exp(-y)))

    c = ExtendedBinnedNLL(data, (xe, ye), model)
    mask = np.ones((4, 3), dtype=bool)
    mask[0, 0] = mask[2, 1] = False
    c.mask = mask

    assert c.ndata == 10
    pulls = c.pulls((80.0,))
    assert pulls.shape == (4, 3)
    assert np.all(np.isnan(pulls[~mask]))
    assert np.all(np.isfinite(pulls[mask]))


def test_Template_2D_mask_pulls():
    xe = np.linspace(0, 1, 4)
    ye = np.linspace(0, 1, 3)
    t1 = np.array([[5.0, 3.0], [2.0, 4.0], [1.0, 6.0]])
    t2 = np.array([[1.0, 2.0], [6.0, 3.0], [4.0, 2.0]])
    n = np.array([[7.0, 4.0], [9.0, 8.0], [5.0, 9.0]])
    c = Template(n, (xe, ye), (t1, t2))
    mask = np.ones((3, 2), dtype=bool)
    mask[1, 0] = False
    c.mask = mask

    assert c.ndata == 5
    pulls = c.pulls((20.0, 20.0))
    assert pulls.shape == (3, 2)
    assert np.isnan(pulls[1, 0])
    assert np.all(np.isfinite(pulls[mask]))


@pytest.mark.parametrize(
    "loss,use_grad",
    [
        ("linear", False),
        ("linear", True),
        ("soft_l1", False),
        ("soft_l1", True),
        (np.arctan, False),
    ],
)
@pytest.mark.parametrize("verbose", (0, 1))
def test_LeastSquares(loss, verbose, use_grad):
    rng = np.random.default_rng(1)

    x = np.linspace(0, 1, 1000)
    ye = 0.1
    y = rng.normal(2 * x + 1, ye)

    cost = LeastSquares(
        x,
        y,
        ye,
        line,
        loss=loss,
        verbose=verbose,
        grad=numerical_model_gradient(line),
    )
    assert cost.ndata == len(x)

    if use_grad:
        ref = numerical_cost_gradient(cost)
        assert_allclose(cost.grad(1, 2), ref(1, 2))

    m = Minuit(cost, a=0, b=0, grad=use_grad)
    m.migrad()
    assert_allclose(m.values, (1, 2), rtol=0.05)
    assert cost.loss == loss
    if loss != "linear":
        cost.loss = "linear"
        assert cost.loss != loss
    m.migrad()
    assert_allclose(m.values, (1, 2), rtol=0.05)
    assert m.ndof == len(x) - 2

    assert_allclose(m.fmin.reduced_chi2, 1, atol=5e-2)

    if use_grad:
        assert m.ngrad > 0
    else:
        assert m.ngrad == 0


@pytest.mark.parametrize(
    "x",
    (
        [0, 1, 2],
        [0.0, 1.0, 2.0],
        np.array([0, 1, 2]),
        np.array([0, 1, 2], dtype=np.float32),
        np.array([0, 1, 2], dtype=np.float64),
    ),
)
def test_LeastSquares_input_types(x):
    y = line(np.asarray(x), 1, 2)
    cost = LeastSquares(x, y, 1, line)
    assert_equal(cost.x, x)
    assert_equal(cost.y, y)
    assert cost(1, 2) == 0


@pytest.mark.parametrize(
    "dtype, exponent",
    [(np.float32, -80), (np.float32, 80), (np.float64, -600), (np.float64, 600)],
)
def test_LeastSquares_grad_rescaling(dtype, exponent):
    def model(x, a):
        return a * x

    def grad(x, a):
        return x[np.newaxis, :]

    scale = dtype(2.0**exponent)
    x = scale * np.array([1, 2], dtype=dtype)
    y = scale * np.array([3, 5], dtype=dtype)
    cost = LeastSquares(x, y, scale, model, grad=grad)

    # The cost is (3 - a)**2 + (5 - 2*a)**2 at every scale.
    assert_allclose(cost(2.0), 2.0)
    assert_allclose(cost.grad(2.0), [-6.0])


@pytest.mark.parametrize(
    "residual, expected, derivative",
    [(1e-10, 1e-20, -2e-10), (-1e160, 2e160, 2.0)],
)
def test_LeastSquares_soft_l1_extreme_residuals(residual, expected, derivative):
    def model(x, a):
        return np.full_like(x, a)

    def grad(x, a):
        return np.ones((1, len(x)))

    cost = LeastSquares([0.0], [residual], 1, model, loss="soft_l1", grad=grad)
    assert_allclose(cost(0.0), expected)
    assert_allclose(cost.grad(0.0), [derivative])


def test_LeastSquares_float16_model():
    # float16 exercises the NumPy fallback even on platforms without float128.
    def model(x, a):
        return (a * x).astype(np.float16)

    cost = LeastSquares([1.0], [4.0], 1, model)
    assert cost(1) == 9
    cost.loss = "soft_l1"
    assert_allclose(cost(1), 2 * (np.sqrt(10) - 1))
    assert cost(np.inf) == np.inf


def test_LeastSquares_name():
    rng = np.random.default_rng(1)

    x = np.linspace(0, 1, 1000)
    ye = 0.1
    y = rng.normal(2 * x + 1, ye)

    cost = LeastSquares(x, y, ye, line_nosig, name=("a", "b"))
    assert cost.ndata == len(x)

    m = Minuit(cost, a=0, b=0)
    assert m.parameters == ("a", "b")
    m.migrad()
    assert_allclose(m.values, (1, 2), rtol=0.05)


def test_LeastSquares_2D():
    def model(xy, a, b):
        x, y = xy
        return a * x + b * y

    x = np.array([1.0, 2.0, 3.0])
    y = np.array([4.0, 5.0, 6.0])
    f = model((x, y), 1.5, 0.2)
    fe = 1.5

    c = LeastSquares((x, y), f, fe, model, grad=numerical_model_gradient(model))
    assert c.ndata == 3

    ref = numerical_cost_gradient(c)
    assert_allclose(c.grad(1, 2), ref(1, 2))

    assert_equal(c.x, (x, y))
    assert_equal(c.y, f)
    assert_equal(c.yerror, fe)
    assert_allclose(c(1.5, 0.2), 0.0)
    assert_allclose(c(2.5, 0.2), np.sum(((f - 2.5 * x - 0.2 * y) / fe) ** 2))
    assert_allclose(c(1.5, 1.2), np.sum(((f - 1.5 * x - 1.2 * y) / fe) ** 2))

    c.y = 2 * f
    assert_equal(c.y, 2 * f)
    c.x = (y, x)
    assert_equal(c.x, (y, x))

    c.mask = [True, False, True]
    assert c.ndata == 2
    assert c(1.5, 0.2) == pytest.approx(
        np.sum(((2 * f - 1.5 * y - 0.2 * x) / fe)[::2] ** 2)
    )


def test_LeastSquares_3D():
    def model(xyz, a, b):
        x, y, z = xyz
        return a * x + b * y + a * b * z

    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([4.0, 5.0, 6.0, 7.0])
    z = np.array([7.0, 8.0, 9.0, 10.0])

    f = model((x, y, z), 1.5, 0.2)
    fe = 1.5

    c = LeastSquares((x, y, z), f, fe, model, grad=numerical_model_gradient(model))
    assert c.ndata == 4

    ref = numerical_cost_gradient(c)
    assert_allclose(c.grad(1, 2), ref(1, 2))

    assert_equal(c.x, (x, y, z))
    assert_equal(c.y, f)
    assert_equal(c.yerror, fe)
    assert_allclose(c(1.5, 0.2), 0.0)
    assert_allclose(
        c(2.5, 0.2), np.sum(((f - 2.5 * x - 0.2 * y - 2.5 * 0.2 * z) / fe) ** 2)
    )
    assert_allclose(
        c(1.5, 1.2), np.sum(((f - 1.5 * x - 1.2 * y - 1.5 * 1.2 * z) / fe) ** 2)
    )

    c.y = 2 * z
    assert_equal(c.y, 2 * z)
    c.x = (y, x, z)
    assert_equal(c.x, (y, x, z))


def test_LeastSquares_bad_input():
    with pytest.raises(ValueError, match="shape mismatch"):
        LeastSquares([1, 2], [], [1], lambda x, a: 0)

    with pytest.raises(ValueError, match="shape mismatch"):
        LeastSquares([1, 2], [3, 4, 5], [1], lambda x, a: 0)

    with pytest.raises(ValueError, match="unknown loss"):
        LeastSquares([1], [1], [1], lambda x, a: 0, loss="foo")

    with pytest.raises(ValueError, match="loss must be str or LossFunction"):
        LeastSquares([1], [1], [1], lambda x, a: 0, loss=[1, 2, 3])


@pytest.mark.parametrize("use_grad", (False, True))
def test_LeastSquares_mask(use_grad):
    c = LeastSquares(
        [1, 2, 3],
        [3, np.nan, 4],
        [1, 1, 1],
        lambda x, a: x + a,
        grad=lambda x, a: np.ones_like(x),
    )
    assert c.ndata == 3
    assert np.isnan(c(0))
    assert np.all(np.isnan(c.grad(1)))

    m = Minuit(c, 1, grad=use_grad)
    assert m.ndof == 2
    m.migrad()
    assert not m.valid

    c.mask = np.arange(3) != 1
    assert c.ndata == 2
    assert not np.isnan(c(0))
    assert not np.any(np.isnan(c.grad(0)))

    assert m.ndof == 1
    m.migrad()
    assert m.valid
    assert_equal(m.values, [1.5])


def test_LeastSquares_mask_2():
    c = LeastSquares([1, 2], [1, 5], 1, lambda x, a: a * x)
    assert c(2) == pytest.approx(2)
    c.mask = [False, True]
    assert c(2) == pytest.approx(1)
    c.x = [2, 2]
    c.y = [4, 4]
    c.yerror = [2, 2]
    assert c(2) == pytest.approx(0)
    assert c(1) == pytest.approx(1)


def test_LeastSquares_inplace_edit():
    # in-place edits of the data must be visible without calling a setter
    c = LeastSquares([1, 2], [1, 5], 1, lambda x, a: a * x)
    assert c(2) == pytest.approx(2)
    c.x[0] = 10
    assert c(2) == pytest.approx(19**2 + 1)
    c.data[1, 1] = 99
    assert c(2) == pytest.approx(19**2 + 95**2)
    c.yerror[:] = 2
    assert c(2) == pytest.approx((19**2 + 95**2) / 4)
    c.data = np.column_stack(([2, 4], [4, 8], [1, 1]))
    assert c(2) == pytest.approx(0)
    assert c(1) == pytest.approx(20)


def test_LeastSquares_properties():
    def model(x, a):
        return x + 2 * a

    c = LeastSquares(1, 2, 3, model)
    assert_equal(c.x, [1])
    assert_equal(c.y, [2])
    assert_equal(c.yerror, [3])
    assert c.model(1, 1) == model(1, 1)
    assert c.model(2, 3) == model(2, 3)
    with pytest.raises(AttributeError):
        c.model = model
    with pytest.raises(ValueError):
        c.x = [1, 2]
    with pytest.raises(ValueError):
        c.y = [1, 2]
    with pytest.raises(ValueError):
        c.yerror = [1, 2]


def test_LeastSquares_visualize():
    pytest.importorskip("matplotlib")

    c = LeastSquares([1, 2], [2, 3], 0.1, line)

    # auto-sampling
    (x, y, ye), (xm, _ym) = c.visualize((1, 2))
    assert_equal(x, (1, 2))
    assert_equal(y, (2, 3))
    assert_equal(ye, 0.1)
    assert len(xm) == 39
    # linear spacing
    (x, y, ye), (xm, _ym) = c.visualize((1, 2), model_points=10)
    assert len(xm) == 10
    assert_allclose(xm[1:] - xm[:-1], xm[1] - xm[0])
    # trigger use of log-spacing
    c = LeastSquares([1, 10, 100], [2, 3, 4], 0.1, line)
    (x, y, ye), (xm, _ym) = c.visualize((1, 2), model_points=10)
    assert len(xm) == 10
    assert_allclose(xm[1:] / xm[:-1], xm[1] / xm[0])
    # manual spacing
    (x, y, ye), (xm, _ym) = c.visualize((1, 2), model_points=np.linspace(1, 100))
    assert_equal(xm, np.linspace(1, 100))


def test_LeastSquares_visualize_unsorted():
    # make sure that xm uses max and min of x, not assuming x is sorted
    pytest.importorskip("matplotlib")

    c = LeastSquares([1, 0, 3, 2], [2, 1, 4, 3], 0.1, line)
    xm, _ = c.visualize((1, 1))[1]
    assert xm[0] == 0
    assert xm[-1] == 3


def test_LeastSquares_visualize_par_array():
    pytest.importorskip("matplotlib")

    def line(x, par):
        return par[0] + par[1] * x

    c = LeastSquares([1, 2], [2, 3], 0.1, line)

    c.visualize((1, 2))


def test_LeastSquares_visualize_2D():
    pytest.importorskip("matplotlib")

    c = LeastSquares([[1, 2], [2, 3]], [1, 2], 0.1, line)

    with pytest.raises(ValueError, match="not implemented for multi-dimensional"):
        c.visualize((1, 2))


def test_LeastSquares_pickle():
    c = LeastSquares([1, 2], [2, 3], 0.1, line)

    b = pickle.dumps(c)
    c2 = pickle.loads(b)
    assert_equal(c.data, c2.data)
    assert c.model is c2.model


def test_LeastSquares_pulls():
    c = LeastSquares([1, 2], [2, 3], 0.1, line)
    # pulls are zero for parameters 1, 1
    assert_equal(c.pulls((1, 1)), [0, 0])
    # correct slope but line offset by 1 with error 0.1 produces pulls [10, 10]
    assert_equal(c.pulls((0, 1)), [10, 10])
    c.mask = [True, False]
    assert_equal(c.pulls((0, 1)), [10, np.nan])


def test_LeastSquares_pulls_mask_index():
    # an index mask must mask the same bins as the equivalent boolean mask;
    # bitwise NOT of an index array would poison the wrong bins
    c = LeastSquares([1, 2, 3], [2, 3, 4], 0.1, line)
    c.mask = [0, 2]
    assert_equal(c.pulls((0, 1)), [10, np.nan, 10])


def test_LeastSquares_pulls_zero_error():
    # bins with zero error must yield NaN pulls, not +-inf, with or without a mask
    c = LeastSquares([1, 2, 3], [2, 3, 4], [0.1, 0.0, 0.1], line)
    p = c.pulls((0, 1))
    assert_equal(p, [10, np.nan, 10])
    c.mask = [True, True, True]
    p = c.pulls((0, 1))
    assert_equal(p, [10, np.nan, 10])


@pytest.mark.parametrize("use_grad", (False, True))
def test_CostSum_1(use_grad):
    def model1(x, a):
        return a + x

    def grad1(x, a):
        return np.ones((1, len(x)))

    def model2(x, b, a):
        return a + b * x

    def grad2(x, b, a):
        g = np.empty((2, len(x)))
        g[0] = x
        g[1] = 1
        return g

    def model3(x, c):
        return c * np.ones_like(x)

    def grad3(x, c):
        return np.ones((1, len(x)))

    lsq1 = LeastSquares(1, 2, 3, model1, grad=grad1)
    assert describe(lsq1) == ["a"]

    if use_grad:
        assert_allclose(lsq1.grad(2), numerical_cost_gradient(lsq1)(2))

    lsq2 = LeastSquares(1, 3, 4, model2, grad=grad2)
    assert describe(lsq2) == ["b", "a"]

    if use_grad:
        assert_allclose(lsq2.grad(2, 3), numerical_cost_gradient(lsq2)(2, 3))

    lsq3 = LeastSquares(1, 1, 1, model3, grad=grad3)
    assert describe(lsq3) == ["c"]

    if use_grad:
        assert_allclose(lsq3.grad(4), numerical_cost_gradient(lsq3)(4))

    lsq12 = lsq1 + lsq2
    assert lsq12._items == [lsq1, lsq2]
    assert isinstance(lsq12, CostSum)
    assert isinstance(lsq1, LeastSquares)
    assert isinstance(lsq2, LeastSquares)
    assert describe(lsq12) == ["a", "b"]
    assert lsq12.ndata == 2

    assert lsq12(1, 2) == lsq1(1) + lsq2(2, 1)

    if use_grad:
        a = 2
        b = 3
        ref = np.zeros(2)
        ref[0] += lsq1.grad(a)[0]
        ref[[1, 0]] += lsq2.grad(b, a)
        assert_allclose(lsq12.grad(a, b), ref)

    lsq121 = lsq12 + lsq1
    assert lsq121._items == [lsq1, lsq2, lsq1]
    assert describe(lsq121) == ["a", "b"]
    assert lsq121.ndata == 3

    if use_grad:
        a = 2
        b = 3
        ref = np.zeros(2)
        ref[0] += lsq1.grad(a)[0]
        ref[[1, 0]] += lsq2.grad(b, a)
        ref[0] += lsq1.grad(a)[0]
        assert_allclose(lsq121.grad(a, b), ref)

    lsq312 = lsq3 + lsq12
    assert lsq312._items == [lsq3, lsq1, lsq2]
    assert describe(lsq312) == ["c", "a", "b"]
    assert lsq312.ndata == 3

    if use_grad:
        a = 2
        b = 3
        c = 4
        ref = np.zeros(3)
        ref[0] += lsq3.grad(c)[0]
        ref[1] += lsq1.grad(a)[0]
        ref[[2, 1]] += lsq2.grad(b, a)
        assert_allclose(lsq312.grad(c, a, b), ref)

    lsq31212 = lsq312 + lsq12
    assert lsq31212._items == [lsq3, lsq1, lsq2, lsq1, lsq2]
    assert describe(lsq31212) == ["c", "a", "b"]
    assert lsq31212.ndata == 5

    if use_grad:
        a = 2
        b = 3
        c = 4
        ref = np.zeros(3)
        ref[:] += lsq312.grad(c, a, b)
        ref[1:] += lsq12.grad(a, b)
        assert_allclose(lsq31212.grad(c, a, b), ref)

    lsq31212 += lsq1
    assert lsq31212._items == [lsq3, lsq1, lsq2, lsq1, lsq2, lsq1]
    assert describe(lsq31212) == ["c", "a", "b"]
    assert lsq31212.ndata == 6

    m = Minuit(lsq12, a=0, b=0, grad=use_grad)
    m.migrad()
    assert m.parameters == ("a", "b")
    assert_allclose(m.values, (1, 2))
    assert_allclose(m.errors, (3, 5))
    assert_allclose(m.covariance, ((9, -9), (-9, 25)), atol=1e-10)

    if use_grad:
        assert m.ngrad > 0
    else:
        assert m.ngrad == 0


def test_CostSum_2():
    ref = NormalConstraint("a", 1, 2), NormalConstraint(("b", "a"), (1, 1), (2, 2))
    cs = ref[0] + ref[1]
    assert cs.ndata == 3
    assert isinstance(cs, Sequence)
    assert len(cs) == 2
    assert cs[0] is ref[0]
    assert cs[1] is ref[1]
    for c, r in zip(cs, ref, strict=True):
        assert c is r
    assert cs.index(ref[0]) == 0
    assert cs.index(ref[1]) == 1
    assert cs.count(ref[0]) == 1


def test_CostSum_3():
    def line_np(x, par):
        return par[0] + par[1] * x

    lsq = LeastSquares([1, 2, 3], [3, 4, 5], 1, line_np)
    con = NormalConstraint("par", (1, 1), (1, 1))
    cs = sum([lsq, con])
    assert cs((1, 1)) == lsq((1, 1)) + con((1, 1))

    cs = 1.5 + lsq + con
    assert cs((1, 1)) == lsq((1, 1)) + con((1, 1)) + 1.5


def test_CostSum_4():
    pytest.importorskip("scipy.special")

    t = Template([1, 2], [1, 2, 3], [[1, 1], [0, 1]], method="asy")
    assert t.errordef == Minuit.LIKELIHOOD

    m1 = Minuit(t, 1, 1)
    m1.migrad()

    cs = CostSum(t)
    assert cs.errordef == Minuit.LEAST_SQUARES

    m2 = Minuit(cs, 1, 1)
    m2.migrad()

    assert_allclose(m1.errors, m2.errors)


def fumili_case(name):
    # Return a cost function, starting values, and limits.
    rng = np.random.default_rng(1)
    x = rng.normal(1, 2, size=1000)
    n, xe = np.histogram(x, bins=30, range=(-6, 8))
    mask = np.arange(len(n)) != 3
    n2 = np.histogram2d(x, x + rng.normal(size=1000), bins=(8, 7))
    lx = np.linspace(0, 1, 20)
    ly = 2 * np.exp(-3 * lx) + rng.normal(0, 0.1, size=20)
    t = [np.histogram(rng.normal(m, 1, size=1000), bins=xe)[0] for m in (-1, 3)]
    nt = rng.poisson(0.5 * t[0] + 0.3 * t[1])

    def model(x, a, b):
        return a * np.exp(-b * x)

    def model_grad(x, a, b):
        e = np.exp(-b * x)
        return np.array([e, -a * x * e])

    def scaled_pdf(x, n, mu, sigma):
        return n, n * norm_pdf(x, mu, sigma)

    def scaled_cdf(x, n, mu, sigma):
        return n * norm_cdf(x, mu, sigma)

    def scaled_cdf_2d(xy, n, mu, sigma):
        return n * norm_cdf(xy[0], mu, sigma) * norm_cdf(xy[1], mu, sigma)

    norm2 = [900, 0.5, 1.5]
    pos2 = {"sigma": (0.1, None)}
    weighted = np.transpose((2 * n, 4 * n))
    lsq = LeastSquares(lx, ly, 0.1, model, grad=model_grad)
    pdf_grad = numerical_model_gradient
    match name:
        case "linear":
            return lsq, [1, 1], {}
        case "linear numerical":
            return LeastSquares(lx, ly, 0.1, model), [1, 1], {}
        case "soft_l1":
            c = LeastSquares(lx, ly, 0.1, model, grad=model_grad, loss="soft_l1")
            return c, [1, 1], {}
        case "unbinned":
            return UnbinnedNLL(x, norm_pdf), norm2[1:], pos2
        case "unbinned grad":
            c = UnbinnedNLL(x, norm_pdf, grad=pdf_grad(norm_pdf))
            return c, norm2[1:], pos2
        case "unbinned log":
            return UnbinnedNLL(x, norm_logpdf, log=True), norm2[1:], pos2
        case "extended unbinned":
            return ExtendedUnbinnedNLL(x, scaled_pdf), norm2, pos2
        case "extended unbinned grad":
            g = numerical_extended_model_gradient(scaled_pdf)
            return ExtendedUnbinnedNLL(x, scaled_pdf, grad=g), norm2, pos2
        case "binned":
            return BinnedNLL(n, xe, norm_cdf), norm2[1:], pos2
        case "binned mask grad":
            c = BinnedNLL(n, xe, norm_cdf, grad=pdf_grad(norm_cdf))
            c.mask = mask
            return c, norm2[1:], pos2
        case "binned weighted":
            c = BinnedNLL(weighted, xe, norm_cdf, grad=pdf_grad(norm_cdf))
            return c, norm2[1:], pos2
        case "extended binned":
            return ExtendedBinnedNLL(n, xe, scaled_cdf), norm2, pos2
        case "extended binned weighted mask grad":
            c = ExtendedBinnedNLL(weighted, xe, scaled_cdf, grad=pdf_grad(scaled_cdf))
            c.mask = mask
            return c, [1800, 0.5, 1.5], pos2
        case "extended binned 2D":
            c = ExtendedBinnedNLL(n2[0], n2[1:], scaled_cdf_2d)
            return c, [900, 0.8, 2], pos2
        case "template da" | "template jsc" | "template asy":
            c = Template(nt, xe, t, method=name.split()[1])
            return c, [400, 400], {}
        case "template model":
            c = Template(nt, xe, (t[0], scaled_cdf))
            return c, [400, 300, 3, 1], {"x1_n": (0, None), "x1_sigma": (0.1, None)}
        case "sum":
            c = lsq + 1.5 + NormalConstraint("a", 2, 0.1)
            c += NormalConstraint(("b", "a"), (3, 2), ((1, 0.1), (0.1, 1)))
            return c + Template(nt, xe, t, method="asy", name=("a", "c")), [1, 1, 1], {}


FUMILI_CASES = (
    "linear",
    "linear numerical",
    "soft_l1",
    "unbinned",
    "unbinned grad",
    "unbinned log",
    "extended unbinned",
    "extended unbinned grad",
    "binned",
    "binned mask grad",
    "binned weighted",
    "extended binned",
    "extended binned weighted mask grad",
    "extended binned 2D",
    "template da",
    "template jsc",
    "template asy",
    "template model",
    "sum",
)


@pytest.mark.parametrize("name", FUMILI_CASES)
def test_fumili_derivatives(name):
    pytest.importorskip("scipy")
    c, start, _ = fumili_case(name)
    x = np.array(start, dtype=float)
    points = c._points(tuple(x))
    assert c._total(points) == pytest.approx(c(*x), rel=1e-12)
    g, h = c._linearize(tuple(x), points, 1e-8 * x)
    # the gradient is exact, the Hessian is approximate and never indefinite
    assert_allclose(g, numerical_cost_gradient(c)(*x), rtol=1e-4, atol=1e-3)
    assert_equal(h, h.T)
    assert np.all(np.linalg.eigvalsh(h) > 0)


@pytest.mark.parametrize("name", FUMILI_CASES)
def test_fumili_agrees_with_migrad(name):
    pytest.importorskip("scipy")
    c, start, limits = fumili_case(name)
    m = Minuit(c, *start)
    for key, lim in limits.items():
        m.limits[key] = lim
    ref = Minuit(c, *start)
    ref.limits = m.limits
    ref.migrad()
    m.fumili()
    assert m.valid
    assert m.fmin.algorithm == "Fumili"
    assert m.fval == pytest.approx(ref.fval, abs=1e-3)
    err = np.array(ref.errors)
    assert_allclose(m.values / err, ref.values / err, atol=0.05)
    assert_allclose(m.errors, err, rtol=0.05)


def test_CostSum_visualize():
    pytest.importorskip("matplotlib")

    lsq = LeastSquares([1, 2, 3], [3, 4, 5], 1, line)
    con = NormalConstraint(("a", "b"), (1, 1), (1, 1))
    c = lsq + con + 1
    c.visualize((1, 2))


def test_CostSum_visualize_single_component():
    # regression test: a CostSum with exactly one visualizable component must
    # not crash; subplots(1, 1) returns a bare Axes unless squeeze=False
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt

    c = UnbinnedNLL([1.0, 2.0, 3.0], norm_pdf) + 10.0
    plt.figure()
    c.visualize((0.0, 1.0))
    plt.close("all")


def test_NormalConstraint_1():
    c1 = NormalConstraint("a", 1, 1.5)
    c2 = NormalConstraint(("a", "b"), (1, 2), (3, 4))
    c3 = NormalConstraint(("a", "b"), (1, 2), ((1, 0.5), (0.5, 4)))

    assert describe(c1) == ["a"]
    assert describe(c2) == ["a", "b"]
    assert describe(c3) == ["a", "b"]
    assert c1.ndata == 1
    assert c2.ndata == 2
    assert c3.ndata == 2
    assert c1.has_grad
    assert c2.has_grad
    assert c3.has_grad
    assert c1.value == 1
    assert_equal(c1.covariance, [1.5**2])
    assert_equal(c2.value, (1, 2))
    assert_equal(c2.covariance, (9, 16))
    assert_equal(c3.value, (1, 2))
    assert_equal(c3.covariance, ((1, 0.5), (0.5, 4)))

    assert_allclose(c1(1), 0)
    assert_allclose(c1(1 + 1.5), 1)
    assert_allclose(c1(1 - 1.5), 1)

    assert_allclose(c2(1, 2), 0)
    assert_allclose(c2(1 + 3, 2), 1)
    assert_allclose(c2(1 - 3, 2), 1)
    assert_allclose(c2(1, 2 + 4), 1)
    assert_allclose(c2(1, 2 - 4), 1)

    def ref(x, y):
        d = np.subtract((x, y), (1, 2))
        c = ((1, 0.5), (0.5, 4))
        cinv = np.linalg.inv(c)
        return d.T @ cinv @ d

    assert_allclose(c3(1, 2), 0)
    assert_allclose(c3(2, 2), ref(2, 2))
    assert_allclose(c3(3, 4), ref(3, 4))
    assert_allclose(c3(-1, -2), ref(-1, -2))

    ref = numerical_cost_gradient(c1)
    assert_allclose(c1.grad(1), [0])
    assert_allclose(c1.grad(2), ref(2))
    assert_allclose(c1.grad(-2), ref(-2))

    ref = numerical_cost_gradient(c2)
    assert_allclose(c2.grad(1, 2), [0, 0])
    assert_allclose(c2.grad(2, 3), ref(2, 3))
    assert_allclose(c2.grad(-2, -4), ref(-2, -4))

    ref = numerical_cost_gradient(c3)
    assert_allclose(c3.grad(1, 2), [0, 0])
    assert_allclose(c3.grad(2, 3), ref(2, 3))
    assert_allclose(c3.grad(-2, -4), ref(-2, -4))

    c1.value = 2
    c1.covariance = 4
    assert_equal(c1.value, 2)
    assert_equal(c1.covariance, 4)
    assert_allclose(c1(2), 0)
    assert_allclose(c1(4), 1)
    assert_allclose(c1(0), 1)

    c2.value = (2, 3)
    c2.covariance = (1, 4)
    assert_equal(c2.value, (2, 3))
    assert_equal(c2.covariance, (1, 4))
    assert_allclose(c2(2, 3), 0)
    assert_allclose(c2(1, 3), 1)
    assert_allclose(c2(2, 5), 1)

    c3.value = (2, 3)
    c3.covariance = [(4, 1), (1, 5)]
    assert_equal(c3.value, (2, 3))
    assert_equal(c3.covariance, [(4, 1), (1, 5)])

    def ref(x, y):
        d = np.subtract((x, y), (2, 3))
        c = ((4, 1), (1, 5))
        cinv = np.linalg.inv(c)
        return d.T @ cinv @ d

    assert_allclose(c3(2, 3), 0)
    assert_allclose(c3(1, 3), ref(1, 3))
    assert_allclose(c3(2, 5), ref(2, 5))


@pytest.mark.parametrize("use_grad", (False, True))
def test_NormalConstraint_2(use_grad):
    c1 = NormalConstraint("a", 1, 1)
    c2 = c1 + NormalConstraint("a", 1, 0.1)

    m = Minuit(c1, 0, grad=use_grad)
    m.migrad()
    if use_grad:
        assert m.ngrad > 0
    assert_allclose(m.values, (1,), atol=1e-2)
    assert_allclose(m.errors, (1,), rtol=1e-2)

    m = Minuit(c2, 0, grad=use_grad)
    m.migrad()
    if use_grad:
        assert m.ngrad > 0
    assert_allclose(m.values, (1,), atol=1e-2)
    assert_allclose(m.errors, (0.1,), rtol=1e-2)


def test_NormalConstraint_3():
    lsq1 = NormalConstraint(("a", "b"), (1, 2), (2, 2))
    lsq2 = lsq1 + NormalConstraint("b", 2, 0.1) + NormalConstraint("a", 1, 0.01)
    sa = 0.1
    sb = 0.02
    rho = 0.5
    cov = ((sa**2, rho * sa * sb), (rho * sa * sb, sb**2))
    lsq3 = lsq1 + NormalConstraint(("a", "b"), (1, 2), cov)
    assert describe(lsq1) == ["a", "b"]
    assert describe(lsq2) == ["a", "b"]
    assert describe(lsq3) == ["a", "b"]
    assert lsq1.ndata == 2
    assert lsq2.ndata == 4

    m = Minuit(lsq1, 0, 0)
    m.migrad()
    assert_allclose(m.values, (1, 2), atol=1e-3)
    assert_allclose(m.errors, (2, 2), rtol=1e-3)

    m = Minuit(lsq2, 0, 0)
    m.migrad()
    assert_allclose(m.values, (1, 2), atol=1e-3)
    assert_allclose(m.errors, (0.01, 0.1), rtol=1e-2)

    m = Minuit(lsq3, 0, 0)
    m.migrad()
    assert_allclose(m.values, (1, 2), atol=1e-3)
    assert_allclose(m.errors, (sa, sb), rtol=1e-2)
    assert_allclose(m.covariance, cov, rtol=1e-2)


def test_NormalConstraint_visualize():
    pytest.importorskip("matplotlib")

    c = NormalConstraint(("a", "b"), (1, 2), (3, 4))
    c.visualize((1, 2))

    c = NormalConstraint(("a", "b"), (1, 2), np.eye(2))
    c.visualize((1, 2))


@pytest.mark.parametrize("args", [(1,), (1, 2, 3)])
def test_NormalConstraint_visualize_wrong_number_of_args(args):
    pytest.importorskip("matplotlib")

    c = NormalConstraint(("a", "b"), (1, 2), (3, 4))
    with pytest.raises(ValueError, match="zip"):
        c.visualize(args)


def test_NormalConstraint_pickle():
    c = NormalConstraint(("a", "b"), (1, 2), (3, 4))
    b = pickle.dumps(c)
    c2 = pickle.loads(b)
    assert describe(c) == describe(c2) and describe(c) == ["a", "b"]
    assert_equal(c.value, c2.value)
    assert_equal(c.covariance, c2.covariance)


@pytest.mark.parametrize("initial_full", (False, True))
@pytest.mark.parametrize("target_full", (False, True))
@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_NormalConstraint_covariance_representation(initial_full, target_full, dtype):
    initial = np.array([[4.0, 1.0], [1.0, 9.0]]) if initial_full else [2.0, 3.0]
    target = np.array([[2.0, 0.5], [0.5, 3.0]]) if target_full else np.array([2.0, 3.0])
    c = NormalConstraint(("a", "b"), [1.0, 2.0], np.asarray(initial, dtype=dtype))
    previous = c.covariance
    original = target.copy()
    c.covariance = target
    expected_cov = target if target_full else np.diag(target)
    precision = np.linalg.inv(expected_cov)
    delta = np.array([2.0, -1.0])
    values = [1.0, 2.0] + delta
    assert_allclose(c(*values), delta @ precision @ delta)
    assert_allclose(c.grad(*values), 2 * precision @ delta)
    assert_equal(c.covariance, target)
    assert c.covariance.dtype == dtype
    if initial_full == target_full:
        assert c.covariance is previous
    assert_equal(target, original)
    target[...] = 99
    assert_equal(c.covariance, original)


@pytest.mark.parametrize("error", [(1.0, 2.0), [[1.0, 0.5], [0.5, 4.0]]])
def test_NormalConstraint_vector_argument(error):
    cost = NormalConstraint("par", (1.0, 2.0), error)
    ref = NormalConstraint(("a", "b"), (1.0, 2.0), error)
    # the two components are at different distances, so swapped ones would show
    point = (1.5, 3.0)
    assert_allclose(cost(point), ref(*point))
    assert cost.grad(point).shape == (2,)
    assert_allclose(cost.grad(point), ref.grad(*point))


def test_NormalConstraint_covariance_broadcast_and_failed_assignment():
    c = NormalConstraint(("a", "b"), [1.0, 2.0], [2.0, 3.0])
    c.covariance = 4
    assert_equal(c.covariance, [4, 4])
    c.covariance = [[2.0, 0.5], [0.5, 3.0]]
    cov = c.covariance.copy()
    value = c(3, 1)
    grad = c.grad(3, 1)
    for invalid in (np.ones((3, 3)), np.ones((2, 2, 2)), [[1, 1], [1, 1]]):
        with pytest.raises(ValueError):
            c.covariance = invalid
        assert_equal(c.covariance, cov)
        assert_allclose(c(3, 1), value)
        assert_allclose(c.grad(3, 1), grad)


def test_NormalConstraint_does_not_modify_inputs():
    value = np.array([1.0, 2.0])
    error = np.array([3.0, 4.0])

    c = NormalConstraint(("a", "b"), value, error)
    assert_equal(value, [1.0, 2.0])
    assert_equal(error, [3.0, 4.0])

    c.value = [5.0, 6.0]
    c.covariance = [7.0, 8.0]
    assert_equal(value, [1.0, 2.0])
    assert_equal(error, [3.0, 4.0])


def test_NormalConstraint_does_not_modify_inputs_2d():
    value = np.array([1.0, 2.0])
    cov = 2 * np.eye(2)

    c = NormalConstraint(("a", "b"), value, cov)
    assert_equal(cov, 2 * np.eye(2))

    c.covariance = 3 * np.eye(2)
    assert_equal(value, [1.0, 2.0])
    assert_equal(cov, 2 * np.eye(2))


def test_UnbinnedNLL_does_not_modify_inputs():
    x = np.array([1.0, 2.0, 3.0])

    c = UnbinnedNLL(x, norm_pdf)
    assert_equal(x, [1.0, 2.0, 3.0])

    c.data = [4.0, 5.0, 6.0]
    assert_equal(x, [1.0, 2.0, 3.0])


@pytest.mark.parametrize("Cost", (BinnedNLL, ExtendedBinnedNLL))
def test_BinnedNLL_does_not_modify_inputs(Cost):
    n = np.array([1.0, 2.0])
    xe = np.array([0.0, 1.0, 2.0])

    c = Cost(n, xe, norm_cdf)
    assert_equal(n, [1.0, 2.0])

    c.n = [3.0, 4.0]
    assert_equal(n, [1.0, 2.0])
    assert_equal(xe, [0.0, 1.0, 2.0])


def test_model_wrong_shape_int_output():
    # a model that returns an integer sequence with the wrong shape must still
    # raise the shape error instead of slipping through the float early-return
    def model(x, a):
        return [1, 2]

    c = LeastSquares([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1.0, model)
    msg = r"output of model has shape \(2,\), but \(3,\) is required"
    with pytest.warns(PerformanceWarning), pytest.raises(ValueError, match=msg):
        c(1)


def test_model_scalar_output():
    # see item 40 in #1192: a scalar is not broadcast and the message says why
    def model(x, a):
        return 1.0

    for c, n in (
        (LeastSquares([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1.0, model), 3),
        (UnbinnedNLL([1.0, 2.0, 3.0], model), 3),
        (BinnedNLL([1, 2, 3], [0, 1, 2, 3], model), 4),
        (ExtendedBinnedNLL([1, 2, 3], [0, 1, 2, 3], model), 4),
    ):
        msg = rf"output of model has shape \(\), but \({n},\) is required"
        with pytest.warns(PerformanceWarning), pytest.raises(ValueError, match=msg):
            c(1)


def test_NormalConstraint_bad_input_1():
    with pytest.raises(ValueError, match="scalar or one-dimensional"):
        NormalConstraint("par", [[[1, 2]]], np.eye(2))


def test_NormalConstraint_bad_input_2():
    with pytest.raises(ValueError, match="not match size of args"):
        NormalConstraint(["a", "b", "c"], [1, 2], np.eye(2))


def test_NormalConstraint_bad_input_3():
    with pytest.raises(ValueError, match="size of error does not match size of value"):
        NormalConstraint(["a", "b"], [1, 2], np.eye(3))


def test_NormalConstraint_bad_input_4():
    with pytest.raises(ValueError, match="positive definite"):
        NormalConstraint(["a", "b"], [1, 2], [[1, 1], [1, 1]])


def test_NormalConstraint_bad_input_5():
    n = NormalConstraint(["a", "b"], [1, 2], [[1, 0], [0, 1]])

    with pytest.raises(ValueError, match="positive definite"):
        n.covariance = [[1, 1], [1, 1]]


def test_NormalConstraint_bad_input_6():
    with pytest.raises(ValueError, match="cannot have more than two dimensions"):
        NormalConstraint(["a", "b"], [1, 2], np.ones((2, 2, 2)))


dtypes_to_test = [np.float32]
if hasattr(np, "float128"):  # not available on all platforms
    dtypes_to_test.append(np.float128)


@pytest.mark.parametrize("mu_dtype", [None, np.float64])
@pytest.mark.parametrize("dtype, count", [(np.uint8, 250), (np.int16, 32722)])
def test_poisson_chi2_small_integer_dtypes(dtype, count, mu_dtype):
    n = np.array([count], dtype=dtype)
    mu = np.array([count + 1], dtype=mu_dtype or dtype)
    expected = 2 * (1 - count * np.log1p(1 / count))
    assert_allclose(poisson_chi2(n, mu), expected, atol=1e-9)


def test_chi2_two_dimensional_input():
    from iminuit.cost import chi2

    assert chi2([1, 2], [1, 1], [0, 0]) == 5
    with pytest.raises(ValueError, match="one-dimensional, but has 2 dimensions"):
        chi2([[1, 2]], [[1, 1]], [[0, 0]])


def test_multinomial_chi2():
    zero = np.array(0)
    one = np.array(1)

    assert multinomial_chi2(zero, zero) == 0
    assert multinomial_chi2(zero, one) == 0
    assert multinomial_chi2(one, zero) == 0
    n = np.array([(0.0, 0.0)])
    assert_allclose(multinomial_chi2(n, zero), 0)
    assert_allclose(multinomial_chi2(n, one), 0)


@pytest.mark.skipif(
    not hasattr(np, "float128"), reason="float128 not available on all platforms"
)
def test_model_float128():
    def model(x, a):
        x = x.astype(np.float128)
        return a + x

    for cost in (
        UnbinnedNLL([1], model),
        ExtendedUnbinnedNLL([1], lambda x, a: (1, model(x, a))),
        BinnedNLL([1], [1, 2], model),
        BinnedNLL([[1, 1]], [1, 2], model),
        ExtendedBinnedNLL([1], [1, 2], model),
        ExtendedBinnedNLL([[1, 1]], [1, 2], model),
        LeastSquares([1.0], [2.0], [3.0], model),
        LeastSquares([1.0], [2.0], [3.0], model, loss="soft_l1"),
    ):
        assert cost(1).dtype == np.float128

        Minuit(cost, a=0).migrad()  # should not raise


def test_model_performance_warning():
    def model(x, a):
        return [0 for xi in x]

    with pytest.warns(PerformanceWarning):
        BinnedNLL([1], [1.0, 2.0], model)(1)

    with pytest.warns(PerformanceWarning):
        ExtendedBinnedNLL([1], [1.0, 2.0], model)(1)

    with pytest.warns(PerformanceWarning):
        UnbinnedNLL([1], model)(1)

    with pytest.warns(PerformanceWarning):
        ExtendedUnbinnedNLL([1], lambda x, a: (1, model(x, a)))(1)


@pytest.mark.parametrize("cls", (BinnedNLL, ExtendedBinnedNLL))
def test_update_data_with_mask(cls):
    xe = np.arange(0, 4)
    nx = np.diff(expon_cdf(xe, 1))
    nx[0] += 1
    c = cls(nx.copy(), xe, expon_cdf)

    c.mask = [False, True, True]
    assert c(1) == 0
    nx[0] += 1
    c.n = nx
    assert c(1) == 0
    nx[1] += 1
    c.n = nx
    assert c(1) != 0
    nx[0] -= 2
    c.mask = (True, False, True)
    c.n = nx
    assert c(1) == 0


@pytest.mark.parametrize("method", ("jsc", "asy", "da"))
def test_Template(method):
    if method == "asy":
        pytest.importorskip("scipy.special")

    xe = np.array([0, 1, 2, 3])
    t = np.array([[1, 1, 0], [0, 1, 3]])
    n = t[0] + t[1]

    c = Template(n, xe, t, method=method)
    assert c.has_grad
    m = Minuit(c, 1, 1)
    assert m.limits[0] == (0, np.inf)
    assert m.limits[1] == (0, np.inf)
    m.migrad()
    assert m.valid
    assert m.ngrad > 0
    assert m.ndof == 1
    if method == "asy":
        assert c.errordef == 0.5
        assert_equal(m.fmin.reduced_chi2, np.nan)
        # asy produces values far away from truth in this case
        assert_allclose(m.values, [1, 3], atol=0.2)
    else:
        assert c.errordef == 1.0
        assert_allclose(m.fval, 0, atol=1e-4)
        assert_allclose(m.fmin.reduced_chi2, 0, atol=1e-5)
        assert_allclose(m.values, [2, 4], atol=1e-2)


@pytest.mark.parametrize(
    "template",
    (
        (np.array([1.0, 1.0, 0.0]), np.array([0.0, 1.0, 3.0])),
        (
            np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]),
            np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]]),
        ),
    ),
)
def test_Template_does_not_modify_inputs(template):
    from copy import deepcopy

    xe = np.array([0, 1, 2, 3])
    template_copy = deepcopy(template)
    n = template[0] + template[1]

    Template(n, xe, template, method="da")
    assert_equal(template, template_copy)


def generate(rng, nmc, truth, bins, tf=1, df=1):
    stats = pytest.importorskip("scipy.stats")
    xe = np.linspace(0, 2, bins + 1)
    b = np.diff(stats.truncexpon(1, 0, 2).cdf(xe))
    s = np.diff(stats.norm(1, 0.1).cdf(xe))
    n = b * truth[0] + s * truth[1]
    t = b * nmc, s * nmc
    if rng is not None:
        n = rng.poisson(n / df) * df
        if df != 1:
            n = np.transpose((n, n * df))
        t = [rng.poisson(ti / tf) * tf for ti in t]
        if tf != 1:
            t = [np.transpose((tj, tj * tf)) for tj in t]
    return n, xe, np.array(t)


@pytest.mark.parametrize("method", ("jsc", "asy", "da"))
@pytest.mark.parametrize("with_mask", (False, True))
@pytest.mark.parametrize("weighted_data", (False, True))
def test_Template_weighted(method, with_mask, weighted_data):
    rng = np.random.default_rng(1)
    truth = 750, 250
    z = []
    rng = np.random.default_rng(1)
    for _ in range(100):
        ni, xe, ti = generate(rng, 400, truth, 15, 1.5, 1.5 if weighted_data else 1)
        c = Template(ni, xe, ti, method=method)
        if with_mask:
            cx = 0.5 * (xe[1:] + xe[:-1])
            c.mask = cx != 1.5
        m = Minuit(c, *truth)
        m.limits = (0, None)
        m.strategy = 0
        for _ in range(10):
            m.migrad(iterate=1)
            m.hesse()
            if m.valid and m.accurate:
                break
        assert m.valid
        z.append((m.values[1] - truth[1]) / m.errors[1])
    assert_allclose(np.mean(z), 0, atol=0.3)
    assert_allclose(np.std(z), 1, rtol=0.1)


@pytest.mark.parametrize("method", ("jsc", "da", "asy"))
@pytest.mark.parametrize("weighted", (False, True))
def test_Template_grad(method, weighted):
    if method == "asy":
        pytest.importorskip("scipy.special")
    xe = np.arange(4)
    n = np.array([3, 0, 7])
    t = np.array([[8, 2, 0], [1, 5, 6]])
    if weighted:
        n = np.stack((n, [6, 0, 5]), axis=-1)
        t = np.stack((t, [[3, 9, 0], [2, 7, 4]]), axis=-1)
    c = Template(n, xe, t, method=method)
    ref = numerical_cost_gradient(c)
    for mask in (None, [2, 0], [False, False, False]):
        c.mask = mask
        assert_allclose(c.grad(4, 9), ref(4, 9), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("method", ("jsc", "da", "asy"))
def test_Template_grad_2D(method):
    if method == "asy":
        pytest.importorskip("scipy.special")
    edges = np.arange(3)
    c = Template(
        [[5, 0], [3, 9]],
        (edges, edges),
        [np.array([[2, 0], [4, 1]]), np.array([[1, 0], [0, 3]])],
        method=method,
    )
    ref = numerical_cost_gradient(c)
    for mask in (None, [True, False], [[True, False], [True, True]]):
        c.mask = mask
        assert_allclose(c.grad(4, 9), ref(4, 9), rtol=1e-6, atol=1e-8)


def test_Template_grad_asy_zero_variance():
    pytest.importorskip("scipy.special")
    c = Template([5, 3], [0, 1, 2], [[[2, 0], [4, 3]]], method="asy")
    assert_allclose(c.grad(8), numerical_cost_gradient(c)(8), rtol=1e-6)


@pytest.mark.parametrize("method", ("jsc", "da", "asy"))
@pytest.mark.parametrize("weighted", (False, True))
def test_Template_grad_zero_yield(method, weighted):
    if method == "asy":
        pytest.importorskip("scipy.special")
    # the second bin is empty and has zero expectation when the second yield is zero
    n = np.array([4, 0, 6])
    t = np.array([[2, 0, 1], [0, 3, 1]])
    if weighted:
        n = np.stack((n, [7, 0, 5]), axis=-1)
        t = np.stack((t, [[3, 0, 2], [0, 7, 4]]), axis=-1)
    c = Template(n, np.arange(4), t, method=method)
    x = np.array([5.0, 0.0])
    h = 1e-7
    # central differences would use negative yields
    ref = [(c(*(x + h * e)) - c(*x)) / h for e in np.eye(2)]
    assert_allclose(c.grad(*x), ref, rtol=1e-4)


def test_Template_grad_negative_data():
    c = Template([[-2, 2], [10, 20]], [0, 1, 2], [[1, 1], [0.1, 1]])
    assert not c.has_grad
    # Minuit selects the gradient once, so the mask must not change has_grad
    c.mask = [False, True]
    assert not c.has_grad


def test_Template_negative_data_mask_change():
    n = np.array([[10, 10], [-1, 1], [12, 12], [8, 8]], dtype=float)
    c = Template(n, np.arange(5), [[1, 2, 3, 4], [4, 3, 2, 1]])
    c.mask = [True, False, True, True]
    m = Minuit(c, 1, 1)
    m.migrad()
    c.mask = None
    m.migrad()
    assert m.valid


def test_Template_negative_data_below_template_count():
    # a bin can be more negative than the effective count of the template in it
    assert_allclose(template_chi2_da([-5.0], [2.0], [1.0]), 11.090354888959125)
    c = Template(
        [[10, 10], [-2, 2], [12, 12], [8, 8]],
        np.arange(5),
        [[1, 1, 3, 4], [4, 0, 2, 1]],
    )
    assert np.isfinite(c(10, 10))
    m = Minuit(c, 10, 10)
    m.migrad()
    assert m.valid


@pytest.mark.parametrize("fields", (1, 3))
def test_Template_weighted_input_requires_two_fields(fields):
    with pytest.raises(ValueError, match="do not match"):
        Template([1, 2], [0, 1, 2], [np.ones((2, fields))])


def test_Template_bad_input():
    with pytest.raises(ValueError):
        Template([1, 2], [1, 2, 3], [])

    with pytest.raises(ValueError, match="do not match"):
        Template([1, 2], [1, 2, 3], [[1, 2, 3], [1, 2, 3]])

    with pytest.raises(ValueError, match="do not match"):
        Template(
            [1, 2],
            [1, 2, 3],
            [[[1, 2], [3, 4]], [[1, 2], [3, 4], [5, 6]]],
        )

    with pytest.raises(ValueError, match="not understood"):
        Template([1], [1, 2], [[1]], method="foo")

    with pytest.raises(ValueError, match="number of names"):
        Template([1], [1, 2], [[1]], name=("b", "s"))

    with pytest.raises(ValueError, match="model_or_template"):
        Template([1], [1, 2], [[1], None])


@pytest.mark.parametrize(
    "cls",
    (
        UnbinnedNLL,
        ExtendedUnbinnedNLL,
        BinnedNLL,
        ExtendedBinnedNLL,
        Template,
        LeastSquares,
        NormalConstraint,
        CostSum,
        Constant,
    ),
)
def test_cost_classes_have_no_instance_dict(cls):
    # see item 78 in #1192; one base class without __slots__ gives all
    # derived classes a __dict__ and makes their __slots__ ineffective
    assert [k.__name__ for k in cls.__mro__[:-1] if "__slots__" not in vars(k)] == []


def test_Template_visualize():
    pytest.importorskip("matplotlib")

    xe = [0, 1, 2]
    n = [1, 2]
    t = [[1, 2], [5, 4]]

    c = Template(n, xe, t)

    c.visualize((1, 2))

    c.mask = np.array([False, True])
    c.visualize((1, 2))


def test_Template_visualize_2D():
    pytest.importorskip("matplotlib")

    xe = ([0, 1, 2], [0, 1, 2])
    n = [[1, 2], [3, 4]]
    t = [[[1, 2], [1, 2]], [[5, 4], [5, 4]]]

    c = Template(n, xe, t)
    c.visualize((1, 2))


@pytest.mark.parametrize("method", ("jsc", "da", "asy"))
def test_Template_all_yields_zero(method):
    if method == "asy":
        pytest.importorskip("scipy.special")

    c = Template([10, 20], [0, 1, 2], [[200, 300]], method=method)
    assert c(0) == np.inf
    m = Minuit(c, 0).migrad()
    assert m.valid
    assert m.values[0] == pytest.approx(30, rel=0.05)

    # zero yields agree with the data if there are no events
    c.n = [0, 0]
    assert c(0) == 0
    c.n = [10, 20]
    c.mask = [False, False]
    assert c(0) == 0


def test_Template_pickle():
    n = np.array([1, 2, 3])
    xe = np.array([0, 1, 2, 3])
    t = np.array([[1, 1, 0], [0, 1, 3]])

    c = Template(n, xe, t)
    b = pickle.dumps(c)
    c2 = pickle.loads(b)

    assert_equal(c.data, c2.data)


def test_Template_with_model():
    n = np.array([3, 2, 3])
    xe = np.array([0, 1, 2, 3])
    t = np.array([0.1, 0, 1])

    c = Template(n, xe, (t, scaled_cdf))
    assert not c.has_grad
    with pytest.raises(ValueError, match="no gradient available"):
        c.grad(1, 1, 0.5, 1)
    assert describe(c) == ["x0", "x1_n", "x1_mu", "x1_sigma"]

    m = Minuit(c, 1, 1, 0.5, 1)
    m.limits["x0", "x1_n"] = (0, None)
    m.limits["x1_sigma"] = (0.1, None)
    m.limits["x1_mu"] = (xe[0], xe[-1])
    m.migrad()
    assert m.valid

    c2 = Template(n, xe, (t, scaled_cdf), name=("a", "b", "c", "d"))
    assert describe(c2) == ["a", "b", "c", "d"]
    m = Minuit(c2, 1, 1, 0.5, 1)
    m.limits["d"] = (0.1, None)
    m.migrad()
    assert m.valid


def test_Template_interleaved_models_and_templates():
    xe = np.array([0.0, 1.0, 2.0])
    t1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    t2 = np.array([[4.0, 1.0], [1.0, 3.0]])

    def cdf(x, a, b):
        return a * x + b * x**2

    c = Template([10, 20], xe, (cdf, t1, cdf, t2))
    mu, err = c.prediction((1, 2, 8, 3, 4, 10))
    # cdf differences are a + b and a + 3 * b
    assert_allclose(mu, [3 + 2 + 7 + 8, 7 + 6 + 15 + 2])
    assert_allclose(err**2, [4 * 2 + 4 * 1, 4 * 4 + 4 * 3])


@pytest.mark.parametrize("method", ("da", "jsc"))
def test_Template_profiled_mixed_variance(method):
    def model(x, amplitude):
        return amplitude * x

    # Only the model contributes to the first bin. The second is at its
    # observed count, so both its Poisson and profile penalties vanish.
    c = Template([24500, 24800], [0, 1, 2], ([0, 100], model), method=method)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert c(800, 24000) == pytest.approx(poisson_chi2(24500, 24000))
    _, err = c.prediction((800, 24000))
    assert_equal(err, [0, 80])


@pytest.mark.parametrize("method", ("da", "jsc"))
def test_Template_profiled_zero_variance_grad(method):
    c = Template([5, 3], [0, 1, 2], [[[2, 0], [4, 3]]], method=method)
    h = 1e-5
    with np.errstate(divide="raise", invalid="raise"):
        ref = (c(8 + h) - c(8 - h)) / (2 * h)
        assert_allclose(c.grad(8), [ref], rtol=1e-6)
        c.mask = [True, False]
        assert c(8) == pytest.approx(poisson_chi2(5, 8 / 3))
        assert_allclose(c.grad(8), [2 * (1 / 3 - 5 / 8)])


def test_Template_asy_with_only_model():
    stats = pytest.importorskip("scipy.stats")
    n = np.array([3, 0, 6])
    xe = np.arange(4)

    def model(x, amplitude):
        return amplitude * x

    c = Template(n, xe, (model,), method="asy")
    for amplitude in (1, 3, 8, 1000):
        assert c(amplitude) == pytest.approx(-stats.poisson.logpmf(n, amplitude).sum())

    m = Minuit(c, 8)
    m.limits[0] = (0.01, None)
    m.migrad()
    assert m.valid
    assert m.values[0] == pytest.approx(n.mean(), abs=0.01)


def test_Template_asy_with_mixed_variance():
    stats = pytest.importorskip("scipy.stats")
    n = np.array([3, 4, 6])
    xe = np.arange(4)

    def model(x, amplitude):
        return amplitude * x

    c = Template(n, xe, ([0, 10, 0], model), method="asy")
    amplitude, yield_ = 3, 5
    mu = amplitude + yield_
    variance = yield_**2 / 10
    alpha = mu**2 / variance + 1
    beta = mu / variance
    expected = -stats.poisson.logpmf(n[[0, 2]], amplitude).sum()
    expected -= stats.nbinom.logpmf(n[1], alpha, beta / (1 + beta))
    assert c(yield_, amplitude) == pytest.approx(expected)


def test_Template_with_model_2D():
    truth1 = (1.0, 0.1, 0.2, 0.1, 0.4)
    x1, y1 = mvnorm(*truth1[1:]).rvs(size=int(truth1[0] * 1000), random_state=1).T
    truth2 = (1.0, 0.2, 0.1, 0.4, 0.1)
    x2, y2 = mvnorm(*truth2[1:]).rvs(size=int(truth2[0] * 1000), random_state=2).T

    x = np.append(x1, x2)
    y = np.append(y1, y2)
    w, xe, ye = np.histogram2d(x, y, bins=(10, 10))

    def model(xy, n, mux, muy, sx, sy):
        return n * 1000 * mvnorm(mux, muy, sx, sy).cdf(np.transpose(xy))

    x3, y3 = mvnorm(*truth2[1:]).rvs(size=int(truth2[0] * 10000), random_state=3).T
    template = np.histogram2d(x3, y3, bins=(xe, ye))[0]

    cost = Template(w, (xe, ye), (model, template))
    assert cost.ndata == np.prod(w.shape)
    # start the template yield near its value, from 1 the fit can end in a side minimum
    m = Minuit(cost, *truth1, 1000)
    m.limits["x0_n", "x0_sx", "x0_sy", "x1"] = (0, None)
    m.limits["x0_mux", "x0_muy"] = (xe[0], xe[-1]), (ye[0], ye[-1])
    m.migrad()
    assert m.valid
    assert_allclose(m.values, truth1 + (1e3,), rtol=0.1)


def test_Template_with_only_models():
    n = np.array([3, 2, 3])
    xe = np.array([0, 1, 2, 3])

    c = Template(n, xe, (lambda x, n, mu: n * expon_cdf(x, mu), scaled_cdf))
    assert describe(c) == ["x0_n", "x0_mu", "x1_n", "x1_mu", "x1_sigma"]

    m = Minuit(c, 1, 0.5, 1, 0.5, 1)
    m.limits["x0_n", "x1_n", "x1_sigma"] = (0, None)
    m.limits["x0_mu", "x1_mu"] = (xe[0], xe[-1])
    m.migrad()
    assert m.valid


def test_Template_pulls():
    rng = np.random.default_rng(1)
    xe = np.linspace(0, 1, 200)
    tmu = np.array(
        [
            np.diff(norm_cdf(xe, 0.5, 0.1)) * 1000,
            np.diff(expon_cdf(xe, 1)) * 10000,
        ]
    )
    truth = (1000, 2000)
    mu = sum(truth[i] * (tmu[i] / np.sum(tmu[i])) for i in range(2))
    n = rng.poisson(mu)
    t = rng.poisson(tmu)
    c = Template(n, xe, t)
    m = Minuit(c, *truth)
    m.migrad()
    assert m.valid
    pulls = c.pulls(m.values)
    assert np.nanmean(pulls) == pytest.approx(0, abs=0.1)
    assert np.nanvar(pulls) == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("cost", (BinnedNLL, ExtendedBinnedNLL))
def test_binned_cost_with_model_shape_error_message_1D(cost):
    n = [1, 2]
    edges = [0.1, 0.2, 0.3]

    # cdf should return same length as xe, not same length as n
    def cdf(xe, a):
        return xe[:-1]

    c = cost(n, edges, cdf)
    with pytest.raises(
        ValueError,
        match=(r"output of model has shape \(2,\), but \(3,\) is required"),
    ):
        c(1)


@pytest.mark.parametrize("cost", (BinnedNLL, ExtendedBinnedNLL))
def test_binned_cost_with_model_shape_error_message_2D(cost):
    n = [[1, 2, 3], [4, 5, 6]]
    edges = [0.5, 0.6, 0.7], [0.1, 0.2, 0.3, 0.4]

    def cdf(xye, a):
        # xye has shape (2, N), returned array should be (N,)
        return np.ones(xye.shape[1] - 1)

    c = cost(n, edges, cdf)
    with pytest.raises(
        ValueError,
        match=(r"output of model has shape \(11,\), but \(12,\) is required"),
    ):
        c(1)


def test_mask_is_independent_of_the_input_array():
    c = BinnedNLL([5, 10, 4], np.arange(4), expon_cdf, grad=expon_cdf_grad)
    selected = np.array([True, False, True])
    c.mask = selected

    expected = c(1)
    selected[1] = True
    assert_equal(c.mask, [True, False, True])
    assert c(1) == expected

    c.mask = selected
    assert c.ndata == 2
    assert np.isfinite(c(1))


def test_mask_rejected_keeps_previous_mask():
    # see item 32 in #1192
    c = LeastSquares([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1.0, lambda x, a: a * x)
    c.mask = [True, False, True]
    expected = c(2.0)
    with pytest.raises(IndexError):
        c.mask = [True, False]
    assert_equal(c.mask, [True, False, True])
    assert c(2.0) == expected


@pytest.mark.parametrize("variance", [1e-12, 1e-14])
@pytest.mark.parametrize("dtype", [float, np.uint32])
def test_Template_profiled_small_variance(variance, dtype):
    n = np.array([50, 3], dtype=dtype)
    mu = np.array([40, 4], dtype=dtype)
    assert template_chi2_da(n, mu, variance) == pytest.approx(
        poisson_chi2(n, mu), rel=1e-11
    )
