"""
Standard cost functions to minimize for statistical fits.

We provide these for convenience, so that you do not have to write your own for standard
fits. The cost functions optionally use Numba to accelerate some calculations, if Numba
is installed.

**There is no need** to set :attr:`iminuit.Minuit.errordef` manually for any of these
cost functions. :class:`iminuit.Minuit` automatically uses the correct value, which is
provided by each cost function with the attribute ``Cost.errordef``.

What to use when
----------------
- Fit a normalised probability density to data

    - Data are not binned: :class:`UnbinnedNLL`
    - Data are binned: :class:`BinnedNLL`, also supports histogram of weighted samples

- Fit a density to data, density is not normalised

    - Data are not binned: :class:`ExtendedUnbinnedNLL`
    - Data are binned: :class:`ExtendedBinnedNLL`, also supports
      histogram of weighted samples

- Fit a template to binned data with bin-wise uncertainties on the template

    - :class:`Template`, also supports weighted data and weighted template histograms

- Fit of a function f(x) to (x, y, yerror) pairs with normal-distributed fluctuations. x
  is one- or multi-dimensional, y is one-dimensional.

    - y values contain no outliers: :class:`LeastSquares`
    - y values contain outliers: :class:`LeastSquares` with loss function set to
      "soft_l1"

- Include constraints from external fits or apply regularisation

    - :class:`NormalConstraint`

Combining cost functions
------------------------
All cost functions can be added, which generates a new combined cost function.
Parameters with the same name are shared between component cost functions. Use this to
constrain one or several parameters with different data sets and using different
statistical models for each data set. Gaussian penalty terms can also be added to the
cost function to introduce external knowledge about a parameter.

Model parameter limits
----------------------
The Minuit algorithms support box constrains in parameter space. A user-defined model
can declare that a parameter is only valid over an interval on the real line with the
``Annotated`` type annotation, see :class:`iminuit.Minuit` for details. A typical
example is the sigma parameter of a normal distribution, which must be positive. The
cost functions defined here propagate this information to :class:`iminuit.Minuit`.

Note: The :class:`Template` declares that the template amplitudes must be non-negative,
which is usually the right choice, however, it may be desirable to fit templates which
can have negative amplitudes. To achieve this, simply reset the limits with
:attr:`iminuit.Minuit.limits` after creating the Minuit instance.

User-defined gradients
----------------------
If the user provides a model gradient, the cost functions defined here can also
provide their gradient. :class:`Template` computes its gradient automatically
for histogram templates with non-negative data. :class:`iminuit.Minuit` uses available
gradients by default (see the constructor for details).

Note that it is perfectly normal to use Minuit without a user-defined gradient, and
Minuit does not always benefit from a user-defined gradient. If the gradient is
expensive to compute, the time to converge may increase. If you have trouble with the
fitting process, it is unlikely that the issues are resolved by a user-defined gradient.

Notes
-----
The cost functions defined here have been optimized with knowledge about implementation
details of Minuit to give the highest accucary and the most robust results, so they
should perform well. If you have trouble with your own implementations, try these.

The binned versions of the log-likelihood fits support weighted samples. For each bin of
the histogram, the sum of weights and the sum of squared weights is needed then, see
class documentation for details.
"""

from __future__ import annotations

__lazy_modules__ = {
    "iminuit.typing",
    "iminuit.util",
    "math",
    "numpy.typing",
    "typing",
    "warnings",
}

import abc
import math
import warnings
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Sequence,
)
from typing import (
    Any,
    cast,
)

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .typing import (
    ExtendedModel,
    ExtendedModelGradient,
    LossFunction,
    Model,
    ModelGradient,
)
from .util import (
    PerformanceWarning,
    _detect_log_spacing,
    _replace_none,
    _smart_sampling,
    describe,
    is_positive_definite,
    merge_signatures,
)

__all__ = [
    "CHISQUARE",
    "NEGATIVE_LOG_LIKELIHOOD",
    "BinnedNLL",
    "Constant",
    "Cost",
    "CostSum",
    "ExtendedBinnedNLL",
    "ExtendedUnbinnedNLL",
    "LeastSquares",
    "NormalConstraint",
    "Template",
    "UnbinnedNLL",
    "chi2",
    "multinomial_chi2",
    "poisson_chi2",
    "template_chi2_da",
    "template_chi2_jsc",
    "template_nll_asy",
]


CHISQUARE = 1.0
NEGATIVE_LOG_LIKELIHOOD = 0.5

_TINY_FLOAT = np.finfo(float).tiny


def log_or_zero(x):
    """
    Evaluate to log(x) for x > 0 and to 0 otherwise.

    Parameters
    ----------
    x : array
        Argument.

    Returns
    -------
    array
        Elementwise contains log(x) for x > 0 and zero otherwise.
    """
    # return 0 for x <= 0
    # Promote ints before the log: np.log runs in float16 for (u)int8 and
    # float32 for (u)int16. x * 1.0 keeps float32/float128 and works in numba.
    x = x * 1.0
    r = np.zeros_like(x)
    ma = x > 0
    r[ma] = np.log(x[ma])
    return r


def _unbinned_nll(x):
    # adding tiny protects against x = 0; np.sum sums pairwise, which is accurate
    # enough that pre-sorting is not worth its cost
    return -np.sum(np.log(x + _TINY_FLOAT))


def _log_likelihood_derivatives(f: NDArray, log: bool) -> tuple[NDArray, NDArray]:
    # derivatives of -2 log(f), or of -2 f if f is already the logarithm
    if log:
        return np.full_like(f, -2.0), np.full_like(f, 2.0)
    d = -2.0 / (f + _TINY_FLOAT)
    return d, 0.5 * d**2


def _z_squared(y, ye, ym):
    z = (y - ym) / ye
    return z * z


def _jacobian(
    fn: Callable[[Sequence[Any]], NDArray],
    args: Sequence[Any],
    points: NDArray,
    steps: NDArray,
) -> NDArray:
    # Derivatives of points = fn(args) with shape (K, N). Uses one call of fn for each
    # parameter with a non-zero step. The other parameters are constant.
    array_call = len(args) == 1 and np.ndim(args[0]) == 1
    xs: Any = np.array(args[0]) if array_call else list(args)
    result = np.zeros((len(xs), len(points)))
    if points.dtype == np.float32:
        steps = steps * 2**14.5  # square root of the ratio of the precisions
    for i, h in enumerate(steps.tolist()):
        if h:
            x = xs[i]
            xs[i] = x + h
            result[i] = (fn((xs,) if array_call else xs) - points) / (xs[i] - x)
            xs[i] = x
    return result


def _gauss_newton(g: NDArray, d: NDArray, w: NDArray) -> tuple[NDArray, NDArray]:
    # Gradient and approximate Hessian from the derivatives g of the predictions, with
    # shape (K, N), and the first and second derivative of the cost for each prediction.
    # Multiplying with the square root first avoids overflow and makes H symmetric.
    h = g * np.sqrt(w)
    return g @ d, h @ h.T


def _exclusion_from_mask(mask: NDArray, n: int) -> NDArray:
    # Return a boolean array of length n that is True for excluded entries.
    # mask may be a boolean array or an array of indices of selected entries.
    if mask.dtype == bool:
        return ~mask
    excluded = np.ones(n, dtype=bool)
    excluded[mask] = False
    return excluded


def chi2(y: ArrayLike, ye: ArrayLike, ym: ArrayLike) -> float:
    """
    Compute (potentially) chi2-distributed cost.

    The value returned by this function is chi2-distributed, if the observed values are
    normally distributed around the expected values with the provided standard
    deviations.

    Parameters
    ----------
    y : array-like with shape (N,)
        Observed values.
    ye : array-like with shape (N,)
        Uncertainties of values.
    ym : array-like with shape (N,)
        Expected values.

    Returns
    -------
    float
        Value of cost function.
    """
    y, ye, ym = np.atleast_1d(y, ye, ym)
    if y.ndim != 1:
        raise ValueError(f"y must be one-dimensional, but has {y.ndim} dimensions")
    return np.sum(_z_squared(y, ye, ym))


def _chi2_grad(y: ArrayLike, ye: ArrayLike, ym: ArrayLike, gym: ArrayLike) -> NDArray:
    """
    Compute gradient of :func:`chi2`.

    Parameters
    ----------
    y : array-like  with shape (N,)
        Observed values.
    ye : array-like  with shape (N,)
        Uncertainties of values.
    ym : array-like with shape (N,)
        Expected values.
    gym : array-like with shape (K, N)
        Gradient of ym with respect to K model parameters.

    Returns
    -------
    array with shape (K,)
        Gradient of cost function with respect to model parameters.
    """
    y, ye, ym, gym = np.atleast_1d(y, ye, ym, gym)
    assert y.ndim == 1
    assert gym.ndim == 2
    # Scale both factors before multiplying to avoid overflow or underflow.
    z = (y - ym) / ye
    return -2 * np.sum(z * (gym / ye), axis=1)


def _soft_l1_cost(y: NDArray, ye: NDArray, ym: NDArray) -> float:
    z = (y - ym) / ye
    # Rationalize sqrt(1 + z**2) - 1 for small residuals and avoid squaring
    # large ones. Preserve infinite costs without dividing inf by inf.
    r = np.hypot(1, z)
    if np.any(np.isinf(r)):
        return np.sum(r)
    return 2 * np.sum(z * (z / (r + 1)))


def _soft_l1_cost_grad(y: NDArray, ye: NDArray, ym: NDArray, gym: NDArray) -> NDArray:
    inv_ye = 1 / ye
    z = (y - ym) * inv_ye
    f = z / np.hypot(1, z)
    return -2 * np.sum(f * inv_ye * gym, axis=tuple(range(1, gym.ndim)))


def poisson_chi2(n: ArrayLike, mu: ArrayLike) -> float:
    """
    Compute asymptotically chi2-distributed cost for Poisson-distributed data.

    See Baker & Cousins, NIM 221 (1984) 437-442.

    Parameters
    ----------
    n : array-like
        Observed counts.
    mu : array-like
        Expected counts per bin.

    Returns
    -------
    float
        Cost function value.

    Notes
    -----
    The implementation makes the result asymptotically chi2-distributed,
    which helps to maximise the numerical accuracy for Minuit.

    If sum(mu) == sum(n), the result is equal to :func:`multinomial_chi2`.
    """
    n, mu = np.atleast_1d(n, mu)
    return 2 * np.sum(n * (log_or_zero(n) - log_or_zero(mu)) + mu - n)


def _n_over_mu_or_zero(n: NDArray, mu: NDArray) -> NDArray:
    # log_or_zero is constant for mu <= 0, so the derivative vanishes in those bins
    try:
        with np.errstate(divide="raise", invalid="raise"):
            return n / mu
    except FloatingPointError:
        return np.divide(n, mu, out=np.zeros_like(mu, dtype=float), where=mu > 0)


def _poisson_chi2_grad(n: NDArray, mu: NDArray, gmu: NDArray) -> NDArray:
    assert gmu.ndim == 2
    return 2 * np.sum((1.0 - _n_over_mu_or_zero(n, mu)) * gmu, axis=1)


def _poisson_derivatives(n: NDArray, mu: NDArray) -> tuple[NDArray, NDArray]:
    # First derivative of poisson_chi2 for each bin, and the expected second derivative
    # 2 / mu instead of 2 * n / mu**2. It is never negative and not zero in empty bins.
    second = np.divide(2, mu, out=np.zeros_like(mu, dtype=float), where=mu > 0)
    return 2 * (1.0 - _n_over_mu_or_zero(n, mu)), second


def multinomial_chi2(n: ArrayLike, mu: ArrayLike) -> float:
    """
    Compute asymptotically chi2-distributed cost for multinomially-distributed data.

    See Baker & Cousins, NIM 221 (1984) 437-442.

    Parameters
    ----------
    n : array-like
        Observed counts.
    mu : array-like
        Expected counts. Must satisfy sum(mu) == sum(n).

    Returns
    -------
    float
        Cost function value.

    Notes
    -----
    The implementation makes the result asymptotically chi2-distributed,
    which helps to maximise the numerical accuracy for Minuit.
    """
    n, mu = np.atleast_1d(n, mu)
    return 2 * np.sum(n * (log_or_zero(n) - log_or_zero(mu)))


def _multinomial_chi2_grad(n: NDArray, mu: NDArray, gmu: NDArray) -> NDArray:
    assert gmu.ndim == 2
    return -2 * np.sum(_n_over_mu_or_zero(n, mu) * gmu, axis=1)


def template_chi2_jsc(n: ArrayLike, mu: ArrayLike, mu_var: ArrayLike) -> float:
    """
    Compute asymptotically chi2-distributed cost for a template fit.

    J.S. Conway, PHYSTAT 2011, https://doi.org/10.48550/arXiv.1103.0354

    Parameters
    ----------
    n : array-like
        Observed counts.
    mu : array-like
        Expected counts. This is the sum of the normalised templates scaled with
        the component yields. Must be positive everywhere.
    mu_var : array-like
        Expected variance of mu. Must be positive everywhere.

    Returns
    -------
    float
        Asymptotically chi-square-distributed test statistic.

    Notes
    -----
    The implementation deviates slightly from the paper by making the result
    asymptotically chi2-distributed, which helps to maximise the numerical
    accuracy for Minuit.
    """
    n, mu, mu_var = np.atleast_1d(n, mu, mu_var)

    beta, beta_var = _jsc_beta(n, mu, mu_var)
    return poisson_chi2(n, mu * beta) + np.sum((beta - 1) ** 2 / beta_var)


def _jsc_beta(n, mu, mu_var):
    # Eq. 15 from https://doi.org/10.48550/arXiv.2206.12346
    beta_var = mu_var / mu**2
    p = 0.5 - 0.5 * mu * beta_var
    return p + np.sqrt(p**2 + n * beta_var), beta_var


def template_chi2_da(n: ArrayLike, mu: ArrayLike, mu_var: ArrayLike) -> float:
    """
    Compute asymptotically chi2-distributed cost for a template fit.

    H.P. Dembinski, A. Abdelmotteleb, https://doi.org/10.48550/arXiv.2206.12346

    Parameters
    ----------
    n : array-like
        Observed counts.
    mu : array-like
        Expected counts. This is the sum of the normalised templates scaled
        with the component yields.
    mu_var : array-like
        Expected variance of mu. Must be positive everywhere.

    Returns
    -------
    float
        Asymptotically chi-square-distributed test statistic.
    """
    n, mu, mu_var = np.atleast_1d(n, mu, mu_var)
    beta, penalty = _da_profile(n, mu, mu_var)
    return poisson_chi2(n, mu * beta) + np.sum(penalty)


def _da_profile(n, mu, mu_var):
    # Cast before subtracting unsigned counts or squaring integer predictions.
    dtype = np.result_type(n, mu, mu_var, np.float64)
    n, mu = np.asarray(n, dtype=dtype), np.asarray(mu, dtype=dtype)
    k = mu**2 / mu_var
    beta = (n + k) / (mu + k + _TINY_FLOAT)
    # Poisson penalty 2 k (beta - 1 - log(beta)). Negative counts can give beta <= 0,
    # where the logarithm is replaced as in poisson_chi2 to keep the cost finite.
    log_beta = np.where(beta > 0, log_or_zero(beta), -log_or_zero(k))
    return beta, 2 * k * (beta - 1 - log_beta)


def _template_chi2_grad(n, mu, mu_var, method):
    # Zero-variance bins are Poisson. Their variance has zero yield derivative.
    dmu = 2 * (1 - n / mu)
    dvar = np.zeros_like(mu)
    ma = mu_var != 0
    n, mu, mu_var = n[ma], mu[ma], mu_var[ma]
    # At the profiled minimum the derivative with respect to beta vanishes.
    # Both penalties are proportional to k = mu**2 / mu_var at fixed beta.
    if method is template_chi2_jsc:
        beta, beta_var = _jsc_beta(n, mu, mu_var)
        penalty = (beta - 1) ** 2 / beta_var
    else:
        beta, penalty = _da_profile(n, mu, mu_var)
    dmu[ma] = 2 * (beta + (penalty - n) / mu)
    dvar[ma] = -penalty / mu_var
    return dmu, dvar


def template_nll_asy(n: ArrayLike, mu: ArrayLike, mu_var: ArrayLike) -> float:
    """
    Compute marginalized negative log-likelikihood for a template fit.

    This is the negative logarithm of equation 3.15 of the paper by
    C.A. Argüelles, A. Schneider, T. Yuan,
    https://doi.org/10.1007/JHEP06(2019)030.

    The authors use a Bayesian approach and integrate over the nuisance
    parameters. Like the other Barlow-Beeston-lite methods, this is an
    approximation. The resulting likelihood cannot be turned into an
    asymptotically chi-square distributed test statistic as detailed
    in Baker & Cousins, NIM 221 (1984) 437-442.

    Parameters
    ----------
    n : array-like
        Observed counts.
    mu : array-like
        Expected counts. This is the sum of the normalised templates scaled
        with the component yields.
    mu_var : array-like
        Expected variance of mu. Zero variance uses the Poisson likelihood.

    Returns
    -------
    float
        Negative log-likelihood function value.
    """
    from scipy.special import loggamma as lg
    from scipy.special import xlogy

    n, mu, mu_var = np.atleast_1d(n, mu, mu_var)
    poisson = 0.0
    if np.any(mu_var == 0):
        n, mu, mu_var = np.broadcast_arrays(n, mu, mu_var)
        deterministic = mu_var == 0
        observed, expected = n[deterministic], mu[deterministic]
        poisson = np.sum(expected - xlogy(observed, expected) + lg(observed + 1))
        stochastic = ~deterministic
        n, mu, mu_var = n[stochastic], mu[stochastic], mu_var[stochastic]

    alpha = mu**2 / mu_var + 1
    beta = mu / mu_var
    return poisson - np.sum(
        alpha * np.log(beta)
        + lg(n + alpha)
        - (lg(n + 1) + (n + alpha) * np.log(1 + beta) + lg(alpha))
    )


def _template_nll_asy_grad(n, mu, mu_var):
    from scipy.special import digamma

    # Zero-variance bins are Poisson. Their variance has zero yield derivative.
    dmu = 1 - n / mu
    dvar = np.zeros_like(mu)
    ma = mu_var > 0
    n, mu, mu_var = n[ma], mu[ma], mu_var[ma]
    alpha = mu**2 / mu_var + 1
    beta = mu / mu_var
    dalpha = digamma(alpha) - digamma(n + alpha) + np.log1p(1 / beta)
    dbeta = (n - alpha / beta) / (1 + beta)
    dmu[ma] = 2 * beta * dalpha + dbeta / mu_var
    dvar[ma] = -beta * (beta * dalpha + dbeta / mu_var)
    return dmu, dvar


# If numba is available, use it to accelerate computations in float32 and float64
# precision. Fall back to plain numpy for float128 which is not currently supported
# by numba.
try:
    from numba import njit
    from numba.extending import overload as nb_overload

    jit = njit(nogil=True, cache=True, error_model="numpy")

    @nb_overload(log_or_zero, inline="always")
    def _ol_log_or_zero(x):
        return log_or_zero  # pragma: no cover

    @nb_overload(_z_squared, inline="always")
    def _ol_z_squared(y, ye, ym):
        return _z_squared  # pragma: no cover

    # _unbinned_nll is not jitted: numba's naive sum is both slower and less accurate
    # than the pairwise sum of np.sum.

    _multinomial_chi2_np = multinomial_chi2
    _multinomial_chi2_nb = jit(_multinomial_chi2_np)

    def multinomial_chi2(n: ArrayLike, mu: ArrayLike) -> float:  # noqa
        n, mu = np.atleast_1d(n, mu)
        if mu.dtype in (np.float32, np.float64):
            return _multinomial_chi2_nb(n, mu)
        # fallback to numpy for float128
        return _multinomial_chi2_np(n, mu)

    multinomial_chi2.__doc__ = _multinomial_chi2_np.__doc__

    _poisson_chi2_np = poisson_chi2
    _poisson_chi2_nb = jit(_poisson_chi2_np)

    def poisson_chi2(n: ArrayLike, mu: ArrayLike) -> float:  # noqa
        n, mu = np.atleast_1d(n, mu)
        if mu.dtype in (np.float32, np.float64):
            return _poisson_chi2_nb(n, mu)
        # fallback to numpy for float128
        return _poisson_chi2_np(n, mu)

    poisson_chi2.__doc__ = _poisson_chi2_np.__doc__

    _chi2_np = chi2
    _chi2_nb = jit(_chi2_np)

    def chi2(y: ArrayLike, ye: ArrayLike, ym: ArrayLike) -> float:  # noqa
        y, ye, ym = np.atleast_1d(y, ye, ym)
        if ym.dtype in (np.float32, np.float64):
            return _chi2_nb(y, ye, ym)
        # fallback to numpy for float128
        return _chi2_np(y, ye, ym)

    chi2.__doc__ = _chi2_np.__doc__

    _soft_l1_cost_np = _soft_l1_cost
    _soft_l1_cost_nb = jit(_soft_l1_cost_np)

    def _soft_l1_cost(y: NDArray, ye: NDArray, ym: NDArray) -> float:
        if ym.dtype in (np.float32, np.float64):
            return _soft_l1_cost_nb(y, ye, ym)
        # fallback to numpy for float128
        return _soft_l1_cost_np(y, ye, ym)

except ModuleNotFoundError:
    pass


class Cost(abc.ABC):
    """
    Base class for all cost functions.

    :meta private:
    """

    __slots__ = ("_parameters", "_verbose")

    _parameters: dict[str, tuple[float, float] | None]
    _verbose: int

    @property
    def errordef(self) -> float:
        """
        For internal use.

        :meta private:
        """
        return self._errordef()

    def _errordef(self):
        return CHISQUARE

    @property
    def ndata(self) -> float:
        """
        Return number of points in least-squares fits or bins in a binned fit.

        :class:`BinnedNLL` returns one less than the number of bins, because the total
        count is not fitted and only the remaining bins are independent.

        Infinity is returned if the cost function is unbinned. This is used by Minuit to
        compute the reduced chi2, a goodness-of-fit estimate.
        """
        return self._ndata()

    @property
    def npar(self) -> int:
        """Return total number of model parameters."""
        return len(self._parameters)

    @abc.abstractmethod
    def _ndata(self) -> float: ...  # pragma: no cover

    @property
    def verbose(self) -> int:
        """
        Access verbosity level.

        Set this to 1 to print all function calls with input and output.
        """
        return self._verbose

    @verbose.setter
    def verbose(self, value: int):
        self._verbose = value

    def __init__(self, parameters: dict[str, tuple[float, float] | None], verbose: int):
        """For internal use."""
        self._parameters = parameters
        self._verbose = verbose

    def __add__(self, rhs):
        """
        Add two cost functions to form a combined cost function.

        Returns
        -------
        CostSum
        """
        return CostSum(self, rhs)

    def __radd__(self, lhs):
        """
        Add two cost functions to form a combined cost function.

        Returns
        -------
        CostSum
        """
        return CostSum(lhs, self)

    def __call__(self, *args: float) -> float:
        """
        Evaluate the cost function.

        If verbose >= 1, print arguments and result.

        Parameters
        ----------
        *args : float
            Parameter values.

        Returns
        -------
        float
        """
        r = self._value(args)
        if self.verbose >= 1:
            print(args, "->", r)
        return r

    def grad(self, *args: float) -> NDArray:
        """
        Compute gradient of the cost function.

        Check :attr:`has_grad` to see whether a gradient is available.

        Parameters
        ----------
        *args : float
            Parameter values.

        Returns
        -------
        ndarray of float
            The length of the array is equal to the length of args.
        """
        return self._grad(args)

    @property
    def has_grad(self) -> bool:
        """Return True if cost function can compute a gradient."""
        return self._has_grad()

    # FUMILI needs more than the value of the cost. It first calls _points to compute
    # the predictions, then _total for the value, and then _linearize if it accepts args.

    def _can_linearize(self) -> bool:
        return False

    def _points(self, args: Sequence[Any]) -> Any:
        return args

    def _total(self, points: Any) -> float:
        return self._value(points)

    def _linearize(
        self, args: Sequence[Any], points: Any, steps: NDArray
    ) -> tuple[NDArray, NDArray]:
        # Return the gradient with shape (K,) and the approximate Hessian. The steps are
        # used for numerical derivatives, a step of zero means that args[i] is constant.
        raise NotImplementedError  # pragma: no cover

    @abc.abstractmethod
    def _value(self, args: Sequence[float]) -> float: ...  # pragma: no cover

    @abc.abstractmethod
    def _grad(self, args: Sequence[float]) -> NDArray: ...  # pragma: no cover

    @abc.abstractmethod
    def _has_grad(self) -> bool: ...  # pragma: no cover


class Constant(Cost):
    """
    Cost function that represents a constant.

    If your cost function produces results that are far away from O(1), adding a
    constant that brings the value closer to zero may improve the numerical stability.
    """

    __slots__ = ("value",)

    def __init__(self, value: float):
        """Initialize constant with a value."""
        self.value = value
        super().__init__({}, False)

    def _ndata(self):
        return 0

    def _value(self, args: Sequence[float]) -> float:
        return self.value

    def _grad(self, args: Sequence[float]) -> NDArray:
        return np.zeros(0)

    @staticmethod
    def _has_grad() -> bool:
        return True

    def _can_linearize(self) -> bool:
        return True

    def _linearize(
        self, args: Sequence[Any], points: Any, steps: NDArray
    ) -> tuple[NDArray, NDArray]:
        return np.zeros(0), np.zeros((0, 0))


class CostSum(Cost, Sequence):
    """
    Sum of cost functions.

    Users do not need to create objects of this class themselves. They should just add
    cost functions, for example::

        nll = UnbinnedNLL(...)
        lsq = LeastSquares(...)
        ncs = NormalConstraint(...)
        csum = nll + lsq + ncs

    CostSum is used to combine data from different experiments or to combine normal cost
    functions with penalty terms (see NormalConstraint).

    The parameters of CostSum are the union of all parameters of its constituents.

    Supports the sequence protocol to access the constituents.

    Warnings
    --------
    CostSum does not support cost functions that accept a parameter array, because the
    function signature does not allow one to determine how many parameters are accepted
    by the function and which parameters overlap between different cost functions.
    """

    __slots__ = "_items", "_maps"

    def __init__(self, *items: Cost | float):
        """
        Initialize with cost functions.

        Parameters
        ----------
        *items : Cost
            Cost functions. May also be other CostSum functions.
        """
        self._items: list[Cost] = []
        for item in items:
            match item:
                case CostSum():
                    self._items += item._items
                case int() | float():
                    if item != 0:
                        self._items.append(Constant(item))
                case _:
                    self._items.append(item)
        signatures, self._maps = merge_signatures(self._items, annotations=True)
        super().__init__(signatures, max(c.verbose for c in self._items))

    def _split(self, args: Sequence[float]):
        for component, cmap in zip(self._items, self._maps, strict=True):
            component_args = tuple(args[i] for i in cmap)
            yield component, component_args

    def _value(self, args: Sequence[float]) -> float:
        r = 0.0
        for component, component_args in self._split(args):
            r += component._value(component_args) / component.errordef
        return r

    def _grad(self, args: Sequence[float]) -> NDArray:
        r = np.zeros(self.npar)
        for component, indices in zip(self._items, self._maps, strict=True):
            component_args = tuple(args[i] for i in indices)
            r[indices] += component._grad(component_args) / component.errordef
        return r

    def _has_grad(self) -> bool:
        return all(component.has_grad for component in self._items)

    def _can_linearize(self) -> bool:
        return all(component._can_linearize() for component in self._items)

    def _points(self, args: Sequence[Any]) -> list[Any]:
        return [component._points(cargs) for component, cargs in self._split(args)]

    def _total(self, points: list[Any]) -> float:
        r = 0.0
        for component, p in zip(self._items, points, strict=True):
            r += component._total(p) / component.errordef
        return r

    def _linearize(
        self, args: Sequence[Any], points: Any, steps: NDArray
    ) -> tuple[NDArray, NDArray]:
        g = np.zeros(self.npar)
        h = np.zeros((self.npar, self.npar))
        for component, indices, p in zip(self._items, self._maps, points, strict=True):
            component_args = tuple(args[i] for i in indices)
            gi, hi = component._linearize(component_args, p, steps[indices])
            g[indices] += gi / component.errordef
            h[np.ix_(indices, indices)] += hi / component.errordef
        return g, h

    def _ndata(self):
        return sum(c.ndata for c in self._items)

    def __len__(self):
        """Return number of constituent cost functions."""
        return self._items.__len__()

    def __getitem__(self, key):
        """Get constituent cost function by index."""
        return self._items.__getitem__(key)

    def visualize(
        self,
        args: Sequence[float],
        component_kwargs: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        """
        Visualize data and model agreement (requires matplotlib).

        The visualization is drawn with matplotlib.pyplot into the current figure.
        Subplots are created to visualize each part of the cost function, the figure
        height is increased accordingly. Parts without a visualize method are silently
        ignored.

        Parameters
        ----------
        args : array-like
            Parameter values.
        component_kwargs : dict of dicts, optional
            Dict that maps an index to dict of keyword arguments. This can be
            used to pass keyword arguments to a visualize method of a component with
            that index.
        """
        from matplotlib import pyplot as plt

        n = sum(hasattr(comp, "visualize") for comp in self)

        fig = plt.gcf()
        fig.set_figwidth(n * fig.get_figwidth() / 1.5)
        _, ax = plt.subplots(1, n, num=fig.number, squeeze=False, clear=True)

        if component_kwargs is None:
            component_kwargs = {}

        i = 0
        for k, (comp, cargs) in enumerate(self._split(args)):
            if not hasattr(comp, "visualize"):
                continue
            kwargs = component_kwargs.get(k, {})
            plt.sca(ax[0, i])
            comp.visualize(cargs, **kwargs)
            i += 1


class MaskedCost(Cost):
    """
    Base class for cost functions that support data masking.

    :meta private:
    """

    __slots__ = "_data", "_mask", "_masked"

    _mask: NDArray | None

    def __init__(
        self,
        parameters: dict[str, tuple[float, float] | None],
        data: NDArray,
        verbose: int,
    ):
        """For internal use."""
        self._data = data
        self._mask = None
        self._update_cache()
        Cost.__init__(self, parameters, verbose)

    @property
    def mask(self):
        """
        Boolean array, array of indices, or None.

        If not None, only values selected by the mask are considered. The mask acts on
        the last dimension of multidimensional unbinned data, i.e. data[..., mask].
        For other data, it acts on the first dimension, i.e. data[mask]. Default is None.
        """
        return self._mask

    @mask.setter
    def mask(self, mask: ArrayLike | None):
        old_mask = self._mask
        self._mask = None if mask is None else np.array(mask, copy=True)
        try:
            self._update_cache()
        except Exception:
            # keep the cost function usable if the new mask is invalid
            self._mask = old_mask
            self._update_cache()
            raise

    @property
    def data(self):
        """Return data samples."""
        return self._data

    @data.setter
    def data(self, value: ArrayLike):
        self._data[...] = value
        self._update_cache()

    def _value(self, args: Sequence[float]) -> float:
        return self._total(self._points(args))

    def _can_linearize(self) -> bool:
        return True

    def _linearize(
        self, args: Sequence[Any], points: NDArray, steps: NDArray
    ) -> tuple[NDArray, NDArray]:
        # The Hessian keeps the second derivative of the cost with respect to the
        # predictions and neglects the second derivatives of the predictions.
        d, w = self._point_derivatives(points)
        if self._has_grad():
            g = self._points_grad(args)
        else:
            g = _jacobian(self._points, args, points, steps)
        return _gauss_newton(g, d, w)

    @abc.abstractmethod
    def _points(self, args: Sequence[float]) -> NDArray:
        # predictions that enter the cost, one-dimensional, with the mask applied
        ...  # pragma: no cover

    @abc.abstractmethod
    def _total(self, points: NDArray) -> float: ...  # pragma: no cover

    @abc.abstractmethod
    def _points_grad(self, args: Sequence[float]) -> NDArray:
        # derivatives of _points with shape (K, N)
        ...  # pragma: no cover

    @abc.abstractmethod
    def _point_derivatives(self, points: NDArray) -> tuple[NDArray, NDArray]:
        # first and approximate second derivative of _total for each prediction
        ...  # pragma: no cover

    def _update_cache(self):
        masked = self._data[_replace_none(self._mask, ...)]
        if self._data.flags.f_contiguous and not self._data.flags.c_contiguous:
            # fancy indexing returns a C-ordered copy, keep the layout of _data
            masked = np.asfortranarray(masked)
        self._masked = masked


class MaskedCostWithPulls(MaskedCost):
    """
    Base class for cost functions with pulls.

    :meta private:
    """

    __slots__ = ()

    def pulls(self, args: Sequence[float]) -> NDArray:
        """
        Return studentized residuals (aka pulls).

        Parameters
        ----------
        args : sequence of float
            Parameter values.

        Returns
        -------
        array
            Array of pull values. If the cost function is masked, the array contains NaN
            values where the mask value is False. Data points with zero error also
            yield NaN.

        Notes
        -----
        Pulls allow one to estimate how well a model fits the data. A pull is a value
        computed for each data point. It is given by (observed - predicted) /
        standard-deviation. If the model is correct, the expectation value of each pull
        is zero and its variance is one in the asymptotic limit of infinite samples.
        Under these conditions, the chi-square statistic is computed from the sum of
        pulls squared has a known probability distribution if the model is correct. It
        therefore serves as a goodness-of-fit statistic.

        Beware: the sum of pulls squared in general is not identical to the value
        returned by the cost function, even if the cost function returns a chi-square
        distributed test-statistic. The cost function is computed in a slightly
        differently way that makes the return value approach the asymptotic chi-square
        distribution faster than a test statistic based on sum of pulls squared. In
        summary, only use pulls for plots. Compute the chi-square test statistic
        directly from the cost function.
        """
        return self._pulls(args)

    @abc.abstractmethod
    def _pulls(self, args: Sequence[float]) -> NDArray: ...  # pragma: no cover


class UnbinnedCost(MaskedCost):
    """
    Base class for unbinned cost functions.

    :meta private:
    """

    __slots__ = "_log", "_model", "_model_grad"

    # The subclasses give the exact callback types in their signatures.
    _model: Callable[..., Any]
    _model_grad: Callable[..., Any] | None

    def __init__(
        self,
        data,
        model: Model | ExtendedModel,
        verbose: int,
        log: bool,
        grad: ModelGradient | ExtendedModelGradient | None,
        name: Sequence[str] | None,
    ):
        """For internal use."""
        self._model = model
        self._log = log
        self._model_grad = grad
        super().__init__(
            _model_parameters(model, name), _norm(data, copy=True), verbose
        )

    @property
    @abc.abstractmethod
    def pdf(self) -> Callable[..., NDArray]:
        """Get probability density model."""
        ...  # pragma: no cover

    @property
    @abc.abstractmethod
    def scaled_pdf(self) -> Callable[..., NDArray]:
        """Get number density model."""
        ...  # pragma: no cover

    def _ndata(self):
        # unbinned likelihoods have infinite degrees of freedom
        return np.inf

    def _npoints(self):
        # cannot use len(self._masked) because multi-dimensional data has format
        # (K, N) with K dimensions and N points
        return self._masked.shape[-1]

    def _update_cache(self):
        if self._mask is None:
            self._masked = self._data
            return
        # data[..., mask] does not keep the memory layout of data
        f_order = self._data.flags.f_contiguous and not self._data.flags.c_contiguous
        self._masked = np.asarray(
            self._data[..., self._mask], order="F" if f_order else "C"
        )

    def visualize(
        self,
        args: Sequence[float],
        model_points: int | Sequence[float] = 0,
        bins: int = 50,
    ):
        """
        Visualize data and model agreement (requires matplotlib).

        The visualization is drawn with matplotlib.pyplot into the current axes.

        Parameters
        ----------
        args : array-like
            Parameter values.
        model_points : int or array-like, optional
            Number of points used to draw the model. By default, smart sampling
            selects the points. If no data remain after masking, pass an array of
            point locations to specify the plotting range.
        bins : int, optional
            number of bins. Default is 50 bins.
        """
        from matplotlib import pyplot as plt

        x = np.sort(self._masked)

        if x.ndim > 1:
            raise ValueError("visualize is not implemented for multi-dimensional data")

        # this implementation only works with a histogram with linear spacing

        if isinstance(model_points, Iterable):
            xm = np.array(model_points)
            ym = self.scaled_pdf(xm, *args)
        elif x.size == 0:
            raise ValueError("pass an array of model_points when no data are selected")
        elif model_points > 0:
            if _detect_log_spacing(x):
                xm = np.geomspace(x[0], x[-1], model_points)
            else:
                xm = np.linspace(x[0], x[-1], model_points)
            ym = self.scaled_pdf(xm, *args)
        else:
            xm, ym = _smart_sampling(lambda x: self.scaled_pdf(x, *args), x[0], x[-1])

        # use xm for range, which may be narrower or wider than x range
        n, xe = np.histogram(x, bins=bins, range=(xm[0], xm[-1]))
        cx = 0.5 * (xe[1:] + xe[:-1])
        dx = xe[1] - xe[0]

        plt.errorbar(cx, n, n**0.5, fmt="ok")
        plt.fill_between(xm, 0, ym * dx, fc="C0")

    def fisher_information(self, *args: float) -> NDArray:
        """
        Estimate Fisher information for model and sample.

        The estimated Fisher information is only meaningful if the arguments provided
        are estimates of the true values.

        Parameters
        ----------
        *args: float
            Estimates of model parameters.
        """
        g = self._pointwise_score(args)
        return np.einsum("ji,ki->jk", g, g)

    def covariance(self, *args: float) -> NDArray:
        """
        Estimate covariance of the parameters from the Fisher information.

        This returns the inverse of :meth:`fisher_information`, which estimates the
        Fisher information with the sum of outer products of the pointwise scores.
        This requires that the model gradient is provided, and that the arguments are
        the maximum-likelihood estimates. The estimate is only asymptotically correct.

        Parameters
        ----------
        *args : float
            Maximum-likelihood estimates of the parameter values.

        Returns
        -------
        ndarray of float
            The array has shape (K, K) for K arguments.
        """
        return np.linalg.inv(self.fisher_information(*args))

    @abc.abstractmethod
    def _pointwise_score(
        self, args: Sequence[float]
    ) -> NDArray: ...  # pragma: no cover

    def _has_grad(self) -> bool:
        return self._model_grad is not None


class UnbinnedNLL(UnbinnedCost):
    """
    Unbinned negative log-likelihood.

    Use this if only the shape of the fitted PDF is of interest and the original
    unbinned data is available. The data can be one- or multi-dimensional.
    """

    __slots__ = ()

    @property
    def pdf(self) -> Model:
        """Get probability density model."""
        if self._log:
            return lambda *args: np.exp(self._model(*args))
        return self._model

    @property
    def scaled_pdf(self) -> Model:
        """Get number density model."""
        # number of data points: for multivariate data of shape (D, N) this
        # is N, the last axis; for 1D data of shape (N,) it is also N
        scale = self.data.shape[-1]
        if self._log:
            return lambda *args: scale * np.exp(self._model(*args))
        return lambda *args: scale * self._model(*args)

    def __init__(
        self,
        data: ArrayLike,
        pdf: Model,
        *,
        verbose: int = 0,
        log: bool = False,
        grad: ModelGradient | None = None,
        name: Sequence[str] | None = None,
    ):
        """
        Initialize UnbinnedNLL with data and model.

        Parameters
        ----------
        data : array-like
            Sample of observations. If the observations are multidimensional, data must
            have the shape (D, N), where D is the number of dimensions and N the number
            of data points.
        pdf : callable
            Probability density function of the form f(data, par0, [par1, ...]), where
            data is the data sample and par0, ... are model parameters. If the data are
            multivariate, data passed to f has shape (D, N), where D is the number of
            dimensions and N the number of data points. Must return an array with the
            shape (N,).
        verbose : int, optional
            Verbosity level. 0: is no output (default). 1: print current args and
            negative log-likelihood value.
        log : bool, optional
            Distributions of the exponential family (normal, exponential, poisson, ...)
            allow one to compute the logarithm of the pdf directly, which is more
            accurate and efficient than numerically computing ``log(pdf)``. Set this
            to True, if the model returns the logpdf instead of the pdf.
            Default is False.
        grad : callable or None, optional
            Optionally pass the gradient of the pdf. Has the same calling signature like
            the pdf, but must return an array with the shape (K, N), where N is the
            number of data points and K is the number of parameters. If `log` is True,
            the function must return the gradient of the logpdf instead of the pdf. The
            gradient can be used by Minuit to improve or speed up convergence and to
            estimate the covariance of the parameter estimates from the Fisher
            information. Default is None.
        name : sequence of str or None, optional
            Optional names for each parameter of the model (in order). Must have the
            same length as there are model parameters. Default is None.
        """
        super().__init__(data, pdf, verbose, log, grad, name)

    def _total(self, points: NDArray) -> float:
        if self._log:
            return -2.0 * np.sum(points)
        return 2.0 * _unbinned_nll(points)

    def _grad(self, args: Sequence[float]) -> NDArray:
        g = self._pointwise_score(args)
        return -2.0 * np.sum(g, axis=1)

    def _points(self, args: Sequence[float]) -> NDArray:
        return self._eval_model(args)

    def _points_grad(self, args: Sequence[float]) -> NDArray:
        return self._eval_model_grad(args)

    def _point_derivatives(self, points: NDArray) -> tuple[NDArray, NDArray]:
        return _log_likelihood_derivatives(points, self._log)

    def _pointwise_score(self, args: Sequence[float]) -> NDArray:
        g = self._eval_model_grad(args)
        if self._log:
            return g
        f = self._eval_model(args)
        return g / (f + _TINY_FLOAT)

    def _eval_model(self, args: Sequence[float]) -> NDArray:
        data = self._masked
        return _normalize_output(self._model(data, *args), "model", self._npoints())

    def _eval_model_grad(self, args: Sequence[float]) -> NDArray:
        if self._model_grad is None:
            raise ValueError("no gradient available")  # pragma: no cover
        data = self._masked
        return _normalize_output(
            self._model_grad(data, *args), "model gradient", self.npar, self._npoints()
        )


class ExtendedUnbinnedNLL(UnbinnedCost):
    """
    Unbinned extended negative log-likelihood.

    Use this if shape and normalization of the fitted PDF are of interest and the
    original unbinned data is available. The data can be one- or multi-dimensional.
    """

    __slots__ = ()

    @property
    def pdf(self) -> Model:
        """Get probability density model."""
        if self._log:

            def fn(*args):
                n, x = self._model(*args)
                return np.exp(x) / n

        else:

            def fn(*args):
                n, x = self._model(*args)
                return x / n

        return fn

    @property
    def scaled_pdf(self) -> Model:
        """Get density model."""
        if self._log:
            return lambda *args: np.exp(self._model(*args)[1])
        return lambda *args: self._model(*args)[1]

    def __init__(
        self,
        data: ArrayLike,
        scaled_pdf: ExtendedModel,
        *,
        verbose: int = 0,
        log: bool = False,
        grad: ExtendedModelGradient | None = None,
        name: Sequence[str] | None = None,
    ):
        """
        Initialize cost function with data and model.

        Parameters
        ----------
        data : array-like
            Sample of observations. If the observations are multidimensional, data must
            have the shape (D, N), where D is the number of dimensions and N the number
            of data points.
        scaled_pdf : callable
            Density function of the form f(data, par0, [par1, ...]), where data is the
            sample and par0, ... are model parameters. Must return a tuple (<integral
            over f in data window>, <f evaluated at data points>). The first value is
            the density integrated over the data window, the interval that we consider
            for the fit. For example, if the data are exponentially distributed, but we
            fit only the interval (0, 5), then the first value is the density integrated
            from 0 to 5. If the data are multivariate, data passed to f has shape (D,
            N), where D is the number of dimensions and N the number of data points.
        verbose : int, optional
            Verbosity level. 0: is no output (default). 1: print current args and
            negative log-likelihood value.
        log : bool, optional
            Distributions of the exponential family (normal, exponential, poisson, ...)
            allow one to compute the logarithm of the pdf directly, which is more
            accurate and efficient than effectively doing ``log(exp(logpdf))``. Set this
            to True, if the model returns the logarithm of the density as the second
            argument instead of the density. Default is False.
        grad : callable or None, optional
            Optionally pass the gradient of the density function. Has the same calling
            signature like the density function, but must return two arrays. The first
            array has shape (K,) where K are the number of parameters, while the second
            has shape (K, N), where N is the number of data points. The first array is
            the gradient of the integrated density. The second array is the gradient of
            the density itself. If `log` is True, the second array must be the gradient
            of the log-density instead. The gradient can be used by Minuit to improve or
            speed up convergence and to estimate the covariance of the parameter
            estimates from the Fisher information. Default is None.
        name : sequence of str or None, optional
            Optional names for each parameter of the model (in order). Must have the
            same length as there are model parameters. Default is None.
        """
        super().__init__(data, scaled_pdf, verbose, log, grad, name)

    def _total(self, points: NDArray) -> float:
        f, fint = points[:-1], points[-1]
        if self._log:
            return 2 * (fint - np.sum(f))
        return 2 * (fint + _unbinned_nll(f))

    def _grad(self, args: Sequence[float]) -> NDArray:
        gint, g = self._score_components(args)
        return 2 * (gint - np.sum(g, axis=1))

    def _points(self, args: Sequence[float]) -> NDArray:
        fint, f = self._eval_model(args)
        return np.append(f, fint)

    def _points_grad(self, args: Sequence[float]) -> NDArray:
        gint, g = self._eval_model_grad(args)
        return np.column_stack((g, gint))

    def _point_derivatives(self, points: NDArray) -> tuple[NDArray, NDArray]:
        # the cost is linear in the integral, which is the last prediction
        d, w = _log_likelihood_derivatives(points[:-1], self._log)
        return np.append(d, 2.0), np.append(w, 0.0)

    def _pointwise_score(self, args: Sequence[float]) -> NDArray:
        # Subtracting the integral gradient per event would cancel the
        # Poisson information about the expected count at the optimum.
        _, g = self._score_components(args)
        return g

    def _score_components(self, args: Sequence[float]) -> tuple[NDArray, NDArray]:
        gint, g = self._eval_model_grad(args)
        if not self._log and self._npoints():
            _, f = self._eval_model(args)
            g = g / (f + _TINY_FLOAT)
        # Accumulate scores in the common floating-point type of both gradients.
        dtype = np.result_type(gint, g, 1.0)
        return gint, g.astype(dtype, copy=False)

    def _eval_model(self, args: Sequence[float]) -> tuple[float, float]:
        data = self._masked
        fint, f = self._model(data, *args)
        f = _normalize_output(f, "model", self._npoints(), msg="in second position")
        return fint, f

    def _eval_model_grad(self, args: Sequence[float]) -> tuple[NDArray, NDArray]:
        if self._model_grad is None:
            raise ValueError("no gradient available")  # pragma: no cover
        data = self._masked
        gint, g = self._model_grad(data, *args)
        gint = _normalize_output(
            gint, "model gradient", self.npar, msg="in first position"
        )
        g = _normalize_output(
            g, "model gradient", self.npar, self._npoints(), msg="in second position"
        )
        return gint, g


class BinnedCost(MaskedCostWithPulls):
    """
    Base class for binned cost functions to support histograms filled with weights.

    Histograms filled with weights are supported by applying the Bohm-Zech transform.

    The Bohm-Zech approach was further generalized to handle sums of weights which are
    negative. See Baker & Cousins, NIM 221 (1984) 437-442; Bohm and Zech, NIMA 748
    (2014) 1-6; H. Dembinski, M. Schmelling, R. Waldi, Nucl.Instrum.Meth.A 940 (2019)
    135-141.

    Bohm and Zech use the scaled Poisson distribution (SPD) as an approximate way to
    handle sums of weights instead of Poisson counts. This approach also works for
    multinomial distributions. The idea of the Bohm and Zech is to use the likelihood
    for Poisson distributed data also for weighted data. They show that one can match
    the first and second moment of the compound Poisson distribution for weighted data
    with a single Poisson distribution with a scaling factor s, that is multiplied with
    the predicted expectation and the observation.

    This scaling factor is computed as s = sum(wi) / sum(wi**2), wi are the weights in
    the current bin. Instead of the Baker & Cousins transformed log-likelihood
    l(n; mu) for Poisson-distributed data, where n is the observed count and mu is the
    expectation, we now compute l(sum(w) * s; mu * s), this can be further simplified:

    l(w * s, mu * s) = 2 * [(w * s) * (log(w * s) - log(mu * s)) - s * mu + s * w]
                     = 2 * s * [w * (log(w) - log(mu)) - mu + w]
                     = s * l(w, mu)

    For multinomially-distributed data and s = 1, sum(w-mu) = 0, which is why these
    terms can be omitted in the standard calculation without weights, but in case of
    weighted counts, sum(s * (w - m)) != 0 and the terms must be kept.

    The original formulas from Bohm and Zech are only applicable if w >= 0 (with the
    extra condition that w * log(w) evaluates to 0 for w = 0). One can generalize the
    formula to w < 0, which is relevant in practice for example in fits of sweighted
    samples, by computing s = abs(sum(wi)) / sum(wi ** 2) and replacing w * log(w) with
    0 for w <= 0.

    This works, because this extension has the right gradient. The gradient should be
    equal to hat of the quadratic function s * (w - mu)**2/mu', where mu'=mu but fixed
    during the gradient computation, see D. Dembinski, M. Schmelling, R. Waldi. The
    minimum of this quadratic function yields an unbiased estimate of mu, even if some w
    are negative. Since the quadratic function and the original function have the same
    gradient, the minima of both functions are the same, and the original function also
    yields an unbiased estimate.

    The gradient is not affected by the particular choice of how to handle w * log(w)
    with w < 0, since this term drops out in the computation of the gradient. Other
    choices are possible. Our goal was to select an option which keeps the function
    minimum approximately chi-square distributed, although that property tends to
    dissolve when negative weights are involved. The minimum can even become negative.

    :meta private:
    """

    __slots__ = (
        "_bohm_zech_n",
        "_bohm_zech_s",
        "_model_len",
        "_model_xe",
        "_ndim",
        "_xe",
        "_xe_shape",
    )

    _xe: NDArray | tuple[NDArray, ...]
    _ndim: int
    # bin edges in the form expected by a model cdf, (N,) or (D, N)
    _model_xe: NDArray
    _model_len: int
    _xe_shape: tuple[int, ...]
    _bohm_zech_n: NDArray
    _bohm_zech_s: NDArray | None

    n = MaskedCost.data

    @property
    def xe(self):
        """Access bin edges."""
        return self._xe

    def __init__(
        self,
        parameters: dict[str, tuple[float, float] | None],
        n: ArrayLike,
        xe: ArrayLike | Sequence[ArrayLike],
        verbose: int,
    ):
        """For internal use."""
        if not isinstance(xe, Iterable):
            raise ValueError("xe must be iterable")

        shape = _shape_from_xe(xe)
        self._ndim = len(shape)
        if self._ndim == 1:
            self._xe = _norm(cast(ArrayLike, xe))
        else:
            self._xe = tuple(_norm(xei) for xei in xe)

        n = _norm(n, copy=True)

        is_weighted = n.ndim > self._ndim and n.shape[-1] == 2

        if n.ndim != (self._ndim + int(is_weighted)):
            raise ValueError("n must either have same dimension as xe or one extra")

        xes = (self._xe,) if isinstance(self._xe, np.ndarray) else self._xe
        for i, xei in enumerate(xes):
            if len(xei) != n.shape[i] + 1:
                raise ValueError(
                    f"n and xe have incompatible shapes along dimension {i}, "
                    "xe must be longer by one element along each dimension"
                )

        self._xe_shape = tuple(len(xei) for xei in xes)
        self._model_len = math.prod(self._xe_shape)
        if self._ndim == 1:
            self._model_xe = xes[0]
        else:
            self._model_xe = np.vstack(
                [x.flatten() for x in np.meshgrid(*xes, indexing="ij")]
            )

        # _bohm_zech_s will be set properly when init of base class
        # is called, which in turn calls our _update_cache() override
        self._bohm_zech_s = np.zeros(0) if is_weighted else None
        super().__init__(parameters, n, verbose)

    def prediction(self, args: Sequence[float]) -> NDArray | tuple[NDArray, NDArray]:
        """
        Return the bin-wise expectation for the fitted model.

        Parameters
        ----------
        args : array-like
            Parameter values.

        Returns
        -------
        NDArray
            Model prediction for each bin. The expectation is always returned for all
            bins, even if some bins are temporarily masked.
        """
        return self._pred(args)

    def visualize(self, args: Sequence[float]) -> None:
        """
        Visualize data and model agreement (requires matplotlib).

        The visualization is drawn with matplotlib.pyplot into the current axes.

        Parameters
        ----------
        args : sequence of float
            Parameter values.

        Notes
        -----
        The automatically provided visualization for multi-dimensional data set is often
        not very pretty, but still helps to judge whether the fit is reasonable. Since
        there is no obvious way to draw higher dimensional data with error bars in
        comparison to a model, the visualization shows all data bins as a single
        sequence.
        """
        return self._visualize(args)

    def _visualize(self, args: Sequence[float]) -> None:
        from matplotlib import pyplot as plt

        n, ne = self._n_err()
        mu = self.prediction(args)
        assert not isinstance(mu, tuple)

        if self._ndim > 1:
            # flatten higher-dimensional data
            n = n.reshape(-1)
            ne = ne.reshape(-1)
            mu = mu.reshape(-1)
            # just use bin numbers instead of original values
            xe = np.arange(len(n) + 1) - 0.5
            cx = np.arange(len(n)).astype(float)
        else:
            xe = cast(NDArray, self.xe)  # one-dimensional here
            cx = 0.5 * (xe[1:] + xe[:-1])
        plt.errorbar(cx, n, ne, fmt="ok")
        plt.stairs(mu, xe, fill=True, color="C0")

    @abc.abstractmethod
    def _pred(
        self, args: Sequence[float]
    ) -> NDArray | tuple[NDArray, NDArray]: ...  # pragma: no cover

    def _integrate_cdf(self, cdf: Model, args: Sequence[float]) -> NDArray:
        d = cdf(self._model_xe, *args)
        d = _normalize_output(d, "model", self._model_len)
        if self._ndim > 1:
            d = d.reshape(self._xe_shape)
        for i in range(self._ndim):
            d = np.diff(d, axis=i)
        # differences can come out negative due to round-off error in subtraction,
        # we set negative values to zero
        d[d < 0] = 0
        return d

    def _n_err(self) -> tuple[NDArray, NDArray]:
        d = self.data
        if self._bohm_zech_s is None:
            n = d.copy()
            err = d**0.5
        else:
            n = d[..., 0].copy()
            err = d[..., 1] ** 0.5
        # mask values where error is zero
        ma = err == 0
        if self.mask is not None:
            # a boolean mask has the shape of the histogram, an index mask selects
            # along the first axis; broadcast the exclusion over any remaining axes
            excluded = _exclusion_from_mask(self.mask, n.shape[0])
            excluded = excluded.reshape(
                excluded.shape + (1,) * (n.ndim - excluded.ndim)
            )
            ma = ma | excluded
        n[ma] = np.nan
        err[ma] = np.nan
        return n, err

    def _pulls(self, args: Sequence[float]) -> NDArray:
        mu = self.prediction(args)
        n, ne = self._n_err()
        return (n - mu) / ne

    def _ndata(self):
        shape = self._masked.shape
        if self._bohm_zech_s is not None:
            # the last axis holds the sum of weights and the sum of weights squared
            shape = shape[:-1]
        return np.prod(shape)

    def _update_cache(self):
        super()._update_cache()
        n = self._masked
        if self._bohm_zech_s is not None:
            val = n[..., 0]
            var = n[..., 1]
            s = np.zeros_like(val)
            ma = var > 0
            s[ma] = np.abs(val[ma]) / var[ma]
            # Use median of s from bins with entries to bins which have zero entries.
            # This is arbitrary, but still better than other arbitrary choices.
            # Without bins with entries, use the scale of an unweighted histogram.
            s[~ma] = np.median(s[ma]) if np.any(ma) else 1.0
            self._bohm_zech_s = s
            self._bohm_zech_n = val * s
        else:
            self._bohm_zech_n = n

    def _transformed(self, val: NDArray) -> tuple[NDArray, NDArray]:
        s = self._bohm_zech_s
        ma = self.mask
        if ma is not None:
            val = val[ma]
        n = self._bohm_zech_n
        if s is None:
            return n, val
        return n, val * s

    def _transformed2(
        self, val: NDArray, var: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        s = self._bohm_zech_s
        ma = self.mask
        if ma is not None:
            val = val[ma]
            var = var[ma]
        n = self._bohm_zech_n
        if s is None:
            return n, val, var
        return n, val * s, var * s**2

    def _counts(self):
        if self._bohm_zech_s is None:
            return self._masked
        return self._masked[..., 0]


class BinnedCostWithModel(BinnedCost):
    """
    Base class for binned cost functions with parametric model.

    :meta private:
    """

    __slots__ = (
        "_model",
        "_model_dx",
        "_model_grad",
        "_model_xm",
        "_pred_impl",
    )

    def __init__(self, n, xe, model, verbose, grad, use_pdf, name):
        """For internal use."""
        self._model = model
        self._model_grad = grad

        if use_pdf and grad:
            raise ValueError("keywords use_pdf and grad cannot be used together")

        match use_pdf:
            case "approximate":
                self._pred_impl = self._pred_approximate
            case "numerical":
                self._pred_impl = self._pred_numerical
            case "":
                self._pred_impl = self._pred_cdf
            case _:
                msg = (
                    f"use_pdf={use_pdf} is not understood, "
                    "allowed values are '', 'approximate', or 'numerical'"
                )
                raise ValueError(msg)

        super().__init__(_model_parameters(model, name), n, xe, verbose)

        if self._ndim == 1:
            if use_pdf:
                dx = np.diff(self._model_xe)
                self._model_dx = dx
                self._model_xm = self._model_xe[:-1] + 0.5 * dx
        else:
            if use_pdf == "approximate":
                dx = [np.diff(xe) for xe in self.xe]
                xm = [
                    xei[:-1] + 0.5 * dxi for (xei, dxi) in zip(self.xe, dx, strict=True)
                ]
                xm = np.meshgrid(*xm, indexing="ij")
                dx = np.meshgrid(*dx, indexing="ij")
                # the model expects points with shape (D, N), like the cdf
                self._model_xm = np.vstack([x.flatten() for x in xm])
                self._model_dx = np.prod(dx, axis=0)
            elif use_pdf == "numerical":
                raise ValueError(
                    'use_pdf="numerical" is not supported for '
                    "multidimensional histograms"
                )

    def _pred(self, args: Sequence[float]) -> NDArray:
        return self._pred_impl(args)

    def _pred_cdf(self, args: Sequence[float]) -> NDArray:
        return self._integrate_cdf(self._model, args)

    def _pred_approximate(self, args: Sequence[float]) -> NDArray:
        y = self._model(self._model_xm, *args)
        if self._ndim > 1:
            y = _normalize_output(y, "model", self._model_dx.size)
            y = y.reshape(self._model_dx.shape)
        return y * self._model_dx

    def _pred_numerical(self, args: Sequence[float]) -> NDArray:
        from scipy.integrate import quad

        assert self._ndim == 1

        d = np.empty(self._model_len - 1)
        for i in range(self._model_len - 1):
            a = self._model_xe[i]
            b = self._model_xe[i + 1]
            d[i] = quad(lambda x: self._model(x, *args), a, b)[0]
        return d

    def _pred_grad(self, args: Sequence[float]) -> NDArray:
        d = self._model_grad(self._model_xe, *args)
        d = _normalize_output(d, "model gradient", self.npar, self._model_len)
        if self._ndim > 1:
            d = d.reshape((self.npar, *self._xe_shape))
        for i in range(1, self._ndim + 1):
            d = np.diff(d, axis=i)
        return d

    def _pred_and_grad(self, args: Sequence[float]) -> tuple[NDArray, NDArray]:
        # prediction and its gradient for all bins, mask not applied yet
        return self._pred(args), self._pred_grad(args)

    def _points(self, args: Sequence[float]) -> NDArray:
        _, mu = self._transformed(self._pred(args))
        return mu.reshape(-1)

    def _points_and_grad(self, args: Sequence[float]) -> tuple[NDArray, NDArray]:
        mu, g = self._pred_and_grad(args)
        _, mu = self._transformed(mu)
        if self.mask is not None:
            g = g[:, self.mask]
        g = g.reshape(self.npar, -1)
        s = self._bohm_zech_s
        return mu.reshape(-1), g if s is None else g * s.reshape(-1)

    def _points_grad(self, args: Sequence[float]) -> NDArray:
        return self._points_and_grad(args)[1]

    def _total(self, points: NDArray) -> float:
        return poisson_chi2(np.reshape(self._bohm_zech_n, -1), points)

    def _total_grad(self, points: NDArray, grad: NDArray) -> NDArray:
        return _poisson_chi2_grad(np.reshape(self._bohm_zech_n, -1), points, grad)

    def _point_derivatives(self, points: NDArray) -> tuple[NDArray, NDArray]:
        return _poisson_derivatives(np.reshape(self._bohm_zech_n, -1), points)

    def _grad(self, args: Sequence[float]) -> NDArray:
        return self._total_grad(*self._points_and_grad(args))

    def _has_grad(self) -> bool:
        return self._model_grad is not None


class Template(BinnedCost):
    """
    Binned cost function for a template fit with uncertainties on the template.

    This cost function is for a mixture of components. Use this if the sample originate
    from two or more components and you are interested in estimating the yield that
    originates from one or more components. In high-energy physics, one component is
    often a peaking signal over a smooth background component. A component can be
    described by a parametric model or a template.

    A parametric model is accepted in form of a scaled cumulative density function,
    while a template is a non-parametric shape estimate obtained by histogramming a
    Monte-Carlo simulation. Even if the Monte-Carlo simulation is asymptotically
    correct, estimating the shape from a finite simulation sample introduces some
    uncertainty. This cost function takes that additional uncertainty into account.

    There are several ways to fit templates and take the sampling uncertainty into
    account. Barlow and Beeston [1]_ found an exact likelihood for this problem, with
    one nuisance parameter per component per bin. Solving this likelihood is somewhat
    challenging though. The Barlow-Beeston likelihood also does not handle the
    additional uncertainty in weighted templates unless the weights per bin are all
    equal.

    Other works [2]_ [3]_ [4]_ describe likelihoods that use only one nuisance parameter
    per bin, which is an approximation. Some marginalize over the nuisance parameters
    with some prior, while others profile over the nuisance parameter. This class
    implements several of these methods. The default method is the one which performs
    best under most conditions, according to current knowledge. The default may change
    if this assessment changes.

    The cost function returns an asymptotically chi-square distributed test statistic,
    except for the method "asy", where it is the negative logarithm of the marginalised
    likelihood instead. The standard transform [5]_ which we use convert likelihoods
    into test statistics only works for (profiled) likelihoods, not for likelihoods
    marginalized over a prior.

    All methods implemented here have been generalized to work with both weighted data
    and weighted templates, under the assumption that the weights are independent of the
    data. This is not the case for sWeights, and the uncertaintes for results obtained
    with sWeights will only be approximately correct [6]_. The methods have been further
    generalized to allow fitting a mixture of parametric models and templates.

    For histogram templates, all three methods provide an analytic gradient
    with respect to the yields. Minuit uses numerical derivatives if any
    component is a parametric model or an included data bin is negative.

    .. [1] Barlow and Beeston, Comput.Phys.Commun. 77 (1993) 219-228
    .. [2] Conway, PHYSTAT 2011 proceeding, https://doi.org/10.48550/arXiv.1103.0354
    .. [3] Argüelles, Schneider, Yuan, JHEP 06 (2019) 030
    .. [4] Dembinski and Abdelmotteleb, https://doi.org/10.48550/arXiv.2206.12346
    .. [5] Baker and Cousins, NIM 221 (1984) 437-442
    .. [6] Langenbruch, Eur.Phys.J.C 82 (2022) 5, 393
    """

    __slots__ = "_impl", "_models", "_templates", "_templates_var", "_yield_index"

    # normalized templates and their variances, (M, number of bins)
    _templates: NDArray
    _templates_var: NDArray
    # positions of the M template yields in the arguments
    _yield_index: NDArray
    # model cdf, position of its first argument, number of arguments
    _models: list[tuple[Model, int, int]]

    def __init__(
        self,
        n: ArrayLike,
        xe: ArrayLike | Sequence[ArrayLike],
        model_or_template: Collection[Model | ArrayLike],
        *,
        name: Sequence[str] | None = None,
        verbose: int = 0,
        method: str = "da",
    ):
        """
        Initialize cost function with data and model.

        Parameters
        ----------
        n : array-like
            Histogram counts. If this is an array with dimension D+1, where D is the
            number of histogram axes, then the last dimension must have two elements and
            is interpreted as pairs of sum of weights and sum of weights squared.
        xe : array-like or collection of array-like
            Bin edge locations, must be len(n) + 1, where n is the number of bins. If
            the histogram has more than one axis, xe must be a collection of the bin
            edge locations along each axis.
        model_or_template : collection of array-like or callable
            Collection of models or arrays. An array represent the histogram counts of a
            template. The template histograms must use the same axes as the data
            histogram. If the counts are represented by an array with dimension D+1,
            where D is the number of histogram axes, then the last dimension must have
            two elements and is interpreted as pairs of sum of weights and sum of
            weights squared. Callables must return the model cdf evaluated as xe.
        name : sequence of str or None, optional
            Optional name for the yield of each template and the parameter of each model
            (in order). Must have the same length as there are templates and model
            parameters in templates_or_model. Default is None.
        verbose : int, optional
            Verbosity level. 0: is no output (default). 1: print current args and
            negative log-likelihood value.
        method : {"jsc", "asy", "da"}, optional
            Which method to use. "jsc": Conway's method [2]_. "asy": ASY method [3]_.
            "da": DA method [4]_. Default is "da", which to current knowledge offers the
            best overall performance. The default may change in the future, so please
            set this parameter explicitly in code that has to be stable. For all methods
            except the "asy" method, the minimum value is chi-square distributed.
        """
        M = len(model_or_template)
        if M < 1:
            raise ValueError("at least one template or model is required")

        shape = _shape_from_xe(xe)
        ndim = len(shape)

        annotated: dict[str, tuple[float, float] | None] = {}
        templates = []
        templates_var = []
        yield_index = []
        self._models = []
        for i, t in enumerate(model_or_template):
            match t:
                case Collection():
                    tt = _norm(t)
                    if tt.ndim > ndim:
                        # template is weighted
                        if tt.shape != (*shape, 2):
                            raise ValueError("shapes of n and templates do not match")
                        t1 = tt[..., 0].copy()
                        t2 = tt[..., 1].copy()
                    else:
                        if tt.ndim != ndim or tt.shape != shape:
                            raise ValueError("shapes of n and templates do not match")
                        t1 = tt.copy()
                        t2 = tt.copy()
                    # normalize to unity
                    f = 1 / np.sum(t1)
                    t1 *= f
                    t2 *= f**2
                    yield_index.append(len(annotated))
                    templates.append(t1.reshape(-1))
                    templates_var.append(t2.reshape(-1))
                    annotated[f"x{i}"] = (0.0, np.inf)
                case Model():
                    ann = _model_parameters(t, None)
                    npar = len(ann)
                    self._models.append((t, len(annotated), npar))
                    for k in ann:
                        annotated[f"x{i}_{k}"] = ann[k]
                case _:
                    raise ValueError(
                        "model_or_template must be a collection of array-likes "
                        "and/or Model types"
                    )

        stack_shape = (len(templates), math.prod(shape))
        self._templates = np.array(templates, dtype=float).reshape(stack_shape)
        self._templates_var = np.array(templates_var, dtype=float).reshape(stack_shape)
        self._yield_index = np.array(yield_index, dtype=int)

        if name is not None:
            if len(annotated) != len(name):
                raise ValueError(
                    "number of names must match number of templates and "
                    "model parameters"
                )
            annotated = {
                new: annotated[old] for (old, new) in zip(annotated, name, strict=True)
            }

        known_methods = {
            "jsc": template_chi2_jsc,
            "asy": template_nll_asy,
            "da": template_chi2_da,
        }
        try:
            self._impl = known_methods[method]
        except KeyError:
            raise ValueError(
                f"method {method} is not understood, allowed values: {known_methods}"
            ) from None

        super().__init__(annotated, n, xe, verbose)

    def _pred(self, args: Sequence[float]) -> tuple[NDArray, NDArray]:
        shape = self._data.shape[: self._ndim]
        a = np.asarray(args, dtype=float)[self._yield_index]
        mu = (a @ self._templates).reshape(shape)
        mu_var = (a**2 @ self._templates_var).reshape(shape)
        for model, start, npar in self._models:
            mu += self._integrate_cdf(model, args[start : start + npar])
        return mu, mu_var

    def _total(self, points: NDArray) -> float:
        k = len(points) // 2
        mu, mu_var = points[:k], points[k:]
        n = np.reshape(self._bohm_zech_n, -1)
        ma = mu > 0
        # Without any prediction the sum below would be zero, which is the minimum.
        if not np.any(ma) and np.any(n > 0):
            return np.inf
        # With no template uncertainty the profile factor is fixed at one.
        poisson = 0.0
        if self._impl is not template_nll_asy:
            fixed = ma & (mu_var == 0)
            if np.any(fixed):
                poisson = poisson_chi2(n[fixed], mu[fixed])
                ma &= ~fixed
        return poisson + self._impl(n[ma], mu[ma], mu_var[ma])

    def _grad(self, args: Sequence[float]) -> NDArray:
        if not self._has_grad():
            raise ValueError("no gradient available")

        mu, mu_var = self._pred(args)
        shape = mu.shape
        n, mu, mu_var = self._transformed2(mu, mu_var)
        ma = mu > 0
        if self._impl is template_nll_asy:
            dmu, dvar = _template_nll_asy_grad(n[ma], mu[ma], mu_var[ma])
        else:
            dmu, dvar = _template_chi2_grad(n[ma], mu[ma], mu_var[ma], self._impl)

        # Empty bins with zero expectation contribute the right derivative. There,
        # mu**2 / mu_var has the finite limit t**2 / t2 for the yield that varies.
        # Bins with n > 0 are skipped, since the cost is not continuous there.
        zero = (mu == 0) & (n == 0)
        has_zero = np.any(zero)

        # Each yield contributes a * t to mu and a**2 * t2 to its variance.
        grad = np.empty(len(args))
        templates = zip(self._templates, self._templates_var, strict=True)
        for i, (t, t2) in enumerate(templates):
            _, t, t2 = self._transformed2(t.reshape(shape), t2.reshape(shape))
            grad[i] = np.sum(dmu * t[ma] + 2 * args[i] * dvar * t2[ma])
            if has_zero:
                tz = t[zero]
                if self._impl is template_nll_asy:
                    t2z = t2[zero]
                    grad[i] += np.sum(
                        tz + np.divide(t2z, tz, out=np.zeros_like(t2z), where=tz > 0)
                    )
                else:
                    grad[i] += 2 * np.sum(tz)
        return grad

    def _points(self, args: Sequence[float]) -> NDArray:
        _, mu, mu_var = self._transformed2(*self._pred(args))
        return np.concatenate((mu.reshape(-1), mu_var.reshape(-1)))

    def _points_grad(self, args: Sequence[float]) -> NDArray:
        # each yield contributes a * t to mu and a**2 * t2 to its variance
        shape = self._data.shape[: self._ndim]
        rows = []
        for a, t, t2 in zip(args, self._templates, self._templates_var, strict=True):
            _, t, t2 = self._transformed2(t.reshape(shape), t2.reshape(shape))
            rows.append(np.concatenate((t.reshape(-1), 2 * a * t2.reshape(-1))))
        return np.array(rows)

    def _point_derivatives(self, points: NDArray) -> tuple[NDArray, NDArray]:
        mu, mu_var = np.split(points, 2)
        n = np.reshape(self._bohm_zech_n, -1)
        errordef = self._errordef()
        ma = mu > 0
        dmu = np.where(n == 0, 2 * errordef, 0.0)
        dvar = np.zeros_like(mu)
        w = np.zeros_like(mu)
        if self._impl is template_nll_asy:
            dmu[ma], dvar[ma] = _template_nll_asy_grad(n[ma], mu[ma], mu_var[ma])
        else:
            dmu[ma], dvar[ma] = _template_chi2_grad(
                n[ma], mu[ma], mu_var[ma], self._impl
            )
        # variance of the observed minus the expected count
        w[ma] = 2 * errordef / (mu[ma] + mu_var[ma])
        return np.concatenate((dmu, dvar)), np.concatenate((w, np.zeros_like(w)))

    def _has_grad(self) -> bool:
        # Negative counts can give a non-positive profiled Poisson mean. Minuit selects
        # the gradient once, so this must not depend on the mask.
        n = self._data if self._bohm_zech_s is None else self._data[..., 0]
        return not self._models and not np.any(n < 0)

    def _errordef(self) -> float:
        return NEGATIVE_LOG_LIKELIHOOD if self._impl is template_nll_asy else CHISQUARE

    def prediction(self, args: Sequence[float]) -> tuple[NDArray, NDArray]:
        """
        Return the fitted template and its standard deviation.

        This returns the prediction from the templates, the sum over the products of the
        template yields with the normalized templates. The standard deviation is
        returned as the second argument, this is the estimated uncertainty of the fitted
        template alone. It is obtained via error propagation, taking the statistical
        uncertainty in the template into account, but regarding the yields as parameters
        without uncertainty.

        Parameters
        ----------
        args : array-like
            Parameter values.

        Returns
        -------
        y, yerr : NDArray, NDArray
            Template prediction and its standard deviation, based on the statistical
            uncertainty of the template only.
        """
        mu, mu_var = self._pred(args)
        return mu, np.sqrt(mu_var)

    def _visualize(self, args: Sequence[float]) -> None:
        from matplotlib import pyplot as plt

        n, ne = self._n_err()
        mu, mue = self.prediction(args)

        # see implementation notes in BinnedCost.visualize
        if self._ndim > 1:
            n = n.reshape(-1)
            ne = ne.reshape(-1)
            mu = mu.reshape(-1)
            mue = mue.reshape(-1)
            xe = np.arange(len(n) + 1) - 0.5
            cx = np.arange(len(n)).astype(float)
        else:
            xe = cast(NDArray, self.xe)  # one-dimensional here
            cx = 0.5 * (xe[1:] + xe[:-1])

        plt.errorbar(cx, n, ne, fmt="ok")

        # need fill=True and fill=False so that bins with mue=0 show up
        for fill in (False, True):
            plt.stairs(mu + mue, xe, baseline=mu - mue, fill=fill, color="C0")

    def _pulls(self, args: Sequence[float]) -> NDArray:
        mu, mue = self.prediction(args)
        n, ne = self._n_err()
        return (n - mu) / (mue**2 + ne**2) ** 0.5


class BinnedNLL(BinnedCostWithModel):
    """
    Binned negative log-likelihood.

    Use this if only the shape of the fitted PDF is of interest and the data is binned.
    This cost function works with normal and weighted histograms. The histogram can be
    one- or multi-dimensional.

    The cost function has a minimum value that is asymptotically chi2-distributed. It is
    constructed from the log-likelihood assuming a multivariate-normal distribution and
    using the saturated model as a reference, see :func:`multinomial_chi2` for details.

    The minimum has one degree of freedom less than the number of bins, because the
    prediction is scaled to the observed total. For weighted histograms this number is
    exact only if the ratio of the sum of weights to the sum of squared weights is the
    same in all bins, and approximate otherwise.

    When this class is used with weighted data, we use the Bohm-Zech transform for
    Poisson-distributed data and the :func:`poisson_chi2` cost function, because
    :func:`multinomial_chi2` yields biased results for weighted data. The
    reasoning for this choice is that :func:`multinomial_chi2` and :func:`poisson_chi2`
    yield the same result for a model which predicts probabilities and expected counts
    are computed by multiplying the probability with the total number of counts. Thus we
    can derive :func:`multinomial_chi2` as a special case of :func:`poisson_chi2` in
    case of unweighted data, but this mathematical equivalence is gone when data are
    weighted. The correct cost function is then :func:`poisson_chi2`.
    """

    __slots__ = ("_chi2",)

    @property
    def cdf(self) -> Model:
        """Get cumulative density function."""
        return self._model

    def __init__(
        self,
        n: ArrayLike,
        xe: ArrayLike | Sequence[ArrayLike],
        cdf: Model,
        *,
        verbose: int = 0,
        grad: ModelGradient | None = None,
        use_pdf: str = "",
        name: Sequence[str] | None = None,
    ):
        """
        Initialize cost function with data and model.

        Parameters
        ----------
        n : array-like
            Histogram counts. If this is an array with dimension D+1, where D is the
            number of histogram axes, then the last dimension must have two elements
            and is interpreted as pairs of sum of weights and sum of weights squared.
        xe : array-like or collection of array-like
            Bin edge locations, must be len(n) + 1, where n is the number of bins.
            If the histogram has more than one axis, xe must be a collection of the
            bin edge locations along each axis.
        cdf : callable
            Cumulative density function of the form f(xe, par0, par1, ..., parN),
            where xe is a bin edge and par0, ... are model parameters. The corresponding
            density must be normalized to unity over the space covered by the histogram.
            If the model is multivariate, xe must be an array-like with shape (D, N),
            where D is the dimension and N is the number of points where the model is
            evaluated.
        verbose : int, optional
            Verbosity level. 0: is no output (default).
            1: print current args and negative log-likelihood value.
        grad: callable or None, optional
            Optionally pass the gradient of the cdf (Default is None). Has the same
            calling signature like the cdf, but must return an array with the shape (K,
            N), where N is the number of data points and K is the number of parameters.
            The gradient can be used by Minuit to improve or speed up convergence.
        use_pdf: str, optional
            Either "", "numerical", or "approximate" (Default is ""). If the model cdf
            is not available, but the model pdf is, this option can be set to
            "numerical" or "approximate" to compute the integral of the pdf over the bin
            patch. The option "numerical" uses numerical integration, which is accurate
            but computationally expensive and only supported for 1D histograms. The
            option "approximate" uses the zero-order approximation of evaluating the pdf
            at the bin center, multiplied with the bin area. This is fast and works in
            higher dimensions, but can lead to biased results if the curvature of the
            pdf inside the bin is significant.
        name : sequence of str or None, optional
            Optional names for each parameter of the model (in order). Must have the
            same length as there are model parameters. Default is None.
        """
        super().__init__(n, xe, cdf, verbose, grad, use_pdf, name)
        if self._bohm_zech_s is None:
            self._chi2 = multinomial_chi2
        else:
            self._chi2 = poisson_chi2

    def _ndata(self):
        # the prediction is scaled to the observed total, which removes one degree of
        # freedom compared to ExtendedBinnedNLL
        return max(super()._ndata() - 1, 0)

    def _pred(self, args: Sequence[float]) -> NDArray:
        # must return array of full length, mask not applied yet
        p = super()._pred(args)
        # normalise probability of remaining bins
        ma = self.mask
        if ma is not None:
            p /= np.sum(p[ma])
        # scale probabilities with total number of entries of unmasked bins in
        # histogram; not cached, so that in-place edits of the counts are visible
        return p * self._counts().sum()

    def _pred_and_grad(self, args: Sequence[float]) -> tuple[NDArray, NDArray]:
        # pg and p must be arrays of full length, mask not applied yet
        pg = super()._pred_grad(args)
        p = super()._pred(args)
        ma = self.mask
        # normalise probability of remaining bins
        if ma is not None:
            psum = np.sum(p[ma])
            # sum over all bin axes; pg[:, ma] keeps the trailing axes of a
            # multi-dimensional histogram, so it needs a reshape to broadcast over p
            corr = np.sum(pg[:, ma].reshape(len(pg), -1), axis=1)
            p /= psum
            # Apply the quotient rule without squaring a small probability sum.
            pg = (pg - p * corr.reshape((-1,) + (1,) * p.ndim)) / psum
        # scale probabilities with total number of entries of unmasked bins in histogram
        ntot = self._counts().sum()
        return p * ntot, pg * ntot

    def _total(self, points: NDArray) -> float:
        return self._chi2(np.reshape(self._bohm_zech_n, -1), points)

    def _total_grad(self, points: NDArray, grad: NDArray) -> NDArray:
        if self._bohm_zech_s is None:
            n = np.reshape(self._bohm_zech_n, -1)
            return _multinomial_chi2_grad(n, points, grad)
        return super()._total_grad(points, grad)

    def _point_derivatives(self, points: NDArray) -> tuple[NDArray, NDArray]:
        first, second = super()._point_derivatives(points)
        if self._bohm_zech_s is None:
            first -= 2  # multinomial_chi2 does not contain the sum of the prediction
        return first, second


class ExtendedBinnedNLL(BinnedCostWithModel):
    """
    Binned extended negative log-likelihood.

    Use this if shape and normalization of the fitted PDF are of interest and the data
    is binned. This cost function works with normal and weighted histograms. The
    histogram can be one- or multi-dimensional.

    The cost function works for both weighted data. The cost function assumes that
    the weights are independent of the data. This is not the case for sWeights, and
    the uncertaintes for results obtained with sWeights will only be approximately
    correct, see C. Langenbruch, Eur.Phys.J.C 82 (2022) 5, 393.

    The cost function has a minimum value that is asymptotically chi2-distributed. It is
    constructed from the log-likelihood assuming a poisson distribution and using the
    saturated model as a reference.
    """

    __slots__ = ()

    @property
    def scaled_cdf(self) -> Model:
        """Get integrated density model."""
        return self._model

    def __init__(
        self,
        n: ArrayLike,
        xe: ArrayLike | Sequence[ArrayLike],
        scaled_cdf: Model,
        *,
        verbose: int = 0,
        grad: ModelGradient | None = None,
        use_pdf: str = "",
        name: Sequence[str] | None = None,
    ):
        """
        Initialize cost function with data and model.

        Parameters
        ----------
        n : array-like
            Histogram counts. If this is an array with dimension D+1, where D is the
            number of histogram axes, then the last dimension must have two elements
            and is interpreted as pairs of sum of weights and sum of weights squared.
        xe : array-like or collection of array-like
            Bin edge locations, must be len(n) + 1, where n is the number of bins.
            If the histogram has more than one axis, xe must be a collection of the
            bin edge locations along each axis.
        scaled_cdf : callable
            Scaled Cumulative density function of the form f(xe, par0, [par1, ...]),
            where xe is a bin edge and par0, ... are model parameters.  If the model is
            multivariate, xe must be an array-like with shape (D, N), where D is the
            dimension and N is the number of points where the model is evaluated.
        verbose : int, optional
            Verbosity level. 0: is no output (default). 1: print current args and
            negative log-likelihood value.
        grad: callable or None, optional
            Optionally pass the gradient of the cdf (Default is None). Has the same
            calling signature like the cdf, but must return an array with the shape (K,
            N), where N is the number of data points and K is the number of parameters.
            The gradient can be used by Minuit to improve or speed up convergence.
        use_pdf: str, optional
            Either "", "numerical", or "approximate". If the model cdf is not available,
            but the model pdf is, this option can be set to "numerical" or "approximate"
            to compute the integral of the pdf over the bin patch. The option
            "numerical" uses numerical integration, which is accurate but
            computationally expensive and only supported for 1D histograms. The option
            "approximate" uses the zero-order approximation of evaluating the pdf at the
            bin center, multiplied with the bin area. This is fast and works in higher
            dimensions, but can lead to biased results if the curvature of the pdf
            inside the bin is significant.
        name : sequence of str or None, optional
            Optional names for each parameter of the model (in order). Must have the
            same length as there are model parameters. Default is None.
        """
        super().__init__(n, xe, scaled_cdf, verbose, grad, use_pdf, name)


class LeastSquares(MaskedCostWithPulls):
    """
    Least-squares cost function (aka chisquare function).

    Use this if you have data of the form (x, y +/- yerror), where x can be
    one-dimensional or multi-dimensional, but y is always one-dimensional. See
    :meth:`__init__` for details on how to use a multivariate model.
    """

    __slots__ = "_cost", "_cost_grad", "_loss", "_model", "_model_grad", "_ndim"

    _loss: str | LossFunction
    _cost: Callable[[ArrayLike, ArrayLike, ArrayLike], float]
    _cost_grad: Callable[[NDArray, NDArray, NDArray, NDArray], NDArray] | None
    _model: Model
    _model_grad: ModelGradient | None
    _ndim: int

    @property
    def x(self) -> NDArray:
        """Get explanatory variables."""
        return self._x_columns(self.data)

    @x.setter
    def x(self, value: ArrayLike):
        if self._ndim == 1:
            self.data[:, 0] = _norm(value)
        else:
            self.data[:, : self._ndim] = _norm(value).T
        self._update_cache()

    @property
    def y(self) -> NDArray:
        """Get samples."""
        return self.data[:, self._ndim]

    @y.setter
    def y(self, value: ArrayLike):
        self.data[:, self._ndim] = _norm(value)
        self._update_cache()

    @property
    def yerror(self) -> NDArray:
        """Get sample uncertainties."""
        return self.data[:, self._ndim + 1]

    @yerror.setter
    def yerror(self, value: ArrayLike):
        self.data[:, self._ndim + 1] = _norm(value)
        self._update_cache()

    @property
    def model(self) -> Model:
        """Get model of the form y = f(x, par0, [par1, ...])."""
        if len(self._parameters) == 1:
            return lambda x, *args: (
                self._model(x, args) if len(args) > 1 else self._model(x, *args)
            )
        else:
            return self._model

    @property
    def loss(self) -> str | LossFunction:
        """Get loss function."""
        return self._loss

    @loss.setter
    def loss(self, loss: str | LossFunction):
        self._loss = loss
        match loss:
            case str("linear"):
                self._cost = chi2
                self._cost_grad = _chi2_grad
            case str("soft_l1"):
                self._cost = _soft_l1_cost  # type: ignore
                self._cost_grad = _soft_l1_cost_grad
            case str():
                raise ValueError(f"unknown loss {loss!r}")
            case LossFunction():
                self._cost = lambda y, ye, ym: np.sum(loss(_z_squared(y, ye, ym)))
                self._cost_grad = None
            case _:
                raise ValueError("loss must be str or LossFunction")

    def __init__(
        self,
        x: ArrayLike,
        y: ArrayLike,
        yerror: ArrayLike,
        model: Model,
        *,
        loss: str | LossFunction = "linear",
        verbose: int = 0,
        grad: ModelGradient | None = None,
        name: Sequence[str] | None = None,
    ):
        """
        Initialize cost function with data and model.

        Parameters
        ----------
        x : array-like
            Locations where the model is evaluated. If the model is multivariate, x must
            have shape (D, N), where D is the number of dimensions and N the number of
            data points.
        y : array-like
            Observed values. Must have the same length as x.
        yerror : array-like or float
            Estimated uncertainty of observed values. Must have same shape as y or be a
            scalar, which is then broadcasted to same shape as y.
        model : callable
            Function of the form f(x, par0, [par1, ...]) whose output is compared to
            observed values, where x is the location and par0, ... are model parameters.
            If the model is multivariate, x has shape (D, N), where D is the number
            of dimensions and N the number of data points.
        loss : str or callable, optional
            The loss function can be modified to make the fit robust against outliers,
            see scipy.optimize.least_squares for details. Only "linear" (default) and
            "soft_l1" are currently implemented, but users can pass any loss function as
            this argument. It should be a monotonic, twice differentiable function,
            which accepts the squared residual and returns a modified squared residual.
        verbose : int, optional
            Verbosity level. 0: is no output (default). 1: print current args and
            negative log-likelihood value.

        Notes
        -----
        Alternative loss functions make the fit more robust against outliers by
        weakening the pull of outliers. The mechanical analog of a least-squares fit is
        a system with attractive forces. The points pull the model towards them with a
        force whose potential is given by :math:`rho(z)` for a squared-offset :math:`z`.
        The plot shows the standard potential in comparison with the weaker soft-l1
        potential, in which outliers act with a constant force independent of their
        distance.

        .. plot:: plots/loss.py
        """
        x = _norm(x)
        y = _norm(y)
        assert x.ndim >= 1  # guaranteed by _norm

        self._ndim = x.shape[0] if x.ndim > 1 else 1
        self._model = model
        self._model_grad = grad
        self.loss = loss

        x = np.atleast_2d(x)
        # .T of the stack is Fortran-ordered, so columns are contiguous views
        data = np.stack(np.broadcast_arrays(*x, y, yerror)).T
        super().__init__(_model_parameters(model, name), data, verbose)

    def _x_columns(self, data: NDArray) -> NDArray:
        t = data.T
        return t[0] if self._ndim == 1 else t[: self._ndim]

    def _ndata(self):
        return len(self._masked)

    def visualize(
        self, args: ArrayLike, model_points: int | Sequence[float] = 0
    ) -> tuple[tuple[NDArray, NDArray, NDArray], tuple[NDArray, NDArray]]:
        """
        Visualize data and model agreement (requires matplotlib).

        The visualization is drawn with matplotlib.pyplot into the current axes.

        Parameters
        ----------
        args : array-like
            Parameter values.

        model_points : int or array-like, optional
            How many points to use to draw the model. Default is 0, in this case
            an smart sampling algorithm selects the number of points. If array-like,
            it is interpreted as the point locations.
        """
        from matplotlib import pyplot as plt

        args = _norm(args)

        if self._ndim > 1:
            raise ValueError("visualize is not implemented for multi-dimensional data")

        x, y, ye = self._masked.T
        plt.errorbar(x, y, ye, fmt="ok")

        xmin = np.min(x)
        xmax = np.max(x)
        if isinstance(model_points, Iterable):
            xm = np.array(model_points)
            ym = self.model(xm, *args)
        elif model_points > 0:
            # beware, x may not be sorted
            if _detect_log_spacing(x):
                xm = np.geomspace(xmin, xmax, model_points)
            else:
                xm = np.linspace(xmin, xmax, model_points)
            ym = self.model(xm, *args)
        else:
            xm, ym = _smart_sampling(lambda x: self.model(x, *args), xmin, xmax)
        plt.plot(xm, ym)
        return (x, y, ye), (xm, ym)

    def prediction(self, args: Sequence[float]) -> NDArray:
        """
        Return the prediction from the fitted model.

        Parameters
        ----------
        args : array-like
            Parameter values.

        Returns
        -------
        NDArray
            Model prediction for each bin.
        """
        return self.model(self.x, *args)

    def _pulls(self, args: Sequence[float]) -> NDArray:
        y = self.y.copy()
        ye = self.yerror.copy()
        ym = self.prediction(args)

        ma = ye == 0
        if self.mask is not None:
            ma = ma | _exclusion_from_mask(self.mask, y.shape[0])
        y[ma] = np.nan
        ye[ma] = np.nan
        return (y - ym) / ye

    def _pred(self, args: Sequence[float]) -> NDArray:
        ym = self._model(self._x_columns(self._masked), *args)
        return _normalize_output(ym, "model", self._ndata())

    def _pred_grad(self, args: Sequence[float]) -> NDArray:
        if self._model_grad is None:
            raise ValueError("no gradient available")  # pragma: no cover
        ymg = self._model_grad(self._x_columns(self._masked), *args)
        return _normalize_output(ymg, "model gradient", self.npar, self._ndata())

    def _total(self, points: NDArray) -> float:
        y, ye = self._masked.T[self._ndim :]
        return self._cost(y, ye, points)

    def _grad(self, args: Sequence[float]) -> NDArray:
        if self._cost_grad is None:
            raise ValueError("no cost gradient available")  # pragma: no cover
        y, ye = self._masked.T[self._ndim :]
        ym = self._pred(args)
        ymg = self._pred_grad(args)
        return self._cost_grad(y, ye, ym, ymg)

    def _has_grad(self) -> bool:
        return self._model_grad is not None and self._cost_grad is not None

    def _can_linearize(self) -> bool:
        return self._cost_grad is not None

    def _points(self, args: Sequence[float]) -> NDArray:
        return self._pred(args)

    def _points_grad(self, args: Sequence[float]) -> NDArray:
        return self._pred_grad(args)

    def _point_derivatives(self, points: NDArray) -> tuple[NDArray, NDArray]:
        y, ye = self._masked.T[self._ndim :]
        z = (points - y) / ye
        d, w = 2 * z / ye, 2 / ye**2
        if self._cost_grad is _soft_l1_cost_grad:
            r = np.hypot(1, z)
            return d / r, w / r**3
        return d, w


class NormalConstraint(Cost):
    """
    Gaussian penalty for one or several parameters.

    The Gaussian penalty acts like a pseudo-measurement of the parameter itself, based
    on a (multi-variate) normal distribution. Penalties can be set for one or several
    parameters at once (which is more efficient). When several parameter are
    constrained, one can specify the full covariance matrix of the parameters.

    Notes
    -----
    It is sometimes necessary to add a weak penalty on a parameter to avoid
    instabilities in the fit. A typical example in high-energy physics is the fit of a
    signal peak above some background. If the amplitude of the peak vanishes, the shape
    parameters of the peak become unconstrained and the fit becomes unstable. This can
    be avoided by adding weak (large uncertainty) penalty on the shape parameters whose
    pull is negligible if the peak amplitude is non-zero.

    This class can also be used to approximately include external measurements of some
    parameters, if the original cost function is not available or too costly to compute.
    If the external measurement was performed in the asymptotic limit with a large
    sample, a Gaussian penalty is an accurate statistical representation of the external
    result.
    """

    __slots__ = "_cov", "_covinv", "_expected"

    def __init__(
        self,
        args: str | Iterable[str],
        value: ArrayLike,
        error: ArrayLike,
    ):
        """
        Initialize the normal constraint with expected value(s) and error(s).

        Parameters
        ----------
        args : str or sequence of str
            Parameter name(s).
        value : float or array-like
            Expected value(s). Must have same length as `args`.
        error : float or array-like
            Expected error(s). If 1D, must have same length as `args`. If 2D, must be
            the covariance matrix of the parameters.
        """
        tp_args = (args,) if isinstance(args, str) else tuple(args)
        nargs = len(tp_args)
        # copy, since the setters write into these arrays
        self._expected = _norm(value, copy=True)
        if self._expected.ndim > 1:
            raise ValueError("value must be a scalar or one-dimensional")
        # args can be a vector of values, in this case we have nargs == 1
        if nargs > 1 and len(self._expected) != nargs:
            raise ValueError("size of value does not match size of args")
        self._cov = _norm(error, copy=True)
        if len(self._cov) != len(self._expected):
            raise ValueError("size of error does not match size of value")
        if self._cov.ndim < 2:
            self._cov **= 2
        elif self._cov.ndim == 2:
            if not is_positive_definite(self._cov):
                raise ValueError("covariance matrix is not positive definite")
        else:
            raise ValueError("covariance matrix cannot have more than two dimensions")
        self._covinv = _covinv(self._cov)
        super().__init__({k: None for k in tp_args}, False)

    @property
    def covariance(self) -> NDArray:
        """
        Get expected covariance of parameters.

        Can be 1D (diagonal of covariance matrix) or 2D (full covariance matrix).
        """
        return self._cov

    @covariance.setter
    def covariance(self, value: ArrayLike):
        value = _norm(value)
        if value.ndim == 1:
            value = np.broadcast_to(value, self._expected.shape)
        elif value.ndim == 2:
            size = len(self._expected)
            if value.shape != (size, size):
                raise ValueError("size of covariance does not match size of value")
            if not is_positive_definite(value):
                raise ValueError("covariance matrix is not positive definite")
        else:
            raise ValueError("covariance matrix cannot have more than two dimensions")
        cov = np.array(value, dtype=self._cov.dtype, copy=True)
        covinv = _covinv(cov)
        if cov.shape == self._cov.shape:
            self._cov[...] = cov
        else:
            self._cov = cov
        self._covinv = covinv

    @property
    def value(self) -> NDArray:
        """Get expected parameter values."""
        return self._expected

    @value.setter
    def value(self, value: ArrayLike):
        self._expected[:] = value

    def _delta(self, args: Sequence[float]) -> NDArray:
        delta = args - self._expected
        if delta.shape == (1, self._expected.size):
            return delta[0]
        return delta

    def _value(self, args: Sequence[float]) -> float:
        delta = self._delta(args)
        if self._covinv.ndim < 2:
            return np.sum(delta**2 * self._covinv)
        return np.einsum("i,ij,j", delta, self._covinv, delta)

    def _grad(self, args: Sequence[float]) -> NDArray:
        delta = self._delta(args)
        if self._covinv.ndim < 2:
            return 2 * delta * self._covinv
        return 2 * self._covinv @ delta

    def _has_grad(self) -> bool:
        return True

    def _can_linearize(self) -> bool:
        return True

    def _linearize(
        self, args: Sequence[Any], points: Any, steps: NDArray
    ) -> tuple[NDArray, NDArray]:
        h = 2 * self._covinv
        return self._grad(args), np.diag(h) if h.ndim < 2 else h

    def _ndata(self):
        return len(self._expected)

    def visualize(self, args: ArrayLike) -> None:
        """
        Visualize data and model agreement (requires matplotlib).

        The visualization is drawn with matplotlib.pyplot into the current axes.

        Parameters
        ----------
        args : array-like
            Parameter values.
        """
        from matplotlib import pyplot as plt

        args = np.atleast_1d(args)

        par = self._parameters
        val = self.value
        cov = self.covariance
        if cov.ndim == 2:
            cov = np.diag(cov)
        err = np.sqrt(cov)

        n = len(par)

        max_pull = 0
        for i, (v, e, a) in enumerate(zip(val, err, args, strict=True)):
            pull = (a - v) / e
            max_pull = max(abs(pull), max_pull)
            plt.errorbar(pull, -i, 0, 1, fmt="o", color="C0")
        plt.axvline(0, color="k")
        plt.xlim(-max_pull - 1.1, max_pull + 1.1)
        yaxis = plt.gca().yaxis
        yaxis.set_ticks(-np.arange(n))
        yaxis.set_ticklabels(par)
        plt.ylim(-n + 0.5, 0.5)


def _norm(value: ArrayLike, copy: bool = False) -> NDArray:
    value = np.atleast_1d(value)
    dtype = value.dtype if value.dtype.kind == "f" else np.float64
    if copy:
        return np.array(value, dtype=dtype, copy=True)
    # np.asarray copies only if needed on both NumPy 1 and 2.
    return np.asarray(value, dtype=dtype)


def _covinv(array):
    return np.linalg.inv(array) if array.ndim == 2 else 1.0 / array


def _normalize_output(x, kind, *shape, msg=None):
    if not isinstance(x, np.ndarray):
        if msg is None:
            msg = f"{kind} should return numpy array, but returns {type(x)}"
        else:
            msg = f"{kind} should return numpy array {msg}, but returns {type(x)}"
        warnings.warn(msg, PerformanceWarning, stacklevel=2)
        x = np.array(x)
        if x.dtype.kind != "f":
            x = x.astype(float)
    if x.ndim < len(shape) and x.size == np.prod(shape):
        return x.reshape(*shape)
    elif x.shape != shape:
        # NumPy 2 uses a numpy int here
        pretty_shape = tuple(int(i) for i in shape)
        msg = (
            f"output of {kind} has shape {x.shape!r}, but {pretty_shape!r} is required"
        )
        raise ValueError(msg)
    return x


def _shape_from_xe(xe):
    if isinstance(xe[0], Iterable):
        return tuple(len(xei) - 1 for xei in xe)
    return (len(xe) - 1,)


def _model_parameters(
    model: Callable, name: Sequence[str] | None
) -> dict[str, tuple[float, float] | None]:
    # strip first argument from model
    ann = describe(model, annotations=True)
    if not ann:
        # for example, a model with the signature f(*args)
        if not name:
            raise ValueError(
                "cannot detect the parameters of the model from its signature, "
                "which should have the form f(x, par0, [par1, ...])"
            )
        return dict.fromkeys(name)
    args = iter(ann)
    next(args)
    params: dict[str, tuple[float, float] | None] = {k: ann[k] for k in args}
    if name:
        if len(params) == len(name):
            params = {n: att for (n, att) in zip(name, params.values(), strict=True)}
        elif len(params) > 0:
            raise ValueError("length of name does not match number of model parameters")
        else:
            params = {n: None for n in name}
    return params
