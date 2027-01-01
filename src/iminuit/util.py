"""
Data classes and utilities used by :class:`iminuit.Minuit`.

You can look up the interface of data classes that iminuit uses here.
"""

from __future__ import annotations

__lazy_modules__ = {
    "collections.abc",
    "iminuit",
    "iminuit.typing",
    "iminuit.warnings",
    "importlib.util",
    "itertools",
    "numpy.typing",
    "operator",
    "types",
    "warnings",
}

import abc
import importlib.util
import inspect
import itertools
import operator
import sys
import warnings
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from time import perf_counter
from types import EllipsisType
from typing import (
    Annotated,
    Any,
    SupportsIndex,
    TypeVar,
    get_args,
    get_origin,
    overload,
)

import numpy as np
from numpy.typing import ArrayLike, NDArray

from iminuit import _repr_html, _repr_text
from iminuit.typing import Cost, CostVector, Key, UserBound
from iminuit.warnings import HesseFailedWarning, IMinuitWarning, PerformanceWarning

T = TypeVar("T")

__all__ = (
    "FMin",
    "FixedView",
    "HesseFailedWarning",
    "IMinuitWarning",
    "LimitView",
    "MError",
    "MErrors",
    "Matrix",
    "Param",
    "Params",
    "PerformanceWarning",
    "ValueView",
    "describe",
    "g2",
    "gradient",
    "hessian",
    "is_jupyter",
    "is_module_available",
    "is_positive_definite",
    "make_with_signature",
    "merge_signatures",
)


class BasicView(abc.ABC):
    """
    Array-like view of parameter state.

    Derived classes need to implement methods _set and _get to access
    specific properties of the parameter state.

    :meta private:
    """

    __slots__ = ("_minuit", "_ndim")

    def __init__(self, minuit: Any, ndim: int = 0):
        # Users should not call this __init__, instances are created by the library
        self._minuit = minuit
        self._ndim = ndim

    def __iter__(self) -> Generator:
        """Get iterator over values."""
        for i in range(len(self)):
            yield self._get(i)

    def __len__(self) -> int:
        """Get number of paramters."""
        return self._minuit.npar

    @abc.abstractmethod
    def _get(self, idx: int) -> Any:
        return NotImplemented  # pragma: no cover

    @abc.abstractmethod
    def _set(self, idx: int, value: Any) -> None: ...  # pragma: no cover

    def __getitem__(self, key: Key) -> Any:
        """
        Get values of the view.

        Parameters
        ----------
        key: int, str, slice, list of int or str
            If the key is an int or str, return corresponding value.
            If it is a slice, list of int or str, return the corresponding subset.
        """
        index = _key2index(self._minuit._var2pos, key)
        if isinstance(index, list):
            return [self._get(i) for i in index]
        return self._get(index)

    def __setitem__(self, key: Key, value: Any) -> None:
        """Assign new value at key, which can be index, parameter name, or slice."""
        self._minuit._copy_state_if_needed()
        index = _key2index(self._minuit._var2pos, key)
        if isinstance(index, list):
            # support basic broadcasting; None is a scalar for every view
            if value is None or _ndim(value) == self._ndim:
                for i in index:
                    self._set(i, value)
            else:
                if len(value) != len(index):
                    raise ValueError("length of argument does not match slice")
                for i, v in zip(index, value, strict=True):
                    self._set(i, v)
        else:
            self._set(index, value)

    def __eq__(self, other: object) -> bool:
        """Return true if all values are equal."""
        a, b = np.broadcast_arrays(np.asarray(self), np.asarray(other))
        return bool(np.all(a == b))

    def __repr__(self) -> str:
        """Get detailed text representation."""
        s = f"<{self.__class__.__name__}"
        for k, v in zip(self._minuit._pos2var, self, strict=True):
            s += f" {k}={v}"
        s += ">"
        return s

    def to_dict(self) -> dict[str, float]:
        """Obtain dict representation."""
        return {k: self._get(i) for i, k in enumerate(self._minuit._pos2var)}


def _ndim(obj: Any) -> int:
    nd = 0
    # A str is Iterable, but indexing it yields another str, which would
    # cause an infinite loop here; treat it (and other str-likes) as scalar.
    while isinstance(obj, Iterable) and not isinstance(obj, str):
        nd += 1
        for x in obj:
            if x is not None:
                obj = x
                break
        else:
            break
    return nd


class ValueView(BasicView):
    """Array-like view of parameter values."""

    def _get(self, idx: int) -> float:
        return self._minuit._last_state[idx].value

    def _set(self, idx: int, value: float) -> None:
        self._minuit._last_state.set_value(idx, value)


class ErrorView(BasicView):
    """Array-like view of parameter errors."""

    def _get(self, idx: int) -> float:
        return self._minuit._last_state[idx].error

    def _set(self, idx: int, value: float) -> None:
        if value <= 0:
            warnings.warn(
                "Assigned errors must be positive. "
                "Non-positive values are replaced by a heuristic.",
                IMinuitWarning,
                stacklevel=2,
            )
            # same heuristic as for the initial error, based on the parameter value
            value = _guess_initial_step(self._minuit._last_state[idx].value)
        self._minuit._last_state.set_error(idx, value)


class FixedView(BasicView):
    """Array-like view of whether parameters are fixed."""

    def _get(self, idx: int) -> bool:
        return self._minuit._last_state[idx].is_fixed

    def _set(self, idx: int, value: bool) -> None:
        if value:
            self._minuit._last_state.fix(idx)
        else:
            self._minuit._last_state.release(idx)

    def __invert__(self) -> list:
        """Return list with inverted elements."""
        return [not self._get(i) for i in range(len(self))]


class LimitView(BasicView):
    """Array-like view of parameter limits."""

    def __init__(self, minuit: Any):
        # Users should not call this __init__, instances are created by the library
        super().__init__(minuit, 1)

    def _get(self, idx: int) -> tuple[float, float]:
        p = self._minuit._last_state[idx]
        return (
            p.lower_limit if p.has_lower_limit else -np.inf,
            p.upper_limit if p.has_upper_limit else np.inf,
        )

    def _set(self, idx: int, value: UserBound) -> None:
        # validate first, so that a rejected value leaves the old limits in place
        low, high = _normalize_limit(value)
        state = self._minuit._last_state
        val = state[idx].value
        err = state[idx].error
        # changing limits is a cheap operation, start from clean state
        state.remove_limits(idx)
        if low != -np.inf and high != np.inf:  # both must be set
            if low == high:
                state.fix(idx)
            else:
                state.set_limits(idx, low, high)
        elif low != -np.inf:  # lower limit must be set
            state.set_lower_limit(idx, low)
        elif high != np.inf:  # lower limit must be set
            state.set_upper_limit(idx, high)
        # bug in Minuit2: must set parameter value and error again after changing limits
        if val < low:
            val = low
        elif val > high:
            val = high
        state.set_value(idx, val)
        state.set_error(idx, err)


def _normalize_limit(lim: Iterable | None) -> tuple[float, float]:
    if lim is None:
        return (-np.inf, np.inf)
    a, b = lim
    if a is None:
        a = -np.inf
    if b is None:
        b = np.inf
    if a > b:
        raise ValueError(f"limit {lim!r} is invalid")
    return a, b


class Matrix(np.ndarray):
    """
    Enhanced Numpy ndarray.

    Works like a normal ndarray in computations, but also supports pretty printing in
    ipython and Jupyter notebooks. Elements can be accessed via indices or parameter
    names.
    """

    __slots__ = ("_var2pos",)

    def __new__(cls, parameters: dict | tuple) -> Any:  # noqa D102
        # Users should not call __new__, instances are created by the library
        match parameters:
            case dict():
                var2pos = parameters
            case tuple():
                var2pos = {x: i for i, x in enumerate(parameters)}
            case _:
                raise TypeError("parameters must be tuple or dict")
        n = len(parameters)
        obj: Any = super().__new__(cls, (n, n))
        obj._var2pos = var2pos
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        """For internal use."""
        if obj is None:
            self._var2pos: dict[str, int] = {}
        else:
            self._var2pos = getattr(obj, "_var2pos", {})

    def _is_square(self) -> bool:
        return self.ndim == 2 and self.shape[0] == self.shape[1]

    def _names(self) -> tuple[str, ...]:
        # Positional labels if names are unknown or stale, e.g. after numpy
        # fancy indexing produced a non-square matrix.
        if self._is_square() and self.shape[0] == len(self._var2pos):
            return tuple(self._var2pos)
        return tuple(str(i) for i in range(len(self)))

    def __getitem__(  # type:ignore
        self,
        key: Key | tuple[Key, Key] | Iterable[Key] | NDArray,
    ) -> Any:  # a number, vector, or matrix, depending on key
        """Get matrix element at key."""
        var2pos = self._var2pos

        def trafo(key):
            match key:
                case str():
                    return var2pos[key]
                case slice(start=start, stop=stop, step=step):
                    return slice(trafo(start), trafo(stop), step)
                case tuple():
                    return tuple(trafo(k) for k in key)
                case _:
                    return key

        if self.ndim != 2:
            # a row, a column or the result of np.diag
            return super().__getitem__(trafo(key))

        if isinstance(key, slice):
            # slice returns square matrix
            sl = trafo(key)
            sub: Any = super().__getitem__((sl, sl))
            positions = range(len(self))[sl]
        elif isinstance(key, Iterable) and not isinstance(
            key, (str, tuple, np.ndarray)
        ):
            # iterable returns square matrix
            key = list(key)
            if key and all(isinstance(k, (bool, np.bool_)) for k in key):
                if len(key) != len(self):
                    raise IndexError(
                        "boolean mask length does not match matrix dimension"
                    )
                positions = [i for i, k in enumerate(key) if k]
            else:
                positions = [trafo(k) for k in key]
            sub = super().__getitem__(np.ix_(positions, positions))
        else:
            return super().__getitem__(trafo(key))

        # names of the square sub-matrix, if the names of this matrix are known
        names = tuple(var2pos) if len(var2pos) == len(self) else ()
        sub._var2pos = {names[p]: i for i, p in enumerate(positions)} if names else {}
        return sub

    def to_dict(self) -> dict[tuple[str, str], float]:
        """
        Convert matrix to dict.

        Since the matrix is symmetric, the dict only contains the upper triangular
        matrix.
        """
        names = self._names()
        rows = np.asarray(self, dtype=float).tolist()
        return {
            (pi, pj): rows[i][j]
            for i, pi in enumerate(names)
            for j, pj in enumerate(names[i:], i)
        }

    def to_table(self) -> tuple[list[list[str]], tuple[str, ...]]:
        """
        Convert matrix to tabular format.

        The output is consumable by the external
        `tabulate <https://pypi.org/project/tabulate>`_ module.

        Examples
        --------
        >>> import tabulate as tab
        >>> from iminuit import Minuit
        >>> m = Minuit(lambda x, y: x ** 2 + y ** 2, x=1, y=2).migrad()
        >>> tab.tabulate(*m.covariance.to_table())
              x    y
        --  ---  ---
        x     1   -0
        y    -0    4
        """
        names = self._names()
        nums = _repr_text.matrix_format(self)
        tab = []
        n = len(self)
        for i, name in enumerate(names):
            tab.append([name] + [nums[n * i + j] for j in range(n)])
        return tab, names

    def correlation(self) -> Matrix:
        """
        Compute and return correlation matrix.

        If the matrix is already a correlation matrix, this effectively returns a copy
        of the original matrix.
        """
        d = np.diag(self) ** 0.5
        # Leave fixed parameters at zero without perturbing small variances.
        d[d == 0] = 1
        corr: Any = self / np.outer(d, d)
        return corr

    def __repr__(self):
        """Get detailed text representation."""
        return super().__str__()

    def __str__(self):
        """Get user-friendly text representation."""
        if not self._is_square():
            return repr(self)
        return _repr_text.matrix(self)

    def _repr_html_(self):
        if not self._is_square():
            return f"<pre>{self!r}</pre>"
        return _repr_html.matrix(self)

    def _repr_pretty_(self, p, cycle):
        if cycle:
            p.text("<Matrix ...>")
        else:
            p.text(str(self))

    # ndarray uses __reduce__ for pickling instead of __getstate__
    def __reduce__(self):
        """Get representation for pickling and copying."""
        restore, args, state = super().__reduce__()
        return restore, args, (state, self._var2pos)

    def __setstate__(self, state):
        """Restore from pickled state."""
        state, self._var2pos = state
        super().__setstate__(state)


class FMin:
    """
    Function minimum view.

    This object provides detailed metadata about the function minimum. Inspect this to
    check what exactly happened if the fit did not converge. Use the attribute
    :attr:`iminuit.Minuit.fmin` to get the best fit values, their uncertainties, or the
    function value at the minimum. For convenience, you can also get a basic OK from
    :class:`iminuit.Minuit` with the methods :attr:`iminuit.Minuit.valid` and
    :attr:`iminuit.Minuit.accurate`.

    See Also
    --------
    :attr:`iminuit.Minuit.values`
    :attr:`iminuit.Minuit.errors`
    :attr:`iminuit.Minuit.merrors`
    :attr:`iminuit.Minuit.covariance`
    :attr:`iminuit.Minuit.fval`
    :attr:`iminuit.Minuit.valid`
    :attr:`iminuit.Minuit.accurate`
    """

    __slots__ = (
        "_algorithm",
        "_earlier",
        "_edm_goal",
        "_has_parameters_at_limit",
        "_ndof",
        "_nfcn",
        "_nfcn_start",
        "_ng2",
        "_ngrad",
        "_nhessian",
        "_src",
        "_time",
    )

    def __init__(
        self,
        fmin: Any,
        algorithm: str,
        nfcn: int,
        ngrad: int,
        ng2: int,
        nhessian: int,
        ndof: float,
        edm_goal: float,
        time: float,
        earlier: tuple[tuple[str, Any], ...] = (),
        nfcn_start: int = 0,
    ):
        # Users should not call this __init__, instances are created by the library
        self._src = fmin
        self._earlier = earlier
        # Value of Minuit.nfcn when the first attempt started. Each attempt counts its
        # calls from zero.
        self._nfcn_start = nfcn_start
        self._algorithm = algorithm
        self._has_parameters_at_limit = False
        for mp in fmin.state:
            if mp.is_fixed or not mp.has_limits:
                continue
            v = mp.value
            e = mp.error
            lb = mp.lower_limit if mp.has_lower_limit else -np.inf
            ub = mp.upper_limit if mp.has_upper_limit else np.inf
            # the 0.5 error threshold is somewhat arbitrary
            self._has_parameters_at_limit |= min(v - lb, ub - v) < 0.5 * e
        self._nfcn = nfcn
        self._ngrad = ngrad
        self._ng2 = ng2
        self._nhessian = nhessian
        self._ndof = ndof
        self._edm_goal = edm_goal
        self._time = time

    @property
    def algorithm(self) -> str:
        """Get algorithm that was used to compute the function minimum."""
        return self._algorithm

    @property
    def iterations(self) -> NDArray:
        """
        Get the points that the minimizer accepted on the way to the minimum.

        This is a structured array with one row for each point and the fields:

        - ``algorithm``: name of the minimizer.
        - ``nfcn``: value of :attr:`iminuit.Minuit.nfcn` when the point was accepted.
        - ``fval``: function value.
        - ``edm``: estimated distance to minimum.
        - ``values``: parameter values, NaN if they are not stored.

        The first point of each attempt is the start. If the first attempt of
        :meth:`iminuit.Minuit.migrad` failed, all attempts are listed, with Simplex in
        between. A last point with the same function value comes from Hesse, which
        computes a new EDM.

        Use this to see why a fit is slow or does not converge. For example, plot the
        EDM over the number of calls::

            it = m.fmin.iterations
            plt.semilogy(it["nfcn"], it["edm"])

        Trial points that were not accepted and the steps for numerical derivatives are
        not included. To see every call, use :attr:`iminuit.Minuit.record_calls`. Both
        count the calls in the same way.
        """
        rows = []
        nfcn = self._nfcn_start
        for algorithm, fm in (*self._earlier, (self._algorithm, self._src)):
            rows += [(algorithm, nfcn + n, *row) for n, *row in fm.iterations]
            nfcn += fm.nfcn
        npar = len(self._src.state)
        result = np.empty(
            len(rows),
            [
                ("algorithm", f"U{max(len(row[0]) for row in rows)}"),
                ("nfcn", np.int64),
                ("fval", float),
                ("edm", float),
                ("values", float, (npar,)),
            ],
        )
        for i, (*row, values) in enumerate(rows):
            result[i] = (*row, np.nan if values is None else values)
        return result

    @property
    def edm(self) -> float:
        """
        Get Estimated Distance to Minimum.

        Minuit uses this criterion to determine whether the fit converged. It depends
        on the gradient and the Hessian matrix. It measures how well the current
        second order expansion around the function minimum describes the function, by
        taking the difference between the predicted (based on gradient and Hessian)
        function value at the minimum and the actual value.
        """
        return self._src.edm

    @property
    def edm_goal(self) -> float:
        """
        Get EDM threshold value for stopping the minimization.

        The threshold is allowed to be violated by a factor of 10 in some situations.

        This is the value that was used by the last algorithm. It does not change when
        :attr:`iminuit.Minuit.errordef` or :attr:`iminuit.Minuit.tol` are set after the
        fit.
        """
        return self._edm_goal

    @property
    def fval(self) -> float:
        """Get cost function value at the minimum."""
        return self._src.fval

    @property
    def reduced_chi2(self) -> float:
        """
        Get χ²/ndof of the fit.

        This returns NaN if the cost function is unbinned, errordef is not 1,
        or if the cost function does not report the degrees of freedom.
        """
        if np.isfinite(self._ndof) and self._ndof > 0 and self.errordef == 1:
            return self.fval / self._ndof
        return np.nan

    @property
    def has_parameters_at_limit(self) -> bool:
        """
        Return whether any bounded parameter was fitted close to a bound.

        The estimated error for the affected parameters is usually off. May be an
        indication to remove or loosen the limits on the affected parameter.
        """
        return self._has_parameters_at_limit

    @property
    def nfcn(self) -> int:
        """
        Get number of function calls so far.

        This is the total number when the minimum was computed or last updated by
        :meth:`iminuit.Minuit.hesse` or :meth:`iminuit.Minuit.minos`. It does not include
        later calls, for example by :meth:`iminuit.Minuit.mncontour`. The attribute
        :attr:`iminuit.Minuit.nfcn` is always up to date.
        """
        return self._nfcn

    @property
    def ngrad(self) -> int:
        """Get number of gradient calls so far."""
        return self._ngrad

    @property
    def ng2(self) -> int:
        """Get number of g2 calls so far."""
        return self._ng2

    @property
    def nhessian(self) -> int:
        """Get number of hessian calls so far."""
        return self._nhessian

    @property
    def is_valid(self) -> bool:
        """
        Return whether Migrad converged successfully.

        For it to return True, the following conditions need to be fulfilled:

          - :attr:`has_reached_call_limit` is False
          - :attr:`is_above_max_edm` is False

        Note: The actual verdict is computed inside the Minuit2 C++ code, so we
        cannot guarantee that is_valid is exactly equivalent to these conditions.
        """
        valid = self._src.is_valid
        if valid and self.edm < 0:
            return False
        return valid

    @property
    def has_valid_parameters(self) -> bool:
        """
        Return whether parameters are valid.

        This is the same as :attr:`is_valid` and only kept for backward compatibility.
        """
        return self.is_valid

    @property
    def has_accurate_covar(self) -> bool:
        """
        Return whether Minuit considers the covariance matrix accurate.

        This is True if the matrix was computed by the Hesse method. It is also True if
        the matrix is the approximation that Migrad updates while it runs, and this
        approximation changed by less than about 10 % in the last iterations. Migrad
        runs Hesse at the end only if the strategy is not 0 and the approximation
        changed by more than about 5 %, or if the strategy is 2.

        A small change does not prove that the approximation is good. It can be wrong if
        Migrad needed fewer iterations than there are parameters, or if it started from
        the covariance matrix of a previous fit that was not accurate. Call
        :meth:`iminuit.Minuit.hesse` after Migrad to be sure.
        """
        return self._src.has_accurate_covar

    @property
    def has_posdef_covar(self) -> bool:
        """
        Return whether the Hessian matrix is positive definite.

        This must be the case if the extremum is a minimum, otherwise it is a saddle
        point. If it returns False, the fitted result may be correct, but the reported
        uncertainties are false. This may affect some parameters or all of them.
        Possible causes:

            * Model contains redundanted parameters that are 100% correlated. Fix:
              remove the parameters that are 100% correlated.
            * Cost function is not computed in double precision. Fix: try adjusting
              :attr:`iminuit.Minuit.precision` or change the cost function to compute
              in double precision.
            * Cost function is not analytical near the minimum. Fix: change the cost
              function to something analytical. Functions are not analytical if:

                * It does computations based on (pseudo)random numbers.
                * It contains vertical steps, for example from code like this::

                      if cond:
                          return value1
                      else:
                          return value2
        """
        return self._src.has_posdef_covar

    @property
    def has_made_posdef_covar(self) -> bool:
        """
        Return whether the matrix was forced to be positive definite.

        While Migrad runs, it computes an approximation to the current Hessian matrix.
        It can happen that this approximation is not positive definite, but that is
        required to compute the next Newton step. Migrad then adds an appropriate
        diagonal matrix to enforce positive definiteness.

        If the fit has converged successfully, this should always return False. If
        Minuit forced the matrix to be positive definite, the parameter uncertainties
        are false, see :attr:`has_posdef_covar` for more details.
        """
        return self._src.has_made_posdef_covar

    @property
    def hesse_failed(self) -> bool:
        """Return whether the last call to Hesse failed."""
        return self._src.hesse_failed

    @property
    def has_covariance(self) -> bool:
        """
        Return whether a covariance matrix was computed at all.

        This is false if the Simplex minimization algorithm was used instead of
        Migrad, in which no approximation to the Hessian is computed.
        """
        return self._src.has_covariance

    @property
    def is_above_max_edm(self) -> bool:
        """
        Return whether the EDM value is above the convergence threshold.

        Returns True, if the fit did not converge; otherwise returns False.
        """
        return self._src.is_above_max_edm

    @property
    def has_reached_call_limit(self) -> bool:
        """
        Return whether Migrad exceeded the allowed number of function calls.

        Returns True true, the fit was stopped before convergence was reached;
        otherwise returns False.
        """
        return self._src.has_reached_call_limit

    @property
    def errordef(self) -> float:
        """Equal to the value of :attr:`iminuit.Minuit.errordef`."""
        return self._src.errordef

    @property
    def time(self) -> float:
        """Runtime of the last algorithm."""
        return self._time

    def __eq__(self, other: object) -> bool:
        """Return True if all attributes are equal."""
        if not isinstance(other, FMin):
            return NotImplemented

        def relaxed_equal(k: str, a: object, b: object) -> bool:
            a = getattr(a, k)
            b = getattr(b, k)
            if isinstance(a, float) and np.isnan(a):
                return isinstance(b, float) and bool(np.isnan(b))
            return a == b

        return all(relaxed_equal(k, self, other) for k in self.__slots__)

    def __repr__(self) -> str:
        """Get detailed text representation."""
        s = "<FMin"
        for key in sorted(dir(self)):
            if key.startswith("_") or key == "iterations":
                continue
            val = getattr(self, key)
            s += f" {key}={val!r}"
        s += ">"
        return s

    def __str__(self) -> str:
        """Get user-friendly text representation."""
        return _repr_text.fmin(self)

    def _repr_html_(self) -> str:
        return _repr_html.fmin(self)

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        if cycle:
            p.text("<FMin ...>")
        else:
            p.text(str(self))


@dataclass
class Param:
    """Data object for a single Parameter."""

    number: int
    name: str
    value: float
    error: float
    merror: tuple[float, float] | None
    is_const: bool
    is_fixed: bool
    lower_limit: float | None
    upper_limit: float | None

    def __repr__(self) -> str:
        """Get detailed text representation."""
        pairs = []
        for k, v in asdict(self).items():
            pairs.append(f"{k}={v!r}")
        return "Param(" + ", ".join(pairs) + ")"

    @property
    def has_limits(self) -> bool:
        """Query whether the parameter has an lower or upper limit."""
        return self.has_lower_limit or self.has_upper_limit

    @property
    def has_lower_limit(self) -> bool:
        """Query whether parameter has a lower limit."""
        return self.lower_limit is not None

    @property
    def has_upper_limit(self) -> bool:
        """Query whether parameter has an upper limit."""
        return self.upper_limit is not None

    def __str__(self) -> str:
        """Get user-friendly text representation."""
        return _repr_text.params([self])

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        if cycle:
            p.text("Param(...)")
        else:
            p.text(str(self))


class Params(tuple):
    """Tuple-like holder of parameter data objects."""

    __slots__ = ()

    def _repr_html_(self) -> str:
        return _repr_html.params(self)

    def to_table(self) -> tuple[list[list[int | str]], list[str]]:
        """
        Convert parameter data to a tabular format.

        The output is consumable by the external
        `tabulate <https://pypi.org/project/tabulate>`_ module.

        Examples
        --------
        >>> import tabulate as tab
        >>> from iminuit import Minuit
        >>> m = Minuit(lambda x, y: x ** 2 + (y / 2) ** 2 + 1, x=0, y=0)
        >>> m.fixed["x"] = True
        >>> m.migrad().minos()
        >>> tab.tabulate(*m.params.to_table())
          pos  name      value    error  error-    error+    limit-    limit+    fixed
        -----  ------  -------  -------  --------  --------  --------  --------  -------
            0  x             0      0.1                                          yes
            1  y             0      1.4  -1.0      1.0
        """
        header = [
            "pos",
            "name",
            "value",
            "error",
            "error-",
            "error+",
            "limit-",
            "limit+",
            "fixed",
        ]
        tab = []
        for i, mp in enumerate(self):
            name = mp.name
            row = [i, name]
            me = mp.merror
            if me:
                val, err, mel, meu = _repr_text.pdg_format(mp.value, mp.error, *me)
            else:
                val, err = _repr_text.pdg_format(mp.value, mp.error)
                mel = ""
                meu = ""
            row += [
                val,
                err,
                mel,
                meu,
                f"{mp.lower_limit}" if mp.lower_limit is not None else "",
                f"{mp.upper_limit}" if mp.upper_limit is not None else "",
                "yes" if mp.is_fixed else "",
            ]
            tab.append(row)
        return tab, header

    @overload
    def __getitem__(self, key: SupportsIndex) -> Param: ...

    @overload
    def __getitem__(self, key: slice) -> Params: ...

    @overload
    def __getitem__(self, key: str) -> Param: ...

    def __getitem__(self, key: str | SupportsIndex | slice) -> Param | Params:
        """Get item at key, which can be an index, a slice or a parameter name."""
        match key:
            case slice():
                return Params(super().__getitem__(key))
            case str():
                for i, p in enumerate(self):
                    if p.name == key:
                        return super().__getitem__(i)
                raise KeyError(key)
            case _:
                return super().__getitem__(key)

    def __str__(self) -> str:
        """Get user-friendly text representation."""
        return _repr_text.params(self)

    def _repr_pretty_(self, p, cycle):
        if cycle:
            p.text("Params(...)")
        else:
            p.text(str(self))


@dataclass
class MError:
    """
    Minos data object.

    Attributes
    ----------
    number : int
        Parameter index.
    name : str
        Parameter name.
    lower : float
        Lower error, a negative number. If lower_valid is False, this is not a result of
        Minos but the negative error from Hesse.
    upper : float
        Upper error. If upper_valid is False, this is not a result of Minos but the error
        from Hesse.
    is_valid : bool
        Whether Minos computation was successful.
    lower_valid : bool
        Whether downward scan was successful.
    upper_valid : bool
        Whether upward scan was successful.
    at_lower_limit : bool
        Whether scan reached lower limit.
    at_upper_limit : bool
        Whether scan reached upper limit.
    at_lower_max_fcn : bool
        Whether allowed number of function evaluations was exhausted.
    at_upper_max_fcn : bool
        Whether allowed number of function evaluations was exhausted.
    lower_new_min : float
        Parameter value for new minimum, if one was found in downward scan.
    upper_new_min : float
        Parameter value for new minimum, if one was found in upward scan.
    nfcn : int
        Number of function calls made to find both ends of the interval.
    min : float
        Function value at the new minimum.
    """

    number: int
    name: str
    lower: float
    upper: float
    is_valid: bool
    lower_valid: bool
    upper_valid: bool
    at_lower_limit: bool
    at_upper_limit: bool
    at_lower_max_fcn: bool
    at_upper_max_fcn: bool
    lower_new_min: float
    upper_new_min: float
    nfcn: int
    min: float

    def __repr__(self) -> str:
        """Get detailed text representation."""
        s = "<MError"
        for k, v in asdict(self).items():
            s += f" {k}={v!r}"
        s += ">"
        return s

    def __str__(self) -> str:
        """Get user-friendly text representation."""
        return _repr_text.merrors({None: self})

    def _repr_html_(self) -> str:
        return _repr_html.merrors({None: self})

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        if cycle:
            p.text("<MError ...>")
        else:
            p.text(str(self))


class MErrors(dict[str, MError]):
    """Dict-like map from parameter name to Minos result object."""

    __slots__ = ()

    def _repr_html_(self) -> str:
        return _repr_html.merrors(self)

    def __repr__(self) -> str:
        """Get detailed text representation."""
        return "<MErrors\n  " + ",\n  ".join(repr(x) for x in self.values()) + "\n>"

    def __str__(self) -> str:
        """Get user-friendly text representation."""
        return _repr_text.merrors(self)

    def _repr_pretty_(self, p, cycle):
        if cycle:
            p.text("<MErrors ...>")
        else:
            p.text(str(self))

    def __getitem__(self, key: SupportsIndex | str) -> MError:
        """Get item at key, which can be an index or a parameter name."""
        if not isinstance(key, str):
            # Accept any integer-like key (including numpy integers) by
            # converting it with operator.index, which raises TypeError for
            # non-integer, non-str keys.
            try:
                index = operator.index(key)
            except TypeError:
                raise TypeError(
                    f"key must be an integer or parameter name, not {key!r}"
                ) from None
            if index < 0:
                index += len(self)
            if index < 0 or index >= len(self):
                raise IndexError("index out of range")
            key = next(itertools.islice(self, index, None))
        return super().__getitem__(key)

    def copy(self) -> MErrors:
        """Return a shallow copy."""
        return MErrors(self)


class _Timer:
    def __init__(self, fmin):
        self.value = fmin.time if fmin else 0.0

    def __enter__(self):
        self.value -= perf_counter()

    def __exit__(self, *args):
        self.value += perf_counter()


def make_with_signature(
    callable: Callable, *varnames: str, **replacements: str
) -> Callable:
    """
    Return new callable with altered signature.

    Parameters
    ----------
    callable:
        Original callable with positional arguments, whose names shall be changed.
    *varnames: sequence of str
        Replace the first N argument names with these.
    **replacements: mapping of str to str, optional
        Replace old argument name (key) with new argument name (value).

    Returns
    -------
    Callable with positional-only arguments.
    """
    pars = describe(callable, annotations=True)
    if pars:
        args = list(pars)
        n = len(varnames)
        if n > len(args):
            raise ValueError("varnames longer than original signature")
        args[:n] = varnames
        for old, new in replacements.items():
            if old not in args:
                raise ValueError(
                    f"cannot replace parameter {old!r}, it does not exist; "
                    f"parameters are {args}"
                )
            i = args.index(old)
            args[i] = new
        pars = {new: pars[old] for (new, old) in zip(args, pars, strict=True)}

    class Caller:
        def __init__(self, parameters):
            self._parameters = parameters

        def __call__(self, *args: Any) -> Any:
            return callable(*args)

    return Caller(pars)


def merge_signatures(
    callables: Iterable[Callable], annotations: bool = False
) -> tuple[Any, list[list[int]]]:
    """
    Merge signatures of callables with positional arguments.

    This is best explained by an example::

        def f(x, y, z): ...

        def g(x, p): ...

        parameters, mapping = merge_signatures([f, g])
        # parameters is ['x', 'y', 'z', 'p']
        # mapping is [[0, 1, 2], [0, 3]]

    Parameters
    ----------
    callables :
        Callables whose parameters can be extracted with :func:`describe`.
    annotations : bool, optional
        Whether to return the annotions. Default is False, for backward
        compatibility.

    Returns
    -------
    tuple(parameters, mapping)
        parameters is the list of the merged parameter names.
        mapping contains the mapping of parameters indices from the merged signature to
        the original signatures.
    """
    args: list[str] = []
    anns: list[tuple[float, float] | None] = []
    mapping = []

    for f in callables:
        amap = []
        for k, ann in describe(f, annotations=True).items():
            if k in args:
                i = args.index(k)
                amap.append(i)
                # an annotation from a later callable fills a missing one
                if anns[i] is None:
                    anns[i] = ann
            else:
                amap.append(len(args))
                args.append(k)
                anns.append(ann)
        mapping.append(amap)

    if annotations:
        return {k: a for (k, a) in zip(args, anns, strict=True)}, mapping
    return args, mapping


@overload
def describe(callable: Callable) -> list[str]: ...  # pragma: no cover


@overload
def describe(
    callable: Callable, *, annotations: bool
) -> dict[str, tuple[float, float] | None]: ...  # pragma: no cover


def describe(callable, *, annotations=False):
    """
    Attempt to extract the function argument names and annotations.

    Parameters
    ----------
    callable : callable
        Callable whose parameter names should be extracted.
    annotations : bool, optional
        Whether to also extract annotations. Default is false.

    Returns
    -------
    list or dict
        If annotate is False, return list of strings with the parameters names if
        successful and an empty list otherwise. If annotations is True, return a dict,
        which maps parameter names to annotations. For parameters without annotations,
        the dict maps to None.

    Notes
    -----
    Parameter names are extracted with the following three methods, which are attempted
    in order. The first to succeed determines the result.

    1.  Using ``obj._parameters``, which is a dict that maps parameter names to
        parameter limits or None if the parameter has to limits. Users are encouraged
        to use this mechanism to provide signatures for objects that otherwise would
        not have a detectable signature. Example::

            def f(*args):  # no signature
                x, y = args
                return (x - 2) ** 2 + (y - 3) ** 2

            f._parameters = {"x": None, "y": (1, 4)}

        Here, the first parameter is declared to have no limits (values from minus to
        plus infinity are allowed), while the second parameter is declared to have
        limits, it cannot be smaller than 1 or larger than 4.

        Note: In the past, the ``func_code`` attribute was used for a similar purpose as
        ``_parameters``. It is still supported for legacy code, but should not be used
        anymore in new code, since it does not support declaring parameter limits.

        If an object has a ``func_code`` attribute with the fields ``co_varnames``
        and ``co_argcount``, it is used to detect the parameters.

    2.  Using :func:`inspect.signature`. The :mod:`inspect` module provides a general
        function to extract the signature of a Python callable. It works on most
        callables, including Functors like this::

            class MyLeastSquares:
                def __call__(self, a, b):
                    ...

        Limits are supported via annotations, using the Annotated type. In the
        following example, the second parameter has a lower limit at 0, because it must
        be positive::

            from typing import Annotated

            def my_cost_function(a: float, b: Annotated[float, 0:]):
                ...

        There are no standard annotations yet at the time of this writing. iminuit
        supports the annotations Gt, Ge, Lt, Le from the external package
        annotated-types, and interprets slice notation as limits.

    3.  Using the docstring. The docstring is textually parsed to detect the parameter
        names. This requires that a docstring is present which follows the Python
        standard formatting for function signatures. Here is a contrived example which
        is parsed correctly: fn(a, b: float, int c, d=1, e: float=2.2, double e=3).

    Ambiguous cases with positional and keyword argument are handled in the following
    way::

        def fcn(a, b, *args, **kwargs): ...
        # describe returns [a, b];
        # *args and **kwargs are ignored

        def fcn(a, b, c=1): ...
        # describe returns [a, b, c];
        # positional arguments with default values are detected

        def fcn(a, b, *, c=1): ...
        # describe returns [a, b];
        # keyword-only arguments are ignored, since the function is called
        # with positional arguments only
    """
    if _address_of_cfunc(callable) != 0:
        return {} if annotations else []

    args = (
        getattr(callable, "_parameters", {})
        or _describe_impl_func_code(callable)
        or _describe_impl_inspect(callable)
        or _describe_impl_docstring(callable)
    )

    if annotations:
        return args
    # for backward-compatibility
    return list(args)


def _describe_impl_func_code(callable):
    # Check (faked) f.func_code; for backward-compatibility with iminuit-1.x
    if hasattr(callable, "func_code"):
        # cannot warn about deprecation here, since numba.njit also uses .func_code
        fc = callable.func_code
        return {x: None for x in fc.co_varnames[: fc.co_argcount]}
    return {}


_signature: Callable[..., inspect.Signature] = inspect.signature
if sys.version_info >= (3, 14):
    from annotationlib import Format

    # Annotations are evaluated when they are read. The default format raises
    # NameError for names which are only imported if TYPE_CHECKING is true.
    _signature = partial(inspect.signature, annotation_format=Format.FORWARDREF)


def _describe_impl_inspect(callable):
    try:
        signature = _signature(callable)
    except ValueError:  # raised when used on built-in function
        return {}

    _check_partial_keywords(callable, signature)

    r = {}
    for name, par in signature.parameters.items():
        # stop when variable number of arguments is encountered
        if par.kind is inspect.Parameter.VAR_POSITIONAL:
            break
        # stop when keyword argument is encountered
        if par.kind is inspect.Parameter.VAR_KEYWORD:
            break
        # stop at keyword-only arguments, the FCN calls the function positionally
        if par.kind is inspect.Parameter.KEYWORD_ONLY:
            break
        r[name] = _get_limit(par.annotation)
    return r


def _check_partial_keywords(callable, signature):
    # Binding an argument by keyword with functools.partial turns all following
    # parameters into keyword-only parameters. iminuit calls the function with
    # positional arguments and ignores keyword-only parameters, so these would
    # silently disappear (or be fixed to their default values). See #1107.
    if not isinstance(callable, partial):
        return
    bound = set()
    func = callable
    while isinstance(func, partial):
        bound.update(func.keywords)
        func = func.func
    if not bound:
        return
    try:
        original = _signature(func).parameters
    except (TypeError, ValueError):
        # partial may carry its own __signature__ while the wrapped callable has none
        return
    hidden = [
        name
        for name, par in signature.parameters.items()
        if par.kind is inspect.Parameter.KEYWORD_ONLY
        and name not in bound
        and name in original
        and original[name].kind is not inspect.Parameter.KEYWORD_ONLY
    ]
    if hidden:
        names = ", ".join(repr(x) for x in hidden)
        bound_names = ", ".join(repr(x) for x in sorted(bound))
        msg = (
            f"functools.partial binds {bound_names} by keyword, which turns the "
            f"following parameters into keyword-only parameters: {names}. iminuit "
            "calls the function with positional arguments, so these parameters "
            "cannot be fitted. Bind the arguments positionally (on Python 3.14+ with "
            "functools.Placeholder), bind all parameters that follow them as well, "
            "or use a lambda or a wrapper function instead."
        )
        raise ValueError(msg)


def _describe_impl_docstring(callable):
    doc = inspect.getdoc(callable)

    if doc is None:
        return {}

    # Examples of strings we want to parse:
    #   min(iterable, *[, default=obj, key=func]) -> value
    #   min(arg1, arg2, *args, *[, key=func]) -> value
    #   Foo.bar(self, int ncall_me =10000, [resume=True, int nsplit=1])
    #   Foo.baz(self: Foo, ncall_me: int =10000)

    try:
        # function wrapper functools.partial does not offer __name__,
        # we cannot extract the signature in this case
        name = callable.__name__
    except AttributeError:
        return {}

    token = name + "("
    start = doc.find(token)
    if start < 0:
        return {}
    start += len(token)

    nbrace = 1
    ich = 0
    for ich, ch in enumerate(doc[start:]):  # noqa: B007
        if ch == "(":
            nbrace += 1
        elif ch == ")":
            nbrace -= 1
        if nbrace == 0:
            break
    items = [x.strip(" []") for x in doc[start : start + ich].split(",")]

    # strip self if callable is a class method
    if inspect.ismethod(callable):
        items = items[1:]

    #   "iterable", "*", "default=obj", "key=func"
    #   "arg1", "arg2", "*args", "*", "key=func"
    #   "int ncall_me =10000", "resume=True", "int nsplit=1"
    #   "ncall_me: int =10000"

    # *args, *vals, ... end the positional parameters; a bare "*" is kept
    for i, x in enumerate(items):
        if x.startswith("*") and not x.startswith("**") and x != "*":
            items = items[:i]
            break

    # **kwargs is not a parameter
    items = [x for x in items if not x.startswith("**")]

    #   "iterable", "*", "default=obj", "key=func"
    #   "arg1", "arg2", "*", "key=func"
    #   "int ncall_me =10000", "resume=True", "int nsplit=1"
    #   "ncall_me: int =10000"

    def extract(s: str) -> str:
        i = s.find("=")
        if i >= 0:
            s = s[:i]
        i = s.find(":")
        if i >= 0:
            return s[:i].strip()
        s = s.strip()
        i = s.find(" ")
        if i >= 0:
            return s[i:].strip()
        return s

    #   "iterable", "*", "default", "key"
    #   "arg1", "arg2", "key"
    #   "ncall_me", "resume", "nsplit"
    #   "ncall_me"
    return {extract(x): None for x in items if x != "*"}


def _get_limit(
    annotation: type | Annotated[float, Any] | str,
) -> tuple[float, float] | None:
    from iminuit import typing

    if isinstance(annotation, str):
        # This provides limited support for string annotations, which
        # have a lot of problems, see https://peps.python.org/pep-0649.
        try:
            annotation = eval(annotation, None, typing.__dict__)
        except Exception:  # noqa: BLE001, S110
            # We ignore annotations that cannot be evaluated to fix issue #846.
            # I cannot replicate here what inspect.signature(..., eval_str=True) does.
            # I need a dict with the global objects at the call site of describe, but
            # it is not globals(). Anyway, when using strings, only the annotations
            # from the package annotated-types are supported.
            pass

    if annotation == inspect.Parameter.empty:
        return None

    if get_origin(annotation) is not Annotated:
        return None

    # The base type (first argument) is irrelevant for limit extraction.
    _, *constraints = get_args(annotation)
    lower = -np.inf
    upper = np.inf
    for c in constraints:
        match c:
            case slice(start=start, stop=stop):
                if start is not None:
                    lower = start
                if stop is not None:
                    upper = stop
                continue
            case Sequence() if not isinstance(c, (str, bytes)):
                lower, upper = c
                continue

        # Minuit does not distinguish between closed and open intervals.
        # We use a chain of ifs so that the code also works with the
        # `Interval` class, which contains several of those attributes
        # and which can be None.
        gt = getattr(c, "gt", None)
        ge = getattr(c, "ge", None)
        lt = getattr(c, "lt", None)
        le = getattr(c, "le", None)
        if gt is not None:
            lower = gt
        if ge is not None:
            lower = ge
        if lt is not None:
            upper = lt
        if le is not None:
            upper = le
    return lower, upper


def _guess_initial_step(val: float) -> float:
    return 1e-2 * abs(val) if val != 0 else 1e-1  # heuristic


def _key2index_from_slice(var2pos: dict[str, int], key: slice) -> list[int]:
    start = var2pos[key.start] if isinstance(key.start, str) else key.start
    stop = var2pos[key.stop] if isinstance(key.stop, str) else key.stop
    start, stop, step = slice(start, stop, key.step).indices(len(var2pos))
    return list(range(start, stop, step))


def _key2index_item(var2pos: dict[str, int], key: str | int) -> int:
    if isinstance(key, str):
        return var2pos[key]
    i = key
    if i < 0:
        i += len(var2pos)
    if i < 0 or i >= len(var2pos):
        raise IndexError
    return i


def _key2index(
    var2pos: dict[str, int],
    key: Key,
) -> int | list[int]:
    match key:
        case EllipsisType():
            return list(range(len(var2pos)))
        case slice():
            return _key2index_from_slice(var2pos, key)
        case str():
            return _key2index_item(var2pos, key)
        case Iterable():
            # convert into a list so we can index it and check for emptiness;
            # this also materializes generators and numpy arrays
            key = list(key)
            # convert boolean masks into list of indices; np.bool_ is not a
            # subclass of bool, so we must check for it explicitly, otherwise
            # numpy booleans would be silently interpreted as integer indices
            if key and isinstance(key[0], (bool, np.bool_)):
                if len(key) != len(var2pos):
                    raise IndexError(
                        "boolean index did not match number of parameters; size is "
                        f"{len(var2pos)} but corresponding boolean size is {len(key)}"
                    )
                key = [k for k in range(len(var2pos)) if key[k]]
            return [_key2index_item(var2pos, k) for k in key]
        case _:
            return _key2index_item(var2pos, key)


def _address_of_cfunc(fcn: Any) -> int:
    from ctypes import (
        CFUNCTYPE,
        POINTER,
        c_double,
        c_uint32,
        c_void_p,
    )
    from ctypes import (
        cast as ctypes_cast,
    )

    c_sig = CFUNCTYPE(c_double, c_uint32, POINTER(c_double))

    fcn = getattr(fcn, "ctypes", None)
    if isinstance(fcn, c_sig):
        return ctypes_cast(fcn, c_void_p).value  # type: ignore
    return 0


def _iterate(x):
    if not isinstance(x, Iterable):
        yield x
    else:
        yield from x


def _replace_none(x: T | None, v: T) -> T:
    if x is None:
        return v
    return x


# poor-mans progressbar
class ProgressBar:
    """
    Simple progress bar.

    Renders as nice HTML progressbar in Jupyter notebooks.
    """

    value: int = 0
    max_value: int
    _update: Callable[[float], object]
    _finish: Callable[[], object]

    def _write_update(self, fraction: float) -> None:
        self._out.write(f"\r{100 * fraction:.0f} %")
        self._out.flush()

    def _write_finish(self) -> None:
        self._out.write("\r     ")
        self._out.flush()

    def __init__(self, max_value):
        """
        Initialize bar.

        Parameters
        ----------
        max_value: int
            Total number of entries.
        """
        self.max_value = max_value
        self._out = sys.stdout
        self._update = self._write_update
        self._finish = self._write_finish

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                # DeprecationWarning: Jupyter is migrating its paths ...
                from ipykernel.iostream import OutStream

            if isinstance(self._out, OutStream):
                from IPython.display import HTML, display

                self._update = lambda v: display(
                    HTML(
                        f"<progress value='{100 * v:.0f}' max='100'></progress> "
                        f"{100 * v:.0f} %"
                    ),
                    clear=True,
                )
                self._finish = lambda: display(HTML(""), clear=True)
        except ModuleNotFoundError:
            pass

        self._update(self.value)

    def __enter__(self, *args):
        """Noop."""
        return self

    def __exit__(self, *args):
        """Clean up the bar."""
        self._finish()

    def __iadd__(self, v):
        """Increment progress."""
        self.value += v
        self._update(self.value / self.max_value)
        return self


def _smart_sampling(f, xmin, xmax, start=20, tol=5e-3, maxiter=20, maxtime=10):
    t0 = perf_counter()
    x = np.linspace(xmin, xmax, start)
    ynew = f(x)
    ymin = np.min(ynew)
    ymax = np.max(ynew)
    y = {xi: yi for (xi, yi) in zip(x, ynew, strict=True)}
    a = x[:-1]
    b = x[1:]
    niter = 0
    while len(a):
        niter += 1
        if niter > maxiter:
            msg = (
                f"Iteration limit {maxiter} in smart sampling reached, "
                f"produced {len(y)} points"
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            break
        if perf_counter() - t0 > maxtime:
            msg = (
                f"Time limit {maxtime} in smart sampling reached, "
                f"produced {len(y)} points"
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            break
        xnew = 0.5 * (a + b)
        ynew = f(xnew)
        ymin = min(ymin, np.min(ynew))
        ymax = max(ymax, np.max(ynew))
        for xi, yi in zip(xnew, ynew, strict=True):
            y[xi] = yi
        yint = 0.5 * (
            np.fromiter((y[ai] for ai in a), float)
            + np.fromiter((y[bi] for bi in b), float)
        )
        dy = np.abs(ynew - yint)
        dx = np.abs(b - a)

        # in next iteration, handle intervals which do not
        # pass interpolation test and are not too narrow
        mask = (dy > tol * (ymax - ymin)) & (dx > tol * abs(xmax - xmin))
        a = a[mask]
        b = b[mask]
        xnew = xnew[mask]
        a = np.append(a, xnew)
        b = np.append(xnew, b)

    xy = list(y.items())
    xy.sort()
    return np.transpose(xy)


def _detect_log_spacing(x: NDArray) -> bool:
    # x should never contain NaN
    x = np.sort(x)
    # need at least two intervals to compare their spread
    if len(x) < 3 or x[0] <= 0:
        return False
    d_lin = np.diff(x)
    d_log = np.diff(np.log(x))
    lin_rel_std = np.std(d_lin) / np.mean(d_lin)
    log_rel_std = np.std(d_log) / np.mean(d_log)
    return bool(log_rel_std < lin_rel_std)


def gradient(fcn: Cost) -> CostVector | None:
    """
    Return a callable which computes the gradient of fcn or None.

    Parameters
    ----------
    fcn: Cost
        Cost function which may provide a callable gradient. How the gradient
        is detected is specified below in the Notes.

    Notes
    -----
    This function checks whether the following attributes exist: `fcn.grad` and
    `fcn.has_grad`. If `fcn.grad` exists and and satisfies the
    :class:`iminuit.typing.CostVector` protocol, it is returned unless `fcn.has_grad`
    exists and is False. If no useable gradient is detected, None is returned.

    Returns
    -------
    callable or None
        The gradient function or None
    """
    return _cost_extra_impl(fcn, "grad")


def g2(fcn: Cost) -> CostVector | None:
    """
    Return a callable which computes the diagonal of the Hessian of fcn or None.

    Parameters
    ----------
    fcn: Cost
        Cost function which may provide a callable g2 function. How the g2
        is detected is specified below in the Notes.

    Notes
    -----
    This function checks whether the following attributes exist: `fcn.g2` and
    `fcn.has_g2`. If `fcn.g2` exists and satisfies the
    :class:`iminuit.typing.CostVector` protocol, it is returned unless `fcn.has_g2` exists
    and is False. If no useable g2 function is detected, None is returned.

    Returns
    -------
    callable or None
        The g2 function or None
    """
    return _cost_extra_impl(fcn, "g2")


def hessian(fcn: Cost) -> CostVector | None:
    """
    Return a callable which computes the Hessian matrix of fcn or None.

    Parameters
    ----------
    fcn: Cost
        Cost function which may provide a callable Hessian function. How the Hessian
        is detected is specified below in the Notes.

    Notes
    -----
    This function checks whether the following attributes exist: `fcn.hessian` and
    `fcn.has_hessian`. If `fcn.hessian` exists and satisfies the
    :class:`iminuit.typing.CostVector` protocol, it is returned unless
    `fcn.has_hessian` exists and is False. If no useable Hessian is detected, None is
    returned.

    Returns
    -------
    callable or None
        The Hessian function or None
    """
    return _cost_extra_impl(fcn, "hessian")


def _cost_extra_impl(fcn: Cost, kind: str) -> CostVector | None:
    aux = getattr(fcn, kind, None)
    has_aux = getattr(fcn, f"has_{kind}", True)
    if aux and isinstance(aux, CostVector) and has_aux:
        return aux
    return None


def is_positive_definite(m: ArrayLike) -> bool:
    """
    Return True if argument is a positive definite matrix.

    This test is somewhat expensive, because we attempt a cholesky decomposition.

    Parameters
    ----------
    m : array-like
        Matrix to be tested.

    Returns
    -------
    bool
        True if matrix is positive definite and False otherwise.
    """
    m = np.atleast_2d(m)
    if np.all(m.T == m):
        # maybe check this first https://en.wikipedia.org/wiki/Diagonally_dominant_matrix
        # and only try cholesky if that fails
        try:
            ll = np.linalg.cholesky(m)
        except np.linalg.LinAlgError:
            return False
        # some LAPACK builds (e.g. pyodide) return NaN instead of raising
        return bool(np.all(np.isfinite(ll)))
    return False


def is_jupyter() -> bool:
    """Return True if we are running in Jupyter."""
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return False
        return ip.has_trait("kernel")
    except ImportError:
        return False


def is_module_available(module: str) -> bool:
    """Return True if a module is available."""
    try:
        # find_spec only inspects metadata; it is much cheaper than a full import.
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        # raised if a parent package of a dotted name is missing
        return False


def _make_finite(x: float) -> float:
    sign = -1 if x < 0 else 1
    if abs(x) == np.inf:
        return sign * sys.float_info.max
    return x


def _widget_guess_initial_step(val: float, vmin: float, vmax: float) -> float:
    if np.isfinite(vmin) and np.isfinite(vmax):
        return 1e-2 * (vmax - vmin)
    # without a finite range, scale the step with the value
    return 1e-2 * abs(val) if val != 0 else 1e-2
