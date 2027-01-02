"""Minuit class."""

from __future__ import annotations

__lazy_modules__ = {
    "collections.abc",
    "copy",
    "iminuit",
    "iminuit._core",
    "iminuit._optional_dependencies",
    "iminuit.cost",
    "iminuit.typing",
    "iminuit.util",
    "iminuit.warnings",
    "itertools",
    "numpy",
    "numpy.typing",
    "operator",
    "typing",
    "warnings",
}

import copy
import itertools
import operator
import warnings
from collections.abc import Callable, Collection, Generator, Iterable
from contextlib import contextmanager
from typing import (
    Any,
    Self,
    SupportsIndex,
    cast,
)

import numpy as np
from numpy.typing import ArrayLike

from iminuit import util as mutil
from iminuit._core import (
    FCN,
    FunctionMinimum,
    MnContours,
    MnHesse,
    MnMachinePrecision,
    MnMigrad,
    MnMinos,
    MnPrint,
    MnSimplex,
    MnStrategy,
    MnUserParameterState,
    fumili,
)
from iminuit._optional_dependencies import optional_module_for
from iminuit.cost import Cost as BuiltinCost
from iminuit.typing import Cost, CostVector
from iminuit.util import _replace_none as replace_none
from iminuit.warnings import ErrordefAlreadySetWarning

__all__ = ["Minuit"]


class Minuit:
    """Function minimizer and error computer."""

    __slots__ = (
        "_covariance",
        "_errors",
        "_fcn",
        "_fixed",
        "_fmin",
        "_init_state",
        "_last_state",
        "_limits",
        "_merrors",
        "_pos2var",
        "_precision",
        "_print_level",
        "_strategy",
        "_tolerance",
        "_values",
        "_var2pos",
    )

    _fmin: mutil.FMin | None
    _covariance: mutil.Matrix | None

    # Set errordef to this for a least-squares cost function.
    LEAST_SQUARES = 1.0

    # Set errordef to this for a negated log-likelihood function.
    LIKELIHOOD = 0.5

    @property
    def fcn(self) -> FCN:
        """Get cost function (usually a least-squares or likelihood function)."""
        return self._fcn

    @property
    def grad(self) -> Callable[[np.ndarray], np.ndarray]:
        """Get gradient function of the cost function."""
        return self._fcn.gradient

    @property
    def g2(self) -> Callable[[np.ndarray], np.ndarray] | None:
        """Get user-provided second derivative function, or None if not set."""
        return self._fcn._g2

    @property
    def hessian(self) -> Callable[[np.ndarray], np.ndarray] | None:
        """Get user-provided Hessian function, or None if not set."""
        return self._fcn._hessian

    @property
    def pos2var(self) -> tuple[str, ...]:
        """Map variable index to name."""
        return self._pos2var

    @property
    def var2pos(self) -> dict[str, int]:
        """Map variable name to index."""
        return self._var2pos

    @property
    def parameters(self) -> tuple[str, ...]:
        """
        Get tuple of parameter names.

        This is an alias for :attr:`pos2var`.
        """
        return self._pos2var

    @property
    def errordef(self) -> float:
        """
        Access FCN increment above minimum that corresponds to one standard deviation.

        Default value is 1.0. `errordef` should be 1.0 for a least-squares cost function
        and 0.5 for a negative log-likelihood function. See section 1.5.1 on page 6 of
        the :download:`MINUIT2 User's Guide <mnusersguide.pdf>`. This parameter is also
        called *UP* in MINUIT documents.

        If FCN has an attribute ``errordef``, its value is used automatically and you
        should not set errordef by hand. Doing so will raise a
        ErrordefAlreadySetWarning.

        For the builtin cost functions in :mod:`iminuit.cost`, you don't need to set
        this value, because they all have the ``errordef`` attribute set.

        To make user code more readable, we provided two named constants::

            m_lsq = Minuit(a_least_squares_function)
            m_lsq.errordef = Minuit.LEAST_SQUARES  # == 1

            m_nll = Minuit(a_likelihood_function)
            m_nll.errordef = Minuit.LIKELIHOOD     # == 0.5
        """
        return self._fcn._errordef

    @errordef.setter
    def errordef(self, value: float) -> None:
        fcn_errordef = getattr(self._fcn._fcn, "errordef", None)
        if fcn_errordef is not None:
            msg = (
                f"cost function has an errordef attribute equal to {fcn_errordef}, "
                "you should not override this with Minuit.errordef"
            )
            warnings.warn(msg, ErrordefAlreadySetWarning, stacklevel=2)
        if value <= 0:
            raise ValueError(f"errordef={value} must be a positive number")
        if value != self._fcn._errordef:
            # unlike the errors from HESSE, those from MINOS cannot be rescaled
            self._merrors = mutil.MErrors()
        self._fcn._errordef = value
        if self._fmin:
            self._fmin._src.errordef = value
            # Minuit2 rescaled the errors in the user state, refresh our copy of the
            # covariance matrix, unless the user already modified the state.
            if self._last_state is self._fmin._src.state:
                self._make_covariance()

    @property
    def precision(self) -> float | None:
        """
        Access estimated precision of the cost function.

        Default: None. If set to None, Minuit assumes the cost function is computed in
        double precision. If the precision of the cost function is lower (because it
        computes in single precision, for example) set this to some multiple of the
        smallest relative change of a parameter that still changes the function.
        """
        return self._precision

    @precision.setter
    def precision(self, value: float | None) -> None:
        if value is not None and not (value > 0):
            raise ValueError("precision must be a positive number or None")
        self._precision = value

    @property
    def tol(self) -> float:
        """
        Access tolerance for convergence with the EDM criterion.

        Minuit detects converge with the EDM criterion. EDM stands for *Estimated
        Distance to Minimum*, it is mathematically described in the `MINUIT paper`_.
        The EDM criterion is well suited for statistical cost functions,
        since it stops the minimization when parameter improvements become small
        compared to parameter uncertainties.

        The convergence is detected when `edm < edm_max`, where `edm_max` is calculated
        as

            * Migrad: edm_max = 0.002 * tol * errordef
            * Simplex: edm_max = tol * errordef

        Users can set `tol` (default: 0.1) to a different value to either speed up
        convergence at the cost of a larger error on the fitted parameters and possibly
        invalid estimates for parameter uncertainties or smaller values to get more
        accurate parameter values, although this should never be necessary as the
        default is fine.

        If the tolerance is set to a very small value or zero, Minuit will use an
        internal lower limit for the tolerance. To restore the default use, one can
        assign `None`.

        Under some circumstances, Migrad is allowed to violate edm_max by a factor of
        10. Users should not try to detect convergence by comparing edm with edm_max,
        but query :attr:`iminuit.util.FMin.is_above_max_edm`.
        """
        return self._tolerance

    @tol.setter
    def tol(self, value: float | None) -> None:
        if value is None:  # used to reset tolerance
            value = 0.1
        elif value < 0:
            raise ValueError("tolerance must be non-negative")
        self._tolerance = value

    @property
    def strategy(self) -> MnStrategy:
        """
        Access current minimization strategy.

        You can assign an integer:

        - 0: Fast. Does not improve Hesse matrix at minimum. Extra call to
          :meth:`hesse` after :meth:`migrad` is always needed for good error estimates.
        - 1: Default. Checks and usually improves Hesse matrix at minimum. Extra call
          to :meth:`hesse` after :meth:`migrad` is usually superfluous.
        - 2: Careful. Like 1, but does extra checks of intermediate Hessian matrix
          during minimization. The effect in benchmarks is a somewhat improved accuracy
          at the cost of more function evaluations. A similar effect can be achieved by
          reducing the tolerance :attr:`tol` for convergence at any strategy level.

        A user-provided gradient is not compared with a numerical gradient at any level.
        With a wrong gradient, :meth:`migrad` can report a valid minimum at a wrong
        point. To check a gradient at the starting point, call
        ``scipy.optimize.check_grad(m.fcn, m.grad, m.values)``. The result should be
        small compared to the length of the gradient.
        """
        return self._strategy

    @strategy.setter
    def strategy(self, value: int) -> None:
        self._strategy.strategy = value

    @property
    def print_level(self) -> int:
        """
        Access current print level.

        You can assign an integer:

        - 0: quiet (default)
        - 1: print minimal debug messages to terminal
        - 2: print more debug messages to terminal
        - 3: print even more debug messages to terminal

        The level applies only to this instance.
        """
        return self._print_level

    @print_level.setter
    def print_level(self, level: int) -> None:
        self._print_level = operator.index(level)

    @property
    def throw_nan(self) -> bool:
        """
        Access whether to raise runtime error if the function evaluates to NaN.

        If you set this to True, an error is raised whenever the function evaluates
        to NaN.
        """
        return self._fcn._throw_nan

    @throw_nan.setter
    def throw_nan(self, value: bool) -> None:
        self._fcn._throw_nan = value

    @property
    def values(self) -> mutil.ValueView:
        """
        Access parameter values via an array-like view.

        Use to read or write current parameter values based on the parameter index
        or the parameter name as a string. If you change a parameter value and run
        :meth:`migrad`, the minimization will start from that value, similar for
        :meth:`hesse` and :meth:`minos`.

        Changing a value does not reset the results of the last fit. :attr:`fmin`,
        :attr:`valid`, :attr:`fval`, :attr:`errors`, :attr:`covariance` and
        :attr:`merrors` describe the previous point until you run one of the algorithms
        again.

        See Also
        --------
        errors, fixed, limits
        """
        return self._values

    @values.setter
    def values(self, args: float | Iterable) -> None:
        self._values[:] = args

    @property
    def errors(self) -> mutil.ErrorView:
        """
        Access parameter parabolic errors via an array-like view.

        Like :attr:`values`, but instead of reading or writing the values, you read
        or write the errors (which double as step sizes for MINUITs numerical gradient
        estimation). Only positive values are accepted when assigning to errors.

        For a parameter without limits, the error is the square root of the diagonal
        element of the :attr:`covariance`. For a parameter with limits, the two can
        differ. The error is then the average distance by which the parameter moves if
        the internal, unlimited parameter of MINUIT moves one standard deviation up and
        down. The covariance matrix is computed with the derivative of this
        transformation. The difference is large if the error is not small compared to
        the distance to a limit::

            m = Minuit(lambda x: ((x - 0.2) / 0.5) ** 2, x=0.3)
            m.limits = (0, 1)
            m.migrad()
            m.errors["x"]  # 0.59
            m.covariance["x", "x"] ** 0.5  # 0.50, from the curvature at the minimum

        Use :meth:`minos` to get an interval in such a case.

        See Also
        --------
        values, fixed, limits
        """
        return self._errors

    @errors.setter
    def errors(self, args: float | Iterable) -> None:
        self._errors[:] = args

    @property
    def fixed(self) -> mutil.FixedView:
        """
        Access whether parameters are fixed via an array-like view.

        Use to read or write the fixation state of a parameter based on the parameter
        index or the parameter name as a string. If you change the state and run
        :meth:`migrad`, :meth:`hesse`, or :meth:`minos`, the new state is used.

        In case of complex fits, it can help to fix some parameters first and only
        minimize the function with respect to the other parameters, then release the
        fixed parameters and minimize again starting from that state.

        See Also
        --------
        values, errors, limits
        """
        return self._fixed

    @fixed.setter
    def fixed(self, args: bool | Iterable) -> None:
        self._fixed[:] = args

    @property
    def limits(self) -> mutil.LimitView:
        """
        Access parameter limits via a array-like view.

        Use to read or write the limits of a parameter based on the parameter index
        or the parameter name as a string. If you change the limits and run
        :meth:`migrad`, :meth:`hesse`, or :meth:`minos`, the new state is used.

        In case of complex fits, it can help to limit some parameters first, run Migrad,
        then remove the limits and run Migrad again. Limits will bias the result only if
        the best fit value is outside the limits, not if it is inside. Limits will
        affect the estimated Hesse uncertainties if the parameter is close to a limit.
        They do not affect the Minos uncertainties, because those are invariant to
        transformations and limits are implemented via a variable transformation.

        See Also
        --------
        values, errors, fixed
        """
        return self._limits

    @limits.setter
    def limits(self, args: Iterable) -> None:
        self._limits[:] = args

    @property
    def merrors(self) -> mutil.MErrors:
        """
        Return a dict-like with Minos data objects.

        The Minos data objects contain the full status information of the Minos run.

        See Also
        --------
        util.MError
        util.MErrors
        """
        return self._merrors

    @property
    def covariance(self) -> mutil.Matrix | None:
        r"""
        Return covariance matrix.

        The square-root of the diagonal elements of the covariance matrix correspond to
        a standard deviation for each parameter with 68 % coverage probability in the
        asymptotic limit (large samples). To get k standard deviations, multiply the
        covariance matrix with k^2. For parameters with limits, they can differ from
        :attr:`errors`, see there.

        The submatrix formed by two parameters describes an ellipse. The asymptotic
        coverage probabilty of the standard ellipse is lower than 68 %. It can be
        computed from the :math:`\chi^2` distribution with 2 degrees of freedom. In
        general, to obtain a (hyper-)ellipsoid with coverage probability CL, one has to
        multiply the submatrix of the corresponding k parameters with a factor. For k =
        1,2,3 and CL = 0.99 ::

            from scipy.stats import chi2

            chi2(1).ppf(0.99) # 6.63...
            chi2(2).ppf(0.99) # 9.21...
            chi2(3).ppf(0.99) # 11.3...

        See Also
        --------
        util.Matrix
        """
        return self._covariance

    @property
    def npar(self) -> int:
        """Get number of parameters."""
        return len(self._last_state)

    @property
    def nfit(self) -> int:
        """Get number of fitted parameters (fixed parameters not counted)."""
        return self.npar - sum(self.fixed)

    @property
    def ndof(self) -> float:
        """
        Get number of degrees of freedom if cost function supports this.

        To support this feature, the cost function has to report the number of data
        points with a property called ``ndata``. Unbinned cost functions should return
        infinity.
        """
        return self._fcn._ndata() - self.nfit

    @property
    def fmin(self) -> mutil.FMin | None:
        """
        Get function minimum data object.

        See Also
        --------
        util.FMin
        """
        return self._fmin

    @property
    def fval(self) -> float | None:
        """
        Get function value at minimum.

        This is an alias for :attr:`iminuit.util.FMin.fval`.

        See Also
        --------
        util.FMin
        """
        fm = self._fmin
        return fm.fval if fm else None

    @property
    def params(self) -> mutil.Params:
        """
        Get list of current parameter data objects.

        See Also
        --------
        init_params, util.Params
        """
        return _get_params(self._last_state, self._merrors)

    @property
    def init_params(self) -> mutil.Params:
        """
        Get list of current parameter data objects set to the initial fit state.

        See Also
        --------
        params, util.Params
        """
        return _get_params(self._init_state, mutil.MErrors())

    @property
    def valid(self) -> bool:
        """
        Return True if the function minimum is valid.

        This is an alias for :attr:`iminuit.util.FMin.is_valid`.

        See Also
        --------
        util.FMin
        """
        return self._fmin.is_valid if self._fmin else False

    @property
    def accurate(self) -> bool:
        """
        Return True if the covariance matrix is accurate.

        This is an alias for :attr:`iminuit.util.FMin.has_accurate_covar`.

        See Also
        --------
        util.FMin
        """
        return self._fmin.has_accurate_covar if self._fmin else False

    @property
    def nfcn(self) -> int:
        """
        Get total number of function calls.

        This counts all calls since the last :meth:`reset`, including those of
        :meth:`minos`, :meth:`mncontour`, :meth:`profile`, and so on. To get the number of
        calls made by one method, compare the values before and after.
        """
        return self._fcn._nfcn

    @property
    def ngrad(self) -> int:
        """Get total number of gradient calls."""
        return self._fcn._ngrad

    @property
    def ng2(self) -> int:
        """Get total number of G2 calls."""
        return self._fcn._ng2

    @property
    def nhessian(self) -> int:
        """Get total number of Hessian calls."""
        return self._fcn._nhessian

    def __init__(
        self,
        fcn: Cost,
        *args: float | ArrayLike,
        grad: CostVector | bool | None = None,
        g2: CostVector | bool | None = None,
        hessian: CostVector | bool | None = None,
        name: Collection[str] | None = None,
        **kwds: float,
    ):
        """
        Initialize Minuit object.

        This does not start the minimization or perform any other work yet. Algorithms
        are started by calling the corresponding methods.

        Parameters
        ----------
        fcn :
            Function to minimize. See notes for details on what kind of functions are
            accepted.
        *args :
            Starting values for the minimization as positional arguments.
            See notes for details on how to set starting values.
        grad : callable, bool, or None, optional
            If grad is a callable, it must be a function that calculates the gradient
            and returns an iterable object with one entry for each parameter, which is
            the derivative of `fcn` for that parameter. If None (default), Minuit will
            call the function :func:`iminuit.util.gradient` on `fcn`. If this function
            returns a callable, it will be used, otherwise Minuit will internally
            compute the gradient numerically. Please see the documentation of
            :func:`iminuit.util.gradient` how gradients are detected. Passing a boolean
            override this detection. If grad=True is used, a ValueError is raised if no
            useable gradient is found. If grad=False, Minuit will internally compute the
            gradient numerically.
        g2 : callable, bool, or None, optional
            Analog to grad, but computes G2, the diagonal of the hessian matrix. If None
            (default), Minuit will call the function :func:`iminuit.util.g2` on `fcn`.
            If both `g2` and `hessian` are available, MIGRAD uses the Hessian to
            initialize curvature and may still call `g2` during a line search for
            negative curvature.
        hessian : callable, bool, or None, optional
            Analog to grad, but computes the Hessian matrix. The Hessian matrix must be
            a square symmetric matrix. Returning numpy arrays is the most efficient
            way, but any array-like works. If None (default), Minuit will call the
            function :func:`iminuit.util.hessian` on `fcn`.
        name : sequence of str, optional
            If it is set, it overrides iminuit's function signature detection.
        **kwds :
            Starting values for the minimization as keyword arguments.
            See notes for details on how to set starting values.

        Notes
        -----
        *Callables*

        By default, Minuit assumes that the callable `fcn` behaves like chi-square
        function, meaning that the function minimum in repeated identical random
        experiments is chi-square distributed up to an arbitrary additive constant. This
        is important for the correct error calculation. If `fcn` returns a
        log-likelihood, one should multiply the result with -2 to adapt it. If the
        function returns the negated log-likelihood, one can alternatively set the
        attribute `fcn.errordef` = :attr:`Minuit.LIKELIHOOD` or :attr:`Minuit.errordef`
        = :attr:`Minuit.LIKELIHOOD` after initialization to make Minuit calculate errors
        properly.

        Minuit reads the function signature of `fcn` to detect the number and names of
        the function parameters. Two kinds of function signatures are understood.

        a) Function with positional arguments.

            The function has positional arguments, one for each fit
            parameter. Example::

                def fcn(a, b, c): ...

            The parameters a, b, c must accept a real number.

            iminuit automatically detects the parameters names in this case.
            More information about how the function signature is detected can
            be found in :func:`iminuit.util.describe`.

        b) Function with arguments passed as a single Numpy array.

            The function has a single argument which is a Numpy array.
            Example::

                def fcn_np(x): ...

            To use this form, starting values need to be passed to Minuit in form as
            an array-like type, e.g. a numpy array, tuple or list. For more details,
            see "Parameter Keyword Arguments" further down.

        In some cases, the detection fails, for example, for a function like this::

                def difficult_fcn(*args): ...

        To use such a function, set the `name` keyword as described further below.

        *Parameter initialization*

        Initial values for the minimization can be set with positional arguments or
        via keywords. This is best explained through an example::

            def fcn(x, y):
                return (x - 2) ** 2 + (y - 3) ** 2

        The following ways of passing starting values are equivalent::

            Minuit(fcn, x=1, y=2)
            Minuit(fcn, y=2, x=1) # order is irrelevant when keywords are used ...
            Minuit(fcn, 1, 2)     # ... but here the order matters

        Positional arguments can also be used if the function has no signature::

            def fcn_no_sig(*args):
                # ...

            Minuit(fcn_no_sig, 1, 2)

        If the arguments are explicitly named with the `name` keyword described
        further below, keywords can be used for initialization::

            Minuit(fcn_no_sig, x=1, y=2, name=("x", "y"))  # this also works

        If the function accepts a single Numpy array, then the initial values
        must be passed as a single array-like object::

            def fcn_np(x):
                return (x[0] - 2) ** 2 + (x[1] - 3) ** 2

            Minuit(fcn_np, (1, 2))

        Setting the values with keywords is not possible in this case. Minuit
        deduces the number of parameters from the length of the initialization
        sequence.

        See Also
        --------
        migrad, hesse, minos, scan, simplex, iminuit.util.gradient
        """
        array_call = False
        if len(args) == 1 and isinstance(args[0], Iterable):
            array_call = True
            start = np.array(args[0])
        else:
            start = np.array(args)
        if start.dtype.kind in "SU":
            # numpy turned all values into strings, keep them as given so that
            # the error names the parameter which got the string
            start = np.array(args[0] if array_call else args, dtype=object)
        del args

        annotated = mutil.describe(fcn, annotations=True)
        if name is None:
            name = list(annotated)
            if len(name) == 0 or (array_call and len(name) == 1):
                name = tuple(f"x{i}" for i in range(len(start)))
        if len(name) == len(annotated):
            annotated = dict(zip(name, annotated.values(), strict=True))
        elif any(annotated.values()):
            raise ValueError(
                f"cannot apply annotated limits, fcn has {len(annotated)} parameter(s), "
                f"but the fit has {len(name)}; if the number of parameters is right, "
                "remove the annotation and set Minuit.limits instead"
            )

        if len(start) == 0 and len(kwds) == 0:
            raise RuntimeError(
                "starting value(s) are required"
                + (f" for [{' '.join(name)}]" if name else "")
            )

        # Maintain two dictionaries to easily convert between
        # parameter names and position
        self._pos2var = tuple(name)
        self._var2pos = {k: i for i, k in enumerate(name)}

        # set self.tol to default value
        self.tol = None
        self._strategy = MnStrategy(1)
        self._print_level = 0

        self._fcn = FCN(
            fcn,
            _resolve_derivative(fcn, grad, "gradient"),
            _resolve_derivative(fcn, g2, "g2"),
            _resolve_derivative(fcn, hessian, "hessian"),
            array_call,
            getattr(fcn, "errordef", 1.0),
        )

        self._init_state = _make_init_state(self._pos2var, start, kwds)
        self._values = mutil.ValueView(self)
        self._errors = mutil.ErrorView(self)
        self._fixed = mutil.FixedView(self)
        self._limits = mutil.LimitView(self)

        self.precision = getattr(fcn, "precision", None)

        self.reset()

        for k, lim in annotated.items():
            if lim is not None:
                self.limits[k] = lim

    def fixto(self, key: mutil.Key, value: float | Iterable[float]) -> Self:
        """
        Fix parameter and set it to value.

        This is a convenience function to fix a parameter and set it to a value
        at the same time. It is equivalent to calling :attr:`fixed` and :attr:`values`.

        Parameters
        ----------
        key : int, str, slice, list of int or str
            Key, which can be an index, name, slice, or list of indices or names.
        value : float or sequence of float
            Value(s) assigned to key(s).

        Returns
        -------
        self
        """
        index = mutil._key2index(self._var2pos, key)
        if isinstance(index, list):
            if isinstance(value, Iterable):
                values = list(value)  # also accepts an iterator
                if len(values) != len(index):
                    raise ValueError("length of argument does not match slice")
                for i, v in zip(index, values, strict=True):
                    self.fixto(i, v)
            else:  # support basic broadcasting
                for i in index:
                    self.fixto(i, value)
        else:
            self._copy_state_if_needed()
            self._last_state.fix(index)
            self._last_state.set_value(index, cast(float, value))
        return self  # return self for method chaining

    def reset(self) -> Self:
        """
        Reset minimization state to initial state.

        Leaves :attr:`strategy`, :attr:`precision`, :attr:`tol`, :attr:`errordef`,
        :attr:`print_level` unchanged.
        """
        self._last_state = self._init_state
        self._fmin = None
        self._fcn._nfcn = 0
        self._fcn._ngrad = 0
        self._fcn._ng2 = 0
        self._fcn._nhessian = 0
        self._merrors = mutil.MErrors()
        self._covariance = None
        return self  # return self for method chaining and to autodisplay current state

    def migrad(
        self,
        ncall: int | None = None,
        iterate: int = 5,
        use_simplex: bool = True,
    ) -> Self:
        """
        Run Migrad minimization.

        Migrad from the Minuit2 library is a robust minimisation algorithm which earned
        its reputation in 40+ years of almost exclusive usage in high-energy physics.
        How Migrad works is described in the `Minuit paper`_. It uses first and
        approximate second derivatives to achieve quadratic convergence near the
        minimum.

        Migrad is a local minimizer. If the cost function has multiple minima, run
        separate fits from different starting points and compare the objective values
        of the valid fits. Even with several starts, the global minimum is not guaranteed.

        Parameters
        ----------
        ncall : int or None, optional
            Approximate maximum number of calls before minimization will be aborted.
            If set to None, use the adaptive heuristic from the Minuit2 library
            (Default: None). Note: The limit may be slightly violated, because the
            condition is checked only after a full iteration of the algorithm, which
            usually performs several function calls.
        iterate : int, optional
            Maximum number of Migrad attempts, including the first one (Default: 5).
            Retry if the minimum is invalid and the call limit was not reached. Set
            this to 1 to run a single Migrad attempt.
        use_simplex : bool, optional
            Run Simplex before each Migrad retry (Default: True). The first attempt
            always starts with Migrad. Set this to False to retry without Simplex.

        See Also
        --------
        simplex, scan
        """
        if iterate < 1:
            raise ValueError("iterate must be at least 1")

        t = mutil._Timer(self._fmin)
        with t, _TemporaryPrintLevel(self._print_level):
            fm = _robust_low_level_fit(
                self._fcn,
                self._last_state,
                replace_none(ncall, 0),
                self._strategy,
                self._tolerance,
                self._precision,
                iterate,
                use_simplex,
            )
            self._last_state = fm.state

        self._fmin = mutil.FMin(
            fm,
            "Migrad",
            self.nfcn,
            self.ngrad,
            self.ng2,
            self.nhessian,
            self.ndof,
            self._edm_goal(migrad_factor=True),
            t.value,
        )
        self._make_covariance()
        self._merrors = mutil.MErrors()

        return self  # return self for method chaining and to autodisplay current state

    def fumili(self, ncall: int | None = None) -> Self:
        """
        Run Fumili minimization.

        Fumili from the Minuit2 library is a Gauss-Newton method with a trust region. It
        is specialized to cost functions that are sums over data points. Unlike Migrad,
        which learns the second derivatives while it iterates, Fumili computes them in
        each iteration from the first derivatives of the model. It often needs fewer
        iterations, in particular in fits with many parameters.

        This works with the cost functions in :mod:`iminuit.cost` and their sums, except
        for :class:`~iminuit.cost.LeastSquares` with a custom loss function. The gradient
        of the model is used if it was passed to the cost function. Otherwise, it is
        computed numerically.

        Parameters
        ----------
        ncall :
            Approximate maximum number of calls before minimization will be aborted.
            If set to None, use the same limit as Migrad (Default: None).

        Notes
        -----
        The approximate second derivatives are exact if the model is linear in the
        parameters and otherwise a good approximation if the model describes the data.
        With :attr:`strategy` 0, the covariance matrix is computed from them. Otherwise,
        a valid minimum is followed by :meth:`hesse`, so that the errors have the same
        meaning as those from :meth:`migrad`.

        Fumili is a local minimizer like Migrad. Run :meth:`migrad` instead, which also
        continues from the current parameter values, if the model does not describe the
        data or if Fumili does not converge. This currently always happens if the best
        value of a parameter is at its limit.

        See Also
        --------
        migrad, hesse
        """
        fcn = _FumiliAdapter(self)
        # Minuit2 counts iterations. Each needs the value and numerical derivatives.
        calls_per_iteration = self.nfit + 1
        ncall = replace_none(ncall, self._migrad_maxcall())

        t = mutil._Timer(self._fmin)
        with t, _TemporaryPrintLevel(self._print_level):
            fm = fumili(
                self._fcn,
                fcn.value,
                fcn.linearize,
                self._last_state,
                max(ncall // calls_per_iteration, 1),
                self._tolerance,
                self._precision,
            )
            self._last_state = fm.state

        self._fmin = mutil.FMin(
            fm,
            "Fumili",
            self.nfcn,
            self.ngrad,
            self.ng2,
            self.nhessian,
            self.ndof,
            1e-4 * self._edm_goal(),
            t.value,
        )
        self._make_covariance()
        self._merrors = mutil.MErrors()

        if self._strategy.strategy > 0 and self.valid and self.nfit > 0:
            with _TemporaryPrintLevel(self._print_level):
                self._hesse(None)

        return self  # return self for method chaining and to autodisplay current state

    def simplex(self, ncall: int | None = None) -> Self:
        """
        Run Simplex minimization.

        Simplex from the Minuit2 C++ library is a variant of the Nelder-Mead algorithm
        to find the minimum of a function. It does not make use of derivatives. `The
        Wikipedia has a good article on the Nelder-Mead method
        <https://en.wikipedia.org/wiki/Nelder%E2%80%93Mead_method>`_.

        Parameters
        ----------
        ncall :
            Approximate maximum number of calls before minimization will be aborted.
            If set to None, use the adaptive heuristic from the Minuit2 library
            (Default: None). Note: The limit may be slightly violated, because the
            condition is checked only after a full iteration of the algorithm, which
            usually performs several function calls.

        Notes
        -----
        The Simplex method usually converges more slowly than Migrad, but performs
        better in certain cases, the Rosenbrock function is a notable example. Unlike
        Migrad, the Simplex method does not have quadratic convergence near the minimum,
        so it is a good approach to run Migrad after Simplex to obtain an accurate
        solution in fewer steps. Simplex may also be useful to get close to the minimum
        from an unsuitable starting point.

        The convergence criterion for Simplex is also based on EDM, but the threshold
        is much more lax than that of Migrad (see :attr:`Minuit.tol` for details).
        This was made so that Simplex stops early when getting near the minimum, to give
        the user a chance to switch to the more efficient Migrad algorithm to finish the
        minimization. Early stopping can be avoided by setting Minuit.tol to an
        accordingly smaller value, however.
        """
        t = mutil._Timer(self._fmin)
        with t, _TemporaryPrintLevel(self._print_level):
            simplex = MnSimplex(self._fcn, self._last_state, self.strategy)
            if self._precision is not None:
                simplex.precision = self._precision
            # ncall = 0 tells C++ Minuit to use its internal heuristic
            fm = simplex(replace_none(ncall, 0), self._tolerance)
            self._last_state = fm.state

        self._fmin = mutil.FMin(
            fm,
            "Simplex",
            self.nfcn,
            self.ngrad,
            self.ng2,
            self.nhessian,
            self.ndof,
            self._edm_goal(),
            t.value,
        )
        self._covariance = None
        self._merrors = mutil.MErrors()

        return self  # return self for method chaining and to autodisplay current state

    def scan(self, ncall: int | None = None) -> Self:
        """
        Brute-force minimization.

        Scans the function on a regular hypercube grid, whose bounds are defined either
        by parameter limits if present or by Minuit.values +/- Minuit.errors.
        Minuit.errors are initialized to very small values by default, too small for
        this scan. They should be increased before running scan or limits should be set.
        The scan evaluates the function exactly at the limit boundary, so the function
        should be defined there.

        Parameters
        ----------
        ncall :
            Approximate number of function calls to spend on the scan. The
            actual number will be close to this, the scan uses ncall^(1/npar) steps per
            cube dimension, but at least 2. If no value is given, a heuristic is used
            to set ncall.

        Raises
        ------
        RuntimeError
            If all parameters are fixed, there is nothing to scan.

        Notes
        -----
        The scan can return an invalid minimum, this is not a cause for alarm. It just
        minimizes the cost function, the EDM value is only computed after the scan found
        a best point. If the best point still has a bad EDM value, the minimum is
        considered invalid. But even if it is considered valid, it is probably not
        accurate, since the tolerance is very lax. One should always run :meth:`migrad`
        after the scan.

        This implementation here does a full scan of the hypercube in Python.
        Originally, this was supposed to use MnScan from C++ Minuit2, but MnScan is
        unsuitable. It does a 1D scan with 41 steps (not configurable) for each
        parameter in sequence, so it is not actually scanning the full hypercube. It
        first scans one parameter, then starts the scan of the second parameter from the
        best value of the first and so on. This fails easily when the parameters are
        correlated.
        """
        n = self.nfit
        if n == 0:
            raise RuntimeError("all parameters are fixed")
        if ncall is None:
            ncall = self._migrad_maxcall()
        nstep = max(2, int(ncall ** (1 / n)))

        if self._last_state is self._init_state:
            # avoid overriding initial state
            self._last_state = MnUserParameterState(self._last_state)

        grid = []
        for v, e, fixed, (low, up) in zip(
            self.values, self.errors, self.fixed, self.limits, strict=True
        ):
            if fixed:
                low = up = v
            else:
                low = v - e if low == -np.inf else low
                up = v + e if up == np.inf else up
            grid.append(np.linspace(low, up, 1 if low == up else nstep).tolist())

        t = mutil._Timer(self._fmin)
        with t, _TemporaryPrintLevel(self._print_level):
            best = np.inf
            for x in itertools.product(*grid):
                r = self._fcn(x)
                if r < best:
                    best = r
                    self.values[:] = x

        # this computes the gradient and second derivatives at the best point, which are
        # needed to update the step sizes and to estimate the EDM
        edm_goal = self._edm_goal()
        with _TemporaryPrintLevel(self._print_level):
            fm = FunctionMinimum(self._fcn, self._last_state, self.strategy, edm_goal)
            self._last_state = fm.state
        self._fmin = mutil.FMin(
            fm,
            "Scan",
            self.nfcn,
            self.ngrad,
            self.ng2,
            self.nhessian,
            self.ndof,
            edm_goal,
            t.value,
        )
        self._covariance = None
        self._merrors = mutil.MErrors()

        return self  # return self for method chaining and to autodisplay current state

    def scipy(
        self,
        method: str | Callable | None = None,
        ncall: int | None = None,
        hess: Any = None,
        hessp: Any = None,
        constraints: Iterable | None = None,
        options: dict[str, Any] | None = None,
    ) -> Self:
        """
        Minimize with SciPy algorithms.

        Parameters
        ----------
        method : str or Callable, optional
            Which scipy method to use.
        ncall : int, optional
            Function call limit.
        hess : Callable, optional
            Function that computes the Hessian matrix. It must use the exact same
            calling conversion as the original fcn (several arguments which are numbers
            or a single array argument).
        hessp : Callable, optional
            Function that computes the product of the Hessian matrix with a vector.
            It must use the same calling conversion as the original fcn (several
            arguments which are numbers or a single array argument) and end with another
            argument which is an arbitrary vector.
        constraints : scipy.optimize.LinearConstraint or
                      scipy.optimize.NonlinearConstraint, optional
            Linear or non-linear constraints, see docs of
            :func:`scipy.optimize.minimize` look for the `constraints` parameter. The
            function used in the constraint must use the exact same calling convention
            as the original fcn, see hess parameter for details. No parameters may be
            omitted in the signature, even if those parameters are not used in the
            constraint.
        options : dict, optional
            A dictionary of solver options to pass to the SciPy minimizer through the
            `options` parameter of :func:`scipy.optimize.minimize`. See each solver
            method for the options it accepts.

        Notes
        -----
        The call limit may be violated since many algorithms checks the call limit only
        after a full iteraction of their algorithm, which consists of several function
        calls. Some algorithms do not check the number of function calls at all, in this
        case the call limit acts on the number of iterations of the algorithm. This
        issue should be fixed in scipy.

        The SciPy minimizers use their own internal rule for convergence. The EDM
        criterion is evaluated only after the original algorithm already stopped. This
        means that usually SciPy minimizers will use more iterations than Migrad and
        the tolerance :attr:`tol` has no effect on SciPy minimizers.
        If the solver returns no gradient, iminuit estimates it for the EDM with
        one additional function call per free parameter. These calls respect the
        parameter limits and are included in :attr:`nfcn`.

        Calls of `hess` and `hessp` are counted in :attr:`nhessian`.

        You can specify convergence tolerance and other options for the SciPy minimizers
        through the `options` parameter. Note that providing the SciPy options
        `"maxiter"`, `"maxfev"`, and/or `"maxfun"` (depending on the minimizer) takes
        precedence over providing a value for `ncall`. If you want to explicitly control
        the number of iterations or function evaluations for a particular SciPy minimizer,
        you should provide values for all of its relevant options.
        """
        try:
            from scipy.optimize import (
                Bounds,
                LinearConstraint,
                NonlinearConstraint,
                OptimizeResult,
                minimize,
            )
        except ModuleNotFoundError as exc:
            exc.msg += "\n\nPlease install scipy to use scipy minimizers in iminuit."
            raise

        if ncall is None:
            ncall = self._migrad_maxcall()

        cfree = ~np.array(self.fixed[:], dtype=bool)
        cpar = np.array(self.values[:])
        no_fixed_parameters = np.all(cfree)

        array_call = self._fcn._array_call
        nfcn_start = self.nfcn

        # SciPy sees only the free parameters, the functions expect all of them. Return a
        # new array each time: SciPy can call from several threads (option "workers"),
        # which must not share one array. The call counters are not protected, so on
        # free-threaded Python such calls can lose counts.
        def expand(par, others=cpar):
            if no_fixed_parameters:
                return par
            x = others.copy()
            x[cfree] = par
            return x

        def wrap(fcn):
            if array_call:
                return lambda par, *args: fcn(expand(par), *args)
            return lambda par, *args: fcn(*expand(par), *args)

        # Count the calls here. The counts of SciPy are not complete, and there are none if
        # a solver raises an exception. Calling FCN counts the function calls.
        def fcn(par):
            return self._fcn(expand(par))

        grad = self._fcn._grad
        if grad:
            full_grad = wrap(grad)

            def grad(par):
                self._fcn._ngrad += 1
                return np.atleast_1d(full_grad(par))[cfree]

        if hess:
            full_hess = wrap(hess)

            def hess(par):
                self._fcn._nhessian += 1
                return np.atleast_2d(full_hess(par))[np.ix_(cfree, cfree)]

        if hessp:
            full_hessp = wrap(hessp)

            def hessp(par, v):
                self._fcn._nhessian += 1
                return np.array(full_hessp(par, expand(v, np.zeros_like(cpar))))[cfree]

        if constraints is not None:
            if isinstance(constraints, dict):
                raise ValueError("setting constraints with dicts is not supported")

            # a single constraint or several, copied so that we can replace items
            constraints = cast(
                list[Any],
                list(constraints)
                if isinstance(constraints, Iterable)
                else [constraints],
            )

            for i, c in enumerate(constraints):
                match c:
                    case NonlinearConstraint():
                        # copy instead of mutating the user's object, which would
                        # double-wrap fun on a second call
                        c = copy.copy(c)
                        c.fun = wrap(c.fun)
                        constraints[i] = c
                    case LinearConstraint():
                        if not no_fixed_parameters:
                            x = cpar.copy()
                            x[cfree] = 0
                            shift = np.dot(c.A, x)
                            lb = c.lb - shift
                            ub = c.ub - shift
                            A = np.atleast_2d(c.A)[:, cfree]
                            constraints[i] = LinearConstraint(
                                A, lb, ub, c.keep_feasible
                            )
                    case _:
                        raise ValueError(
                            "setting constraints with dicts is not supported, use "
                            "LinearConstraint or NonlinearConstraint from scipy.optimize."
                        )

        pr = self._mnprecision()

        # Limits for scipy need to be a little bit tighter than the ones for Minuit
        # so that the Jacobian of the transformation is not zero or infinite.
        start = []
        lower_bound = []
        upper_bound = []
        has_limits = False
        for p in self.params:
            if p.is_fixed:
                continue
            has_limits |= p.has_limits
            # ensure lower < x < upper for Minuit
            ai = -np.inf if p.lower_limit is None else p.lower_limit
            bi = np.inf if p.upper_limit is None else p.upper_limit
            if ai > 0:
                ai *= 1 + pr.eps2
            elif ai < 0:
                ai *= 1 - pr.eps2
            else:
                ai = pr.eps2
            if bi > 0:
                bi *= 1 - pr.eps2
            elif bi < 0:
                bi *= 1 + pr.eps2
            else:
                bi = -pr.eps2
            xi = np.clip(p.value, ai, bi)
            lower_bound.append(ai)
            upper_bound.append(bi)
            start.append(xi)

        if method is None:
            # like in scipy.optimize.minimize
            if constraints:
                method = "SLSQP"
            elif has_limits:
                method = "L-BFGS-B"
            else:
                method = "BFGS"

        options = dict(options or {})

        # attempt to set default number of function evaluations if not provided
        # various workarounds for API inconsistencies in scipy.optimize.minimize
        added_maxiter = False
        if "maxiter" not in options:
            options["maxiter"] = ncall
            added_maxiter = True
        if method in (
            "Nelder-Mead",
            "Powell",
        ):
            if "maxfev" not in options:
                options["maxfev"] = ncall

            if added_maxiter:
                del options["maxiter"]

        if method in ("L-BFGS-B", "TNC"):
            if "maxfun" not in options:
                options["maxfun"] = ncall

            if added_maxiter:
                del options["maxiter"]

        if method in ("COBYLA", "SLSQP", "trust-constr") and constraints is None:
            constraints = ()

        t = mutil._Timer(self._fmin)
        with t, _TemporaryPrintLevel(self._print_level):
            if self.nfit == 0:
                # Without free parameters most solvers raise an exception, L-BFGS-B
                # returns a function value of zero, and SLSQP can terminate Python.
                # Evaluate the function once instead, like Minuit.migrad.
                r = OptimizeResult(x=np.empty(0), fun=fcn(np.empty(0)))
            else:
                r = minimize(
                    fcn,
                    start,
                    method=method,
                    bounds=(
                        Bounds(lower_bound, upper_bound, keep_feasible=True)
                        if has_limits
                        else None
                    ),
                    jac=grad,
                    hess=hess,
                    hessp=hessp,
                    constraints=constraints,
                    options=options,
                )
        if self.print_level > 0:
            print(r)

        nfcn = self.nfcn - nfcn_start

        # Get inverse Hesse matrix, working around many inconsistencies in scipy.
        # Try in order:
        # 1) If hess_inv is returned as full matrix as result, use that.
        # 2) If hess is returned as full matrix, invert it and use that.
        # - These two are approximations to the exact Hessian. -
        # 3) If externally computed hessian was passed to method, use that.
        #    Hessian is considered accurate then.

        matrix = None
        needs_invert = False
        if "hess_inv" in r:
            matrix = r.hess_inv
        elif "hess" in r:
            matrix = r.hess
            needs_invert = True
        # hess_inv is a function, need to convert to full matrix
        if callable(matrix):
            assert matrix is not None  # for mypy
            matrix = matrix(np.eye(self.nfit))
        accurate_covar = bool(hess) or bool(hessp)

        # Newton-CG neither returns hessian nor inverted hessian. Without free parameters
        # there is nothing to compute, the matrix is empty.
        if matrix is None and accurate_covar and self.nfit > 0:
            if hessp:
                matrix = [hessp(r.x, ei) for ei in np.eye(self.nfit)]
            else:
                assert hess is not None
                matrix = hess(r.x)
            needs_invert = True

        if needs_invert:
            matrix = np.linalg.inv(matrix)  # type: ignore

        # Last resort: use parameter step sizes as "errors"
        if matrix is None:
            matrix = np.zeros((self.nfit, self.nfit))
            i = 0
            for p in self.params:
                if p.is_fixed:
                    continue
                matrix[i, i] = p.error**2
                i += 1

        if "grad" in r:  # trust-constr has "grad" and "jac", but "grad" is "jac"!
            jac = r.grad
        elif "jac" in r:
            jac = r.jac
        else:
            dx = np.sqrt(np.diag(matrix) * 1e-10)
            # Methods without a Jacobian need one extra call per free parameter.
            # Use FCN for the counters and reuse the cost at the returned point.
            par = cpar.copy()
            par[cfree] = r.x
            jac = np.empty(self.nfit)
            for i, j in enumerate(np.flatnonzero(cfree)):
                x = par[j]
                lo, hi = lower_bound[i], upper_bound[i]
                d = dx[i]
                if x + d == x or x - d == x:
                    d = np.sqrt(np.finfo(float).eps) * max(1.0, abs(x))
                if x + d > hi and hi - x < x - lo:
                    d = -d
                par[j] = np.clip(x + d, lo, hi)
                with _TemporaryPrintLevel(self._print_level):
                    jac[i] = (self._fcn(par) - r.fun) / (par[j] - x)
                par[j] = x

        edm_goal = self._edm_goal(migrad_factor=True)
        with _TemporaryPrintLevel(self._print_level):
            fm = FunctionMinimum(
                self._last_state.trafo,
                r.x,
                matrix,
                jac,
                r.fun,
                self.errordef,
                edm_goal,
                nfcn,
                ncall,
                accurate_covar,
            )
            self._last_state = fm.state
        self._fmin = mutil.FMin(
            fm,
            f"SciPy[{method}]",
            self.nfcn,
            self.ngrad,
            self.ng2,
            self.nhessian,
            self.ndof,
            edm_goal,
            t.value,
        )

        self._merrors = mutil.MErrors()

        if not accurate_covar and self.strategy.strategy > 0 and self.nfit > 0:
            with _TemporaryPrintLevel(self._print_level):
                self._hesse(None)
        else:
            self._make_covariance()

        return self

    def visualize(self, plot: Callable | None = None, **kwargs) -> Any:
        """
        Visualize agreement of current model with data (requires matplotlib).

        This generates a plot of the data/model agreement, using the current
        parameter values, if the likelihood function supports this, otherwise
        AttributeError is raised.

        Parameters
        ----------
        plot : Callable, optional
            This function tries to call the visualize method on the cost function, which
            accepts the current model parameters as an array-like and potentially
            further keyword arguments, and draws a visualization into the current
            matplotlib axes. If the cost function does not provide a visualize method or
            if you want to override it, pass the function here.
        kwargs :
            Other keyword arguments are forwarded to the
            plot function.

        See Also
        --------
        Minuit.interactive
        """
        return self._visualize(plot)(self.values, **kwargs)

    def hesse(self, ncall: int | None = None) -> Self:
        """
        Run Hesse algorithm to compute asymptotic errors.

        The Hesse method estimates the covariance matrix by inverting the matrix of
        `second derivatives (Hesse matrix) at the minimum
        <https://en.wikipedia.org/wiki/Hessian_matrix>`_. To get parameters correlations,
        you need to use this. The Minos algorithm is another way to estimate parameter
        uncertainties, see :meth:`minos`.

        Parameters
        ----------
        ncall :
            Approximate upper limit for the number of calls made by the Hesse algorithm.
            If set to None, use the adaptive heuristic from the Minuit2 library
            (Default: None).

        Notes
        -----
        Check :attr:`Minuit.valid` again after calling Hesse. An initially valid minimum
        may become invalid if Hesse fails to compute a covariance matrix or revises the
        estimated distance to minimum (EDM) above the fit's target. This transition
        emits an :class:`~iminuit.warnings.IMinuitWarning` when Hesse runs on an
        unchanged minimum. Check :attr:`iminuit.util.FMin.hesse_failed` on
        :attr:`Minuit.fmin`. For example, an unused parameter produces a flat direction
        and can make the Hessian singular. If that parameter is redundant, remove it
        from the fit or fix it before fitting again.

        The covariance matrix is asymptotically (in large samples) valid. By valid we
        mean that confidence intervals constructed from the errors contain the true
        value with a well-known coverage probability (68 % for each interval). In finite
        samples, this is likely to be true if your cost function looks like a
        hyperparabola around the minimum.

        In practice, the errors very likely have correct coverage if the results from
        Minos and Hesse methods agree. It is possible to construct artifical functions
        where this rule is violated, but in practice it should always work.

        See Also
        --------
        minos
        """
        was_valid = (
            self.valid and not self._fmin_does_not_exist_or_last_state_was_modified()
        )
        with _TemporaryPrintLevel(self._print_level):
            self._hesse(ncall)
        if was_valid and not self.valid:
            warnings.warn(
                "Hesse invalidated the previous minimum. Check Minuit.fmin for details.",
                mutil.IMinuitWarning,
                stacklevel=2,
            )
        return self

    def _hesse(self, ncall: int | None) -> None:
        # Should be fixed upstream: workaround for segfault in MnHesse when all
        # parameters are fixed
        if self.nfit == 0:
            warnings.warn(
                "Hesse called with all parameters fixed",
                mutil.IMinuitWarning,
                stacklevel=3,
            )
            return

        if self._fmin_does_not_exist_or_last_state_was_modified():
            # create a seed minimum
            edm_goal = self._edm_goal(migrad_factor=True)
            fm = FunctionMinimum(
                self._fcn,
                self._last_state,
                self._strategy,
                edm_goal,
            )
            self._fmin = mutil.FMin(
                fm,
                "External",
                self.nfcn,
                self.ngrad,
                self.ng2,
                self.nhessian,
                self.ndof,
                edm_goal,
                0,
            )
            self._merrors = mutil.MErrors()

        assert self._fmin is not None
        fm = self._fmin._src

        # update _fmin with Hesse
        hesse = MnHesse(self.strategy)
        if self._precision is not None:
            # a FunctionMinimum does not store the precision, so set it here
            fm.state.precision = self._precision

        # tol and errordef may have changed since the minimum was found
        edm_goal = self._edm_goal(
            migrad_factor=self._fmin.algorithm not in ("Simplex", "Scan")
        )

        t = mutil._Timer(self._fmin)
        with t:
            # ncall = 0 tells C++ Minuit to use its internal heuristic
            hesse(self._fcn, fm, replace_none(ncall, 0), edm_goal)

        self._last_state = fm.state
        self._fmin = mutil.FMin(
            fm,
            self._fmin.algorithm,
            self.nfcn,
            self.ngrad,
            self.ng2,
            self.nhessian,
            self.ndof,
            edm_goal,
            t.value,
        )

        self._make_covariance()

    def minos(
        self,
        *parameters: int | str,
        cl: float | None = None,
        ncall: int | None = None,
    ) -> Self:
        """
        Run Minos algorithm to compute confidence intervals.

        The Minos algorithm uses the profile likelihood method to compute (generally
        asymmetric) confidence intervals. It scans the negative log-likelihood or
        (equivalently) the least-squares cost function around the minimum to construct a
        confidence interval.

        Parameters
        ----------
        *parameters :
            Names of parameters to generate Minos errors for. If no positional
            arguments are given, Minos is run for each parameter.
        cl : float or None, optional
            Confidence level of the interval. If not set or None, a standard
            interval is computed (default). A standard interval has about 68.3 %
            confidence, which is the probability of being within one standard
            deviation around the mean of a normal distribution. If 0 < cl < 1,
            the value is interpreted as the confidence level (a probability).
            For convenience, values cl >= 1 are interpreted as the probability
            content of a central symmetric interval covering that many standard
            deviations of a normal distribution. For example, cl=1 is
            interpreted as about 68.3 %, and cl=2 as 95.4 %, and so on. Using
            values other than 0.68, 0.9, 0.95, 0.99, 1, 2, 3, 4, 5 require the
            scipy module.
        ncall : int or None, optional
            Limit the number of calls made by each of the minimizations with which Minos
            searches for one end of an interval. The total number of calls can be several
            times larger. If None, an adaptive internal heuristic of the Minuit2 library is
            used (Default: None).

        Notes
        -----
        Asymptotically (large samples), the Minos interval has a coverage probability
        equal to the given confidence level. The coverage probability is the probability
        for the interval to contain the true value in repeated identical experiments.

        The interval is invariant to transformations and thus not distorted by parameter
        limits, unless the limits intersect with the confidence interval. As a
        rule-of-thumb: when the confidence intervals computed with the Hesse and Minos
        algorithms differ strongly, the Minos intervals are preferred. Otherwise, Hesse
        intervals are preferred.

        Running Minos is computationally expensive when there are many fit parameters.
        Effectively, it scans over one parameter in small steps and runs a full
        minimisation for all other parameters of the cost function for each scan point.
        This requires many more function evaluations than running the Hesse algorithm.
        """
        factor = _cl_to_errordef(cl, 1, 1.0)

        if self.nfit == 0:
            warnings.warn(
                "Minos called with all parameters fixed",
                mutil.IMinuitWarning,
                stacklevel=2,
            )
            return self

        # MnMinos starts from the covariance matrix, which simplex() and scan() do not
        # compute
        if (
            self._fmin_does_not_exist_or_last_state_was_modified()
            or self.covariance is None
        ):
            self.hesse()  # creates self._fmin

        assert self._fmin is not None
        fm = self._fmin._src

        if not self.valid:
            raise RuntimeError(f"Function minimum is not valid: {self._fmin!r}")

        if len(parameters) == 0:
            ipars = [ipar for ipar in range(self.npar) if not self.fixed[ipar]]
        else:
            ipars = []
            for par in parameters:
                ip, pname = self._normalize_key(par)
                if self.fixed[ip]:
                    warnings.warn(
                        f"Cannot scan over fixed parameter {pname!r}",
                        mutil.IMinuitWarning,
                        stacklevel=2,
                    )
                else:
                    ipars.append(ip)

        t = mutil._Timer(self._fmin)
        with (
            t,
            _TemporaryErrordef(self._fcn, factor),
            _TemporaryPrintLevel(self._print_level),
        ):
            minos = MnMinos(self._fcn, fm, self.strategy)
            for ipar in ipars:
                par = self._pos2var[ipar]
                me = minos(ipar, replace_none(ncall, 0), self._tolerance)
                self._merrors[par] = mutil.MError(
                    me.number,
                    par,
                    me.lower,
                    me.upper,
                    me.is_valid,
                    me.lower_valid,
                    me.upper_valid,
                    me.at_lower_limit,
                    me.at_upper_limit,
                    me.at_lower_max_fcn,
                    me.at_upper_max_fcn,
                    me.lower_new_min,
                    me.upper_new_min,
                    me.nfcn,
                    me.min,
                )

        if self._fmin:
            self._fmin._nfcn = self.nfcn
            self._fmin._ngrad = self.ngrad
            self._fmin._ng2 = self.ng2
            self._fmin._nhessian = self.nhessian
            self._fmin._time = t.value

        return self  # return self for method chaining and to autodisplay current state

    def mnprofile(
        self,
        vname: int | str,
        *,
        size: int = 30,
        bound: float | tuple[float, float] = 2,
        grid: ArrayLike | None = None,
        subtract_min: bool = False,
        ncall: int = 0,
        iterate: int = 5,
        use_simplex: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""
        Get Minos profile over a specified interval.

        Scans over one parameter and minimises the function with respect to all other
        parameters for each scan point.

        Parameters
        ----------
        vname : int or str
            Parameter to scan over.
        size : int, optional
            Number of scanning points (Default: 30). Ignored if grid is set.
        bound : tuple of float or float, optional
            If bound is tuple, (left, right) scanning bound.
            If bound is a number, it specifies an interval of N :math:`\sigma`
            symmetrically around the minimum (Default: 2). Ignored if grid is set.
        grid : array-like, optional
            Parameter values on which to compute the profile. If grid is set, size and
            bound are ignored.
        subtract_min : bool, optional
            If true, subtract offset so that smallest value is zero (Default: False).
        ncall : int, optional
            Approximate maximum number of calls before minimization will be aborted.
            If set to 0, use the adaptive heuristic from the Minuit2 library
            (Default: 0). Note: The limit may be slightly violated, because the
            condition is checked only after a full iteration of the algorithm, which
            usually performs several function calls.
        iterate : int, optional
            Automatically call Migrad up to N times if convergence was not reached
            (Default: 5). This simple heuristic makes Migrad converge more often even if
            the numerical precision of the cost function is low. Setting this to 1
            disables the feature.
        use_simplex: bool, optional
            If we have to iterate, set this to True to call the Simplex algorithm before
            each call to Migrad (Default: True). This may improve convergence in
            pathological cases (which we are in when we have to iterate).

        Returns
        -------
        array of float
            Parameter values where the profile was computed.
        array of float
            Profile values.
        array of bool
            Whether minimisation in each point succeeded or not.

        See Also
        --------
        profile, contour, mncontour
        """
        ipar, pname = self._normalize_key(vname)
        del vname

        if grid is not None:
            x = np.array(grid, dtype=float)
            if x.ndim != 1:
                raise ValueError("grid must be 1D array-like")
        else:
            a, b = self._normalize_bound(pname, bound)
            x = np.linspace(a, b, size, dtype=float)

        y = np.empty_like(x)
        status = np.empty(len(x), dtype=bool)

        state = MnUserParameterState(self._last_state)  # copy
        state.fix(ipar)
        # strategy 0 to avoid expensive computation of Hesse matrix
        strategy = MnStrategy(0)
        for i, v in enumerate(x):
            state.set_value(ipar, v)
            with _TemporaryPrintLevel(self._print_level):
                fm = _robust_low_level_fit(
                    self._fcn,
                    state,
                    ncall,
                    strategy,
                    self._tolerance,
                    self._precision,
                    iterate,
                    use_simplex,
                )
            if not fm.is_valid:
                warnings.warn(
                    f"MIGRAD fails to converge for {pname}={v}",
                    mutil.IMinuitWarning,
                    stacklevel=2,
                )
            status[i] = fm.is_valid
            y[i] = fm.fval

        if subtract_min:
            y -= np.min(y)

        return x, y, status

    def draw_mnprofile(
        self, vname: int | str, *, band: bool = True, text: bool = True, **kwargs
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Draw Minos profile over a specified interval (requires matplotlib).

        See :meth:`mnprofile` for details and shared arguments. The following additional
        arguments are accepted.

        Parameters
        ----------
        vname: int or string
            Which variable to scan over, can be identified by index or name.
        band : bool, optional
            If true, show a band to indicate the Hesse error interval (Default: True).
        text : bool, optional
            If true, show text a title with the function value and the Hesse error
            (Default: True).
        **kwargs :
            Other keyword arguments are forwarded to :meth:`mnprofile`.

        Examples
        --------
        .. plot:: plots/mnprofile.py
            :include-source:

        See Also
        --------
        mnprofile, draw_profile, draw_contour, draw_mnmatrix
        """
        ipar, _pname = self._normalize_key(vname)
        del vname
        if "subtract_min" not in kwargs:
            kwargs["subtract_min"] = True
        x, y, _ = self.mnprofile(ipar, **kwargs)
        return self._draw_profile(ipar, x, y, band, text)

    def profile(
        self,
        vname: int | str,
        *,
        size: int = 100,
        bound: float | tuple[float, float] = 2,
        grid: ArrayLike | None = None,
        subtract_min: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Calculate 1D cost function profile over a range.

        A 1D scan of the cost function around the minimum, useful to inspect the
        minimum. For a fit with several free parameters this is not the same as the
        Minos profile computed by :meth:`mnprofile`.

        Parameters
        ----------
        vname : int or str
            Parameter to scan over.
        size : int, optional
            Number of scanning points (Default: 100). Ignored if grid is set.
        bound : tuple of float or float, optional
            If bound is tuple, (left, right) scanning bound.
            If bound is a number, it specifies an interval of N :math:`\sigma`
            symmetrically around the minimum (Default: 2). Ignored if grid is set.
        grid : array-like, optional
            Parameter values on which to compute the profile. If grid is set, size and
            bound are ignored.
        subtract_min : bool, optional
            If true, subtract offset so that smallest value is zero (Default: False).

        Returns
        -------
        array of float
            Parameter values.
        array of float
            Function values.

        See Also
        --------
        mnprofile, contour, mncontour
        """
        ipar, par = self._normalize_key(vname)
        del vname

        if grid is not None:
            x = np.array(grid, dtype=float)
            if x.ndim != 1:
                raise ValueError("grid must be 1D array-like")
        else:
            a, b = self._normalize_bound(par, bound)
            x = np.linspace(a, b, size, dtype=float)

        y = np.empty_like(x)
        values = np.array(self.values)
        with _TemporaryPrintLevel(self._print_level):
            for i, vi in enumerate(x):
                values[ipar] = vi
                y[i] = self._fcn(values)

        if subtract_min:
            y -= np.min(y)

        return x, y

    def draw_profile(
        self, vname: int | str, *, band: bool = True, text: bool = True, **kwargs
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Draw 1D cost function profile over a range (requires matplotlib).

        See :meth:`profile` for details and shared arguments. The following additional
        arguments are accepted.

        Parameters
        ----------
        band : bool, optional
            If true, show a band to indicate the Hesse error interval (Default: True).

        text : bool, optional
            If true, show text a title with the function value and the Hesse error
            (Default: True).

        See Also
        --------
        profile, draw_mnprofile, draw_contour, draw_mncontour
        """
        ipar, _pname = self._normalize_key(vname)
        del vname

        if "subtract_min" not in kwargs:
            kwargs["subtract_min"] = True
        x, y = self.profile(ipar, **kwargs)
        return self._draw_profile(ipar, x, y, band, text)

    def _draw_profile(
        self,
        ipar: int,
        x: np.ndarray,
        y: np.ndarray,
        band: bool,
        text: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        from matplotlib import pyplot as plt

        pname = self._pos2var[ipar]
        plt.plot(x, y)
        plt.xlabel(pname)
        plt.ylabel("FCN")

        v = self.values[ipar]
        plt.axvline(v, color="k", linestyle="--")

        if pname in self.merrors:
            vmin = v + self.merrors[pname].lower
            vmax = v + self.merrors[pname].upper
        else:
            vmin = v - self.errors[ipar]
            vmax = v + self.errors[ipar]

        if band:
            plt.axvspan(vmin, vmax, facecolor="0.8")

        if text:
            plt.title(
                f"{pname} = {v:.3g} - {v - vmin:.3g} + {vmax - v:.3g}",
                fontsize="large",
            )

        return x, y

    def contour(
        self,
        x: int | str,
        y: int | str,
        *,
        size: int = 50,
        bound: float | Iterable[tuple[float, float]] = 2,
        grid: tuple[ArrayLike, ArrayLike] | None = None,
        subtract_min: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""
        Get a 2D contour of the function around the minimum.

        It computes the contour via a function scan over two parameters, while keeping
        all other parameters fixed. The related :meth:`mncontour` works differently: for
        each pair of parameter values in the scan, it minimises the function with the
        respect to all other parameters.

        This method is useful to inspect the function near the minimum to detect issues
        (the contours should look smooth). It is not a confidence region unless the
        function only has two parameters. Use :meth:`mncontour` to compute confidence
        regions.

        Parameters
        ----------
        x : int or str
            First parameter for scan.
        y : int or str
            Second parameter for scan.
        size : int or tuple of int, optional
            Number of scanning points per parameter (Default: 50). A tuple is
            interpreted as the number of scanning points per parameter.
            Ignored if grid is set.
        bound : float or tuple of floats, optional
            If bound is 2x2 array, [[v1min,v1max],[v2min,v2max]].
            If bound is a number, it specifies how many :math:`\sigma`
            symmetrically from minimum (minimum+- bound*:math:`\sigma`).
            (Default: 2). Ignored if grid is set.
        grid : tuple of array-like, optional
            Grid points to scan over. If grid is set, size and bound are ignored.
        subtract_min :
            Subtract minimum from return values (Default: False).

        Returns
        -------
        array of float
            Parameter values of first parameter.
        array of float
            Parameter values of second parameter.
        2D array of float
            Function values.

        See Also
        --------
        mncontour, mnprofile, profile
        """
        ix, xname = self._normalize_key(x)
        iy, yname = self._normalize_key(y)
        del x
        del y

        if grid is not None:
            xg, yg = grid
            xv = np.array(xg, dtype=float)
            yv = np.array(yg, dtype=float)
            if xv.ndim != 1 or yv.ndim != 1:
                raise ValueError("grid per parameter must be 1D array-like")
        else:
            if isinstance(bound, Iterable):
                xb, yb = bound
                xrange = self._normalize_bound(xname, xb)
                yrange = self._normalize_bound(yname, yb)
            else:
                n = float(bound)
                xrange = self._normalize_bound(xname, n)
                yrange = self._normalize_bound(yname, n)
            if isinstance(size, Iterable):
                xsize, ysize = size
            else:
                xsize = size
                ysize = size
            xv = np.linspace(xrange[0], xrange[1], xsize)
            yv = np.linspace(yrange[0], yrange[1], ysize)
        zv = np.empty((len(xv), len(yv)), dtype=float)

        values = np.array(self.values)
        with _TemporaryPrintLevel(self._print_level):
            for i, xi in enumerate(xv):
                values[ix] = xi
                for j, yi in enumerate(yv):
                    values[iy] = yi
                    zv[i, j] = self._fcn(values)

        if subtract_min:
            zv -= np.min(zv)

        return xv, yv, zv

    def draw_contour(
        self,
        x: int | str,
        y: int | str,
        **kwargs,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Draw 2D contour around minimum (requires matplotlib).

        See :meth:`contour` for details on parameters and interpretation. Please also
        read the docs of :meth:`mncontour` to understand the difference between the two.

        See Also
        --------
        contour, draw_mncontour, draw_profile, draw_mnmatrix
        """
        from matplotlib import pyplot as plt

        ix, xname = self._normalize_key(x)
        iy, yname = self._normalize_key(y)
        del x
        del y

        if "subtract_min" not in kwargs:
            kwargs["subtract_min"] = True
        vx, vy, vz = self.contour(ix, iy, **kwargs)

        v = [self.errordef * (i + 1) for i in range(4)]

        CS = plt.contour(vx, vy, vz.T, v)
        plt.clabel(CS, v)
        plt.xlabel(xname)
        plt.ylabel(yname)
        plt.axhline(self.values[iy], color="k", ls="--")
        plt.axvline(self.values[ix], color="k", ls="--")
        return vx, vy, vz

    def mncontour(
        self,
        x: int | str,
        y: int | str,
        *,
        cl: float | None = None,
        size: int = 100,
        interpolated: int = 0,
        experimental: bool = False,
        ncall: int = 0,
        iterate: int = 5,
        use_simplex: bool = True,
    ) -> np.ndarray:
        """
        Get 2D Minos confidence region.

        This scans over two parameters and minimises all other free parameters for each
        scan point. This scan produces a statistical confidence region according to the
        `profile likelihood method <https://en.wikipedia.org/wiki/Likelihood_function>`_
        with a confidence level `cl`, which is asymptotically equal to the coverage
        probability of the confidence region according to `Wilks' theorem
        <https://en.wikipedia.org/wiki/Wilks%27_theorem>`. Note that 1D projections of
        the 2D confidence region are larger than 1D Minos intervals computed for the
        same confidence level. This is not an error, but a consequence of Wilks'
        theorem.

        The calculation is expensive since a numerical minimisation has to be performed
        at various points.

        Parameters
        ----------
        x : str
            Variable name of the first parameter.
        y : str
            Variable name of the second parameter.
        cl : float or None, optional
            Confidence level of the contour. If not set or None, a standard 68 % contour
            is computed (default). If 0 < cl < 1, the value is interpreted as the
            confidence level (a probability). For convenience, values cl >= 1 are
            interpreted as the probability content of a central symmetric interval
            covering that many standard deviations of a normal distribution. For
            example, cl=1 is interpreted as 68.3 %, and cl=2 is 95.4 %, and so on. Using
            values other than 0.68, 0.9, 0.95, 0.99, 1, 2, 3, 4, 5 require the scipy
            module.
        size : int, optional
            Number of points on the contour to find (default: 100). Increasing this
            makes the contour smoother, but requires more computation time.
        interpolated : int, optional
            Number of interpolated points on the contour (default: 0). If you set this
            to a value larger than size, cubic spline interpolation is used to generate
            a smoother curve and the interpolated coordinates are returned. Values
            smaller than size are ignored. Good results can be obtained with size=20,
            interpolated=200. This requires scipy. If the spline samples exceed the
            parameter limits, a warning is issued and linear interpolation is used.
            Points just outside the parameter limits due to rounding are clipped
            before interpolation.
        experimental : bool, optional
            If true, use experimental implementation to compute contour, otherwise use
            MnContour from the Minuit2 library. The experimental implementation was
            found to succeed in cases where MnContour produced no reasonable result, but
            is slower and not yet well tested in practice. Use with caution and report
            back any issues via Github.
        ncall : int, optional
            This parameter only takes effect if ``experimental`` is True.
            Approximate maximum number of calls before minimization will be aborted. If
            set to 0, use the adaptive heuristic from the Minuit2 library (Default: 0).
        iterate : int, optional
            This parameter only takes effect if ``experimental`` is True.
            Automatically call Migrad up to N times if convergence was not reached
            (Default: 5). This simple heuristic makes Migrad converge more often even if
            the numerical precision of the cost function is low. Setting this to 1
            disables the feature.
        use_simplex: bool, optional
            This parameter only takes effect if ``experimental`` is True.
            If we have to iterate, set this to True to call the Simplex algorithm before
            each call to Migrad (Default: True). This may improve convergence in
            pathological cases (which we are in when we have to iterate).

        Returns
        -------
        array of float (N x 2)
            Contour points of the form [[x1, y1]...[xn, yn]].
            Note that N = size + 1, the last point [xn, yn] is identical to [x1, y1].
            This makes it easier to draw a closed contour. A warning is issued if
            Minuit2 finds fewer than size points, which can happen if the contour
            touches a parameter limit. The contour is closed also in that case. The
            array is empty if no point was found.

        See Also
        --------
        contour, mnprofile, profile
        """
        ix, xname = self._normalize_key(x)
        iy, yname = self._normalize_key(y)
        del x
        del y

        factor = _cl_to_errordef(cl, 2, 0.68)

        # both algorithms start from the covariance matrix, which simplex() and
        # scan() do not compute
        if (
            self._fmin_does_not_exist_or_last_state_was_modified()
            or self.covariance is None
        ):
            self.hesse()  # creates self._fmin

        if not self.valid:
            raise RuntimeError(f"Function minimum is not valid: {self._fmin!r}")

        pars = {xname, yname} - self._free_parameters()
        if pars:
            raise ValueError(
                f"mncontour can only be run on free parameters, not on {pars}"
            )

        if experimental:
            with _TemporaryPrintLevel(self._print_level):
                ce = self._experimental_mncontour(
                    factor, ix, iy, size, ncall, iterate, use_simplex
                )
        else:
            with (
                _TemporaryErrordef(self._fcn, factor),
                _TemporaryPrintLevel(self._print_level),
            ):
                assert self._fmin is not None
                mnc = MnContours(self._fcn, self._fmin._src, self.strategy)
                ce = mnc(ix, iy, size)[2]
            if len(ce) < size:
                warnings.warn(
                    f"MnContours found {len(ce)} of {size} points of the contour "
                    f"for {xname} and {yname}, its shape can be wrong",
                    mutil.IMinuitWarning,
                    stacklevel=2,
                )
            if not ce:
                return np.empty((0, 2))

        pts = np.asarray(ce)
        # add starting point at end to close the contour
        pts = np.append(pts, pts[:1], axis=0)

        if interpolated > size:
            with optional_module_for("interpolation"):
                from scipy.interpolate import CubicSpline

                lower, upper = np.asarray(self.limits[[ix, iy]]).T
                # Minuit2 adds the MINOS displacement back to the fitted value
                # at a limit. The result can lie just outside the limit.
                scale = np.max(np.abs(pts), axis=0, initial=0)
                tol = 4 * np.finfo(float).eps * scale
                if np.any((pts < lower - tol) | (pts > upper + tol)):
                    raise RuntimeError(
                        "Cannot interpolate points outside parameter limits"
                    )
                pts = np.clip(pts, lower, upper)

                xg = np.linspace(0, 1, len(pts))
                t = np.linspace(0, 1, interpolated)
                smooth = CubicSpline(xg, pts, bc_type="periodic")(t)
                if np.any((smooth < lower) | (smooth > upper)):
                    warnings.warn(
                        "Contour spline exceeds parameter limits, "
                        "using linear interpolation",
                        mutil.IMinuitWarning,
                        stacklevel=2,
                    )
                    smooth = np.column_stack([np.interp(t, xg, p) for p in pts.T])
                    smooth = np.clip(smooth, lower, upper)
                pts = smooth
        return pts

    def draw_mncontour(
        self,
        x: int | str,
        y: int | str,
        *,
        cl: float | ArrayLike | None = None,
        size: int = 100,
        interpolated: int = 0,
        experimental: bool = False,
    ) -> Any:
        """
        Draw 2D Minos confidence region (requires matplotlib).

        See :meth:`mncontour` for details on the interpretation of the region
        and for the parameters accepted by this function.

        Examples
        --------
        .. plot:: plots/mncontour.py
            :include-source:

        Returns
        -------
        ContourSet
            Instance of a ContourSet class from matplot.contour.

        See Also
        --------
        mncontour, draw_contour, draw_mnmatrix, draw_profile
        """
        from matplotlib import pyplot as plt
        from matplotlib.contour import ContourSet
        from matplotlib.path import Path

        ix, xname = self._normalize_key(x)
        iy, yname = self._normalize_key(y)

        cls = [replace_none(x, 0.68) for x in mutil._iterate(cl)]

        c_val = []
        c_pts = []
        codes = []
        for cli in cls:
            pts = self.mncontour(
                ix,
                iy,
                cl=cli,
                size=size,
                interpolated=interpolated,
                experimental=experimental,
            )
            if len(pts) == 0:
                raise RuntimeError(f"no contour found for {xname} and {yname}")
            n_lineto = len(pts) - 2
            c_val.append(cli)
            c_pts.append([pts])  # level can have more than one contour in mpl
            codes.append([[Path.MOVETO] + [Path.LINETO] * n_lineto + [Path.CLOSEPOLY]])
        assert len(c_val) == len(codes), f"{len(c_val)} {len(codes)}"
        cs = ContourSet(plt.gca(), c_val, c_pts, codes)
        plt.clabel(cs)
        plt.xlabel(xname)
        plt.ylabel(yname)

        return cs

    def draw_mnmatrix(
        self,
        *,
        cl: float | ArrayLike | None = None,
        size: int = 100,
        experimental: bool = False,
        figsize=None,
    ) -> Any:
        """
        Draw matrix of Minos scans (requires matplotlib).

        This draws a matrix of Minos likelihood scans, meaning that the likelihood is
        minimized with respect to the parameters that are not scanned over. The diagonal
        cells of the matrix show the 1D scan, the off-diagonal cells show 2D scans for
        all unique pairs of parameters.

        The projected edges of the 2D contours do not align with the 1D intervals,
        because of Wilks' theorem. The levels for 2D confidence regions are higher. For
        more information on the interpretation of 2D confidence regions, see
        :meth:`mncontour`.

        Parameters
        ----------
        cl : float or array-like of floats, optional
            See :meth:`mncontour`.
        size : int, optional
            See :meth:`mncontour`
        experimental : bool, optional
            See :meth:`mncontour`
        figsize : (float, float) or None, optional
            Width and height of figure in inches.

        Examples
        --------
        .. plot:: plots/mnmatrix.py
            :include-source:

        Returns
        -------
        fig, ax
            Figure and axes instances generated by matplotlib.

        See Also
        --------
        mncontour, mnprofile, draw_mncontour, draw_contour, draw_profile
        """
        if not self.valid:
            raise RuntimeError(f"Function minimum is not valid: {self._fmin!r}")

        pars = [p for p in self.parameters if not self.fixed[p]]
        npar = len(pars)

        if npar == 0:
            raise RuntimeError("all parameters are fixed")

        cls = [replace_none(x, 0.68) for x in mutil._iterate(cl)]
        if len(cls) == 0:
            raise ValueError("cl must have at least one value")

        from matplotlib import pyplot as plt

        fig, ax = plt.subplots(
            npar,
            npar,
            figsize=figsize,
            constrained_layout=True,
            squeeze=False,
        )

        prange = {p: (np.inf, -np.inf) for p in pars}

        with mutil.ProgressBar(
            max_value=npar + (npar * (npar + 1) // 2 - npar) * len(cls)
        ) as bar:
            for i, par1 in enumerate(pars):
                plt.sca(ax[i, i])
                fmax = 0
                for k, cli in enumerate(cls):
                    f = _cl_to_errordef(cli, 1, 0.68)
                    fmax = max(fmax, f)
                    plt.axhline(f, color=f"C{k}")
                bound = fmax**0.5 + 1
                for _ in range(5):
                    x, y, ok = self.mnprofile(par1, bound=bound, subtract_min=True)
                    x = x[ok]
                    y = y[ok]
                    if y[0] > fmax and y[-1] > fmax:
                        break
                    bound *= 1.6
                bar += 1
                plt.plot(x, y, "k")
                a, b = prange[par1]
                extremes = []
                for k, (xk, yk) in enumerate(zip(x, y, strict=True)):
                    if k == 0:
                        # y[k - 1] would wrap around to the last point
                        continue
                    if yk < fmax and y[k - 1] > fmax:
                        extremes.append(x[k - 1])
                    if yk > fmax and y[k - 1] < fmax:
                        extremes.append(xk)
                if extremes:
                    a = min(*extremes, a)
                    b = max(*extremes, b)
                prange[par1] = (a, b)
                plt.ylim(0, fmax + 0.5)
                for j in range(i):
                    par2 = pars[j]
                    plt.sca(ax[i, j])
                    plt.plot(self.values[par2], self.values[par1], "+", color="k")
                    for k, cli in enumerate(cls):
                        pts = self.mncontour(
                            par1, par2, cl=cli, size=size, experimental=experimental
                        )
                        bar += 1
                        if len(pts) > 0:
                            x, y = np.transpose(pts)
                            plt.plot(y, x, color=f"C{k}")
                            for r, p in ((x, par1), (y, par2)):
                                a, b = prange[p]
                                a = min(float(np.min(r)), a)
                                b = max(float(np.max(r)), b)
                                prange[p] = (a, b)
                    ax[j, i].set_visible(False)

        for i, par1 in enumerate(pars):
            ax[i, i].set_xlim(*prange[par1])
            if i > 0:
                ax[i, 0].set_ylabel(par1)
            ax[-1, i].set_xlabel(par1)
            for j in range(i):
                par2 = pars[j]
                ax[j, i].set_xlim(*prange[par1])
                ax[j, i].set_ylim(*prange[par2])

        return fig, ax

    def interactive(
        self,
        plot: Callable | None = None,
        raise_on_exception=False,
        **kwargs,
    ) -> Any:
        """
        Interactive GUI for fitting.

        Starts a fitting application (requires PySide6, matplotlib) in which the
        fit is visualized and the parameters can be manipulated to find good
        starting parameters and to debug the fit.

        When called in a Jupyter notebook (requires ipywidgets, IPython, matplotlib),
        a fitting widget is returned instead, which can be displayed.

        Parameters
        ----------
        plot : Callable, optional
            To visualize the fit, interactive tries to access the visualize method on
            the cost function, which accepts the current model parameters as an
            array-like and potentially further keyword arguments, and draws a
            visualization into the current matplotlib axes. If the cost function does
            not provide a visualize method or if you want to override it, pass the
            function here.
        raise_on_exception : bool, optional
            The default is to catch exceptions in the plot function and convert them
            into a plotted message. In unit tests, raise_on_exception should be set to
            True to allow detecting errors.
        **kwargs :
            Any other keyword arguments are forwarded to the plot function.

        Examples
        --------
        .. literalinclude:: /plots/interactive.py
            :language: python

        See Also
        --------
        Minuit.visualize
        """
        plot = self._visualize(plot)

        if mutil.is_jupyter():
            from iminuit.ipywidget import make_widget

        else:
            from iminuit.qtwidget import make_widget

        return make_widget(self, plot, kwargs, raise_on_exception)

    def _free_parameters(self) -> set[str]:
        return {mp.name for mp in self._last_state if not mp.is_fixed}

    def _mnprecision(self) -> MnMachinePrecision:
        pr = MnMachinePrecision()
        if self._precision is not None:
            pr.eps = self._precision
        return pr

    def _normalize_key(self, key: SupportsIndex | str) -> tuple[int, str]:
        try:
            # operator.index accepts Python int, numpy integers, and other
            # SupportsIndex types
            i = mutil._key2index_item(
                self._var2pos, key if isinstance(key, str) else operator.index(key)
            )
        except (KeyError, TypeError):
            raise ValueError(f"unknown parameter {key!r}") from None
        except IndexError:
            raise ValueError(
                f"parameter {key} is out of range (max: {self.npar - 1})"
            ) from None
        return i, self._pos2var[i]

    def _normalize_bound(
        self, vname: str, bound: float | tuple[float, float]
    ) -> tuple[float, float]:
        if isinstance(bound, Iterable):
            return mutil._normalize_limit(bound)

        if not self.accurate:
            warnings.warn(
                "Specified nsigma bound, but error matrix is not accurate",
                mutil.IMinuitWarning,
                stacklevel=2,
            )
        start = self.values[vname]
        sigma = self.errors[vname]
        return (start - bound * sigma, start + bound * sigma)

    def _copy_state_if_needed(self):
        # If FunctionMinimum exists, _last_state may be a reference to its user state.
        # The state is read-only in C++, but mutable in Python. To not violate
        # invariants, we need to make a copy of the state when the user requests a
        # modification. If a copy was already made (_last_state is already a copy),
        # no further copy has to be made.
        #
        # If FunctionMinimum does not exist, we don't want to copy. We want to
        # implicitly modify _init_state; _last_state is an alias for _init_state, then.
        if self._fmin and self._last_state is self._fmin._src.state:
            self._last_state = MnUserParameterState(self._last_state)

    def _make_covariance(self) -> None:
        if self._last_state.has_covariance:
            cov = self._last_state.covariance.to_numpy()
            m = mutil.Matrix(self._var2pos)
            if len(cov) < self.npar:
                # Minuit2 leaves out fixed parameters
                free = [mp.number for mp in self._last_state if not mp.is_fixed]
                m.fill(0)
                m[np.ix_(free, free)] = cov
            else:
                m[:] = cov
            self._covariance = m
        else:
            self._covariance = None

    def _edm_goal(self, migrad_factor=False) -> float:
        # EDM goal
        # - taken from the source code, see VariableMeticBuilder::Minimum and
        #   ModularFunctionMinimizer::Minimize
        # - goal is used to detect convergence but violations by 10x are also accepted;
        #   see VariableMetricBuilder.cxx:425
        edm_goal = max(
            self.tol * self.errordef,
            self._mnprecision().eps2,
        )
        if migrad_factor:
            edm_goal *= 2e-3
        return edm_goal

    def _migrad_maxcall(self) -> int:
        n = self.nfit
        return 200 + 100 * n + 5 * n * n

    def _fmin_does_not_exist_or_last_state_was_modified(self) -> bool:
        return not self._fmin or self._fmin._src.state is not self._last_state

    def __copy__(self) -> Self:
        """Copy the fit state while sharing user callables and attributes."""
        result = object.__new__(type(self))
        attributes, slots = cast(
            tuple[dict[str, Any] | None, dict[str, Any]], object.__getstate__(self)
        )
        callbacks = (self._fcn._fcn, self._fcn._grad, self._fcn._g2, self._fcn._hessian)
        memo = {id(callback): callback for callback in callbacks}
        # The copied views must refer to the new Minuit instance.
        memo[id(self)] = result
        fit_state = {name: slots.pop(name) for name in Minuit.__slots__}
        Minuit.__setstate__(result, (None, copy.deepcopy(fit_state, memo)))

        if attributes is not None:
            vars(result).update(attributes)
        for name, value in slots.items():
            setattr(result, name, value)
        return result

    def __setstate__(self, state: tuple[Any, dict[str, Any]]) -> None:
        """Restore a pickled or copied instance."""
        self._print_level = 0  # missing in pickles from iminuit <= 2.33
        for k, v in state[1].items():
            setattr(self, k, v)
        # Copying breaks the identity of _last_state and the state inside the
        # FunctionMinimum, which is how a user modification is detected. Restore it,
        # so that hesse() and minos() can still reuse the existing minimum.
        if self._fmin and self._fmin._src.state == self._last_state:
            self._last_state = self._fmin._src.state

    def _repr_parts(self) -> list[Any]:
        parts: list[Any] = []
        if self.fmin is not None:
            parts.append(self.fmin)
        parts.append(self.params)
        if self.merrors:
            parts.append(self.merrors)
        if self.covariance is not None:
            parts.append(self.covariance)
        return parts

    def __repr__(self):
        """Get detailed text representation."""
        return "\n".join(repr(x) for x in self._repr_parts())

    def __str__(self):
        """Get user-friendly text representation."""
        return "\n".join(str(x) for x in self._repr_parts())

    def _repr_html_(self):
        s = "".join(x._repr_html_() for x in self._repr_parts())
        if self.fmin is not None:
            try:
                import io

                import matplotlib.pyplot as plt

                with _TemporaryFigure(5, 4):
                    self.visualize()
                    with io.StringIO() as buf:
                        plt.savefig(buf, format="svg", dpi=10)
                        s += buf.getvalue()
            except (ModuleNotFoundError, AttributeError, ValueError):
                pass
        return s

    def _repr_pretty_(self, p, cycle):
        if cycle:
            p.text("<Minuit ...>")
        else:
            p.text(str(self))

    def _visualize(self, plot: Callable[..., None] | None) -> Callable[..., None]:
        pyfcn = self._fcn._fcn
        if plot is None:
            if hasattr(pyfcn, "visualize"):
                plot = pyfcn.visualize
            else:
                msg = (
                    f"class {pyfcn.__class__.__name__} has no visualize method, "
                    "please use the 'plot' keyword to pass a visualization function"
                )
                raise AttributeError(msg)
        return plot

    def _experimental_mncontour(
        self,
        factor: float,
        ix: int,
        iy: int,
        size: int,
        ncall: int,
        iterate: int,
        use_simplex: bool,
    ) -> list[tuple[float, float]]:
        from scipy.optimize import root_scalar

        center = self.values[[ix, iy]]
        assert self.covariance is not None
        fval = self.fval
        assert fval is not None
        # the covariance block is symmetric, so eigh gives real eigenvalues;
        # eig would return complex128 even for real symmetric input (numpy >= 2.5).
        # eigh sorts ascending, reverse to descending to keep the phase of the
        # phi parametrization below stable under the discrete size grid
        t, u = np.linalg.eigh(
            [
                [self.covariance[ix, ix], self.covariance[ix, iy]],
                [self.covariance[ix, iy], self.covariance[iy, iy]],
            ]
        )
        t = t[::-1]
        u = u[:, ::-1]
        s = (t * factor) ** 0.5

        # strategy 0 to avoid expensive computation of Hesse matrix
        strategy = MnStrategy(0)

        ce = []
        for phi in np.linspace(-np.pi, np.pi, size, endpoint=False):

            def args(z):
                r = u @ (
                    z * s[0] * np.cos(phi),  # noqa: B023
                    z * s[1] * np.sin(phi),  # noqa: B023
                )
                x = r[0] + center[0]
                xlim = self.limits[ix]
                x = max(xlim[0], min(x, xlim[1]))
                y = r[1] + center[1]
                ylim = self.limits[iy]
                y = max(ylim[0], min(y, ylim[1]))
                return x, y

            def scan(z):
                state = MnUserParameterState(self._last_state)  # copy
                state.fix(ix)
                state.fix(iy)
                xy = args(z)
                state.set_value(ix, xy[0])
                state.set_value(iy, xy[1])
                fm = _robust_low_level_fit(
                    self._fcn,
                    state,
                    ncall,
                    strategy,
                    self._tolerance,
                    self._precision,
                    iterate,
                    use_simplex,
                )
                return fm.fval - fval - factor * self._fcn._errordef

            # find bracket
            a = 0.5
            while scan(a) > 0 and a > 1e-7:
                a *= 0.5  # pragma: no cover

            if a < 1e-7:
                ce.append((np.nan, np.nan))  # pragma: no cover
                continue  # pragma: no cover

            b = 1.2
            while scan(b) < 0 and b < 8:
                b *= 1.1

            if b > 8:
                ce.append(args(b))
                continue

            # low xtol was found to be sufficient in experimental trials
            r = root_scalar(scan, bracket=(a, b), xtol=1e-3)
            ce.append(args(r.root) if r.converged else (np.nan, np.nan))
        return ce


def _resolve_derivative(
    fcn: Cost,
    derivative: CostVector | bool | None,
    kind: str,
) -> CostVector | None:
    # None: use detected derivative if there is one, True: require it, False: ignore it
    if derivative is False:
        return None
    if derivative is None or derivative is True:
        enforced = derivative is True
        derivative = getattr(mutil, kind)(fcn)
        if derivative is None:
            if enforced:
                raise ValueError(
                    f"{kind} enforced, but iminuit.util.{kind} returned None"
                )
            return None
    if not isinstance(derivative, CostVector):
        raise ValueError(f"provided {kind} function is not a CostVector")
    return derivative


def _make_init_state(
    pos2var: tuple[str, ...], args: np.ndarray, kwds: dict[str, float]
) -> MnUserParameterState:
    nargs = len(args)
    # check kwds
    if nargs:
        if kwds:
            raise RuntimeError(
                f"positional arguments cannot be mixed with "
                f"parameter keyword arguments {kwds}"
            )
    else:
        for kw in kwds:
            if kw not in pos2var:
                raise RuntimeError(
                    f"{kw} is not one of the parameters [{' '.join(pos2var)}]"
                )
        nargs = len(kwds)

    if len(pos2var) != nargs:
        raise RuntimeError(
            f"{nargs} values given for {len(pos2var)} function parameter(s)"
        )

    state = MnUserParameterState()
    for i, x in enumerate(pos2var):
        val = kwds[x] if kwds else args[i]
        try:
            err = mutil._guess_initial_step(val)
        except TypeError:
            raise TypeError(
                f"start value of parameter {x!r} is not a number: {val!r}"
            ) from None
        state.add(x, val, err)
    return state


def _get_params(mps: MnUserParameterState, merrors: mutil.MErrors) -> mutil.Params:
    def get_me(name: str) -> tuple[float, float] | None:
        if name in merrors:
            me = merrors[name]
            return me.lower, me.upper
        return None

    return mutil.Params(
        (
            mutil.Param(
                mp.number,
                mp.name,
                mp.value,
                mp.error,
                get_me(mp.name),
                mp.is_const,
                mp.is_fixed,
                mp.lower_limit if mp.has_lower_limit else None,
                mp.upper_limit if mp.has_upper_limit else None,
            )
            for mp in mps
        ),
    )


@contextmanager
def _TemporaryErrordef(fcn: FCN, factor: float) -> Generator[None]:
    saved = fcn._errordef
    fcn._errordef *= factor
    try:
        yield
    finally:
        fcn._errordef = saved


@contextmanager
def _TemporaryPrintLevel(level: int) -> Generator[None]:
    # The C++ print level is thread-local, so set it in the thread that runs the
    # algorithm. C++ objects read it when they are constructed.
    saved = MnPrint.global_level
    MnPrint.global_level = level
    try:
        yield
    finally:
        MnPrint.global_level = saved


@contextmanager
def _TemporaryFigure(w, h):
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(w, h), constrained_layout=True)
    try:
        yield
    finally:
        plt.close(fig)


def _cl_to_errordef(cl, npar, default):
    assert 0 < npar < 3
    cl = float(default if cl is None else cl)
    if cl <= 0:
        raise ValueError("cl must be positive")

    if npar == 1:
        if cl >= 1.0:
            factor = cl**2
        else:
            factor = {
                0.68: 0.988946481478023,  # chi2(1).ppf(0.68)
                0.90: 2.705543454095404,  # chi2(1).ppf(0.9)
                0.95: 3.841458820694124,  # chi2(1).ppf(0.95)
                0.99: 6.634896601021215,  # chi2(1).ppf(0.99)
            }.get(cl, 0.0)
    else:
        factor = {
            0.68: 2.27886856637673,  # chi2(2).ppf(0.68)
            0.90: 4.605170185988092,  # chi2(2).ppf(0.9)
            0.95: 5.991464547107979,  # chi2(2).ppf(0.95)
            0.99: 9.21034037197618,  # chi2(2).ppf(0.99)
            1.0: 2.295748928898636,  # chi2(2).ppf(chi2(1).cdf(1))
            2.0: 6.180074306244168,  # chi2(2).ppf(chi2(1).cdf(2 ** 2))
            3.0: 11.829158081900795,  # chi2(2).ppf(chi2(1).cdf(3 ** 2))
            4.0: 19.333908611934685,  # chi2(2).ppf(chi2(1).cdf(4 ** 2))
            5.0: 28.743702426935496,  # chi2(2).ppf(chi2(1).cdf(5 ** 2))
        }.get(cl, 0.0)

    if factor == 0.0:
        try:
            from scipy.stats import chi2

        except ModuleNotFoundError as exc:
            exc.msg += (
                "\n\n"
                "You set an uncommon cl value, "
                "scipy is needed to process it. Please install scipy."
            )
            raise

        if cl >= 1.0:
            from scipy.special import log_ndtr

            # For two parameters the chi-square survival probability is
            # exp(-factor / 2). Use the two-sided normal tail in log space.
            return float(-2 * (np.log(2) + log_ndtr(-cl)))
        factor = chi2(npar).ppf(cl)

    return factor


class _FumiliAdapter:
    """Evaluate a cost function of iminuit.cost for Fumili."""

    def __init__(self, minuit: Minuit):
        self._fcn = minuit._fcn
        self._cost = self._fcn._fcn
        if not isinstance(self._cost, BuiltinCost) or not self._cost._can_linearize():
            raise ValueError(
                "Fumili requires a cost function from iminuit.cost with a built-in loss"
            )
        self._precision = minuit._precision or 0.0
        self._upper = np.array([upper for _, upper in minuit.limits])
        # the error sets the scale for parameters near zero, fixed ones are not varied
        self._free = np.array([not p.is_fixed for p in minuit._last_state])
        self._scale = np.array(minuit.errors)
        self._args: tuple[Any, ...] = ()
        self._points: Any = None

    def _evaluate(self, x: np.ndarray) -> None:
        self._args = (x,) if self._fcn._array_call else tuple(x.tolist())
        self._points = self._cost._points(self._args)
        self._fcn._nfcn += 1

    def value(self, x: np.ndarray) -> float:
        self._evaluate(x)
        r = self._cost._total(self._points)
        if self._cost.verbose >= 1:
            print(self._args, "->", r)
        return r

    def linearize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Fumili usually asks for the derivatives at the point that it evaluated last.
        if not np.array_equal(x, np.ravel(self._args)):
            self._evaluate(x)
        # Forward differences are most accurate with a relative step of order eps**(1/2).
        eps = max(np.finfo(float).eps, self._precision)
        h = eps**0.5 * self._free * np.maximum(np.abs(x), self._scale)
        h = np.where(x + h > self._upper, -h, h)
        if self._cost.has_grad:
            self._fcn._ngrad += 1
        else:
            self._fcn._nfcn += int(np.count_nonzero(h))
        return self._cost._linearize(self._args, self._points, h)


def _robust_low_level_fit(
    fcn: FCN,
    state: MnUserParameterState,
    ncall: int,
    strategy: MnStrategy,
    tolerance: float,
    precision: float | None,
    iterate: int,
    use_simplex: bool,
) -> FunctionMinimum:
    # Automatically call Migrad up to `iterate` times if minimum is not valid.
    # This simple heuristic makes Migrad converge more often. Optionally,
    # one can interleave calls to Simplex and Migrad, which may also help.
    migrad = MnMigrad(fcn, state, strategy)
    if precision is not None:
        migrad.precision = precision
    fm = migrad(ncall, tolerance)
    # If we have to iterate, we have a pathological case. Increasing the
    # strategy to 2 in this case was found to be beneficial.
    if not fm.is_valid and not fm.has_reached_call_limit and iterate > 1:
        strategy = MnStrategy(2)
        migrad = MnMigrad(fcn, fm.state, strategy)
    while not fm.is_valid and not fm.has_reached_call_limit and iterate > 1:
        if use_simplex:
            simplex = MnSimplex(fcn, fm.state, strategy)
            if precision is not None:
                simplex.precision = precision
            fm = simplex(ncall, tolerance)
            # recreate MnMigrad instance to start from updated state
            migrad = MnMigrad(fcn, fm.state, strategy)
        # workaround: precision must be set again after each call
        if precision is not None:
            migrad.precision = precision
        fm = migrad(ncall, tolerance)
        iterate -= 1
    return fm
