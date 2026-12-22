"""Scipy interface for Minuit."""

__lazy_modules__ = {"numpy", "warnings", f"{__spec__.parent}.minuit"}

from .minuit import Minuit
import warnings
import numpy as np


def minimize(
    fun,
    x0,
    args=(),
    method="migrad",
    jac=None,
    hess=None,
    hessp=None,
    bounds=None,
    constraints=None,
    tol=None,
    callback=None,
    options=None,
):
    """
    Interface to MIGRAD using the ``scipy.optimize.minimize`` API.

    This function provides the same interface as ``scipy.optimize.minimize``. If you are
    familiar with the latter, this allows you to use Minuit with a quick start.
    Eventually, you still may want to learn the interface of the :class:`Minuit` class,
    as it provides more functionality if you are interested in parameter uncertainties.

    For a general description of the arguments of this function, see
    ``scipy.optimize.minimize``. We list only a few in the following.

    .. note::

        Unlike ``scipy.optimize.minimize``, where ``callback`` is invoked once per
        iteration, here ``callback`` is invoked on *every* function evaluation. This
        is a deviation from the scipy API.

    Parameters
    ----------
    method: str
        Allowed values are "migrad" or "simplex". Default: "migrad".
    options: dict
        Can be used to pass special settings to Minuit. All are optional.
        The following options are supported.
        *disp* (bool): Set to true to print convergence messages. Default: False.
        *stra* (int): Minuit strategy (0: fast/inaccurate, 1: balanced,
        2: slow/accurate). Default: 1.
        *maxfun* (int): Maximum allowed number of iterations. Default: None.
        *maxfev* (int): Deprecated alias for *maxfun*.
        *eps* (sequence): Initial step size to numerical compute derivative.
        Minuit automatically refines this in subsequent iterations and is very
        insensitive to the initial choice. Default: 1.

    Returns
    -------
    OptimizeResult
        Dict with attribute access that holds the result. It contains the following
        lists of fields. *x* (ndarray): Solution of optimization.
        *fun* (float): Value of objective function at minimum.
        *message* (str): Description of cause of termination.
        *hess_inv* (ndarray): Inverse of Hesse matrix at minimum (may not be exact).
        *nfev* (int): Number of function evaluations.
        *njev* (int): Number of jacobian evaluations.
        *minuit* (Minuit): Minuit object internally used to do the minimization.
        Use this to extract more information about the parameter errors.
    """
    from scipy.optimize import OptimizeResult, Bounds

    x0 = np.atleast_1d(x0)

    if constraints is not None:
        raise ValueError("Constraints are not supported by Minuit, only bounds")

    if hess or hessp:
        warnings.warn(
            "hess and hessp arguments cannot be handled and are ignored", stacklevel=2
        )

    def wrapped(func, args, callback=None):
        if callback is None:
            return lambda x: func(x, *args)

        def f(x):
            callback(x)
            return func(x, *args)

        return f

    wrapped_fun = wrapped(fun, args, callback)

    if bool(jac):
        if not callable(jac):
            raise ValueError(f"jac={jac!r} is not supported, only jac=callable")
        wrapped_grad = wrapped(jac, args)
    else:
        wrapped_grad = None

    m = Minuit(wrapped_fun, x0, grad=wrapped_grad)
    m.errordef = 0.5  # so that hesse is really second derivative
    if bounds is not None:
        if isinstance(bounds, Bounds):
            # scipy.optimize.Bounds allows scalar lb/ub, which broadcast over all
            # parameters; mirror that here so e.g. Bounds(0, 1) works.
            lb = np.broadcast_to(bounds.lb, len(x0))
            ub = np.broadcast_to(bounds.ub, len(x0))
            m.limits = [(a, b) for a, b in zip(lb, ub, strict=False)]
        else:
            m.limits = bounds
    if tol:
        m.tol = tol

    ncall = 0
    if options:
        if "maxiter" in options:
            warnings.warn(
                "maxiter not supported, acts like maxfun instead", stacklevel=2
            )
        if "maxfev" in options:
            warnings.warn(
                "maxfev is deprecated, use maxfun instead",
                DeprecationWarning,
                stacklevel=2,
            )
        ncall = options.get("maxfun", options.get("maxfev", options.get("maxiter", 0)))
        errors = options.get("eps", None)
        if errors is not None:
            m.errors = errors
        m.strategy = options.get("stra", 1)

    # The print level is global, so restore it, also when the cost function raises
    print_level = m.print_level
    if options:
        m.print_level = 2 if options.get("disp", False) else 0
    try:
        if method == "migrad":
            m.migrad(ncall=ncall)
        elif method == "simplex":
            m.simplex(ncall=ncall)
        else:
            raise ValueError(f"keyword method={method} not understood")
    finally:
        m.print_level = print_level

    if m.valid:
        message = "Optimization terminated successfully"
        if m.accurate:
            message += "."
        else:
            message += ", but uncertainties are unreliable."
    else:
        message = "Optimization failed."
        fmin = m.fmin
        assert fmin is not None  # set by migrad or simplex above
        if fmin.has_reached_call_limit:
            message += " Call limit was reached."
        if fmin.is_above_max_edm:
            message += " Estimated distance to minimum too large."

    n = len(x0)
    return OptimizeResult(
        x=np.array(m.values),
        success=m.valid,
        fun=m.fval,
        hess_inv=m.covariance if m.covariance is not None else np.full((n, n), np.nan),
        message=message,
        nfev=m.nfcn,
        njev=m.ngrad,
        minuit=m,
    )
