"""Compare calls, errors and convergence for the iminuit benchmark example."""

import nlopt
import numpy as np
from scipy.optimize import minimize

from iminuit import Minuit


def trial(y, method):
    """Fit a single target and measure the result against the known minimum."""
    calls = 0

    def cost(x, *args):
        nonlocal calls
        calls += 1
        z = y - x
        return float(np.sum(z**2 + 0.1 * z**4))

    start = np.zeros_like(y)
    if isinstance(method, int):
        m = Minuit(cost, start)
        m.strategy = method
        m.migrad()
        x, success = np.array(m.values), m.valid
    elif method.startswith("LN_"):
        opt = nlopt.opt(getattr(nlopt, method), len(y))
        opt.set_min_objective(cost)
        opt.set_xtol_abs(1e-2)
        x = opt.optimize(start)
        success = opt.last_optimize_result() > 0
    else:
        result = minimize(cost, start, method=method)
        x, success = result.x, result.success
    return calls / len(y), np.max(np.abs(x - y)), success


def main():
    """Print medians and convergence counts for matched random targets."""
    methods = (
        0,
        1,
        2,
        "LN_BOBYQA",
        "LN_NEWUOA",
        "LN_PRAXIS",
        "LN_SBPLX",
        "BFGS",
        "CG",
        "L-BFGS-B",
        "Powell",
        "Nelder-Mead",
    )
    nlopt.srand(1)
    rng = np.random.default_rng(1)
    print("parameters,method,calls_per_parameter,max_deviation,converged")
    for n in (2, 10, 100):
        targets = 5 * rng.standard_normal((16, n))
        for method in methods:
            trials = [trial(y, method) for y in targets]
            calls, deviations, converged = zip(*trials, strict=True)
            print(
                f"{n},{method},{np.median(calls):.1f},"
                f"{np.median(deviations):.2g},{sum(converged)}"
            )


if __name__ == "__main__":
    main()
