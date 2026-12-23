import pytest

from iminuit import Minuit


def _quadratic_minuit(second_derivative):
    def cost(x):
        return (x - 2) ** 2

    def grad(x):
        return (2 * (x - 2),)

    def g2(x):
        return (2.0,)

    def hessian(x):
        return ((2.0,),)

    callbacks = {"grad": {}, "g2": {"g2": g2}, "hessian": {"hessian": hessian}}
    return Minuit(cost, x=0, grad=grad, **callbacks[second_derivative])


@pytest.mark.parametrize("second_derivative", ["grad", "g2", "hessian"])
def test_migrad_bounded_parameter_with_analytical_derivatives(second_derivative):
    m = _quadratic_minuit(second_derivative)
    m.limits["x"] = (0, 1)
    m.errors["x"] = 1
    m.strategy = 1
    m.tol = 1e-4
    m.errordef = Minuit.LIKELIHOOD

    # Retrying MIGRAD can conceal a failure in the first fit at the limit.
    m.migrad(iterate=1, use_simplex=False)

    assert m.values["x"] == pytest.approx(1, abs=1e-7)
    assert m.fval == pytest.approx(1, abs=1e-7)
    assert m.valid, m.fmin


@pytest.mark.parametrize("second_derivative", ["g2", "hessian"])
def test_migrad_start_on_lower_limit_with_analytical_curvature(second_derivative):
    m = _quadratic_minuit(second_derivative)
    m.limits["x"] = (0, None)

    m.migrad(iterate=1, use_simplex=False)

    assert m.values["x"] == pytest.approx(2, abs=1e-3)
    assert m.fval == pytest.approx(0, abs=1e-6)
    assert m.valid, m.fmin


@pytest.mark.parametrize(
    ("fixed", "free", "variance"), [("x", "y", 1), ("y", "x", 1 / 16)]
)
def test_hesse_analytical_covariance_with_fixed_parameter(fixed, free, variance):
    def cost(x, y):
        return 16 * x**2 + (y - 2) ** 2

    def grad(x, y):
        return (32 * x, 2 * (y - 2))

    def hessian(x, y):
        return ((32.0, 0.0), (0.0, 2.0))

    m = Minuit(cost, x=0, y=2, grad=grad, hessian=hessian)
    m.errordef = Minuit.LEAST_SQUARES
    m.fixed[fixed] = True
    m.hesse()

    assert m.accurate, m.fmin
    assert m.covariance[free, free] == pytest.approx(variance)


@pytest.mark.parametrize("second_derivative", ["g2", "hessian"])
def test_migrad_analytical_derivatives_at_negative_curvature(second_derivative):
    # Karrenbelt's example from iminuit #1250 starts with negative x curvature.
    def cost(x, y):
        return x**4 - x**2 + y**2

    def grad(x, y):
        return (4 * x**3 - 2 * x, 2 * y)

    def g2(x, y):
        return (12 * x**2 - 2, 2.0)

    def hessian(x, y):
        return ((12 * x**2 - 2, 0.0), (0.0, 2.0))

    callbacks = {"g2": g2, "hessian": hessian}
    m = Minuit(
        cost, x=0.1, y=1, grad=grad, **{second_derivative: callbacks[second_derivative]}
    )
    m.migrad()

    assert m.valid, m.fmin
    assert m.fval == pytest.approx(-0.25, abs=1e-4)
