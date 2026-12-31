import math
import random
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from iminuit.pdg_format import _last_digit, _round, _strip, latex, pdg_format, term

nan = math.nan
inf = math.inf

# The error with its digits as they are, and the error as it is shown.
RULE = [
    ("100", "10e1"),
    ("101", "10e1"),
    ("1049", "10e2"),
    ("105", "11e1"),
    ("119", "12e1"),
    ("1254", "13e2"),
    ("3446", "34e2"),
    ("354", "35e1"),
    ("3549", "35e2"),
    ("354999999999999", "35e13"),
    ("355", "4e2"),
    ("367", "4e2"),
    ("449", "4e2"),
    ("45", "5e1"),
    ("949", "9e2"),
    ("9499", "9e3"),
    ("949999999999999", "9e14"),
    ("95", "10e1"),
    ("950", "10e2"),
    ("96", "10e1"),
    ("999", "10e2"),
    ("9996", "10e3"),
    ("999999999999999", "10e14"),
]

# arguments, keywords, result
TERM = [
    ((2.345e-09, 0.1e-09), {}, "(2.35 ± 0.10)E-09"),
    ((2.345e-09, 0.354e-09), {}, "(2.35 ± 0.35)E-09"),
    ((2.345e-09, 0.355e-09), {}, "(2.3 ± 0.4)E-09"),
    ((2.345e-09, 0.949e-09), {}, "(2.3 ± 0.9)E-09"),
    ((2.345e-09, 0.95e-09), {}, "(2.3 ± 1.0)E-09"),
    ((2.345e-09, 0.999e-09), {}, "(2.3 ± 1.0)E-09"),
    ((2.3456, 0.001), {}, "2.3456 ± 0.0010"),
    ((2.3456, 0.00354), {}, "2.3456 ± 0.0035"),
    ((2.3456, 0.00355), {}, "2.346 ± 0.004"),
    ((2.3456, 0.00949), {}, "2.346 ± 0.009"),
    ((2.3456, 0.0095), {}, "2.346 ± 0.010"),
    ((2.3456, 0.00999), {}, "2.346 ± 0.010"),
    ((2.3456, 0.01), {}, "2.346 ± 0.010"),
    ((2.3456, 0.0354), {}, "2.346 ± 0.035"),
    ((2.3456, 0.0355), {}, "2.35 ± 0.04"),
    ((2.3456, 0.0949), {}, "2.35 ± 0.09"),
    ((2.3456, 0.095), {}, "2.35 ± 0.10"),
    ((2.3456, 0.0999), {}, "2.35 ± 0.10"),
    ((2.3456, 0.1), {}, "2.35 ± 0.10"),
    ((2.3456, 0.354), {}, "2.35 ± 0.35"),
    ((2.3456, 0.355), {}, "2.3 ± 0.4"),
    ((2.3456, 0.949), {}, "2.3 ± 0.9"),
    ((2.3456, 0.95), {}, "2.3 ± 1.0"),
    ((2.3456, 0.3549), {}, "2.35 ± 0.35"),
    ((2.3456, 0.9499), {}, "2.3 ± 0.9"),
    ((2.3456, 0.3446), {}, "2.35 ± 0.34"),
    ((2.3456, 0.1254), {}, "2.35 ± 0.13"),
    ((2.3456, 0.999), {}, "2.3 ± 1.0"),
    ((2.3456, 1), {}, "2.3 ± 1.0"),
    ((2.3456, 3.54), {}, "2.3 ± 3.5"),
    ((2.3456, 3.55), {}, "2 ± 4"),
    ((2.3456, 9.49), {}, "2 ± 9"),
    ((2.3456, 9.5), {}, "2 ± 10"),
    ((2.3456, 9.99), {}, "2 ± 10"),
    ((23.456, 10), {}, "23 ± 10"),
    ((23.456, 35.4), {}, "23 ± 35"),
    ((23.456, 35.5), {}, "20 ± 40"),
    ((23.456, 94.9), {}, "20 ± 90"),
    ((23.456, 95.0), {}, "20 ± 100"),
    ((23.456, 99.9), {}, "20 ± 100"),
    ((234.56, 100), {}, "(0.23 ± 0.10)E+03"),
    ((234.56, 354), {}, "(0.23 ± 0.35)E+03"),
    ((234.56, 355), {}, "(0.2 ± 0.4)E+03"),
    ((234.56, 949), {}, "(0.2 ± 0.9)E+03"),
    ((234.56, 950), {}, "(0.2 ± 1.0)E+03"),
    ((234.56, 999), {}, "(0.2 ± 1.0)E+03"),
    ((2345.6, 1000), {}, "(2.3 ± 1.0)E+03"),
    ((2345.6, 3540), {}, "(2.3 ± 3.5)E+03"),
    ((2345.6, 3550), {}, "(2 ± 4)E+03"),
    ((2345.6, 9490), {}, "(2 ± 9)E+03"),
    ((2345.6, 9500), {}, "(2 ± 10)E+03"),
    ((2345.6, 9990), {}, "(2 ± 10)E+03"),
    ((2.3456e12, 1e11), {}, "(2.35 ± 0.10)E+12"),
    ((2.3456e12, 3.54e11), {}, "(2.35 ± 0.35)E+12"),
    ((2.3456e12, 3.55e11), {}, "(2.3 ± 0.4)E+12"),
    ((2.3456e12, 9.49e11), {}, "(2.3 ± 0.9)E+12"),
    ((2.3456e12, 9.5e11), {}, "(2.3 ± 1.0)E+12"),
    ((2.3456e12, 9.99e11), {}, "(2.3 ± 1.0)E+12"),
    ((-2.3456e13, 1e11), {}, "(-23.46 ± 0.10)E+12"),
    ((-2.3456e13, 3.54e11), {}, "(-23.46 ± 0.35)E+12"),
    ((-2.3456e13, 3.55e11), {}, "(-23.5 ± 0.4)E+12"),
    ((-2.3456e13, 9.49e11), {}, "(-23.5 ± 0.9)E+12"),
    ((-2.3456e13, 9.5e11), {}, "(-23.5 ± 1.0)E+12"),
    ((-2.3456e13, 9.99e11), {}, "(-23.5 ± 1.0)E+12"),
    ((nan, 1.0), {}, "nan ± 1"),
    ((nan, 3.54), {}, "nan ± 3.5"),
    ((nan, 3.55), {}, "nan ± 4"),
    ((nan, 9.49), {}, "nan ± 9"),
    ((nan, 9.99), {}, "nan ± 10"),
    ((inf, 1.0), {}, "inf ± 1"),
    ((inf, 3.54), {}, "inf ± 3.5"),
    ((-inf, 3.55), {}, "-inf ± 4"),
    ((inf, 9.49), {}, "inf ± 9"),
    ((-inf, 9.99), {}, "-inf ± 10"),
    ((nan, 1.0e3), {}, "(nan ± 1)E+03"),
    ((nan, 3.54e3), {}, "(nan ± 3.5)E+03"),
    ((nan, 3.55e3), {}, "(nan ± 4)E+03"),
    ((nan, 9.49e3), {}, "(nan ± 9)E+03"),
    ((nan, 9.99e3), {}, "(nan ± 10)E+03"),
    ((2.3456, nan), {}, "2.3456 ± nan"),
    ((1.2345e9, nan), {}, "(1.2345 ± nan)E+09"),
    ((2.3456e4, inf), {}, "(2.3456 ± inf)E+04"),
    ((2.3456e-3, -1), {}, "0 -1"),
    ((0, 0), {}, "0 ± 0"),
    ((2.3456e10, 0), {}, "(2.3456 ± 0.0000)E+10"),
    ((1.2345e100, 1.2345e100), {}, "(0.012 ± 0.012)E+102"),
    ((1.2345, 0.123, 0.0123), {}, "1.235 ± 0.123 ± 0.012"),
    ((1.2345, 0.1, 0.4), {}, "1.23 ± 0.10 ± 0.40"),
    ((1.234, (0.11, 0.22), 0.45), {}, "1.23 -0.11 +0.22 ± 0.45"),
    (
        (1.234, -0.11, 0.22, 0.45),
        {"labels": ("a", "b")},
        "1.23 -0.11 +0.22 (a) ± 0.45 (b)",
    ),
    (
        (1.234, -0.11, 0.22, 0.45),
        {"labels": ("a", "b"), "leader": 1},
        "1.2 -0.1 +0.2 (a) ± 0.5 (b)",
    ),
    ((1.234, -0.11, 0.22, 0.45), {"leader": 1}, "1.2 -0.1 +0.2 ± 0.5"),
    ((1.2, -0.0, 0.0, 0.0), {"leader": 0}, "1.2 -0.0 +0.0 ± 0.0"),
    ((-1.234567e-22, 1.234567e-11), {}, "(-0.000 ± 0.012)E-09"),
]

LATEX = [
    ((234.56, 12.3), {}, r"235 \pm 12"),
    ((2345.6, 123), {}, r"(2.35 \pm 0.12) \times 10^{3}"),
    ((2345.6, 355), {}, r"(2.3 \pm 0.4) \times 10^{3}"),
    ((234.5, 123.4), {}, r"(0.23 \pm 0.12) \times 10^{3}"),
    ((23.45, 12.34), {}, r"23 \pm 12"),
    ((2.345, 1.234), {}, r"2.3 \pm 1.2"),
    ((0.2345, 0.1234), {}, r"0.23 \pm 0.12"),
    ((0.02345, 0.01234), {}, r"0.023 \pm 0.012"),
    ((0.02345, 0.09123), {}, r"0.02 \pm 0.09"),
    ((nan, 2.34e3), {}, r"(\mathrm{NaN} \pm 2.3) \times 10^{3}"),
    ((1e9, nan), {}, r"(1 \pm \mathrm{NaN}) \times 10^{9}"),
    ((inf, 2.345e3), {}, r"(\infty \pm 2.3) \times 10^{3}"),
    ((1.2345e9, inf), {}, r"(1.2345 \pm \infty) \times 10^{9}"),
    ((inf, -inf), {}, r"\infty \pm \infty"),
    ((-inf, 2.345e3), {}, r"(-\infty \pm 2.3) \times 10^{3}"),
    ((-inf, 1.0), {}, r"-\infty \pm 1"),
    ((0, 0), {}, r"0 \pm 0"),
    ((1.234, 0.123, 2.345), {}, r"1.23 \pm 0.12 \pm 2.35"),
    ((1.234, 0.96, 0.45), {}, r"1.2 \pm 1.0 \pm 0.5"),
    (
        (1.234, (0.12, 0.78), (0.045, 0.067)),
        {},
        r"1.23 {}_{-0.12}^{+0.78} {}_{-0.05}^{+0.07}",
    ),
    (
        (1.234, (0.12, 0.78), (0.45, 0.67)),
        {"leader": 1},
        r"1.2 {}_{-0.1}^{+0.8} {}_{-0.5}^{+0.7}",
    ),
    (
        (1.234, -0.12, 0.78, -0.45, 0.67),
        {"leader": 1},
        r"1.2 {}_{-0.1}^{+0.8} {}_{-0.5}^{+0.7}",
    ),
    (
        (1.234, 0.123, 2.345),
        {"labels": (r"_\mathrm{a}", "b")},
        r"1.23 \pm 0.12_\mathrm{a} \pm 2.35 (\mathrm{b})",
    ),
    (
        (1.234, (0.123, 2.345), 4.56),
        {"labels": ("a", "b")},
        r"1.23 {}_{-0.12}^{+2.35} (\mathrm{a}) \pm 4.56 (\mathrm{b})",
    ),
]


@pytest.mark.parametrize(("error", "shown"), RULE)
@pytest.mark.parametrize("exponent", [-300, -30, -16, -7, -3, -2, -1, 0, 1, 5, 280])
def test_rule(error, shown, exponent):
    last = Decimal(shown).as_tuple().exponent
    for sign in ("", "-"):
        numbers = [float(f"{sign}{error}e{exponent}")]
        assert _last_digit(Decimal(f"{error}e{exponent}")) == last + exponent
        # with exp equal to the last digit, only the shown digits are left
        assert _round(0, numbers, exp=last + exponent) == (
            ["0", sign + shown.partition("e")[0]],
            last + exponent,
        )


def expected(value, error):
    """Implement the text of the PDG for the digits of an error, a positive integer."""
    three = int(str(error)[:3])
    n = len(str(error)) - (2 if three <= 354 else 1)
    unit = 10**n
    if three >= 950:
        assert (error + unit // 2) // unit == 10

    def nearest(x):
        y = (abs(x) * 2 + unit) // (2 * unit) * unit
        return -y if x < 0 else y

    return n, nearest(value), nearest(error)


def test_rule_for_all_leading_digits():
    rng = random.Random(1)
    for three, tail in product(range(100, 1000), ("", "0001", "49", "5", "9999")):
        error = int(f"{three}{tail}")
        value = rng.randrange(-(10**7), 10**7)
        n, value_shown, error_shown = expected(value, error)
        e = rng.randint(-20, 20)
        strings, exp = _round(float(f"{value}e{e}"), [float(f"{error}e{e}")], exp=e)
        assert exp == e
        assert [int(x) for x in strings] == [value_shown, error_shown]
        # same digits in another notation, now all digits are after the point
        strings, _ = _round(float(f"{value}e{e}"), [float(f"{error}e{e}")], exp=e + 9)
        assert [Fraction(x) * 10**9 for x in strings] == [value_shown, error_shown]
        assert [len(x.partition(".")[2]) for x in strings] == [9 - n, 9 - n]


def test_same_digits_in_all_units():
    for e in range(-320, 300):
        strings, _ = _round(float(f"12345e{e}"), [float(f"125e{e}")], exp=e)
        assert strings == ["12350", "130"]


def test_examples_of_the_pdg():
    assert pdg_format(0.827, 0.119) == "0.83 ± 0.12"
    assert pdg_format(0.827, 0.367) == "0.8 ± 0.4"


@pytest.mark.parametrize(("args", "kwargs", "result"), TERM)
def test_term_format(args, kwargs, result):
    assert pdg_format(*args, format=term, **kwargs) == result


@pytest.mark.parametrize(("args", "kwargs", "result"), LATEX)
def test_latex_format(args, kwargs, result):
    assert pdg_format(*args, format=latex, **kwargs) == result


@pytest.mark.parametrize(
    ("args", "result"),
    [
        # 0.045 * 10 is 0.44999999999999996
        ((0, 0.0045), "0.000 ± 0.005"),
        ((0, 0.045), "0.00 ± 0.05"),
        ((0, 0.085), "0.00 ± 0.09"),
        ((0, 8.5), "0 ± 9"),
        ((1.2345, 0.0123), "1.235 ± 0.012"),
        ((12.345, 0.123), "12.35 ± 0.12"),
        ((1, 0.125), "1.00 ± 0.13"),
        # no digits from binary noise
        ((1.1e15, 1), "(1.100000000000000 ± 0.000000000000001)E+15"),
        ((281840000.0, 2.82e-07), "(281.84000000000000 ± 0.00000000000028)E+06"),
        ((np.float32(0.355), np.float32(0.355)), "0.4 ± 0.4"),
        # next to a power of ten
        ((999.9999999999999, 1), "1000 ± 1"),
        ((9.996, 0.01), "9.996 ± 0.010"),
        ((9.996, 0.1), "10.0 ± 0.1"),
        # limits of the floating point range
        ((1.7e308, 1.7e308), "(0.17 ± 0.17)E+309"),
        ((2e-310, 1e-310), "(0.2 ± 0.1)E-309"),
        ((1e-320, nan), "(1 ± nan)E-320"),
    ],
)
def test_rounding_is_decimal(args, result):
    assert pdg_format(*args) == result


def test_independent_of_decimal_context():
    with localcontext(Context(prec=1, rounding="ROUND_UP", Emax=5, Emin=-5)):
        assert pdg_format(1234.5678, 0.0123) == "(1.234568 ± 0.000012)E+03"
        assert pdg_format(1.2341e200, -1.1e198, 1.2e198) == "(123.4 -1.1 +1.2)E+198"


@pytest.mark.parametrize(
    ("args", "result"),
    [
        ((0.1,), "1.0 ± 0.1"),
        ((0.0,), "1 ± 0"),
        ((-0.0,), "1 ± 0"),
        ((nan,), "1 ± nan"),
        ((-nan,), "1 ± nan"),
        ((inf,), "1 ± inf"),
        # input errors, a lower error needs an upper error
        ((-0.1,), "1.0 -0.1"),
        ((-0.1, -0.2), "1.0 -0.1 -0.2"),
        ((-0.1, (0.2, 0.3)), "1.0 -0.1 -0.2 +0.3"),
        ((-inf,), "1 ± inf"),
        ((-0.0, -0.2, 0.3), "1.0 ± 0.0 -0.2 +0.3"),
        # the upper error is on the wrong side
        (((0.1, -0.2), 0.3), "1.0 -0.1 -0.2 ± 0.3"),
    ],
)
def test_kind_of_error(args, result):
    assert pdg_format(1, *args) == result


@pytest.mark.parametrize("lower", [0.3, 0.0, 0, nan, inf])
@pytest.mark.parametrize("upper", [0.8, 0.0, 0, -0.0, nan, inf])
def test_pairs(lower, upper):
    names = {0.3: "0.300", 0.8: "0.800", 0: "0.000"}
    a = names.get(lower, str(abs(lower)))
    b = names.get(upper, str(abs(upper)))
    want = f"2.346 -{a} +{b} (a) ± 0.012 (b)"
    kwargs = {"labels": "ab", "leader": 1}
    for pair in (tuple, list, np.array):
        assert pdg_format(2.3456, pair((lower, upper)), 0.0123, **kwargs) == want
    if not math.isnan(lower):  # the sign of NaN has no meaning
        args = (math.copysign(lower, -1), upper)
        assert pdg_format(2.3456, *args, 0.0123, **kwargs) == want


def test_infinite_and_nan_pairs_in_latex():
    assert pdg_format(1.2, (nan, 0.2), format=latex) == r"1.2 {}_{-\mathrm{NaN}}^{+0.2}"
    assert pdg_format(1.2, (inf, inf), format=latex) == r"1.2 {}_{-\infty}^{+\infty}"
    assert pdg_format(1.2, -inf, 0.2, format=latex) == r"1.2 {}_{-\infty}^{+0.2}"


@pytest.mark.parametrize("sign", [1, -1])
def test_nan_error_is_not_the_start_of_a_pair(sign):
    # 0 / 0 and sqrt(-1) give NaN with the sign bit set on x86
    x = math.copysign(nan, sign)
    assert pdg_format(2.3456, x, 0.0123, leader=1) == "2.346 ± nan ± 0.012"
    assert pdg_format(2.3456, x, 0.0123) == "2.346 ± nan ± 0.012"
    assert pdg_format(2.3456, x, 0.0123, leader=0) == "2.3456 ± nan ± 0.0123"


@pytest.mark.parametrize(
    ("leader", "result"),
    [
        (None, "2.346 ± 0.123 -1.200 +0.450 ± 0.012"),
        (0, "2.35 ± 0.12 -1.20 +0.45 ± 0.01"),
        (1, "2.3 ± 0.1 -1.2 +0.5 ± 0.0"),
        (2, "2.346 ± 0.123 -1.200 +0.450 ± 0.012"),
        (-2, "2.3 ± 0.1 -1.2 +0.5 ± 0.0"),
    ],
)
def test_leader(leader, result):
    assert pdg_format(2.3456, 0.123, (1.2, 0.45), 0.0123, leader=leader) == result
    assert pdg_format(2.3456, 0.123, -1.2, 0.45, 0.0123, leader=leader) == result


@pytest.mark.parametrize(
    ("args", "exp", "result"),
    [
        ((1234.5, 12), 0, "1235 ± 12"),
        ((1234.5, 123), 0, "1230 ± 120"),
        ((1234.5, 123), 1, "(123 ± 12)E+01"),
        ((1234.5, 123), np.int64(-1), "(12300 ± 1200)E-01"),
        # also if there is no error to round to
        ((1234.5, nan), None, "(1.2345 ± nan)E+03"),
        ((1234.5, nan), 0, "1234.5 ± nan"),
        ((0, 0), 3, "(0 ± 0)E+03"),
        ((nan, inf), 3, "(nan ± inf)E+03"),
    ],
)
def test_exp(args, exp, result):
    assert pdg_format(*args, exp=exp) == result


def test_exp_must_be_integer():
    with pytest.raises(TypeError, match="integer"):
        pdg_format(1, 0.1, exp=1.5)


@pytest.mark.parametrize(
    ("args", "result"),
    [
        ((0, 0, 1e-5), "0 ± 0 ± 0.00001"),
        ((nan, 0.0, 12.345), "nan ± 0.0 ± 12.345"),
        ((nan, nan, 1e20), "nan ± nan ± 100000000000000000000"),
    ],
)
def test_nothing_to_round_to(args, result):
    assert pdg_format(*args, leader=0) == result


@pytest.mark.parametrize(
    ("args", "result"),
    [
        ((-0.3, 40), "0 ± 40"),
        ((-0.03, 4), "0 ± 4"),
        ((-0.03, 1), "0 ± 1"),
        ((-0.0, 0.0), "0 ± 0"),
        # the sign is kept if digits are shown
        ((-0.001, 0.12), "-0.00 ± 0.12"),
    ],
)
def test_negative_zero(args, result):
    assert pdg_format(*args) == result


def test_labels():
    def ft(*labels):
        return pdg_format(1, 0.1, (0.2, 0.3), labels=labels)

    assert ft("a", "b") == "1.0 ± 0.1 (a) -0.2 +0.3 (b)"
    assert ft("_a", "^b", "ignored") == "1.0 ± 0.1_a -0.2 +0.3^b"
    assert ft("<a>", r"\b") == r"1.0 ± 0.1<a> -0.2 +0.3\b"
    assert ft("", "b") == "1.0 ± 0.1 () -0.2 +0.3 (b)"
    with pytest.raises(ValueError, match="2 uncertainties need as many labels, got 1"):
        ft("a")


def test_custom_format():
    fmt = ("[%s", ",%s]", "+/-%s", "{%s}", "%s*10^%i", False, ("?", "oo"))
    assert (
        pdg_format(1, (0.1, 0.2), 0.3, labels="ab", format=fmt)
        == "1.00[-0.10,0.20]{a}+/-0.30{b}"
    )
    assert pdg_format(-inf, 1000, nan, inf, format=fmt) == "-oo+/-1.0+/-?+/-oo*10^3"


@pytest.mark.parametrize(
    "number",
    [np.float64, np.float32, np.longdouble, np.array, Decimal, Fraction, lambda x: x],
)
def test_number_types(number):
    assert pdg_format(number(1.5), number(0.25)) == "1.50 ± 0.25"
    assert pdg_format(number(2), (number(1), number(3))) == "2 -1 +3"
    assert pdg_format(True, number(1)) == "1 ± 1"


def test_invalid_arguments():
    for value in ((1, 2), [1, 2], np.array([1, 2])):
        with pytest.raises(ValueError, match="value must be a number"):
            pdg_format(value, 0.1)
    for error in ((), (1,), [1, 2, 3], np.array([1])):
        with pytest.raises(ValueError, match="sequence must have two elements"):
            pdg_format(1, error)
    with pytest.raises(TypeError):
        pdg_format(None, 1)
    with pytest.raises(TypeError):
        pdg_format(1, None)
    with pytest.raises(IndexError):
        pdg_format(1, 0.1, 0.2, leader=2)


def test_strip():
    assert _strip(["123", "20"]) == ["123", "20"]
    assert _strip(["10", "20"]) == ["10", "20"]
    assert _strip(["0.10", "0.20", "0.30"]) == ["0.1", "0.2", "0.3"]
    assert _strip(["0.11", "0.20"]) == ["0.11", "0.20"]
    assert _strip(["10.0", "20.0"]) == ["10", "20"]
    assert _strip(["1.200", "3.40"]) == ["1.20", "3.4"]
    assert _strip(["0.000", "0.000"]) == ["0", "0"]
    assert _strip(["-0.00", "0.00"]) == ["0", "0"]
    assert _strip(["-0", "40"]) == ["0", "40"]
    assert _strip(["10.0", "nan", "inf"]) == ["10", "nan", "inf"]
