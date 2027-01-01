"""
PDG formatting of numbers with uncertainties.

The Particle Data Group rounds quantities with uncertainties in a special way. The rule
is described in the introduction of the Review of Particle Physics, section "Rounding"
(https://pdg.lbl.gov, unchanged from the 2018 to the 2026 edition):

"The basic rule states that if the three highest order digits of the error lie between
100 and 354, we round to two significant digits. If they lie between 355 and 949, we
round to one significant digit. Finally, if they lie between 950 and 999, we round up to
1000 and keep two significant digits. In all cases, the central value is given with a
precision that matches that of the error. So, for example, the result (coming from an
average) 0.827 +- 0.119 would appear as 0.83 +- 0.12, while 0.827 +- 0.367 would turn
into 0.8 +- 0.4."

For asymmetric errors, the narrower one determines the rounding of both. The PDG shows
the average as a symmetric error if the two differ by less than 10 %. This is not done
here, all errors are shown as they were passed.

In addition, the LHCb Editorial Board declared that in case of several errors, the most
precise one defines the number of digits shown.

The PDG does not say what to do in the following cases, these are our conventions:

- The digits are those of the shortest decimal number that represents the float, which
  is what Python prints. The float 0.355 has the digits 355, although it is slightly
  smaller than 355/1000 in binary. Ties are rounded away from zero.
- Errors which are zero, infinite, or NaN cannot determine the rounding. If there is no
  other error, numbers are shown with four digits after the leading digit of the value,
  and with the exponent of the value: 12345 with an error of zero is 1.2345E+04.
- Otherwise large and small numbers are shown in scientific notation, with an exponent
  that is a multiple of three.

This module offers functions that convert values and errors into a string
representation.

Documentation follows these guidelines:
https://numpydoc.readthedocs.io/en/latest/format.html#docstring-standard
"""

__lazy_modules__ = {"operator"}

import operator
from decimal import ROUND_HALF_UP, Context, Decimal, InvalidOperation

term = (" %s", " +%s", " ± %s", " (%s)", "(%s)E%+03i", True, None)
latex = (
    " {}_{%s}",
    "^{+%s}",
    r" \pm %s",
    r" (\mathrm{%s})",
    r"(%s) \times 10^{%i}",
    True,
    (r"\mathrm{NaN}", r"\infty"),
)


def pdg_format(
    value, error, *errors, labels=None, format=term, leader=None, exp=None
) -> str:
    r"""
    Return formatted value with uncertainties according to PDG rules.

    Examples
    --------
    >>> pdg_format(0.827, 0.119)
    '0.83 ± 0.12'
    >>> pdg_format(0.827, 0.354)
    '0.83 ± 0.35'
    >>> pdg_format(0.827, 0.355)
    '0.8 ± 0.4'
    >>> pdg_format(0.827, 0.949)
    '0.8 ± 0.9'
    >>> pdg_format(0.827, 0.950)
    '0.8 ± 1.0'
    >>> pdg_format(2.3456, 0.123, 0.0123)
    '2.346 ± 0.123 ± 0.012'
    >>> pdg_format(2.3456, 0.123, 0.0123, leader=0)
    '2.35 ± 0.12 ± 0.01'
    >>> pdg_format(1.2, (0.1, 0.2), 0.3, format=latex)
    '1.2 {}_{-0.1}^{+0.2} \\pm 0.3'
    >>> pdg_format(2.3e-09, 0.354e-09, format=latex)
    '(2.30 \\pm 0.35) \\times 10^{-9}'
    >>> pdg_format(2.3e3, 0.1e3, 0.2e3, format=latex, labels=('stat', 'sys'))
    '(2.3 \\pm 0.1 (\\mathrm{stat}) \\pm 0.2 (\\mathrm{sys})) \\times 10^{3}'
    >>> pdg_format(1.234, -0.11, 0.22, 0.3, format=latex)
    '1.23 {}_{-0.11}^{+0.22} \\pm 0.30'

    Parameters
    ----------
    value : float
        Estimated value.
    error : float or tuple of floats
        Uncertainty of value. A positive number is interpreted as a symmetric
        uncertainty (value +- error). Asymmetric uncertainties are passed as a tuple of
        positive numbers (x - xmin, xmax - x) OR as a negative number xmin - x
        immediately followed by a positive number xmax - x.
    *errors
        Optional further uncertainties.
    labels : sequence of str, optional
        Optional labels for the different uncertainties (e.g. 'sys', 'stat', 'lumi'). A
        label that starts with one of the characters '_\^<' is used verbatim, otherwise
        it is wrapped according to the format spec for labels. A pair of asymmetric
        errors has one label.
    format : tuple, optional
        Formatting specification. Structure: (
            <str: format spec for lower asymmetric error>,
            <str: format spec for upper asymmetric error>,
            <str: format spec for symmetric error>,
            <str: format spec for label>,
            <str: format spec for scientific notation>,
            <bool: whether to strip trailing zeros and dots>,
            <tuple of str OR None: replacement for 'nan' and 'inf'>
        )
    leader : int, optional
        Index of uncertainty that should be used to determine the number of digits
        shown, if there are several uncertainties. Default is to use the smallest
        uncertainty. If asymmetric uncertainties are passed as tuples or subsequent
        pairs of negative and positive numbers, the index is that of the pair.
    exp : int, optional
        Exponent to use for scientific notation. If omitted, a suitable multiple of
        three is selected, or the exponent of the value if no error is usable. Use 0
        to switch off scientific notation.

    Returns
    -------
    str
        Formatted string.
    """
    if _is_pair(value):
        raise ValueError("value must be a number, only uncertainties can be pairs")
    fmt_ne, fmt_pe, fmt_se, fmt_lab, fmt_sc, strip, trans = format
    fmt = {"-": fmt_ne, "+": fmt_pe, "±": fmt_se}

    uncertainties = _parse((error, *errors))
    if labels is not None:
        labels = list(labels)
        if len(labels) < len(uncertainties):
            raise ValueError(
                f"{len(uncertainties)} uncertainties need as many labels, "
                f"got {len(labels)}"
            )

    # From here on, errors are magnitudes and the kind says how to show them.
    magnitudes = [x for u in uncertainties for _, x in u]
    leading = None if leader is None else [x for _, x in uncertainties[leader]]
    strings, nexp = _round(value, magnitudes, leading, exp)
    if strip:
        strings = _strip(strings)
    if trans:
        nan, inf = trans
        replacement = {"nan": nan, "inf": inf, "-inf": "-" + inf}
        strings = [replacement.get(x, x) for x in strings]

    texts = iter(strings)
    s = next(texts)
    for i, uncertainty in enumerate(uncertainties):
        for kind, _ in uncertainty:
            x = next(texts)
            s += fmt[kind] % ("-" + x if kind == "-" else x)
        if labels is not None:
            y = labels[i]
            s += y if y.startswith(("_", "\\", "^", "<")) else fmt_lab % y

    return s if nexp == 0 else fmt_sc % (s, nexp)


# Wide enough to write any float with all digits, independent of the user's context.
_CONTEXT = Context(prec=10_000, rounding=ROUND_HALF_UP)


def _decimal(x) -> Decimal:
    try:
        return Decimal(str(x))
    except InvalidOperation:  # number with another notation, like bool or Fraction
        return Decimal(str(float(x)))


def _is_pair(x) -> bool:
    try:
        n = len(x)
    except TypeError:  # number, or NumPy array without dimensions
        return False
    if n != 2:
        raise ValueError("sequence must have two elements")
    return True


def _is_negative(x: Decimal) -> bool:
    return x.is_signed() and not x.is_zero()


def _parse(errors) -> list[list[tuple[str, Decimal]]]:
    """
    Convert errors into a list of uncertainties.

    An uncertainty is a list of (kind, magnitude), where kind is "±" for a symmetric
    error, and "-" or "+" for the lower or upper error of a pair.
    """
    items = [
        (_decimal(x[0]), _decimal(x[1])) if _is_pair(x) else _decimal(x) for x in errors
    ]
    result = []
    while items:
        x = items.pop(0)
        following = items[0] if items else None
        if isinstance(x, tuple):
            lower, upper = x
        elif (
            x.is_signed()
            and isinstance(following, Decimal)
            and not _is_negative(following)
        ):
            lower, upper = x, following
            del items[0]
        else:
            # A negative number that is not followed by a positive one is an input
            # error, show it as it is.
            kind = "-" if _is_negative(x) and x.is_finite() else "±"
            result.append([(kind, x.copy_abs())])
            continue
        kind = "-" if _is_negative(upper) else "+"
        result.append([("-", lower.copy_abs()), (kind, upper.copy_abs())])
    return result


def _last_digit(error: Decimal) -> int:
    """Return the power of ten of the last digit that is shown by the PDG rule."""
    first = error.adjusted()  # power of ten of the first digit
    three_highest_digits = int(error.scaleb(2 - first, _CONTEXT))
    if three_highest_digits <= 354:
        return first - 1  # two significant digits
    # One significant digit. This includes 950 to 999, which round up to 10.
    return first


def _exponent(value: Decimal, error: Decimal) -> int:
    """Return a multiple of three that suits the larger one of value and error."""
    n = error.adjusted() + 1
    exp = round(n / 3) * 3 if abs(n) > 2 else 0
    if value.is_finite() and value:
        exp = max(exp, value.adjusted() // 3 * 3)
    return exp


def _round(value, errors, leading=None, exp=None) -> tuple[list[str], int]:
    """
    Round value and errors, and divide them by a common power of ten.

    The smallest of the leading errors determines the rounding, by default the smallest
    of all errors. Numbers keep their sign. Return strings and the power of ten.
    """
    value = _decimal(value)
    errors = [_decimal(x) for x in errors]
    if leading is None:
        leading = errors
    usable = [x.copy_abs() for x in leading if x.is_finite() and x]
    if exp is not None:
        exp = operator.index(exp)

    if usable:
        error = min(usable)
        last = _last_digit(error)
        if exp is None:
            exp = _exponent(value, error)
    elif value.is_finite() and value:
        last = value.adjusted() - 4
        if exp is None:
            exp = value.adjusted()
    else:
        last = None  # nothing to go by, do not round
        if exp is None:
            exp = 0

    def fmt(x: Decimal) -> str:
        if not x.is_finite():
            return str(float(x))
        if last is not None:
            x = x.quantize(Decimal((0, (1,), last)), context=_CONTEXT)
        return f"{x.scaleb(-exp, _CONTEXT):f}"

    return [fmt(x) for x in (value, *errors)], exp


def _strip(items: list[str]) -> list[str]:
    """Strip trailing zeros which all numbers have in common."""
    # Integers, inf, and nan have no digits to strip.
    decimals = [x for x in items if "." in x]
    n = min((len(x) - len(x.rstrip("0")) for x in decimals), default=0)
    if n > 0:
        items = [x[:-n].removesuffix(".") if "." in x else x for x in items]
    # turn negative zero into positive zero
    if items[0] == "-0":
        items[0] = "0"
    return items
