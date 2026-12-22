__lazy_modules__ = {"html", f"{__spec__.parent}._repr_text"}

from html import escape
from ._repr_text import pdg_format, matrix_format, fmin_fields, _parse_latex

good_style = "background-color:#92CCA6;color:black"
bad_style = "background-color:#c15ef7;color:black"
warn_style = "background-color:#FFF79A;color:black"


class ColorGradient:
    """Color gradient."""

    def __init__(self, *steps):
        self._steps = steps

    def __call__(self, v):
        st = self._steps
        z = 0.0
        if v < st[0][0]:
            z = 0.0
            i = 0
        elif v >= st[-1][0]:
            z = 1.0
            i = -2
        else:
            i = 0
            for i in range(len(st) - 1):
                if st[i][0] <= v < st[i + 1][0]:
                    break
            z = (v - st[i][0]) / (st[i + 1][0] - st[i][0])
        az = 1.0 - z
        a = st[i]
        b = st[i + 1]
        return (az * a[1] + z * b[1], az * a[2] + z * b[2], az * a[3] + z * b[3])

    def rgb(self, v):
        return "rgb({:.0f},{:.0f},{:.0f})".format(*self(v))


def to_str(tag):
    lines = []

    def visit(x, level):
        indent = "    " * level
        if len(x) == 1:
            lines.append(indent + x[0])
        else:
            b, *ch, e = x
            lines.append(indent + b)
            for child in ch:
                visit(child, level + 1)
            lines.append(indent + e)

    visit(tag, 0)

    return "\n".join(lines)


def tag(name, *args, **kwargs):
    # sort keys so that order is same on all platforms
    head = "<" + name
    for k in sorted(kwargs):
        v = kwargs[k]
        if v is not None:
            head += f' {k}="{v}"'
    head += ">"
    tail = f"</{name}>"
    if len(args) == 0:
        return [head + tail]
    if len(args) == 1 and isinstance(args[0], str):
        return [f"{head} {args[0]} {tail}"]
    return [head, *args, tail]


def _name(name):
    # parameter names are text chosen by the user, not markup
    return escape(_parse_latex(name), quote=False)


def table(*args, **kwargs):
    return tag("table", *args, **kwargs)


def tr(*args, **kwargs):
    return tag("tr", *args, **kwargs)


def th(*args, **kwargs):
    return tag("th", *args, **kwargs)


def td(*args, **kwargs):
    return tag("td", *args, **kwargs)


def good(x, should_be, alt_style=bad_style):
    return good_style if x == should_be else alt_style


def fmin(fm):
    ff = fmin_fields(fm)
    if fm.hesse_failed:
        cov_style = bad_style
    elif fm.has_accurate_covar:
        cov_style = good_style
    else:
        cov_style = warn_style
    return to_str(
        table(
            tr(
                th(
                    ff[0],
                    colspan=2,
                    style="text-align:center",
                    title="Minimizer",
                ),
            ),
            tr(
                td(
                    ff[1],
                    style="text-align:left",
                    title="Minimum value of function",
                ),
                td(
                    ff[2],
                    style="text-align:center",
                    title=(
                        "Total number of function and (optional) gradient evaluations"
                    ),
                ),
            ),
            tr(
                td(
                    ff[3],
                    style="text-align:left",
                    title="Estimated distance to minimum and goal",
                ),
                td(
                    ff[4],
                    style="text-align:center",
                    title="Total run time of algorithms",
                ),
            ),
            tr(
                td(
                    ff[5],
                    style="text-align:center;" + good(fm.is_valid, True),
                ),
                td(
                    ff[6],
                    style="text-align:center;" + good(fm.is_above_max_edm, False),
                ),
            ),
            tr(
                td(
                    ff[7],
                    style="text-align:center;"
                    + good(fm.has_parameters_at_limit, False, warn_style),
                ),
                td(
                    ff[8],
                    style="text-align:center;" + good(fm.has_reached_call_limit, False),
                ),
            ),
            tr(
                td(ff[9], style="text-align:center;" + cov_style),
                td(ff[10], style="text-align:center;" + cov_style),
            ),
        )
    )


def params(mps):
    # body
    rows = []
    for i, mp in enumerate(mps):
        me = mp.merror
        if me:
            v, e, mem, mep = pdg_format(mp.value, mp.error, *me)
        else:
            v, e = pdg_format(mp.value, mp.error)
            mem = ""
            mep = ""

        name_style = None
        limit_lower_style = None
        limit_upper_style = None

        # Check Hesse error against limits
        if mp.error is not None:
            if mp.lower_limit is not None and (mp.value - mp.error) < mp.lower_limit:
                name_style = warn_style
                limit_lower_style = warn_style
            if mp.upper_limit is not None and (mp.value + mp.error) > mp.upper_limit:
                name_style = warn_style
                limit_upper_style = warn_style

        if me:  # me is a tuple
            me_lower, me_upper = me
            # Check if Minos lower error goes below the parameter's lower limit
            if mp.lower_limit is not None and (mp.value + me_lower) < mp.lower_limit:
                name_style = warn_style
                limit_lower_style = warn_style

            # Check if Minos upper error goes above the parameter's upper limit
            if mp.upper_limit is not None and (mp.value + me_upper) > mp.upper_limit:
                name_style = warn_style
                limit_upper_style = warn_style

        rows.append(
            tr(
                th(str(i)),
                td(_name(mp.name), style=name_style),
                td(v),
                td(e),  # Hesse error - no style from limits
                td(mem),  # Minos Error- - no style from limits
                td(mep),  # Minos Error+ - no style from limits
                td(
                    f"{mp.lower_limit:.3G}" if mp.lower_limit is not None else "",
                    style=limit_lower_style,
                ),
                td(
                    f"{mp.upper_limit:.3G}" if mp.upper_limit is not None else "",
                    style=limit_upper_style,
                ),
                td("yes" if mp.is_fixed else ("CONST" if mp.is_const else "")),
            )
        )

    return to_str(
        table(
            # header
            tr(
                td(),
                th("Name", title="Variable name"),
                th("Value", title="Value of parameter"),
                th("Hesse Error", title="Hesse error"),
                th("Minos Error-", title="Minos lower error"),
                th("Minos Error+", title="Minos upper error"),
                th("Limit-", title="Lower limit of the parameter"),
                th("Limit+", title="Upper limit of the parameter"),
                th("Fixed", title="Is the parameter fixed in the fit"),
            ),
            # body
            *rows,
        )
    )


def merrors(mes):
    mes = mes.values()
    header = [td()]
    error = [th("Error", title="Lower and upper minos error of the parameter")]
    valid = [th("Valid", title="Validity of lower/upper minos error")]
    limit = [th("At Limit", title="Did scan hit limit of any parameter?")]
    maxfcn = [th("Max FCN", title="Did scan hit function call limit?")]
    newmin = [th("New Min", title="New minimum found when doing scan?")]
    for me in mes:
        header.append(
            th(
                _name(me.name),
                colspan=2,
                title="Parameter name",
                style="text-align:center",
            )
        )
        error += [td(x) for x in pdg_format(None, me.lower, me.upper)]
        valid += [
            td(str(x), style=good(x, True)) for x in (me.lower_valid, me.upper_valid)
        ]
        limit += [
            td(str(x), style=good(x, False))
            for x in (me.at_lower_limit, me.at_upper_limit)
        ]
        maxfcn += [
            td(str(x), style=good(x, False))
            for x in (me.at_lower_max_fcn, me.at_upper_max_fcn)
        ]
        newmin += [
            td(str(x), style=good(x, False))
            for x in (me.lower_new_min, me.upper_new_min)
        ]

    return to_str(
        table(
            tr(*header),
            tr(*error),
            tr(*valid),
            tr(*limit),
            tr(*maxfcn),
            tr(*newmin),
        )
    )


def matrix(arr):
    names = [_name(x) for x in arr._names()]

    n = len(names)

    nums = matrix_format(arr)

    grad = ColorGradient(
        (-1.0, 120.0, 120.0, 250.0),
        (0.0, 250.0, 250.0, 250.0),
        (1.0, 250.0, 100.0, 100.0),
    )

    rows = []
    for i, v in enumerate(names):
        cols = [th(v)]
        di = arr[i, i] ** 0.5
        for j in range(len(names)):
            val = arr[i, j]
            dj = arr[j, j] ** 0.5
            if i == j:
                t = td(nums[n * i + j])
            else:
                corr = val / (di * dj + 1e-100)
                color = grad.rgb(corr)
                t = td(
                    nums[n * i + j]
                    + (
                        f" <strong>({corr:.3f})</strong>"
                        if abs(corr - val) > 1e-3
                        else ""
                    ),
                    style="background-color:" + color + ";color:black",
                )
            cols.append(t)
        rows.append(tr(*cols))

    return to_str(table(tr(td(), *[th(v) for v in names]), *rows))
