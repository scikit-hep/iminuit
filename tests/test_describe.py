import functools
import sys
from argparse import Namespace
from functools import partial, wraps
from math import ldexp

import numpy as np
import pytest
from numpy.typing import NDArray

from iminuit.typing import Annotated, Ge, Gt, Interval, Le, Lt
from iminuit.util import describe


def test_function():
    def f(x, y):
        pass

    assert describe(f) == ["x", "y"]


def test_class_method():
    class A:
        def f(self, x, y):
            pass

    assert describe(A().f) == ["x", "y"]


def test_class_unbound_method():
    class A:
        def f(self, x, y):
            pass

    assert describe(A.f) == ["self", "x", "y"]


def test_functor():
    class A:
        def __call__(self, x, y):
            pass

    assert describe(A()) == ["x", "y"]


def test_builtin_by_parsing_doc():
    assert describe(ldexp) == ["x", "i"]


def test_lambda():
    assert describe(lambda a, b: 0) == ["a", "b"]


def test_generic_function():
    def f(*args):
        pass

    assert describe(f) == []


def test_generic_partial():
    from functools import partial

    def f(*args):
        pass

    partial_f = partial(f, 42, 12, 4)
    assert describe(partial_f) == []


def test_generic_lambda():
    assert describe(lambda *args: 0) == []


def test_generic_class_method():
    class A:
        def f(self, *args):
            pass

    assert describe(A().f) == []


def test_generic_functor():
    class A:
        def __call__(self, *args):
            pass

    assert describe(A()) == []


def test_generic_functor_with_fake_func():
    class A:
        def __init__(self):
            self.func_code = Namespace(co_varnames=("x", "y"), co_argcount=2)

        def __call__(self, *args):
            pass

    assert describe(A()) == ["x", "y"]


def test_decorated_function():
    def dummy_decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            return f(*args, **kwargs)

        return decorated

    @dummy_decorator
    def one_arg(x):
        pass

    @dummy_decorator
    def many_arg(x, y, z, t):
        pass

    @dummy_decorator
    def kw_only(x, *, y, z):
        pass

    assert describe(one_arg) == list("x")
    assert describe(many_arg) == list("xyzt")
    assert describe(kw_only) == list("x")


def test_ambiguous_1():
    def f(x, *args):
        pass

    assert describe(f) == ["x"]


def test_ambiguous_2():
    def f(x, kw=None):
        pass

    assert describe(f) == ["x", "kw"]


def test_ambiguous_3():
    def f(x, **kw):
        pass

    assert describe(f) == ["x"]


def test_ambiguous_4():
    class A:
        def __call__(self, x, **kw):
            pass

    assert describe(A()) == ["x"]


def test_from_docstring_1():
    def f(*args):
        """f(x, y, z)"""

    assert describe(f) == ["x", "y", "z"]


def test_from_docstring_2():
    class Foo:
        def bar(self, *args):
            """Foo.bar(self, int ncall_me =10000, [resume=True, int nsplit=1])"""

        def baz(self, *args):
            """Foo.baz(self: Foo, ncall_me: int =10000, arg: np.ndarray = [])"""

    assert describe(Foo().bar) == ["ncall_me", "resume", "nsplit"]
    assert describe(Foo().baz) == ["ncall_me", "arg"]


def test_from_docstring_3():
    assert describe(min) == ["iterable", "default", "key"]


def test_from_docstring_4():
    def f(*args):
        """f(a=(), b=[], *args, *[, foo=1])"""

    assert describe(f) == ["a", "b"]


def test_from_docstring_5():
    # see item 27 in #1192
    def f(*args, **kwargs):
        """f(x, y, **kwargs) -> value"""

    def g(*args, **kwargs):
        """g(**kwargs)"""

    assert describe(f) == ["x", "y"]
    assert describe(g) == []


def test_from_docstring_6():
    # a starred name ends the positional parameters, whatever it is called
    def f(*args, **kwargs):
        """f(x, *vals, **kw) -> value"""

    def g(*args):
        """g(x, y, * rest)"""

    def h(*args):
        """h(x, *args: float)"""

    assert describe(f) == ["x"]
    assert describe(g) == ["x", "y"]
    assert describe(h) == ["x"]


def test_from_bad_docstring_2():
    def foo(*args):
        """foo is some function"""

    assert describe(foo) == []


def test_with_type_hints():
    def foo(
        x: NDArray,
        a: Annotated[float, Gt(0), Lt(1)],
        b: float,
        c: Annotated[float, 0:],
        d: Annotated[float, Ge(1)],
        e: Annotated[float, Le(2)],
        f: Annotated[float, Interval(gt=2, lt=3)],
        g: Annotated[float, (4, 5)],
    ): ...

    r = describe(foo, annotations=True)
    assert r == {
        "x": None,
        "a": (0, 1),
        "b": None,
        "c": (0, np.inf),
        "d": (1, np.inf),
        "e": (-np.inf, 2),
        "f": (2, 3),
        "g": (4, 5),
    }

    class Foo:
        def __call__(self, x: NDArray, a: Annotated[float, Gt(0), Lt(1)], b: float): ...

    r = describe(Foo.__call__, annotations=True)
    assert r == {"self": None, "x": None, "a": (0, 1), "b": None}

    r = describe(Foo(), annotations=True)
    assert r == {"x": None, "a": (0, 1), "b": None}


def test_with_type_hints_non_float_base():
    # The base type of an Annotated hint is irrelevant for limit extraction.
    # Bases other than float (e.g. int or np.float64) must not crash describe()
    # (regression test for an AssertionError that broke Minuit construction).
    def foo(
        x: NDArray,
        a: Annotated[int, Gt(0), Lt(1)],
        b: Annotated[np.float64, Ge(1)],
    ): ...

    r = describe(foo, annotations=True)
    assert r == {
        "x": None,
        "a": (0, 1),
        "b": (1, np.inf),
    }


@pytest.mark.skipif(sys.version_info < (3, 14), reason="annotations are not deferred")
def test_deferred_annotation_with_undefined_name():
    def f(x: Unknown, a: Annotated[float, Gt(0)], b):  # noqa: F821
        pass

    assert describe(f) == ["x", "a", "b"]
    assert describe(f, annotations=True) == {"x": None, "a": (0, np.inf), "b": None}
    assert describe(partial(f, b=1)) == ["x", "a"]


def test_with_pydantic_types():
    tp = pytest.importorskip("pydantic.types")

    def foo(
        x: NDArray,
        a: tp.PositiveFloat,
        b: tp.NonNegativeFloat,
        c: float,
        d: Annotated[float, tp.annotated_types.Gt(1)],
        e: Annotated[float, tp.annotated_types.Interval(gt=0, lt=1)],
    ): ...

    r = describe(foo, annotations=True)
    assert r == {
        "x": None,
        "a": (0, np.inf),
        "b": (0, np.inf),
        "c": None,
        "d": (1, np.inf),
        "e": (0, 1),
    }


def test_with_annotated_types():
    tp = pytest.importorskip("annotated_types")

    def foo(
        x: NDArray,
        a: float,
        b: Annotated[float, tp.Gt(1)],
        c: Annotated[float, tp.Interval(gt=0, lt=1)],
    ): ...

    r = describe(foo, annotations=True)
    assert r == {
        "x": None,
        "a": None,
        "b": (1, np.inf),
        "c": (0, 1),
    }


class Foo(float):
    pass


def test_string_annotation_1():
    def f(x, mu: "Foo"):
        pass

    assert describe(f, annotations=True) == {"x": None, "mu": None}


def test_string_annotation_2():
    def f(x, mu: "Annotated[float, Gt(1)]"):
        pass

    assert describe(f, annotations=True) == {"x": None, "mu": (1, np.inf)}


def test_string_annotation_3():
    def f(x, mu: "Bar"):  # noqa
        pass

    assert describe(f, annotations=True) == {"x": None, "mu": None}


def test_string_annotation_4():
    # annotation that raises something other than NameError when evaluated;
    # np.float_ was removed in numpy-2
    def f(x, mu: "np.float_"):
        pass

    assert describe(f, annotations=True) == {"x": None, "mu": None}


def test_annotation_with_string_metadata():
    # a str is a Sequence, but it is not a limit
    def f(x: Annotated[float, "units: meters"], y: Annotated[float, "ab"]):  # noqa: F821
        pass

    # no constraint found, limits are infinite
    assert describe(f, annotations=True) == {
        "x": (-np.inf, np.inf),
        "y": (-np.inf, np.inf),
    }


def test_keyword_only():
    def f(x, *, y=1):
        pass

    assert describe(f) == ["x"]
    assert describe(f, annotations=True) == {"x": None}


def _logpdf(x, mu, offset, sigma=1.0):
    return x


def _f4(x, a, b, c):
    return x


def _kwonly(x, a, b, *, k=2):
    return x


@pytest.mark.parametrize(
    "fn, hidden",
    [
        (lambda: partial(_f4, b=1), "'c'"),
        (lambda: partial(_logpdf, offset=0.0), "'sigma'"),
        (lambda: partial(partial(_logpdf, offset=0.0)), "'sigma'"),
    ],
    ids=["kw", "kw-sigma", "nested"],
)
def test_partial_keyword_hides_parameters(fn, hidden):
    with pytest.raises(ValueError, match=hidden):
        describe(fn())


def test_partial_keyword_hides_parameters_nested_with_attribute():
    # an attribute on the inner partial prevents CPython from flattening the layers
    inner = partial(_logpdf, offset=0.0)
    inner.label = "Gaussian"
    with pytest.raises(ValueError, match="'sigma'"):
        describe(partial(inner))


def test_partial_keyword_ok():
    inner = partial(_logpdf, offset=0.0)
    inner.label = "Gaussian"
    assert describe(partial(inner, sigma=1.0)) == ["x", "mu"]
    assert describe(partial(_f4, c=1)) == ["x", "a", "b"]
    assert describe(partial(_kwonly, b=1)) == ["x", "a"]
    assert describe(partial(_f4, 0)) == ["a", "b", "c"]


@pytest.mark.skipif(
    not hasattr(functools, "Placeholder"), reason="requires Python 3.14+"
)
def test_partial_placeholder_ok():
    # binding offset positionally with Placeholder keeps sigma as a fit parameter
    p = partial(_logpdf, functools.Placeholder, functools.Placeholder, 0.0)
    assert describe(p) == ["x", "mu", "sigma"]


def test_partial_keyword_with_explicit_signature():
    # the partial provides __signature__, while the wrapped builtin has none
    from inspect import Parameter, Signature

    f = partial(max, 0.0, key=abs)
    f.__signature__ = Signature([Parameter("x", Parameter.POSITIONAL_OR_KEYWORD)])
    assert describe(f) == ["x"]
