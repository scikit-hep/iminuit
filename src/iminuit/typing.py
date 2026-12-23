"""
Types for iminuit.

These are used by mypy and similar tools.
"""

__lazy_modules__ = {"numpy", "numpy.typing"}

import dataclasses
from typing import (
    Annotated,
    Any,
    NamedTuple,
    Protocol,
    runtime_checkable,
)

import numpy as np
from numpy.typing import NDArray

# Key for ValueView, ErrorView, etc.
Key = int | str | slice | list[int] | list[str] | list[int | str]


# In the protocols below, *args: Any, **kwargs: Any accept any further parameters, so
# that functions like f(x, a, b) match. With *args: float, only f(x, *args) would.
@runtime_checkable
class Model(Protocol):
    """Type for user-defined model."""

    def __call__(self, x: np.ndarray, /, *args: Any, **kwargs: Any) -> np.ndarray:
        """Evaluate model at locations x and return results as an array."""
        ...  # pragma: no cover


@runtime_checkable
class ModelGradient(Protocol):
    """Type for user-defined model gradient."""

    def __call__(self, x: np.ndarray, /, *args: Any, **kwargs: Any) -> np.ndarray:
        """Evaluate model gradient at locations x and return results as an array."""
        ...  # pragma: no cover


class ExtendedModel(Protocol):
    """Type for user-defined model of an extended unbinned likelihood."""

    def __call__(
        self, x: np.ndarray, /, *args: Any, **kwargs: Any
    ) -> tuple[float, np.ndarray]:
        """Return the integral of the density and the density at locations x."""
        ...  # pragma: no cover


class ExtendedModelGradient(Protocol):
    """Type for user-defined model gradient of an extended unbinned likelihood."""

    def __call__(
        self, x: np.ndarray, /, *args: Any, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the gradient of the integral and of the density at locations x."""
        ...  # pragma: no cover


@runtime_checkable
class Cost(Protocol):
    """Type for user-defined cost function."""

    def __call__(self, *args: Any, **kwargs: Any) -> float:
        """Evaluate cost and return results as a float."""
        ...  # pragma: no cover


@runtime_checkable
class CostVector(Protocol):
    """Type for user-defined gradient, G2, Hessian of a cost function."""

    def __call__(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Evaluate gradient, G2, or Hessian and return results as an array."""
        ...  # pragma: no cover


# for backward compatibility
CostGradient = CostVector


@runtime_checkable
class LossFunction(Protocol):
    """Type for user-defined loss function for LeastSquares clas."""

    def __call__(self, z: NDArray, /) -> NDArray:
        """Evaluate loss function on values."""
        ...  # pragma: no cover


class UserBound(NamedTuple):
    """Type for user-defined limit."""

    min: float | None
    max: float | None


@dataclasses.dataclass
class Gt:
    """Annotation compatible with annotated-types."""

    gt: float


@dataclasses.dataclass
class Ge:
    """Annotation compatible with annotated-types."""

    ge: float


@dataclasses.dataclass
class Lt:
    """Annotation compatible with annotated-types."""

    lt: float


@dataclasses.dataclass
class Le:
    """Annotation compatible with annotated-types."""

    le: float


@dataclasses.dataclass
class Interval:
    """Annotation compatible with annotated-types."""

    gt: float | None = None
    ge: float | None = None
    lt: float | None = None
    le: float | None = None


# common convenience types
PositiveFloat = Annotated[float, Gt(0)]
Probability = Annotated[float, Interval(ge=0, le=1)]
