"""Shared marshalling helpers for the external-optimizer adapters.

The adapters in this subpackage drive a mature external optimizer (SciPy, optax)
from a SpaceCore :class:`~spacecore.Functional`. They share one central
responsibility, stated here: a SpaceCore gradient ``F.grad(x)`` is a
*metric* (Riesz) gradient, but external NumPy/JAX optimizers consume
a *coordinate* gradient. The correct, geometry-aware handoff is
``X.riesz(F.grad(x))`` -- the identity on a Euclidean space, and mandatory on a
weighted/non-Euclidean one. :func:`coordinate_gradient` performs this conversion
once, centrally. Beck, *First-Order Methods in Optimization*, Remark 3.32.
"""
from __future__ import annotations

from typing import Any

from spacecore import Element, Functional
from spacecore import InnerProductSpace


def element_in(X: Any, x: Any) -> Any:
    """Return the element ``x`` in the context of ``X``; anything else is left for ``X`` to refuse."""
    if not isinstance(x, Element) or x.space.ctx == X.ctx:
        return x
    return x.space.convert_element(x, X.ctx)


def require_functional(F: Any, fname: str) -> Functional:
    """Return ``F`` as a :class:`~spacecore.Functional` or raise a clear type error."""
    if not isinstance(F, Functional):
        raise TypeError(
            f"{fname} requires a spacecore Functional, got {type(F).__name__}."
        )
    return F


def domain_with_geometry(F: Functional, fname: str) -> InnerProductSpace:
    """Return ``F.domain`` after checking it carries an inner-product geometry.

    The metric-to-coordinate gradient handoff needs ``X.riesz``; a domain without
    inner-product geometry has no Riesz map and no well-defined metric gradient
    (the ``Functional`` contract), so the adapter refuses it rather than silently assuming Euclidean.
    """
    X = F.domain
    if not isinstance(X, InnerProductSpace):
        raise TypeError(
            f"{fname} requires F.domain to be an InnerProductSpace so the metric "
            f"gradient can be converted to a coordinate gradient with X.riesz; "
            f"got {type(X).__name__}."
        )
    return X


def coordinate_gradient(F: Functional, X: InnerProductSpace, x: Any) -> Any:
    """Return the coordinate gradient ``F.differential(x)`` at ``x``.

    This is the central conversion: an external coordinate-gradient consumer wants
    the differential covector, which equals ``X.riesz(F.grad(x))``. Coordinate
    functionals return it directly, without a Riesz-map round trip.
    """
    return F.differential(x)


def require_real_field(X: InnerProductSpace, fname: str) -> None:
    """Raise when ``X`` is over the complex field.

    The SciPy adapters drive real-valued optimizers (``scipy.optimize`` works on
    real coordinate vectors). A complex domain must be split into real and
    imaginary coordinates by the caller; refusing here is more honest than
    silently dropping the imaginary part during ``asarray``.
    """
    if X.field != "real":
        raise ValueError(
            f"{fname} drives a real-valued SciPy optimizer and cannot consume a "
            f"complex domain ({type(X).__name__}, field={X.field!r}); split the "
            f"problem into real and imaginary coordinates first."
        )
