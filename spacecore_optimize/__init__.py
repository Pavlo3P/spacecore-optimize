"""Optimization on top of SpaceCore.

External optimizer adapters, plus the functional catalogue in
:mod:`spacecore_optimize.functionals` (re-exported here). The adapters are thin
functions that drive a mature external optimizer from a SpaceCore
:class:`~spacecore.Functional`. Each adapter evaluates the objective through
``F.value``, converts the metric (Riesz) gradient ``F.grad`` to a coordinate
gradient with ``X.riesz`` -- the central, geometry-aware handoff --
and marshals between SpaceCore elements and the optimizer's representation. The
external optimizer owns the loop, line search, and convergence.
"""

from __future__ import annotations

from ._optax import OptaxResult, minimize_optax
from ._scipy import line_search_scipy, minimize_scipy
from .functionals import (
    HuberFunctional,
    KLDivergenceFunctional,
    NegativeEntropyFunctional,
    NuclearNormFunctional,
    RealifiedFunctional,
    SpectralFunctional,
    eigenvalue_space,
    generalized_shrinkage,
    least_squares,
    project_nonneg,
    prox_l1,
    prox_l2sq,
    realify,
    spectralize,
)

__all__ = [
    "HuberFunctional",
    "KLDivergenceFunctional",
    "NegativeEntropyFunctional",
    "NuclearNormFunctional",
    "OptaxResult",
    "RealifiedFunctional",
    "SpectralFunctional",
    "eigenvalue_space",
    "generalized_shrinkage",
    "least_squares",
    "line_search_scipy",
    "minimize_optax",
    "minimize_scipy",
    "project_nonneg",
    "prox_l1",
    "prox_l2sq",
    "realify",
    "spectralize",
]
