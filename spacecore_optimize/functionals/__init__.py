"""Named functionals and closed-form proximal steps built on SpaceCore.

Least squares, entropy objectives, the Huber loss, spectral lifts, the
realified (stacked real) view and the metric-aware shrinkage primitive. The
norms the SpaceCore prox rules use (``LpNormFunctional``,
``SquaredL2NormFunctional``, ``L1NormFunctional``) stay in SpaceCore.
"""

from ._entropy import KLDivergenceFunctional, NegativeEntropyFunctional
from ._huber import HuberFunctional
from ._least_squares import least_squares
from ._proximal import generalized_shrinkage, project_nonneg, prox_l1, prox_l2sq
from ._realified import RealifiedFunctional, realify
from ._spectral import (
    NuclearNormFunctional,
    SpectralFunctional,
    eigenvalue_space,
    spectralize,
)

__all__ = [
    "HuberFunctional",
    "KLDivergenceFunctional",
    "NegativeEntropyFunctional",
    "NuclearNormFunctional",
    "RealifiedFunctional",
    "SpectralFunctional",
    "eigenvalue_space",
    "generalized_shrinkage",
    "least_squares",
    "project_nonneg",
    "prox_l1",
    "prox_l2sq",
    "realify",
    "spectralize",
]
