# spacecore-optimize

Optimization built on [SpaceCore](https://github.com/Pavlo3P/SpaceCore). SpaceCore supplies
spaces, geometry, operators, functionals and proxes; this package supplies the procedures.

Currently: the external-optimizer adapters and the functional catalogue, both moved
out of SpaceCore on branch `0.5.0a`.

- `minimize_scipy`, `line_search_scipy` — drive SciPy with the metric-aware gradient
  `X.riesz(F.grad(x))`.
- `minimize_optax`, `OptaxResult` — compiled optax loop on a JAX-backed domain
  (`pip install spacecore-optimize[optax]`).
- `spacecore_optimize.functionals` — `least_squares`, `NegativeEntropyFunctional`,
  `KLDivergenceFunctional`, `HuberFunctional`, `SpectralFunctional`, `spectralize`,
  `eigenvalue_space`, `NuclearNormFunctional`, and the metric-aware shrinkage
  helpers `generalized_shrinkage`, `prox_l1`, `prox_l2sq`, `project_nonneg`. The
  norms SpaceCore's prox rules cover (`LpNormFunctional`, `SquaredL2NormFunctional`,
  `L1NormFunctional`) stay in SpaceCore.

```python
import spacecore_optimize as spo
result = spo.minimize_scipy(F, X.zeros())
```
