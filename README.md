# spacecore-optimize

Optimization built on [SpaceCore](https://github.com/Pavlo3P/SpaceCore). SpaceCore supplies
spaces, geometry, operators, functionals and proxes; this package supplies the procedures.

Currently: the ADR-018 external-optimizer adapters, moved out of `spacecore.optimize`
(removed from SpaceCore on branch `0.5.0a`).

- `minimize_scipy`, `line_search_scipy` — drive SciPy with the metric-aware gradient
  `X.riesz(F.grad(x))`.
- `minimize_optax`, `OptaxResult` — compiled optax loop on a JAX-backed domain
  (`pip install spacecore-optimize[optax]`).

```python
import spacecore_optimize as spo
result = spo.minimize_scipy(F, X.zeros())
```
