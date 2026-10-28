# Changelog

## [0.0.2] — 2026-10-27

### Fixed

- `minimize_optax` returns `x_element` on the domain's JAX backend. It was a host NumPy
  copy, which a JAX-backed space rejects as a member from check level `"standard"` up.

## [0.0.1] — 2026-10-18

First release, carved out of SpaceCore 0.5.0, which keeps no optimization loops.

- `minimize_scipy`, `line_search_scipy`: SciPy adapters handing over the covector
  `X.riesz(F.grad(x))`.
- `minimize_optax`, `OptaxResult`: a compiled optax loop on a JAX-backed domain, stopping
  on the dual gradient norm.
- Functionals: `least_squares`, `NegativeEntropyFunctional`, `KLDivergenceFunctional`,
  `HuberFunctional`, `SpectralFunctional`, `spectralize`, `eigenvalue_space`,
  `NuclearNormFunctional`, `RealifiedFunctional`, `realify`.
- Proximal steps: `generalized_shrinkage`, `prox_l1`, `prox_l2sq`, `project_nonneg`.
