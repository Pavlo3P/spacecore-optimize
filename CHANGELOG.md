# Changelog

## [0.0.3] — 2026-12-28

Requires SpaceCore 0.6.1.

### Migration

- Every input point is an `Element` and every returned point is an `Element`. Build one
  with `X.element(data)` and read it with `x.value`. This holds for `x0` of
  `minimize_scipy` and `minimize_optax`, for `x` and `d` of `line_search_scipy`, for `b`
  of `least_squares`, for the target of `KLDivergenceFunctional`, and for the arguments of
  `generalized_shrinkage`, `prox_l1`, `prox_l2sq` and `project_nonneg`.
- `result.x_element` is an element of `F.domain` from both adapters and on every domain.
  In 0.0.2 `minimize_optax` returned a bound tree element on a `TreeSpace` and
  `minimize_scipy` returned the plain tree.
- The `project` callable of `minimize_optax` maps an element to an element.
- `RealifiedFunctional.to_real` and `from_real` take and return elements.
- The proximal helpers no longer check shapes themselves. A point of the wrong shape is
  refused when its element is built.

### Fixed

- `minimize_optax` refuses a factored starting point with `CapabilityError`, alone or as a
  leaf of a tree. An update of the two factors is not an update of the point, so it used to
  return a different matrix than the dense start. Call `H.densify(x0)` first.
- `minimize_optax` checks a finite result as a member of the domain. An optimizer that
  leaves the space, such as entrywise noise on a Hermitian domain, now raises instead of
  returning a non-member as an element.
- Negative entropy and KL divergence are `+inf` off their domain `x >= 0`.
- `least_squares` validates its weights on the backend, accepts real weights on a complex
  operator, and compiles under `torch.compile`.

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
