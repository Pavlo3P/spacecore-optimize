API
===

Optimizer adapters
------------------

.. autofunction:: spacecore_optimize.minimize_scipy
.. autofunction:: spacecore_optimize.line_search_scipy
.. autofunction:: spacecore_optimize.minimize_optax
.. autoclass:: spacecore_optimize.OptaxResult

Functionals
-----------

.. autofunction:: spacecore_optimize.least_squares
.. autoclass:: spacecore_optimize.NegativeEntropyFunctional
.. autoclass:: spacecore_optimize.KLDivergenceFunctional
.. autoclass:: spacecore_optimize.HuberFunctional
.. autoclass:: spacecore_optimize.SpectralFunctional
.. autofunction:: spacecore_optimize.spectralize
.. autofunction:: spacecore_optimize.eigenvalue_space
.. autoclass:: spacecore_optimize.NuclearNormFunctional
.. autoclass:: spacecore_optimize.RealifiedFunctional
.. autofunction:: spacecore_optimize.realify

Proximal steps
--------------

.. autofunction:: spacecore_optimize.generalized_shrinkage
.. autofunction:: spacecore_optimize.prox_l1
.. autofunction:: spacecore_optimize.prox_l2sq
.. autofunction:: spacecore_optimize.project_nonneg
