spacecore-optimize
==================

Optimization on top of `SpaceCore <https://github.com/Pavlo3P/SpaceCore>`_: adapters that
hand a SpaceCore :class:`~spacecore.Functional` to SciPy or optax, and a catalogue of
objectives and closed-form proximal steps.

An optimizer that updates flat coordinates receives the covector ``X.riesz(F.grad(x))``;
on a non-Euclidean geometry the Riesz gradient ``F.grad(x)`` is not the coordinate
derivative.

Install with ``pip install spacecore-optimize`` (add ``[optax]`` for
:func:`~spacecore_optimize.minimize_optax`). Requires SpaceCore 0.6.1 or later.

.. code-block:: python

   import numpy as np
   import spacecore as sc
   import spacecore_optimize as spo

   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   X = sc.DenseCoordinateSpace((3,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([1.0, 4.0, 9.0])))
   Y = sc.DenseCoordinateSpace((5,), ctx)
   rng = np.random.default_rng(0)
   A = sc.DenseLinOp(ctx.asarray(rng.standard_normal((5, 3))), X, Y, ctx)
   b = Y.element(ctx.asarray(rng.standard_normal(5)))

   F = spo.least_squares(A, b)
   x = spo.minimize_scipy(F, X.zeros()).x_element

.. toctree::
   :maxdepth: 2

   api
   changelog
