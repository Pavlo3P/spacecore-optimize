"""Tests for the realified (stacked real coordinates) view of a complex functional."""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc
import spacecore_optimize as spo

from tests._helpers import to_numpy

V = np.array([3.0 + 4.0j, 1.0 - 2.0j])
W = np.concatenate([V.real, V.imag])


def _realified(numpy_complex_ctx, geometry=None):
    X = sc.DenseCoordinateSpace((2,), numpy_complex_ctx, geometry=geometry)
    return spo.RealifiedFunctional(sc.SquaredL2NormFunctional(X))


def test_value_and_gradient_are_stacked_identity(numpy_complex_ctx):
    # F(v) = 1/2 ||v||^2 has metric gradient v, so the stacked real gradient is w itself.
    R = _realified(numpy_complex_ctx)
    w = R.domain.element(R.domain.ctx.asarray(W))
    assert R.domain.shape == (4,) and R.domain.field == "real"
    np.testing.assert_allclose(float(R.value(w)), 0.5 * np.sum(np.abs(V) ** 2))
    np.testing.assert_allclose(to_numpy(R.grad(w)), W)
    value, grad = R.value_and_grad(w)
    np.testing.assert_allclose(float(value), 0.5 * np.sum(np.abs(V) ** 2))
    np.testing.assert_allclose(to_numpy(grad), W)


def test_weighted_metric_gradient_goes_through_riesz(numpy_complex_ctx):
    # Metric gradient v under diag(w) is riesz-mapped to w * v before the split.
    weights = np.array([2.0, 5.0])
    R = _realified(numpy_complex_ctx, sc.WeightedInnerProduct(numpy_complex_ctx.asarray(weights)))
    gv = weights * V
    np.testing.assert_allclose(to_numpy(R.grad(R.domain.element(R.domain.ctx.asarray(W)))), np.concatenate([gv.real, gv.imag]))


def test_to_real_and_from_real_round_trip(numpy_complex_ctx):
    R = _realified(numpy_complex_ctx)
    w = R.to_real(R.base.domain.element(numpy_complex_ctx.asarray(V)))
    np.testing.assert_allclose(to_numpy(w), W)
    np.testing.assert_allclose(to_numpy(R.from_real(w)), V)


def test_convert_pairs_the_base_with_the_complex_dtype(numpy_complex_ctx):
    R = _realified(numpy_complex_ctx)
    R32 = R.convert(sc.Context(sc.NumpyOps(), dtype=np.float32))
    assert R32.domain.dtype == np.float32
    assert R32.base.domain.dtype == np.complex64
    np.testing.assert_allclose(float(R32.value(R32.domain.element(R32.domain.ctx.asarray(W)))), 15.0, rtol=1e-6)


def test_realify_is_idempotent_on_real_domains(numpy_ctx, numpy_complex_ctx):
    F = sc.SquaredL2NormFunctional(sc.DenseCoordinateSpace((2,), numpy_ctx))
    assert spo.realify(F) is F
    G = sc.SquaredL2NormFunctional(sc.DenseCoordinateSpace((2,), numpy_complex_ctx))
    assert isinstance(spo.realify(G), spo.RealifiedFunctional)


def test_rejects_real_domain(numpy_ctx):
    F = sc.SquaredL2NormFunctional(sc.DenseCoordinateSpace((2,), numpy_ctx))
    with pytest.raises(ValueError):
        spo.RealifiedFunctional(F)


def test_vvalue_matches_a_loop_of_values(numpy_complex_ctx):
    # SpaceCore 0.5.1 batches through _value_core; a decorated public value was never reached.
    R = _realified(numpy_complex_ctx)
    ws = np.random.default_rng(0).standard_normal((3, R.domain.size))
    rctx = R.domain.ctx
    values = to_numpy(R.vvalue(R.domain.stacked(3).element(rctx.asarray(ws))))
    np.testing.assert_allclose(values, [to_numpy(R.value(R.domain.element(rctx.asarray(w)))) for w in ws])
