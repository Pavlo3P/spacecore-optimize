"""Tests for the entropy, KL and Huber functionals.

Covers value/gradient correctness against NumPy references, the Riesz
gradient contract on non-Euclidean (weighted) metrics via a finite-difference
check, batched evaluation, validation, and pytree/convert round-trips.
"""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc
import spacecore_optimize as spo

from tests._helpers import to_numpy


def _weighted_space(ctx, weights):
    return sc.DenseCoordinateSpace(
        (len(weights),), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(weights))
    )


def _fd_directional(f, x, h, eps=1e-6):
    """Central-difference directional derivative ``D f(x)[h]``."""
    xp = to_numpy(x)
    hp = to_numpy(h)
    plus = float(f.value(f.domain.element(f.ctx.asarray(xp + eps * hp))))
    minus = float(f.value(f.domain.element(f.ctx.asarray(xp - eps * hp))))
    return (plus - minus) / (2.0 * eps)


# ---------------------------------------------------------------------------
# NegativeEntropyFunctional
# ---------------------------------------------------------------------------
class TestNegativeEntropyFunctional:
    def test_value_matches_numpy(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = spo.NegativeEntropyFunctional(X)
        x = X.element(numpy_ctx.asarray([0.5, 1.0, 2.0]))
        expected = np.sum(to_numpy(x) * np.log(to_numpy(x)))
        np.testing.assert_allclose(to_numpy(f.value(x)), expected)

    def test_zero_coordinate_contributes_zero(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = spo.NegativeEntropyFunctional(X)
        x = X.element(numpy_ctx.asarray([0.0, 1.0, 1.0]))
        np.testing.assert_allclose(to_numpy(f.value(x)), 0.0)

    def test_gradient_matches_analytic(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = spo.NegativeEntropyFunctional(X)
        x = X.element(numpy_ctx.asarray([0.5, 1.0, 2.0]))
        np.testing.assert_allclose(to_numpy(f.grad(x)), np.log(to_numpy(x)) + 1.0)

    def test_weighted_gradient_is_riesz_corrected(self, numpy_ctx):
        w = [2.0, 5.0, 11.0]
        X = _weighted_space(numpy_ctx, w)
        f = spo.NegativeEntropyFunctional(X)
        x = X.element(numpy_ctx.asarray([0.5, 1.0, 2.0]))
        expected = (np.log(to_numpy(x)) + 1.0) / np.asarray(w)
        np.testing.assert_allclose(to_numpy(f.grad(x)), expected)

    def test_weighted_gradient_satisfies_riesz_identity(self, numpy_ctx):
        X = _weighted_space(numpy_ctx, [2.0, 5.0, 11.0])
        f = spo.NegativeEntropyFunctional(X)
        x = X.element(numpy_ctx.asarray([0.5, 1.0, 2.0]))
        h = X.element(numpy_ctx.asarray([0.3, -0.7, 1.1]))
        lhs = float(numpy_ctx.ops.real(X.inner(f.grad(x), h)))
        np.testing.assert_allclose(lhs, _fd_directional(f, x, h), rtol=1e-5)


# ---------------------------------------------------------------------------
# KLDivergenceFunctional
# ---------------------------------------------------------------------------
class TestKLDivergenceFunctional:
    def test_value_matches_numpy(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        target = X.element(numpy_ctx.asarray([1.0, 2.0, 0.5]))
        f = spo.KLDivergenceFunctional(target, X)
        x = X.element(numpy_ctx.asarray([0.5, 1.0, 2.0]))
        expected = np.sum(to_numpy(x) * np.log(to_numpy(x) / to_numpy(target)))
        np.testing.assert_allclose(to_numpy(f.value(x)), expected)

    def test_reduces_to_negative_entropy_for_unit_target(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        target = X.element(numpy_ctx.asarray([1.0, 1.0, 1.0]))
        kl = spo.KLDivergenceFunctional(target, X)
        ne = spo.NegativeEntropyFunctional(X)
        x = X.element(numpy_ctx.asarray([0.5, 1.0, 2.0]))
        np.testing.assert_allclose(to_numpy(kl.value(x)), to_numpy(ne.value(x)))
        np.testing.assert_allclose(to_numpy(kl.grad(x)), to_numpy(ne.grad(x)))

    def test_gradient_matches_analytic(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        target = X.element(numpy_ctx.asarray([1.0, 2.0, 0.5]))
        f = spo.KLDivergenceFunctional(target, X)
        x = X.element(numpy_ctx.asarray([0.5, 1.0, 2.0]))
        expected = np.log(to_numpy(x) / to_numpy(target)) + 1.0
        np.testing.assert_allclose(to_numpy(f.grad(x)), expected)

    def test_target_property(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        target = X.element(numpy_ctx.asarray([1.0, 2.0, 0.5]))
        f = spo.KLDivergenceFunctional(target, X)
        np.testing.assert_allclose(to_numpy(f.target), to_numpy(target))


# ---------------------------------------------------------------------------
# HuberFunctional
# ---------------------------------------------------------------------------
class TestHuberFunctional:
    def test_value_matches_numpy(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((4,), numpy_ctx)
        delta = 1.0
        f = spo.HuberFunctional(X, delta)
        x = X.element(numpy_ctx.asarray([0.5, -0.5, 2.0, -3.0]))
        a = np.abs(to_numpy(x))
        expected = np.sum(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta)))
        np.testing.assert_allclose(to_numpy(f.value(x)), expected)

    def test_gradient_matches_analytic(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((4,), numpy_ctx)
        delta = 1.0
        f = spo.HuberFunctional(X, delta)
        x = X.element(numpy_ctx.asarray([0.5, -0.5, 2.0, -3.0]))
        a = np.abs(to_numpy(x))
        expected = np.where(a <= delta, to_numpy(x), delta * np.sign(to_numpy(x)))
        np.testing.assert_allclose(to_numpy(f.grad(x)), expected)

    def test_gradient_matches_finite_difference(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((4,), numpy_ctx)
        f = spo.HuberFunctional(X, 1.0)
        x = X.element(numpy_ctx.asarray([0.4, -0.6, 2.0, -3.0]))
        h = X.element(numpy_ctx.asarray([0.3, -0.7, 1.1, -0.2]))
        lhs = float(numpy_ctx.ops.real(X.inner(f.grad(x), h)))
        np.testing.assert_allclose(lhs, _fd_directional(f, x, h), rtol=1e-5)

    def test_rejects_nonpositive_delta(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        with pytest.raises(ValueError):
            spo.HuberFunctional(X, 0.0)


# ---------------------------------------------------------------------------
# Batched evaluation and pytree/convert round-trips
# ---------------------------------------------------------------------------
class TestBatchingAndConversion:
    def test_vvalue_and_vgrad_match_loop(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = spo.HuberFunctional(X, 1.0)
        xs = X.stacked(2).element(numpy_ctx.asarray([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]))
        values = to_numpy(f.vvalue(xs))
        grads = to_numpy(f.vgrad(xs))
        for i in range(2):
            xi = X.element(numpy_ctx.asarray(to_numpy(xs)[i]))
            np.testing.assert_allclose(values[i], to_numpy(f.value(xi)))
            np.testing.assert_allclose(grads[i], to_numpy(f.grad(xi)))

    def test_kl_convert_preserves_target(self, numpy_ctx, numpy_f32_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        target = X.element(numpy_ctx.asarray([1.0, 2.0, 0.5]))
        f = spo.KLDivergenceFunctional(target, X)
        g = f.convert(numpy_f32_ctx)
        np.testing.assert_allclose(to_numpy(g.target), to_numpy(target), rtol=1e-6)

    def test_domain_and_field(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = spo.HuberFunctional(X, 1.0)
        assert f.domain == X
        # __call__ aliases value
        x = X.element(numpy_ctx.asarray([0.5, -0.5, 2.0]))
        np.testing.assert_allclose(to_numpy(f(x)), to_numpy(f.value(x)))


# ---------------------------------------------------------------------------
# Weighted metric: the gradient is the Euclidean gradient divided by the weights
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "make, x, euclidean_grad",
    [
        (
            lambda X: spo.KLDivergenceFunctional(X.element(X.ctx.asarray([1.0, 2.0, 0.5])), X),
            [0.5, 1.0, 2.0],
            lambda x: np.log(x / np.array([1.0, 2.0, 0.5])) + 1.0,
        ),
        (
            lambda X: spo.HuberFunctional(X, 1.0),
            [0.5, -1.5, 2.0],
            lambda x: np.where(np.abs(x) <= 1.0, x, np.sign(x)),
        ),
    ],
    ids=["kl-divergence", "huber"],
)
def test_weighted_gradient_divides_by_weights(numpy_ctx, make, x, euclidean_grad):
    w = np.array([2.0, 5.0, 11.0])
    f = make(_weighted_space(numpy_ctx, w))
    np.testing.assert_allclose(
        to_numpy(f.grad(f.domain.element(numpy_ctx.asarray(x)))), euclidean_grad(np.array(x)) / w
    )
