"""Tests for the :func:`least_squares` constructor."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

import spacecore as sc
import spacecore_optimize as spo
from spacecore.backend import PyTreeNode

from tests._helpers import to_numpy


def _problem(ctx, m=4, n=3, seed=0):
    rng = np.random.default_rng(seed)
    Amat = rng.standard_normal((m, n))
    b = rng.standard_normal(m)
    X = sc.DenseCoordinateSpace((n,), ctx)
    Y = sc.DenseCoordinateSpace((m,), ctx)
    A = sc.DenseLinOp(ctx.asarray(Amat), X, Y, ctx)
    return A, Y.element(ctx.asarray(b)), Amat, b, X, Y


class TestLeastSquaresValueAndType:
    def test_returns_linop_quadratic_form(self, numpy_ctx):
        A, b, *_ = _problem(numpy_ctx)
        f = spo.least_squares(A, b)
        assert isinstance(f, sc.LinOpQuadraticForm)

    def test_value_equals_half_squared_residual(self, numpy_ctx):
        A, b, Amat, bn, X, Y = _problem(numpy_ctx)
        f = spo.least_squares(A, b)
        x = X.element(numpy_ctx.asarray([0.5, -1.0, 2.0]))
        r = Amat @ to_numpy(x) - bn
        np.testing.assert_allclose(to_numpy(f.value(x)), 0.5 * r @ r)

    def test_scale_one_drops_the_half(self, numpy_ctx):
        A, b, Amat, bn, X, Y = _problem(numpy_ctx)
        f = spo.least_squares(A, b, scale=1.0)
        x = X.element(numpy_ctx.asarray([0.5, -1.0, 2.0]))
        r = Amat @ to_numpy(x) - bn
        np.testing.assert_allclose(to_numpy(f.value(x)), r @ r)

    def test_gradient_is_normal_equation_residual(self, numpy_ctx):
        A, b, Amat, bn, X, Y = _problem(numpy_ctx)
        f = spo.least_squares(A, b)
        x = X.element(numpy_ctx.asarray([0.5, -1.0, 2.0]))
        expected = Amat.T @ (Amat @ to_numpy(x) - bn)
        np.testing.assert_allclose(to_numpy(f.grad(x)), expected)

    def test_minimizer_solves_normal_equations(self, numpy_ctx):
        A, b, Amat, bn, X, Y = _problem(numpy_ctx)
        f = spo.least_squares(A, b)
        x_star = np.linalg.lstsq(Amat, bn, rcond=None)[0]
        g = to_numpy(f.grad(X.element(numpy_ctx.asarray(x_star))))
        np.testing.assert_allclose(g, 0.0, atol=1e-10)


class TestWeightedLeastSquares:
    def test_value_uses_residual_weights(self, numpy_ctx):
        A, b, Amat, bn, X, Y = _problem(numpy_ctx)
        weights = numpy_ctx.asarray([1.0, 2.0, 3.0, 4.0])
        f = spo.least_squares(A, b, weights=weights)
        x = X.element(numpy_ctx.asarray([0.5, -1.0, 2.0]))
        r = Amat @ to_numpy(x) - bn
        expected = 0.5 * np.sum(to_numpy(weights) * r * r)
        np.testing.assert_allclose(to_numpy(f.value(x)), expected)

    def test_gradient_uses_weights(self, numpy_ctx):
        A, b, Amat, bn, X, Y = _problem(numpy_ctx)
        weights = numpy_ctx.asarray([1.0, 2.0, 3.0, 4.0])
        f = spo.least_squares(A, b, weights=weights)
        x = X.element(numpy_ctx.asarray([0.5, -1.0, 2.0]))
        W = np.diag(to_numpy(weights))
        expected = Amat.T @ W @ (Amat @ to_numpy(x) - bn)
        np.testing.assert_allclose(to_numpy(f.grad(x)), expected)

    def test_rejects_wrong_weight_shape(self, numpy_ctx):
        A, b, *_ = _problem(numpy_ctx)
        with pytest.raises(ValueError):
            spo.least_squares(A, b, weights=numpy_ctx.asarray([1.0, 2.0]))

    def test_rejects_nonpositive_weights(self, numpy_ctx):
        A, b, *_ = _problem(numpy_ctx)
        with pytest.raises(ValueError):
            spo.least_squares(A, b, weights=numpy_ctx.asarray([1.0, 0.0, 3.0, 4.0]))


class TestLeastSquaresMetric:
    def test_weighted_domain_gradient_is_metric_correct(self, numpy_ctx):
        # Non-Euclidean *domain*: the gradient must be the Riesz gradient.
        rng = np.random.default_rng(2)
        Amat = rng.standard_normal((4, 3))
        bn = rng.standard_normal(4)
        w = np.array([2.0, 5.0, 11.0])
        X = sc.DenseCoordinateSpace(
            (3,), numpy_ctx, geometry=sc.WeightedInnerProduct(numpy_ctx.asarray(w))
        )
        Y = sc.DenseCoordinateSpace((4,), numpy_ctx)
        A = sc.DenseLinOp(numpy_ctx.asarray(Amat), X, Y, numpy_ctx)
        f = spo.least_squares(A, Y.element(numpy_ctx.asarray(bn)))
        x = X.element(numpy_ctx.asarray([0.5, -1.0, 2.0]))
        # Riesz gradient = G^{-1} * (Euclidean coordinate gradient).
        euclid = Amat.T @ (Amat @ to_numpy(x) - bn)
        np.testing.assert_allclose(to_numpy(f.grad(x)), euclid / w)

    def test_rejects_non_linop(self, numpy_ctx):
        with pytest.raises(TypeError):
            spo.least_squares(object(), numpy_ctx.asarray([1.0]))


# ---------------------------------------------------------------------------
# Native members: no geometry, no coordinates, nothing densified
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Pair(PyTreeNode):
    head: object
    tail: object

    def __array__(self, *args, **kwargs):
        raise AssertionError("Native elements must not be converted to arrays")

    def tree_flatten(self):
        return (self.head, self.tail), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


class BarePairSpace(sc.InnerProductSpace):
    """Weighted inner product ``2 x0 y0 + x1.y1`` on a pair, with no geometry object."""

    def _check_member(self, x):
        assert isinstance(x, Pair)
        assert x.head.shape == () and x.tail.shape == (2,)

    def _convert(self, ctx):
        return BarePairSpace(ctx)

    def _zeros_core(self):
        return Pair(self.ops.zeros((), dtype=self.dtype), self.ops.zeros((2,), dtype=self.dtype))

    def _add_core(self, x, y):
        return Pair(x.head + y.head, x.tail + y.tail)

    def _scale_core(self, a, x):
        return Pair(a * x.head, a * x.tail)

    def _inner_core(self, x, y):
        return 2 * self.ops.conj(x.head) * y.head + self.ops.vdot(x.tail, y.tail)

    def flatten(self, x):
        raise AssertionError("least_squares must not flatten native elements")

    def unflatten(self, x):
        raise AssertionError("least_squares must not unflatten native elements")


def _as_numpy(x):
    return np.concatenate((np.asarray(to_numpy(x.head)).reshape(1), to_numpy(x.tail)))


def test_least_squares_on_native_members():
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    X = BarePairSpace(ctx)
    diag = np.array([3.0, 2.0, 5.0])  # self-adjoint for inner = 2 x0 y0 + x1.y1

    def apply(x):
        return Pair(diag[0] * x.head, diag[1:] * x.tail)

    A = sc.MatrixFreeLinOp(apply, apply, X, X, ctx)
    b = X.element(Pair(np.asarray(1.0), np.array([2.0, -1.0])))
    f = spo.least_squares(A, b)
    x = X.element(Pair(np.asarray(0.5), np.array([1.0, 0.0])))
    r = _as_numpy(x.value) * diag - _as_numpy(b.value)
    w = np.array([2.0, 1.0, 1.0])
    np.testing.assert_allclose(f.value(x), 0.5 * np.sum(w * r * r))
    # Riesz gradient A^*(Ax - b) with self-adjoint diagonal A.
    np.testing.assert_allclose(_as_numpy(f.grad(x).value), diag * r)


def test_traced_and_differentiable_weights():
    # Weight validation must not read values through NumPy: jit traces them, Torch tracks gradients.
    rng = np.random.default_rng(0)
    M, b, x = rng.standard_normal((4, 3)), rng.standard_normal(4), np.ones(3)
    jax = pytest.importorskip("jax")
    ctx = sc.Context("jax", "float32")
    X, Y = sc.DenseCoordinateSpace((3,), ctx), sc.DenseCoordinateSpace((4,), ctx)
    A = sc.DenseLinOp(ctx.asarray(M), X, Y, ctx)
    loss = jax.jit(lambda w: spo.least_squares(A, Y.element(ctx.asarray(b)), weights=w).value(X.element(ctx.asarray(x))))
    np.testing.assert_allclose(loss(ctx.asarray(np.ones(4))), 0.5 * np.sum((M @ x - b) ** 2), rtol=1e-5)
    torch = pytest.importorskip("torch")
    ctx = sc.Context("torch", "float64")
    X, Y = sc.DenseCoordinateSpace((3,), ctx), sc.DenseCoordinateSpace((4,), ctx)
    w = torch.ones(4, dtype=torch.float64, requires_grad=True)
    f = spo.least_squares(sc.DenseLinOp(ctx.asarray(M), X, Y, ctx), Y.element(ctx.asarray(b)), weights=w)
    (grad,) = torch.autograd.grad(f.value(X.element(ctx.asarray(x))), w)
    np.testing.assert_allclose(grad.numpy(), 0.5 * (M @ x - b) ** 2)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_real_weights_in_a_complex_context(backend):
    pytest.importorskip(backend)
    ctx = sc.Context(backend, "complex64")
    X = sc.DenseCoordinateSpace((2,), ctx)
    A = sc.IdentityLinOp(X)
    x = X.element(ctx.asarray([1j, 2.0]))
    loss = spo.least_squares(A, X.zeros(), weights=[2.0, 3.0])
    value, grad = loss.value_and_grad(x)
    np.testing.assert_allclose(to_numpy(value), 7.0)
    np.testing.assert_allclose(to_numpy(grad), [2j, 6.0])
    with pytest.raises(ValueError, match="positive"):
        spo.least_squares(A, X.zeros(), weights=[1 + 2j, 3.0])


# Dynamo bypasses SpaceCore lookup caches. Keep its warning visible and verify both live values.
@pytest.mark.filterwarnings("default:Dynamo detected a call to a .*lru_cache.*:UserWarning")
@sc.use_check_level("none")
def test_torch_compiled_least_squares_with_live_weights():
    torch = pytest.importorskip("torch")
    ctx = sc.Context("torch", "complex64")
    X = sc.DenseCoordinateSpace((2,), ctx)
    op = sc.IdentityLinOp(X)
    x = X.element(ctx.asarray([1j, 2.0]))
    target = X.zeros()

    def evaluate(w):
        return spo.least_squares(op, target, weights=w).value_and_grad(x)

    run = torch.compile(evaluate, fullgraph=True, backend="eager")
    for w in (torch.tensor([2., 3.]), torch.tensor([1., 4.])):
        value, grad = run(w)
        torch.testing.assert_close(value, (w * x.value.abs().square()).sum() / 2)
        torch.testing.assert_close(grad.value, w * x.value)
