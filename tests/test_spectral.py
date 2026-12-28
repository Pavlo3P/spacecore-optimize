"""Tests for the spectral (Schatten) ``p``-norm functional."""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc
import spacecore_optimize as spo

from tests._helpers import to_numpy


def _hermitian(X, matrix):
    """Return a symmetrized element of ``X`` and its NumPy form."""
    m = np.asarray(matrix, dtype=np.float64)
    m = 0.5 * (m + m.T)
    return X.element(X.ctx.asarray(m)), m


_M = [[3.0, 1.0, 0.0], [1.0, 2.0, -1.0], [0.0, -1.0, 4.0]]


def _schatten(X, p):
    """Schatten ``p``-norm as the spectral lift of the coordinate ``p``-norm.

    There is no dedicated Schatten class: ``SpectralFunctional`` lifts any
    symmetric coordinate functional, so the Schatten norm is the coordinate
    ``p``-norm composed with the spectrum.
    """
    return spo.spectralize(X, lambda s: sc.LpNormFunctional(s, p))


class TestSpectralValue:
    @pytest.mark.parametrize("p", [1.0, 1.5, 2.0, 3.0])
    def test_value_is_schatten_p_norm(self, numpy_ctx, p):
        X = sc.HermitianSpace(3, ctx=numpy_ctx)
        A, m = _hermitian(X, _M)
        evals = np.linalg.eigvalsh(m)
        f = _schatten(X, p)
        expected = np.sum(np.abs(evals) ** p) ** (1.0 / p)
        np.testing.assert_allclose(to_numpy(f.value(A)), expected)

    def test_schatten_2_is_frobenius_norm(self, numpy_ctx):
        X = sc.HermitianSpace(3, ctx=numpy_ctx)
        A, m = _hermitian(X, _M)
        f = _schatten(X, 2.0)
        np.testing.assert_allclose(to_numpy(f.value(A)), np.linalg.norm(m, "fro"))

    def test_nuclear_norm_is_sum_of_singular_values(self, numpy_ctx):
        X = sc.HermitianSpace(3, ctx=numpy_ctx)
        A, m = _hermitian(X, _M)
        f = spo.NuclearNormFunctional(X)
        np.testing.assert_allclose(to_numpy(f.value(A)), np.sum(np.abs(np.linalg.eigvalsh(m))))

    def test_nuclear_norm_is_p1_spectral(self, numpy_ctx):
        X = sc.HermitianSpace(2, ctx=numpy_ctx)
        f = spo.NuclearNormFunctional(X)
        assert isinstance(f, spo.SpectralFunctional)
        assert f.base.p == 1.0


class TestSpectralGradient:
    def test_schatten_2_gradient_is_normalized_matrix(self, numpy_ctx):
        X = sc.HermitianSpace(3, ctx=numpy_ctx)
        A, m = _hermitian(X, _M)
        f = _schatten(X, 2.0)
        np.testing.assert_allclose(
            to_numpy(f.grad(A)), m / np.linalg.norm(m, "fro"), atol=1e-12
        )

    def test_nuclear_gradient_is_matrix_sign(self, numpy_ctx):
        X = sc.HermitianSpace(3, ctx=numpy_ctx)
        A, m = _hermitian(X, _M)
        w, U = np.linalg.eigh(m)
        expected = U @ np.diag(np.sign(w)) @ U.T
        np.testing.assert_allclose(to_numpy(spo.NuclearNormFunctional(X).grad(A)), expected, atol=1e-10)

    def test_gradient_is_hermitian(self, numpy_ctx):
        X = sc.HermitianSpace(3, ctx=numpy_ctx)
        A, _ = _hermitian(X, _M)
        g = to_numpy(_schatten(X, 3.0).grad(A))
        np.testing.assert_allclose(g, g.T, atol=1e-12)

    @pytest.mark.parametrize("p", [1.5, 2.0, 3.0])
    def test_gradient_satisfies_directional_derivative_identity(self, numpy_ctx, p):
        X = sc.HermitianSpace(3, ctx=numpy_ctx)
        A, m = _hermitian(X, _M)
        f = _schatten(X, p)
        d = np.array([[0.2, 0.5, -0.1], [0.5, -0.3, 0.4], [-0.1, 0.4, 0.7]])
        d = 0.5 * (d + d.T)
        eps = 1e-6
        plus = float(f.value(X.element(numpy_ctx.asarray(m + eps * d))))
        minus = float(f.value(X.element(numpy_ctx.asarray(m - eps * d))))
        fd = (plus - minus) / (2.0 * eps)
        metric = float(numpy_ctx.ops.real(X.inner(f.grad(A), X.element(numpy_ctx.asarray(d)))))
        np.testing.assert_allclose(fd, metric, rtol=1e-5)

    def test_gradient_at_zero_is_zero(self, numpy_ctx):
        X = sc.HermitianSpace(3, ctx=numpy_ctx)
        for p in (1.0, 2.0, 3.0):
            g = to_numpy(_schatten(X, p).grad(X.zeros()))
            assert np.all(np.isfinite(g))
            np.testing.assert_allclose(g, 0.0)


class TestSpectralReductionAndValidation:
    def test_reduces_to_coordinate_lp_on_elementwise_jordan(self, numpy_ctx):
        # On an elementwise Jordan space the spectrum is the coordinates, so the
        # spectral p-norm coincides with the coordinate p-norm.
        J = sc.EuclideanElementwiseJordanSpace((4,), numpy_ctx)
        v = J.element(numpy_ctx.asarray([1.0, -2.0, 0.5, 3.0]))
        spectral = _schatten(J, 1.5)
        coordinate = sc.LpNormFunctional(J, 1.5)
        np.testing.assert_allclose(to_numpy(spectral.value(v)), to_numpy(coordinate.value(v)))
        np.testing.assert_allclose(to_numpy(spectral.grad(v)), to_numpy(coordinate.grad(v)))

    def test_rejects_non_jordan_domain(self, numpy_ctx):
        plain = sc.DenseCoordinateSpace((3,), numpy_ctx)
        with pytest.raises(TypeError, match="Jordan"):
            _schatten(plain, 2.0)

    def test_rejects_p_below_one(self, numpy_ctx):
        X = sc.HermitianSpace(2, ctx=numpy_ctx)
        with pytest.raises(ValueError):
            _schatten(X, 0.5)

    def test_convert_preserves_p_and_value(self, numpy_ctx, numpy_f32_ctx):
        X = sc.HermitianSpace(3, ctx=numpy_ctx)
        A, m = _hermitian(X, _M)
        f = _schatten(X, 2.0)
        g = f.convert(numpy_f32_ctx)
        assert g.base.p == 2.0 and g.ctx == numpy_f32_ctx
        a32 = g.domain.element(numpy_f32_ctx.asarray(m.astype(np.float32)))
        np.testing.assert_allclose(
            to_numpy(g.value(a32)), np.linalg.norm(m, "fro"), rtol=2e-5
        )


class TestSpectralComplex:
    def test_complex_hermitian_value_and_hermitian_gradient(self, numpy_complex_ctx):
        X = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        m = np.array([[2.0, 1.0 + 1.0j], [1.0 - 1.0j, 3.0]], dtype=np.complex128)
        A = X.element(numpy_complex_ctx.asarray(m))
        evals = np.linalg.eigvalsh(m)
        f = _schatten(X, 1.0)
        np.testing.assert_allclose(to_numpy(f.value(A)), np.sum(np.abs(evals)))
        g = to_numpy(f.grad(A))
        np.testing.assert_allclose(g, g.conj().T, atol=1e-12)


class TestFlatSpectralLift:
    """The spectral lift on flat (non-tree) Jordan domains."""

    def test_hermitian_nuclear_norm(self, numpy_ctx):
        X = sc.HermitianSpace(2, ctx=numpy_ctx)
        A = X.element(numpy_ctx.asarray([[2.0, 0.0], [0.0, -3.0]]))
        f = spo.spectralize(X, lambda s: sc.LpNormFunctional(s, 1))  # |2| + |-3|
        assert float(f.value(A)) == 5.0

    def test_elementwise_frobenius(self, numpy_ctx):
        X = sc.ElementwiseJordanSpace((3,), numpy_ctx)
        x = X.element(numpy_ctx.asarray([3.0, -4.0, 0.0]))
        f = spo.spectralize(X, lambda s: sc.LpNormFunctional(s, 2))  # sqrt(9 + 16) = 5
        assert float(f.value(x)) == pytest.approx(5.0)

    def test_squared_l2_lift_is_half_frobenius(self, numpy_ctx):
        # 1/2 sum lambda_i^2 = 1/2 ||M||_F^2 with gradient M, no eigendecomposition needed.
        X = sc.HermitianSpace(2, ctx=numpy_ctx)
        m = np.array([[2.0, 0.5], [0.5, 3.0]])
        f = spo.spectralize(X, sc.SquaredL2NormFunctional)
        M = X.element(numpy_ctx.asarray(m))
        np.testing.assert_allclose(float(f.value(M)), 0.5 * np.sum(m * m))
        np.testing.assert_allclose(to_numpy(f.grad(M)), m)


def test_entropy_is_infinite_off_its_domain(numpy_ctx):
    # A negative eigenvalue (or entry) lies outside x >= 0, where the entropy is +inf.
    H = sc.HermitianSpace(2, ctx=numpy_ctx)
    X = sc.DenseCoordinateSpace((2,), numpy_ctx)
    lifted = spo.spectralize(H, spo.NegativeEntropyFunctional)
    assert np.isinf(to_numpy(lifted.value(H.element(numpy_ctx.asarray(np.diag([-0.5, 0.5]))))))
    assert np.isinf(to_numpy(spo.NegativeEntropyFunctional(X).value(X.element(numpy_ctx.asarray([-0.5, 0.5])))))
    kl = spo.KLDivergenceFunctional(X.element(numpy_ctx.asarray([1.0, 2.0])), X)
    assert np.isinf(to_numpy(kl.value(X.element(numpy_ctx.asarray([-0.5, 0.5])))))
    assert np.isfinite(to_numpy(lifted.value(H.element(numpy_ctx.asarray(np.diag([0.0, 0.5]))))))
