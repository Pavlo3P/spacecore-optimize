import numpy as np
import pytest

import spacecore as sc


@pytest.fixture(autouse=True)
def _restore_ambient_check_level():
    """Keep a test's ``sc.set_check_level`` from leaking into the next."""
    previous = sc.get_check_level()
    yield
    sc.set_check_level(previous)


@pytest.fixture
def numpy_ctx():
    """Float64 NumPy context (default ``standard`` check level)."""
    return sc.Context(sc.NumpyOps(), dtype=np.float64)


@pytest.fixture
def numpy_complex_ctx():
    """Complex128 NumPy context."""
    return sc.Context(sc.NumpyOps(), dtype=np.complex128)


@pytest.fixture
def numpy_f32_ctx():
    """Float32 NumPy context, for ``convert`` across dtypes."""
    return sc.Context(sc.NumpyOps(), dtype=np.float32)
