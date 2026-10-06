import pytest


@pytest.fixture(autouse=True)
def _restore_ambient_check_level():
    """Keep a test's ``sc.set_check_level`` from leaking into the next."""
    import spacecore as sc

    previous = sc.get_check_level()
    yield
    sc.set_check_level(previous)
