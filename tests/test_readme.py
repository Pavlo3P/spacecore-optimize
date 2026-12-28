"""The README example runs and finds the least-squares minimizer."""
import pathlib
import re

import numpy as np


def test_readme_example_runs():
    readme = (pathlib.Path(__file__).parents[1] / "README.md").read_text()
    code = re.search(r"```python\n(.*?)```", readme, re.S).group(1)
    scope: dict = {}
    exec(code, scope)
    expected = np.linalg.lstsq(np.asarray(scope["A"].A), np.asarray(scope["b"].value), rcond=None)[0]
    np.testing.assert_allclose(np.asarray(scope["x"].value), expected, atol=1e-6)
