"""Sphinx configuration for spacecore-optimize."""

import importlib.metadata

project = "spacecore-optimize"
author = "Pavlo Pelikh"
release = importlib.metadata.version("spacecore-optimize")

extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon"]
autodoc_mock_imports = ["jax", "optax"]
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = False

html_theme = "pydata_sphinx_theme"
exclude_patterns = ["_build"]
