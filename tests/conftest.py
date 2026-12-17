"""Tests marked ``data`` need the data directory (``python -m analytical_astro_prop.data
fetch``) and are skipped without it."""

import pytest

from analytical_astro_prop import data


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip the tests that need the data directory when it has not been fetched."""
    if data.available():
        return
    skip = pytest.mark.skip(reason="data missing: python -m analytical_astro_prop.data fetch")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
