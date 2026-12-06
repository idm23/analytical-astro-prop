"""Comparisons with Orekit: skipped unless the ``orekit`` extra is installed and
orekit-data has been fetched (``python -m analytical_astro_prop.data fetch``)."""

import pytest

from analytical_astro_prop import orekit


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if orekit.available():
        return
    skip = pytest.mark.skip(reason="Orekit or orekit-data missing: uv sync --extra orekit; "
                                   "python -m analytical_astro_prop.data fetch")
    for item in items:
        if "tests/orekit" in str(item.path).replace("\\", "/"):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def jvm() -> None:
    orekit.start()
