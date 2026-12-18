import pytest

from analyst import data


@pytest.fixture(scope="session", autouse=True)
def database():
    """The DuckDB file is gitignored; build it on a fresh clone (no-op if present)."""
    data.build()
