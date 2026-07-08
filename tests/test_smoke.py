"""Smoke test: the package imports and exposes a version string."""

import seminr


def test_import_and_version() -> None:
    assert seminr.__version__ == "0.1.0"
