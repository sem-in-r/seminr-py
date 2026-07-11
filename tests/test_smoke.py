"""Smoke test: the package imports and exposes a version string."""

import re

import seminr


def test_import_and_version() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", seminr.__version__)
