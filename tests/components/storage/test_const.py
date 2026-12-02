"""Tests for the storage component constants."""

from __future__ import annotations

import pytest

from tns.components.storage.const import _database_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        pytest.param(
            "postgresql://postgres@localhost/tns",
            "postgresql+psycopg2://postgres@localhost/tns",
            id="default",
        ),
        pytest.param(
            "postgresql://tns:p%40ss@db:5432/tns",
            "postgresql+psycopg2://tns:p%40ss@db:5432/tns",
            id="password_kept",
        ),
        pytest.param(
            "postgresql+psycopg2://postgres@localhost/tns",
            "postgresql+psycopg2://postgres@localhost/tns",
            id="psycopg2_unchanged",
        ),
        pytest.param(
            "postgresql+psycopg://postgres@localhost/tns",
            "postgresql+psycopg://postgres@localhost/tns",
            id="explicit_driver_unchanged",
        ),
    ],
)
def test_database_url(url: str, expected: str) -> None:
    """Plain postgresql:// URLs are pinned to psycopg2, explicit drivers kept."""
    assert _database_url(url) == expected
