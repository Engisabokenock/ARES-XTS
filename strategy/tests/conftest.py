"""Shared fixtures.

Tests that need the C++ library skip when it has not been built, unless
ARES_REQUIRE_ENGINE=1 (set by `make test` and CI), where a missing library
is a failure: the contract tests must never pass by being skipped.
"""

import os

import pytest

from ares.core.engine import Library, find_library


@pytest.fixture(scope="session")
def library() -> Library:
    if find_library() is None:
        if os.environ.get("ARES_REQUIRE_ENGINE") == "1":
            pytest.fail("C++ engine library not found and ARES_REQUIRE_ENGINE=1")
        pytest.skip("C++ engine library not built")
    return Library()
