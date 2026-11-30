"""Verify the engine package is installed in the workspace."""

import engine


def test_engine_import() -> None:
    """Import the installed engine package without engine logic."""
    assert engine.__name__ == "engine"
