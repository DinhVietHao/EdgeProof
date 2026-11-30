"""Verify the application import used by the container server command."""

from uvicorn.importer import import_from_string

from api.app import app


def test_uvicorn_import_string_returns_api_app() -> None:
    """Uvicorn resolves the container command string to the public ASGI app."""
    assert import_from_string("api.app:app") is app
