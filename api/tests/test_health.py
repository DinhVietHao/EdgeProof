"""Exercise the HTTP liveness contract."""

from api.app import app
from fastapi.testclient import TestClient


def test_health_returns_ok() -> None:
    """The liveness endpoint returns exactly the documented status."""
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
