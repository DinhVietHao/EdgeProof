"""HTTP liveness endpoint for EdgeProof."""

from fastapi import FastAPI

app = FastAPI()


@app.get("/health")
def health() -> dict[str, str]:
    """Return liveness status without checking external services; raises no errors."""
    return {"status": "ok"}
