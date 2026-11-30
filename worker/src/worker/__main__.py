"""Runnable worker scaffold."""

import logging

import engine

logger = logging.getLogger(__name__)


def main() -> int:
    """Log readiness with the imported engine and return exit code zero; no inputs."""
    logger.info("Worker stub ready with %s", engine.__name__)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
