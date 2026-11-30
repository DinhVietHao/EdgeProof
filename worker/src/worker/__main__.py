"""Runnable worker that waits for an orderly process shutdown."""

import logging
import signal
from threading import Event
from types import FrameType

import engine

logger = logging.getLogger(__name__)


def main(stop_event: Event | None = None) -> int:
    """Wait for SIGTERM/SIGINT or a supplied event; return zero after shutdown.

    Call on the main thread so signal handlers can be installed. The optional
    event allows callers to request shutdown directly. Previous handlers are
    restored on exit; signal.signal raises ValueError outside the main thread.
    """
    if stop_event is None:
        stop_event = Event()

    def request_shutdown(signum: int, frame: FrameType | None) -> None:
        stop_event.set()

    previous_handlers = {
        signum: signal.signal(signum, request_shutdown)
        for signum in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        logger.info("Worker stub ready with %s", engine.__name__)
        stop_event.wait()
        logger.info("Worker shutdown")
        return 0
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
