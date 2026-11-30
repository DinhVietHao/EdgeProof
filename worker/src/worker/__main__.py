"""Runnable worker that waits for an orderly process shutdown."""

import logging
import signal
from collections.abc import Callable

import engine

logger = logging.getLogger(__name__)
STOP_SIGNALS = {signal.SIGTERM, signal.SIGINT}


def wait_for_stop() -> int:
    """Consume and return a termination signal; callers must block STOP_SIGNALS.

    Wait synchronously without a Python signal handler. OS errors propagate.
    """
    return signal.sigwait(STOP_SIGNALS)


def main(wait_for_stop: Callable[[], int] = wait_for_stop) -> int:
    """Log readiness, wait for a stop signal, and return zero after shutdown.

    The optional waiter returns a signal number. Restore the calling thread's
    signal mask on exit, including when the waiter raises; OS errors propagate.
    """
    # Block before readiness so signals arriving before sigwait remain pending.
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    try:
        logger.info("Worker stub ready with %s", engine.__name__)
        stop_signal = wait_for_stop()
        logger.info("Worker shutdown on %s", signal.Signals(stop_signal).name)
        return 0
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
