"""Verify worker readiness and graceful signal shutdown."""

import logging
import selectors
import signal
import subprocess
import sys
from threading import Event

import pytest
from pytest import LogCaptureFixture

from worker.__main__ import main

READINESS_TIMEOUT_S = 10
SHUTDOWN_TIMEOUT_S = 10


def test_main_with_preset_stop_event_returns_zero(caplog: LogCaptureFixture) -> None:
    """A requested stop logs readiness and shutdown, then returns zero."""
    stop_event = Event()
    stop_event.set()
    previous_handlers = {
        signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)
    }
    with caplog.at_level(logging.INFO):
        assert main(stop_event) == 0
    assert [record.getMessage() for record in caplog.records] == [
        "Worker stub ready with engine",
        "Worker shutdown",
    ]
    for signum, handler in previous_handlers.items():
        assert signal.getsignal(signum) == handler


@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT])
def test_worker_signal_shutdown_exits_zero(stop_signal: signal.Signals) -> None:
    """A ready worker handles termination signals and exits zero within 10 s."""
    process = subprocess.Popen(
        [sys.executable, "-m", "worker"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert process.stdout is not None
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(READINESS_TIMEOUT_S), "Worker never became ready"
            readiness_line = process.stdout.readline()
        assert "Worker stub ready with engine" in readiness_line
        assert process.poll() is None, "Worker exited before receiving a signal"
        process.send_signal(stop_signal)
        output, _ = process.communicate(timeout=SHUTDOWN_TIMEOUT_S)
        assert process.returncode == 0, output
        assert "Worker shutdown" in output
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=SHUTDOWN_TIMEOUT_S)
        if process.stdout is not None:
            process.stdout.close()
