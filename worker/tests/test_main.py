"""Verify worker readiness and graceful signal shutdown."""

import logging
import selectors
import signal
import subprocess
import sys

import pytest
from pytest import LogCaptureFixture
from worker.__main__ import STOP_SIGNALS, main

READINESS_TIMEOUT_S = 10
SHUTDOWN_TIMEOUT_S = 10


def test_main_with_injected_sigterm_restores_mask(caplog: LogCaptureFixture) -> None:
    """Keep stop signals blocked during the waiter and restore the mask on exit."""
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])

    def waiter() -> int:
        assert STOP_SIGNALS <= signal.pthread_sigmask(signal.SIG_BLOCK, [])
        return signal.SIGTERM

    with caplog.at_level(logging.INFO):
        assert main(waiter) == 0
    assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == previous_mask
    assert [record.getMessage() for record in caplog.records] == [
        "Worker stub ready with engine",
        "Worker shutdown on SIGTERM",
    ]


def test_main_with_waiter_exception_restores_mask() -> None:
    """A waiter exception propagates and restores the thread's signal mask."""
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])

    def failing_waiter() -> int:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        main(failing_waiter)
    assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == previous_mask


def test_wait_for_stop_consumes_pending_sigterm() -> None:
    """A signal arriving before the production wait is consumed without hanging."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import signal; "
            "from worker.__main__ import STOP_SIGNALS, wait_for_stop; "
            "signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS); "
            "signal.raise_signal(signal.SIGTERM); "
            "assert wait_for_stop() == signal.SIGTERM",
        ],
        capture_output=True,
        text=True,
        timeout=SHUTDOWN_TIMEOUT_S,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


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
        assert f"Worker shutdown on {stop_signal.name}" in output
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=SHUTDOWN_TIMEOUT_S)
        if process.stdout is not None:
            process.stdout.close()
