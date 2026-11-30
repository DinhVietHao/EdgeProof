"""Verify the worker entry function."""

import logging

from pytest import LogCaptureFixture

from worker.__main__ import main


def test_main_logs_readiness_and_returns_zero(caplog: LogCaptureFixture) -> None:
    """The stub exits successfully after one readiness log."""
    with caplog.at_level(logging.INFO):
        assert main() == 0
    assert [record.getMessage() for record in caplog.records] == [
        "Worker stub ready with engine"
    ]
