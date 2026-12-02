"""Shared test setup."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _keep_the_test_process_dumpable(monkeypatch: pytest.MonkeyPatch) -> None:
    """``slimx-agent run`` with commands makes its own process non-dumpable; in-process CLI tests
    must not do that to the test runner (the real effect is tested in a child process)."""
    from slimx_agent.reference import cli

    monkeypatch.setattr(cli, "make_process_undumpable", lambda: True)
