"""The legacy ``/internal/run-check`` endpoint is retired (0.22.0).

It ran a host-allowlisted command in a mutable directory on a shared workspace mount, beside the
service's token, so its result could never be bound to an exact snapshot. Command execution is
now an action (``run_check`` / ``run_command``) whose handler the host supplies through an
isolated runner it attests. These tests pin that the service no longer executes anything itself
and that the old enabling flag fails loudly instead of silently doing nothing.
"""

from __future__ import annotations

import ast
import inspect

import pytest
from fastapi.testclient import TestClient

from slimx_agent import service
from slimx_agent.service import RUN_CHECK_ENABLED_ENV, RUN_CHECK_RETIRED, create_app


def test_the_endpoint_is_gone_by_default(monkeypatch):
    monkeypatch.delenv(RUN_CHECK_ENABLED_ENV, raising=False)
    client = TestClient(create_app())
    response = client.post("/internal/run-check", json={"argv": ["true"], "run_id": "r1"})
    assert response.status_code == 404


@pytest.mark.parametrize("flag", ["1", "true", "yes", "on", " TRUE "])
def test_the_retired_flag_stops_the_service_with_an_explanation(monkeypatch, flag):
    monkeypatch.setenv(RUN_CHECK_ENABLED_ENV, flag)
    with pytest.raises(RuntimeError) as caught:
        create_app()
    message = str(caught.value)
    assert message == RUN_CHECK_RETIRED
    for words in ("retired", "exact snapshot", "isolated runner", "run_command"):
        assert words in message


@pytest.mark.parametrize("flag", ["", "0", "false", "no", "off"])
def test_an_off_flag_still_starts(monkeypatch, flag):
    monkeypatch.setenv(RUN_CHECK_ENABLED_ENV, flag)
    assert create_app() is not None


def test_the_service_starts_no_process():
    """No subprocess machinery remains in the service: the host's runner executes commands."""
    tree = ast.parse(inspect.getsource(service))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not imported & {"subprocess", "signal", "selectors", "pty"}
    assert "AGENT_WORKSPACE_ROOT" not in inspect.getsource(service)
