"""The delegation contract against the kernel it now sits beside: a delegate's command honours
the mandate's exact command entries, and the package's execution scan passes on the
external-agent adapter without an exemption."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import slimx_agent
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import COMMAND, DelegateAction, DelegatePolicy
from slimx_agent.mandate import Budgets, Mandate, ResourceScope

ROOT = Path(__file__).resolve().parents[1]


def make_mandate(*allowed: str) -> Mandate:
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",), allowed_commands=allowed),
        budgets=Budgets(),
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return str(root.resolve())


def command(line: str) -> DelegateAction:
    return DelegateAction(COMMAND, "Bash", "c", command=line)


def test_an_exact_command_entry_admits_exactly_that_line(workspace):
    policy = DelegatePolicy(make_mandate("=pytest -q"), workspace)
    assert policy.decide(command("pytest -q")).allowed
    for line in ("pytest -q -k slow", "pytest", "pytest -q; rm -rf .", "python -m pytest -q"):
        assert not policy.decide(command(line)).allowed, line
    prefix = DelegatePolicy(make_mandate("pytest"), workspace)
    assert prefix.decide(command("pytest -q -k slow")).allowed  # a prefix entry still does


def test_the_external_agent_adapter_passes_the_execution_scan_as_it_stands():
    spec = importlib.util.spec_from_file_location(
        "package_guard", ROOT / "tests" / "test_package.py"
    )
    assert spec is not None and spec.loader is not None
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    package = Path(slimx_agent.__file__).resolve().parent
    for module in ("adapters/claude_code.py", "adapters/__init__.py", "delegation.py"):
        assert guard._execution_in(package / module) == [], module
