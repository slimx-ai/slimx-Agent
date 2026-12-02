"""Opt-in live delegation to Claude Code. Never part of the gate.

It runs only when ``SLIMX_LIVE_CLAUDE=1`` and a credential variable the CLI reads
(``ANTHROPIC_API_KEY`` or ``CLAUDE_CODE_OAUTH_TOKEN``) is set in the environment; this test reads
neither value. It starts the Claude Code CLI bundled in the SDK wheel, in an empty temporary
workspace, spends real tokens (bounded by ``SLIMX_LIVE_CLAUDE_MAX_COST``, default 0.50, and 20
turns), and checks what the host can claim afterwards. Run it where that spend is authorized::

    SLIMX_LIVE_CLAUDE=1 ANTHROPIC_API_KEY=... python -m pytest -q -p no:cacheprovider -s \\
        tests/test_claude_code_live.py

Optional: ``SLIMX_LIVE_CLAUDE_MODEL`` (a model name), ``SLIMX_LIVE_CLAUDE_SCRUB=0`` (turn off the
CLI's credential scrub for its tools, if this machine cannot run it: on Linux it needs bubblewrap).

The second test runs the example's ``--probe`` (``examples/claude_code_probe.py``), which answers
with evidence what only a live run shows (hooks before every call, changed input, decision
timeouts, unknown arguments, verbatim prompts, guidance, the scrub's sandbox and the /proc rule,
the session marker and the reaper, setting sources, server tools and per-model usage, the
harness's budget stop, resume, WebFetch, Glob and Grep through a link). Its planned ceiling is
``SLIMX_LIVE_CLAUDE_PROBE_MAX_COST`` (default 1.50; about 20 to 30 model turns; only a single
turn costing more than the probe's reserved turn can take it past that, see the probe's
docstring). It prints the report and fails when a point was contradicted, when the spend passed
the ceiling, or when a file of the probe's layout (the CLI's config and transcripts included)
held the credential or the canary; the layout is removed afterwards. Read the container
requirements at the top of ``examples/delegate_claude_code.py`` first.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMPLETED,
    CONTROL_PER_ACTION,
    ESTIMATED,
    OBSERVATION_PER_ACTION,
    REPORTED,
    DelegationBudget,
    DelegationRequest,
    run_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope

CREDENTIAL_VARIABLES = ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")
LIVE = os.environ.get("SLIMX_LIVE_CLAUDE") == "1" and any(
    name in os.environ for name in CREDENTIAL_VARIABLES
)

pytestmark = pytest.mark.skipif(
    not LIVE,
    reason="live Claude Code delegation is opt-in: set SLIMX_LIVE_CLAUDE=1 and a credential",
)


def test_claude_code_creates_a_function_and_its_test(tmp_path):
    pytest.importorskip("claude_agent_sdk")
    from slimx_agent.adapters.claude_code import ClaudeCodeAgent

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    state = tmp_path / "claude-state"
    mandate = Mandate(
        brief_digest="sha256:live-claude-code-greet",
        actor="live-test",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(
            file_globs=("**",),
            protected_paths=("**/.git", "**/.env*"),
            allowed_commands=("python -m pytest", "python3 -m pytest", "pytest"),
        ),
        budgets=Budgets(max_wall_seconds=600),
    )
    request = DelegationRequest(
        "Create greet.py with a function greet(name) that returns 'Hello, <name>!', and "
        "test_greet.py with a pytest test for it. Keep both files minimal.",
        str(workspace),
        deliverables=("greet.py", "test_greet.py"),
        budget=DelegationBudget(
            max_turns=20,
            max_wall_seconds=300,
            max_cost=float(os.environ.get("SLIMX_LIVE_CLAUDE_MAX_COST", "0.50")),
        ),
        variant=os.environ.get("SLIMX_LIVE_CLAUDE_MODEL") or None,
    )
    agent = ClaudeCodeAgent(
        state_dir=state, scrub_tool_credentials=os.environ.get("SLIMX_LIVE_CLAUDE_SCRUB") != "0"
    )
    outcome = run_delegation(agent, request, mandate)
    for record in outcome.events:
        print(json.dumps(record.to_dict(), default=str))
    print(json.dumps({"delta": outcome.delta.to_dict()}))
    result = outcome.result
    print(json.dumps({"result": result.to_dict()}, default=str))

    assert result.status == COMPLETED, result.error
    assert result.violations == ()
    assert {"greet.py", "test_greet.py"} <= set(outcome.delta.created)
    assert "def greet" in (workspace / "greet.py").read_text()
    assert (result.control, result.observation) == (CONTROL_PER_ACTION, OBSERVATION_PER_ACTION)
    assert result.usage.tokens_basis == REPORTED and result.usage.cost_basis == ESTIMATED
    assert result.session
    # Transcripts and session state stay in the private state directory, never in the source.
    assert not any(path.endswith(".jsonl") for path in outcome.delta.created)
    assert any((state / "config").rglob("*.jsonl"))
    assert result.resume_token and result.resume_token.startswith(f"{result.session}:")


def test_the_probe_answers_each_point_with_evidence(tmp_path):
    pytest.importorskip("claude_agent_sdk")
    example = Path(__file__).resolve().parents[1] / "examples" / "delegate_claude_code.py"
    ceiling = os.environ.get("SLIMX_LIVE_CLAUDE_PROBE_MAX_COST", "1.50")
    # No --keep: the probe scans its layout for the credential and the canary, then removes it,
    # so no transcript or CLI config is left in pytest's temporary directory.
    command = [sys.executable, str(example), str(tmp_path), "--probe", "--max-cost", ceiling]
    if os.environ.get("SLIMX_LIVE_CLAUDE_MODEL"):
        command += ["--model", os.environ["SLIMX_LIVE_CLAUDE_MODEL"]]
    finished = subprocess.run(
        command, capture_output=True, text=True, timeout=3600, check=False, env=dict(os.environ)
    )
    print(finished.stderr)
    lines = [line for line in finished.stdout.splitlines() if line.startswith("{")]
    assert lines, finished.stderr
    report = json.loads(lines[-1])
    print(json.dumps(report, indent=2))
    assert len(report["probe"]) == 14
    assert report["leaks"] == [], report["leaks"]  # file names only, never values
    assert report["spent"] <= float(ceiling), report["plan"]
    assert not any(name.startswith("probe-") for name in os.listdir(tmp_path))
    contradicted = {
        point: entry["evidence"]
        for point, entry in report["probe"].items()
        if entry["status"] == "not_observed"
    }
    assert not contradicted, contradicted
