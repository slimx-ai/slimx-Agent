"""Delegate an objective to Claude Code under a SlimX mandate, and show what really happened.

Usage::

    python examples/delegate_claude_code.py WORKSPACE "OBJECTIVE" [--allow-commands]
        [--model NAME] [--max-turns N] [--max-seconds S] [--max-cost USD] [--state-dir DIR]

The mandate lets the delegate change any file in WORKSPACE except ``.git`` and ``.env*`` (at any
depth), reach no network destination, and run commands only with ``--allow-commands`` (then any
command: the surrounding container is the boundary). Every tool call is decided by the host;
afterwards the host computes the change set from the directory itself.

Output: the event log as JSON lines on stdout, then ``{"delta": ...}`` and ``{"result": ...}``.
Exit status: 0 completed; 1 failed or interrupted; 2 a change outside the mandate (a violation);
3 the delegation could not be set up.

Needs ``pip install 'slimx-agent[claude]'``, on Linux bubblewrap (``bwrap``: Claude Code needs
it for the credential scrub the adapter turns on), and a credential the Claude Code CLI reads
from the environment (``ANTHROPIC_API_KEY``, or ``CLAUDE_CODE_OAUTH_TOKEN`` for an operator's own
use). Run it inside an isolated container with a copy of the source, started with no secret but
that credential: this script sandboxes nothing, and a command run as the same user can read the
environment this process was started with (``/proc/<pid>/environ``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Any

from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMPLETED,
    DelegationBudget,
    DelegationError,
    DelegationRequest,
    DelegationUnsupported,
    EventRecord,
    run_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope


def build_mandate(objective: str, *, allow_commands: bool, max_seconds: int) -> Mandate:
    return Mandate(
        brief_digest="sha256:" + hashlib.sha256(objective.encode("utf-8")).hexdigest(),
        actor="example-operator",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(
            file_globs=("**",),
            protected_paths=("**/.git", "**/.env*"),
            allowed_commands=("*",) if allow_commands else (),
        ),
        budgets=Budgets(max_wall_seconds=max_seconds),
    )


def _print(document: dict[str, Any]) -> None:
    print(json.dumps(document, default=str), flush=True)


def main(argv: list[str] | None = None, *, agent: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workspace")
    parser.add_argument("objective")
    parser.add_argument("--allow-commands", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--max-seconds", type=int, default=900)
    parser.add_argument("--max-cost", type=float, default=1.0)
    parser.add_argument("--state-dir")
    args = parser.parse_args(argv)
    mandate = build_mandate(
        args.objective, allow_commands=args.allow_commands, max_seconds=args.max_seconds
    )
    try:
        request = DelegationRequest(
            args.objective,
            args.workspace,
            budget=DelegationBudget(
                max_turns=args.max_turns,
                max_wall_seconds=args.max_seconds,
                max_cost=args.max_cost,
            ),
            variant=args.model,
        )
        if agent is None:
            from slimx_agent.adapters.claude_code import ClaudeCodeAgent

            agent = ClaudeCodeAgent(state_dir=args.state_dir)

        def show(record: EventRecord) -> None:
            _print(record.to_dict())

        outcome = run_delegation(agent, request, mandate, on_event=show)
    except (DelegationError, DelegationUnsupported, ValueError) as error:
        print(f"delegation not started: {error}", file=sys.stderr)
        return 3
    _print({"delta": outcome.delta.to_dict()})
    _print({"result": outcome.result.to_dict()})
    if outcome.result.violations:
        return 2
    return 0 if outcome.result.status == COMPLETED else 1


if __name__ == "__main__":
    raise SystemExit(main())
