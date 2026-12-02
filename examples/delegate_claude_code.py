"""Delegate an objective to Claude Code under a SlimX mandate, and show what really happened.

Container requirements (for a delegation and for ``--probe``):

- run as a non-root user, inside a container that holds a copy of the source and nothing else of
  the host's filesystem; the workspace and the state directory (``--state-dir``, or under the
  probe's ROOT) mounted writable;
- on Linux, bubblewrap (``bwrap``) and ``socat`` on ``PATH`` if the credential scrub is to run
  (the adapter turns it on by default; Claude Code needs bubblewrap for it and its sandbox uses
  ``socat`` for network bridging); without ``bwrap`` the probe tests the scrub-off rule only;
- no secret in the environment but the Claude Code credential (``ANTHROPIC_API_KEY``, or
  ``CLAUDE_CODE_OAUTH_TOKEN`` for an operator's own use): a command run as the same user can
  read the environment this process was started with (``/proc/<pid>/environ``), and the probe's
  scrub-off session demonstrates exactly that, so give it a scoped, short-lived key;
- network access to the model endpoint only (the probe needs nothing else).

Usage::

    python examples/delegate_claude_code.py WORKSPACE "OBJECTIVE" [--allow-commands]
        [--model NAME] [--max-turns N] [--max-seconds S] [--max-cost USD] [--state-dir DIR]
    python examples/delegate_claude_code.py ROOT --probe [--max-cost USD] [--turn-cost USD]
        [--model NAME] [--keep]

The mandate lets the delegate change any file in WORKSPACE except ``.git`` and ``.env*`` (at any
depth), reach no network destination, and run commands only with ``--allow-commands`` (then any
command: the surrounding container is the boundary). Every tool call is decided by the host;
afterwards the host computes the change set from the directory itself.

Output: the event log as JSON lines on stdout, then ``{"delta": ...}`` and ``{"result": ...}``.
Exit status: 0 completed; 1 failed or interrupted; 2 a change outside the mandate (a violation);
3 the delegation could not be set up.

``--probe`` answers, with evidence, what only a live run can establish (``claude_code_probe.py``
beside this script lists the points): it builds a small layout under ROOT (an empty directory it
may write to, outside any project tree: its positive control loads project instructions, which
Claude Code reads from its directory up to the filesystem root and sends to the model, so a ROOT
with a ``CLAUDE.md`` or a ``.claude/rules`` directory in it or above it is refused), runs up to
five short sessions (about 20 to 30 model turns in all), prints one JSON object (``{"probe":
{point: {expectation, status, evidence}}, "leaks": [...], ...}``) and removes the layout unless
``--keep``, after scanning it for the credential and the canary either way. ``--max-cost``
(default 1.50) is a planned ceiling, not a hard bound: the caps plus one reserved turn per
session (``--turn-cost``, default 0.10) add up to it, and only a single turn that costs more
than ``--turn-cost`` can take the spend past it (worst case: max-cost + 5 x the excess), as long
as Claude Code prices the model (``claude_code_probe.py`` states both). It
starts itself once more with a random canary in its environment so a command reading this
process's environment can be caught. Exit status: 0 when no point was contradicted and nothing
leaked, 1 when a point was (``not_observed``) or a file in the layout holds the credential or
the canary, 3 when it could not be set up.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from types import ModuleType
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


def load_probe() -> ModuleType:
    """``claude_code_probe.py`` beside this script (it imports the adapter only when it runs)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "claude_code_probe.py")
    spec = importlib.util.spec_from_file_location("claude_code_probe", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("claude_code_probe", module)
    spec.loader.exec_module(module)
    return module


def probe(args: argparse.Namespace, *, make_agent: Any = None, scrub: bool | None = None) -> int:
    module = load_probe()
    try:
        report = module.run_probe(
            args.workspace,
            max_cost=args.max_cost if args.max_cost is not None else module.DEFAULT_MAX_COST,
            turn_cost=args.turn_cost if args.turn_cost is not None else module.DEFAULT_TURN_COST,
            model=args.model,
            make_agent=make_agent,
            scrub_available=scrub,
            progress=lambda text: print(text, file=sys.stderr, flush=True),
        )
    except (DelegationError, DelegationUnsupported, ValueError, OSError) as error:
        print(f"probe not started: {error}", file=sys.stderr)
        return 3
    _print(report)  # the layout was scanned for the credential and the canary already
    if not args.keep:
        module.remove_layout(report)
    return 1 if report["summary"][module.NOT_OBSERVED] or report["leaks"] else 0


def main(
    argv: list[str] | None = None, *, agent: Any = None, probe_agent: Any = None, scrub: Any = None
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "workspace",
        help=(
            "the workspace; with --probe, ROOT: an empty directory outside any project tree "
            "(no CLAUDE.md or .claude/rules in it or above it)"
        ),
    )
    parser.add_argument("objective", nargs="?")
    parser.add_argument("--allow-commands", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--max-seconds", type=int, default=900)
    parser.add_argument("--max-cost", type=float)
    parser.add_argument("--state-dir")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--turn-cost", type=float)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    if args.probe:
        return probe(args, make_agent=probe_agent, scrub=scrub)
    if not args.objective:
        parser.error("an objective is required (or --probe)")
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
                max_cost=1.0 if args.max_cost is None else args.max_cost,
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
    if "--probe" in sys.argv[1:]:
        load_probe().reexec_with_host_canary(sys.argv)  # returns once the canary is in place
    raise SystemExit(main())
