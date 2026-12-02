"""Opt-in Codex delegation in an operator-prepared disposable execution environment.

Install slimx-agent[codex]. Prepare/log in to the selected same-platform Codex home yourself;
this example does not provision isolation or authenticate. See docs/delegation.md for its limits.
Importing this file does not start the SDK. Executing it can send workspace content to OpenAI.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import DelegationBudget, DelegationRequest, run_delegation
from slimx_agent.mandate import Budgets, Mandate, ResourceScope


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("objective")
    parser.add_argument("--codex-home", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--allow-cloud", action="store_true", required=True)
    parser.add_argument("--resume")
    args = parser.parse_args()
    from slimx_agent.adapters.codex import CodexAgent

    agent = CodexAgent(codex_home=args.codex_home, state_dir=args.state_dir)
    mandate = Mandate(
        brief_digest="codex-example",
        actor="operator",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",), destinations=("chatgpt.com",)),
        budgets=Budgets(max_actions=20, max_wall_seconds=300),
    )
    request = DelegationRequest(
        args.objective,
        str(args.workspace.resolve()),
        budget=DelegationBudget(max_turns=1),
        resume=args.resume,
    )
    # No asker: command escalations are refused. Sandboxed actions can still occur without one.
    outcome = run_delegation(agent, request, mandate)
    for event in outcome.events:
        print(json.dumps(event.to_dict()))
    print(json.dumps({"result": outcome.result.to_dict(), "delta": outcome.delta.to_dict()}))
    return 0 if outcome.result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
