"""A member's decisions on a standalone run, between drives: what waits, approve, deny, revise.

Each takes the state directory's lock (so it is refused while a run is driving) and is
recorded on the journal, so the journal alone explains the run:

- :func:`pending` lists the actions parked for a member, with the reason they were asked.
- :func:`approve` approves one parked action. The approval is bound to the exact mandate and
  action digests the action was asked under (the engine's own rule): if the mandate or the
  action changed since, the next drive evaluates it again and asks again.
- :func:`deny` declines one parked action: it is skipped with ``reason_code: declined`` and the
  decider sees the member's reason.
- :func:`revise` changes the stored mandate (protected paths added or removed, allowed commands,
  scope, budgets) and the run's model-call budget, recorded as ``agent.mandate.revised`` with
  the old and new digests and what changed. The next drive works under it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from slimx_agent import contracts
from slimx_agent.mandate import Mandate, reason_text
from slimx_agent.native.render import arguments_text
from slimx_agent.reference.run import AskedAction, load_config
from slimx_agent.reference.state import StateLock, record_revision, write_atomically
from slimx_agent.reference.store import JsonlRunStore, StepRecord

REASON_DECLINED = "declined"


@contextmanager
def _locked(state_dir: str | os.PathLike[str]) -> Iterator[tuple[JsonlRunStore, str]]:
    directory = Path(state_dir).resolve()
    load_config(directory)
    lock = StateLock(directory)
    try:
        store = JsonlRunStore(directory / "journal.jsonl")
        runs = store.runs()
        if not runs:
            raise ValueError(f"no run in {directory}")
        yield store, runs[0].id
    finally:
        lock.release()


def _asked(store: JsonlRunStore, run_id: str) -> dict[str, dict[str, Any]]:
    asked: dict[str, dict[str, Any]] = {}
    for event in store.events(run_id):
        if event["type"] == contracts.MANDATE_ASKED and event.get("agent_step_id"):
            asked[str(event["agent_step_id"])] = event.get("payload_json") or {}
    return asked


def _describe(step: StepRecord, ask: dict[str, Any]) -> AskedAction:
    code = str(ask.get("reason_code", ""))
    return AskedAction(step.id, step.type, code, reason_text(code), arguments_text(step.arguments))


def pending(state_dir: str | os.PathLike[str]) -> list[AskedAction]:
    """The actions parked for a member, in order."""
    with _locked(state_dir) as (store, run_id):
        asked = _asked(store, run_id)
        return [
            _describe(step, asked.get(step.id, {}))
            for step in store.get_steps(run_id)
            if step.status == "awaiting_approval"
        ]


def _parked(store: JsonlRunStore, run_id: str, step_id: str) -> StepRecord:
    step = store.get_step(step_id)
    if step is None or step.run_id != run_id or step.status != "awaiting_approval":
        raise ValueError(f"{step_id} is not an action waiting for a member")
    return step


def approve(
    state_dir: str | os.PathLike[str], step_id: str, *, actor: str = "local-user"
) -> AskedAction:
    """Approve a parked action, bound to the digests it was asked under."""
    with _locked(state_dir) as (store, run_id):
        step = _parked(store, run_id, step_id)
        ask = _asked(store, run_id).get(step.id, {})
        store.set_step_state(step.id, "approved")
        store.append_event(
            run_id,
            contracts.APPROVAL_GRANTED,
            step_id=step.id,
            payload={
                "auto": False,
                "policy": "member",
                "actor": actor,
                "reason_code": ask.get("reason_code", ""),
                "mandate_digest": ask.get("mandate_digest", ""),
                "action_digest": ask.get("action_digest", ""),
            },
        )
        return _describe(step, ask)


def deny(
    state_dir: str | os.PathLike[str],
    step_id: str,
    *,
    reason: str = "",
    actor: str = "local-user",
) -> AskedAction:
    """Decline a parked action: skipped, with the member's reason for the decider."""
    with _locked(state_dir) as (store, run_id):
        step = _parked(store, run_id, step_id)
        ask = _asked(store, run_id).get(step.id, {})
        why = f"declined by {actor}" + (f": {reason.strip()[:500]}" if reason.strip() else "")
        store.set_step_state(step.id, "skipped", error=why)
        store.append_event(
            run_id,
            contracts.STEP_SKIPPED,
            step_id=step.id,
            payload={"reason": why, "reason_code": REASON_DECLINED, "actor": actor},
        )
        return _describe(step, ask)


def revise(
    state_dir: str | os.PathLike[str],
    *,
    scope: Sequence[str] | None = None,
    protect: Sequence[str] = (),
    unprotect: Sequence[str] = (),
    allow_commands: Sequence[str] = (),
    disallow_commands: Sequence[str] = (),
    budgets: dict[str, int | None] | None = None,
    max_model_calls: int | None = None,
    actor: str = "local-user",
    by: str = "slimx-agent revise",
) -> list[str]:
    """Change the stored mandate; what changed (empty: nothing to record)."""
    directory = Path(state_dir).resolve()
    with _locked(directory) as (store, run_id):
        config = load_config(directory)
        old = Mandate.from_wire(config.get("mandate"))
        protected = [p for p in old.scope.protected_paths if p not in set(unprotect)]
        allowed = [c for c in old.scope.allowed_commands if c not in set(disallow_commands)]
        new = replace(
            old,
            scope=replace(
                old.scope,
                file_globs=tuple(scope) if scope else old.scope.file_globs,
                protected_paths=tuple(dict.fromkeys([*protected, *protect])),
                allowed_commands=tuple(dict.fromkeys([*allowed, *allow_commands])),
            ),
            budgets=replace(
                old.budgets, **{k: v for k, v in (budgets or {}).items() if v is not None}
            ),
        )
        calls = max_model_calls if max_model_calls is not None else config.get("max_model_calls")
        changes = record_revision(store, run_id, config, new.to_wire(), calls, by=by, actor=actor)
        if changes:
            write_atomically(
                directory / "run.json",
                json.dumps(
                    {**config, "mandate": new.to_wire(), "max_model_calls": calls},
                    indent=2,
                    sort_keys=True,
                ),
            )
        return changes
