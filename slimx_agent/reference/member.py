"""A member's decisions on a standalone run, between drives: what waits, approve, deny, revise.

Each takes the state directory's lock (so it is refused while a run is driving) and is
recorded on the journal, so the journal alone explains the run:

- :func:`pending` lists the actions parked for a member, with the reason they were asked, and
  any action left ``running`` whose outcome is unknown.
- :func:`resolve` settles such an action on the member's word (it happened, or it did not),
  recorded as ``agent.outcome.resolved`` with who decided; the next resume continues.
- :func:`approve` approves one parked action. The approval is bound to the exact mandate and
  action digests the action was asked under (the engine's own rule): if the mandate or the
  action changed since, the next drive evaluates it again and asks again. With
  ``allow_always`` (a command), the member also adds exactly that command line to the mandate's
  allowed commands, so the same command does not park again.
- :func:`deny` declines one parked action: it is skipped with ``reason_code: declined`` and the
  decider sees the member's reason.
- :func:`revise` changes the stored mandate (protected paths added or removed, allowed commands,
  scope, budgets), the run's model-call budget and its host runner, recorded as
  ``agent.mandate.revised`` with the old and new digests and what changed
  (``agent.budget.revised`` for budgets). The next drive works under it.

The journal is the record: every revision journals the whole new configuration with its digest
first, and ``run.json`` is written after, as its copy. Each command that revises (and every
resume) restores a ``run.json`` that is not the one the journal last recorded (and says so), and
refuses one the journal cannot restore (an earlier version recorded only its digest).
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from slimx_agent import contracts
from slimx_agent.actions import exact_command
from slimx_agent.mandate import REASON_COMMAND_NOT_IN_SCOPE, Mandate, reason_text
from slimx_agent.native.ports import OBSERVATION_REF
from slimx_agent.native.render import arguments_text
from slimx_agent.reference.host import COMMAND_GRANT
from slimx_agent.reference.run import AskedAction
from slimx_agent.reference.state import (
    FileObservations,
    StateLock,
    record_revision,
    save_config,
    settle_config,
)
from slimx_agent.reference.store import JsonlRunStore, StepRecord

REASON_DECLINED = "declined"


@contextmanager
def _locked(state_dir: str | os.PathLike[str]) -> Iterator[tuple[JsonlRunStore, str]]:
    directory = Path(state_dir).resolve()
    if not (directory / "journal.jsonl").is_file():
        raise ValueError(f"no run to resume in {state_dir}")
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


REASON_OUTCOME_UNKNOWN = "outcome_unknown"
UNKNOWN_TEXT = (
    "it was running when the run stopped and its outcome was not observed; say whether it "
    "happened (resolve), or resume if it is a read (a read runs again)"
)


def pending(state_dir: str | os.PathLike[str]) -> list[AskedAction]:
    """What waits for a member, in order: the actions parked for approval, and any action left
    ``running`` whose outcome is unknown (to :func:`resolve`)."""
    with _locked(state_dir) as (store, run_id):
        asked = _asked(store, run_id)
        return [
            _describe(step, asked.get(step.id, {}))
            if step.status == "awaiting_approval"
            else AskedAction(
                step.id,
                step.type,
                REASON_OUTCOME_UNKNOWN,
                UNKNOWN_TEXT,
                arguments_text(step.arguments),
            )
            for step in store.get_steps(run_id)
            if step.status in ("awaiting_approval", "running")
        ]


def resolve(
    state_dir: str | os.PathLike[str],
    step_id: str,
    *,
    happened: bool,
    actor: str = "local-user",
) -> AskedAction:
    """Settle an action whose outcome is unknown, on the member's word: ``happened`` completes
    it, otherwise it fails. Recorded as ``agent.outcome.resolved`` with who decided; the decider
    sees the member's statement, and the next resume continues the run."""
    directory = Path(state_dir).resolve()
    with _locked(directory) as (store, run_id):
        step = store.get_step(step_id)
        if step is None or step.run_id != run_id or step.status != "running":
            raise ValueError(f"{step_id} is not an action whose outcome is unknown")
        said = (
            f"{actor} said this action happened; its output was not observed"
            if happened
            else f"{actor} said this action did not happen"
        )
        if happened:
            ref = FileObservations(directory / "observations").put(said)
            refs = {OBSERVATION_REF: ref, "resolved_by": actor}
            store.set_step_state(step.id, "completed", error=None, output_refs=refs)
            store.append_event(
                run_id, contracts.STEP_COMPLETED, step_id=step.id, payload={"type": step.type}
            )
        else:
            store.set_step_state(step.id, "failed", error=said)
            store.append_event(
                run_id,
                contracts.STEP_FAILED,
                step_id=step.id,
                payload={"type": step.type, "error": said},
            )
        store.append_event(
            run_id,
            contracts.OUTCOME_RESOLVED,
            step_id=step.id,
            payload={"happened": happened, "actor": actor, "type": step.type},
        )
        return AskedAction(
            step.id, step.type, REASON_OUTCOME_UNKNOWN, said, arguments_text(step.arguments)
        )


def _parked(store: JsonlRunStore, run_id: str, step_id: str) -> StepRecord:
    step = store.get_step(step_id)
    if step is None or step.run_id != run_id or step.status != "awaiting_approval":
        raise ValueError(f"{step_id} is not an action waiting for a member")
    return step


def allowed_always(step: StepRecord) -> str | None:
    """The allowed-command entry that ``approve --allow-always`` adds for ``step``: exactly its
    command line, nothing appended; ``None`` when the step is not a command."""
    argv = (step.arguments or {}).get("argv")
    if step.type != "run_command" or not isinstance(argv, list) or not argv:
        return None
    if not all(isinstance(word, str) for word in argv):
        return None
    return exact_command(argv)


def approve(
    state_dir: str | os.PathLike[str],
    step_id: str,
    *,
    actor: str = "local-user",
    allow_always: bool = False,
    notices: list[str] | None = None,
) -> AskedAction:
    """Approve a parked action, bound to the digests it was asked under. With ``allow_always``
    (a command only), the member also revises the mandate to allow exactly that command line
    from now on, recorded as ``agent.mandate.revised``: one move, by the member only.
    ``notices`` collects what the member should know (``run.json`` restored from the
    journal)."""
    directory = Path(state_dir).resolve()
    with _locked(directory) as (store, run_id):
        step = _parked(store, run_id, step_id)
        ask = _asked(store, run_id).get(step.id, {})
        if allow_always:
            entry = allowed_always(step)
            if entry is None:
                raise ValueError("--allow-always applies to a waiting command only")
            code = str(ask.get("reason_code", ""))
            if code != REASON_COMMAND_NOT_IN_SCOPE:
                # Allowing the command line would not help: it waits for another reason (a
                # destination, its level, a protected path), which this cannot change.
                raise ValueError(
                    "--allow-always is for a command that waits only because it is not an "
                    f"allowed command; this one waits for: {reason_text(code)} ({code})"
                )
            config = _settled(directory, store, run_id, notices)
            old = Mandate.from_wire(config.get("mandate"))
            new = replace(
                old,
                scope=replace(
                    old.scope,
                    allowed_commands=tuple(dict.fromkeys([*old.scope.allowed_commands, entry])),
                ),
            )
            calls = config.get("max_model_calls")
            revised = {**config, "mandate": new.to_wire()}
            by = "slimx-agent approve --allow-always"
            # The journal records the new configuration first; run.json is its copy.
            if record_revision(
                store, run_id, config, new.to_wire(), calls, by=by, actor=actor, revised=revised
            ):
                save_config(directory, revised)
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
    runner: str | None = None,
    actor: str = "local-user",
    by: str = "slimx-agent revise",
    notices: list[str] | None = None,
) -> list[str]:
    """Change the stored mandate (or the run's host runner); what changed (empty: nothing to
    record). A new ``runner`` reference clears the isolation the old runner attested: the next
    resume records what the new one attests. ``notices`` collects what the member should know
    (``run.json`` restored from the journal)."""
    directory = Path(state_dir).resolve()
    with _locked(directory) as (store, run_id):
        config = _settled(directory, store, run_id, notices)
        old = Mandate.from_wire(config.get("mandate"))
        if runner is not None and COMMAND_GRANT not in old.grants:
            raise ValueError(
                "this run was started without commands, so its mandate grants none; a runner "
                "cannot be added to it (start a new run)"
            )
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
        revised = {**config, "mandate": new.to_wire(), "max_model_calls": calls}
        if runner is not None and runner != config.get("runner"):
            revised.update({"runner": runner, "runner_isolated": None})
        # The journal records the new configuration first; run.json is its copy.
        changes = record_revision(
            store, run_id, config, new.to_wire(), calls, by=by, actor=actor, revised=revised
        )
        if changes:
            save_config(directory, revised)
        return changes


def _settled(
    directory: Path, store: JsonlRunStore, run_id: str, notices: list[str] | None
) -> dict[str, Any]:
    config, notice = settle_config(directory, store, run_id)
    if notice and notices is not None:
        notices.append(notice)
    return config
