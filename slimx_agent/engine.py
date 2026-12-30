"""The agent run engine: one drive loop for plan and objective runs.

Every pass re-reads the run and its action log (steps), then:

1. honors a pause or cancel;
2. takes the next unfinished action from the log, or — when none is left — asks the run's
   **decider** for more. In plan mode the decider is fixed: the next planned row, and
   completion when none remains (the 0.21.0 loop, proven call-for-call by
   ``tests/test_plan_equivalence.py``). In objective mode it is host-supplied
   (:class:`~slimx_agent.objective.Decider`): the engine first checks its stop conditions
   (budgets, engine ceilings, the progress signature), takes pending member guidance, asks the
   decider and records the decision;
3. evaluates that action: permission first (a missing grant is an honest skip and is free),
   then the budget, then approval — plan mode through the stored policy and the legacy plan
   tiers, objective mode through the mandate's effect-level policy (auto / ask / refuse) capped
   by the stored policy;
4. admits it (objective mode: the host binds the automatic verdict to the mandate and action
   digests) and invokes it through the :class:`~slimx_agent.tools.ToolRegistry` (the ONLY path to
   a tool implementation);
5. observes the outcome and continues.

Invariants hosts rely on: gate ordering; fresh run re-reads so mid-run pause/cancel/policy
changes are honored (including during the LAST action); legacy ``approval_policy IS NULL``
behavior in plan mode; event payload shapes; no terminal step state without an authoritative
outcome (a prepared action generation re-enters the gates; in plan mode an unknown outcome ends
the drive untouched); an unrecognized status is refused rather than dispatched ungated; in plan
mode a step left ``running`` whose grant is gone is refused rather than re-entered or skipped.

Objective mode adds: the lease is checked before every store write and host call, and after the
decider returns, so a lost lease means no further write; an approved or admitted action whose
recorded mandate or action digest (for an indirect write, over the claims the host resolves
again before every dispatch) no longer matches is evaluated again; visible arguments that do not
match the descriptor are refused, whatever was approved; one action is in flight at a time; an
unexpected exception from an action handler is an unknown outcome, not a failure. An unknown
outcome retries a replay-safe action once per action (under a new retry generation, recorded)
and otherwise pauses with ``outcome_unknown``; a step a drive finds ``running`` was left by an
earlier drive and is treated the same way, so the engine itself never dispatches it again. An
objective-host seam that raises after the drive started pauses the run with ``host_error``
(naming the callback) instead of leaving it ``running`` without a recorded reason. Guidance
supersedes every action that has not started (pending, parked on an ask, or approved), never
one already dispatched; a superseded action stays closed whatever status a host writes on it
later. Only an ``act`` decision carries actions, and an accepted finish never
completes a run while a proposed action has not run.

The engine holds no model transport, persistence or host capability — hosts provide those via
the store, the registry's handlers, the decider and the objective host — and may observe run
completion/failure through ``on_run_end``.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from enum import Enum
from typing import Any, Final

from slimx_agent import contracts, dependencies, policies
from slimx_agent.actions import (
    MODEL,
    READ,
    ActionCatalog,
    ActionDescriptor,
    EffectLevel,
    Idempotency,
    ResourceClaims,
    action_digest,
)
from slimx_agent.mandate import (
    ASK,
    REASON_GRANT_MISSING,
    REASON_HOST_REFUSED,
    REASON_SUPERSEDED,
    REASON_UNREGISTERED,
    REFUSE,
    Budgets,
    Mandate,
    Verdict,
    describe_mandate,
    evaluate,
    reason_text,
)
from slimx_agent.objective import (
    ACT,
    BLOCKED,
    DECISION_KINDS,
    FINISH,
    MAX_DEFERRED_FINISHES,
    MAX_OBSERVATION_TEXT,
    MAX_RATIONALE_CHARS,
    MAX_REJECTED_FINISHES,
    OBSERVATION_REF,
    PAUSE_BUDGET,
    PAUSE_DECIDER_BLOCKED,
    PAUSE_DECIDER_ERROR,
    PAUSE_DECIDER_FAILED,
    PAUSE_DECISION_UNOBSERVED,
    PAUSE_ENGINE_CEILING,
    PAUSE_FINISH_DEFERRED,
    PAUSE_FINISH_REJECTED,
    PAUSE_HOST_ERROR,
    PAUSE_NO_ACTION,
    PAUSE_NO_PROGRESS,
    PAUSE_OPEN_ACTIONS,
    PAUSE_OUTCOME_UNKNOWN,
    PAUSE_REPEATED_ACTION,
    PAUSE_UNPERSISTED_ACTIONS,
    REASON_NOT_RUN_REPEATED,
    REPEAT_OF_REF,
    WORKSPACE_REF,
    AdmissionRefused,
    Decider,
    DeciderBudgetExhausted,
    Decision,
    DecisionContext,
    DecisionFailed,
    DecisionOutcomeUnknown,
    DriveConfigurationError,
    FinishVerdict,
    Guidance,
    LeaseLost,
    ObjectiveHost,
    Observation,
    ProgressSignature,
    UntrustedText,
    Usage,
    decision_problem,
    empty_workspace_listing,
    empty_workspace_search,
    usage_problem,
)
from slimx_agent.store import (
    UNSET,
    EventPayload,
    HostId,
    OutputRefs,
    PlanWindow,
    RunStore,
    RunView,
    StepView,
    UnsetType,
)
from slimx_agent.tools import (
    StepActionPrepared,
    StepExecutionError,
    StepNotApplicable,
    StepOutcomeUnknown,
    ToolRegistry,
)

# Run statuses a run cannot transition out of.
TERMINAL_RUN_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})

# Engine ceilings for one objective drive, whatever the mandate says: a mandate can clear its
# own limits but never every bound. Reaching one pauses with ``engine_ceiling``.
ENGINE_MAX_DECISIONS_PER_DRIVE: Final = 100
ENGINE_MAX_ACTIONS_PER_DRIVE: Final = 250

# Step statuses an objective drive treats as settled (a failure is an observation there).
_SETTLED_OBJECTIVE: Final = ("completed", "skipped", "failed")
# The events that settle a step, and the status each reports to the decider.
_SETTLED_EVENTS: Final[dict[str, str]] = {
    contracts.STEP_COMPLETED: "completed",
    contracts.STEP_FAILED: "failed",
    contracts.STEP_SKIPPED: "skipped",
}
# The longest failure or skip detail an observation carries.
_MAX_DETAIL_CHARS: Final = 2_000
# An output reference a command reports: ``"listed"`` with ``changed_count``, ``deleted_count``
# and ``direct_count`` (the files it changed in the workspace, kept or directly) when its report
# is complete, else ``"unknown"``.
WORKSPACE_CHANGED: Final = "workspace_changed"
_NOT_RUN_REASON: Final = (
    "Not run: the same action already ran and the workspace has not changed since; the decider "
    "is asked to reflect instead."
)
# Output references left out of an outcome: the stored observation (new on every run) and the
# host's fingerprint of the world after the action (it moves with anything the host can see,
# whatever the action reported).
_NOT_OUTCOME: Final = frozenset({OBSERVATION_REF, WORKSPACE_REF})


def _fixed_l0(descriptor: ActionDescriptor) -> bool:
    """A descriptor whose level is L0 whatever its arguments."""
    return descriptor.level == EffectLevel.L0 and descriptor.derive is None


def _repeats_earlier(step: Any) -> bool:
    """Whether a host names this action a repeat of an identical earlier one on a world that
    had not changed since (``repeat_of``): it ran, and adds no outcome of its own."""
    refs = getattr(step, "output_refs", None)
    return isinstance(refs, dict) and isinstance(refs.get(REPEAT_OF_REF), str)


# Statuses of an action that has not started: guidance supersedes every one of them.
_NOT_STARTED: Final = ("pending", "awaiting_approval", "approved")
# ``reason_code`` of the skip that closes an action guidance superseded.
SUPERSEDED_BY_GUIDANCE: Final = "superseded_by_guidance"
_GENERATION_STARTED: Final = "started"
_GENERATION_UNKNOWN: Final = "unknown"
_SUPERSEDED_REASON: Final[dict[bool | None, str]] = {
    False: "Superseded: member guidance arrived before this action started.",
    True: "Superseded: member guidance arrived after this action prepared its effect and before "
    "it was committed; the host discards the prepared generation.",
    None: "Superseded: member guidance arrived after this action's outcome was left unknown and "
    "the host resolved it; whether it had prepared an effect is not in the log.",
}


class UnknownStepStatus(RuntimeError):
    """A host step's status is outside :data:`~slimx_agent.contracts.STEP_STATUSES`.

    The gates key on exact statuses, so the engine refuses such a step instead of dispatching it
    ungated, and ends the drive without writing anything for it. The host owns the repair.
    """

    def __init__(self, step_id: HostId, status: str) -> None:
        super().__init__(
            f"step {step_id!r} has unrecognized status {str(status)[:64]!r}; it was not dispatched"
        )
        self.step_id = step_id
        self.status = status


class RunningStepNotPermitted(RuntimeError):
    """A step an interrupted drive left ``running`` no longer holds its tool grant.

    The engine cannot skip it: the earlier attempt may already have entered the host, and a
    terminal ``skipped`` would claim an outcome nobody observed. It cannot dispatch it either:
    approval never bypasses a missing grant. So it ends the drive with nothing written for the
    step, and the host's durable records decide what happened.
    """

    def __init__(self, step_id: HostId, reason: str) -> None:
        super().__init__(
            f"step {step_id!r} was left running and is no longer permitted; it was not "
            f"re-entered: {reason}"
        )
        self.step_id = step_id
        self.reason = reason


# Monotonic clock for the wall budget, as a module alias so tests can stub it.
_now = time.monotonic

# ``on_run_end(run, status)`` — called once when the loop finishes a run as "completed" or
# "failed" (after the terminal event is appended, before the final drain, so anything the
# hook appends still reaches a live stream). Never called for pause/cancel: those are user
# decisions the host must not auto-extend. Never called when a drive ends on an unknown outcome.
# Never called again for a step failure an earlier drive already reported with ``agent.run.failed``.
type RunEndHook[RunT] = Callable[[RunT, str], None]

# What a drive yields: ``("event", payload)`` for each newly persisted durable event.
type EngineEvent = tuple[str, EventPayload]

# Bound advisory previews and guidance pages, never the durable decision membership.
_MAX_PAYLOAD_IDS = 64


def is_decision_attempt(kind: object, payload: Mapping[str, Any]) -> bool:
    """Charge each start once. Legacy journals have only the original decision."""
    return kind == contracts.DECISION_STARTED or (
        kind == contracts.DECISION_MADE
        and "attempt_id" not in payload
        and payload.get("reverified") is not True
    )


def drive_mode(run: object) -> str:
    """The run's drive mode (``plan`` when the host declares none); refuses an unknown one."""
    mode = getattr(run, "drive_mode", None)
    if mode is None:
        return contracts.DRIVE_PLAN
    if mode not in contracts.DRIVE_MODES:
        raise DriveConfigurationError(f"unknown drive mode {str(mode)[:64]!r}")
    return str(mode)


def execute_run[RunT: RunView, StepT: StepView, ContextT, ProfileT](
    store: RunStore[RunT, StepT, ContextT],
    registry: ToolRegistry[ContextT, RunT, StepT, ProfileT],
    run: RunT,
    *,
    profile: ProfileT,
    on_run_end: RunEndHook[RunT] | None = None,
    decider: Decider[RunT, StepT] | None = None,
    host: ObjectiveHost[RunT, StepT] | None = None,
    catalog: ActionCatalog | None = None,
) -> RunT:
    """Drive a run to its next stop (approval gate / pause / cancel / failure / completion).

    Thin drain of :func:`execute_run_events` so streaming and non-streaming execution share
    ONE path. Raises :class:`~slimx_agent.tools.StepOutcomeUnknown` when a step's outcome could
    not be observed."""
    for _ in execute_run_events(
        store,
        registry,
        run,
        profile=profile,
        on_run_end=on_run_end,
        decider=decider,
        host=host,
        catalog=catalog,
    ):
        pass
    refreshed = store.get_run(run.id)
    return refreshed if refreshed is not None else run


def execute_run_events[RunT: RunView, StepT: StepView, ContextT, ProfileT](
    store: RunStore[RunT, StepT, ContextT],
    registry: ToolRegistry[ContextT, RunT, StepT, ProfileT],
    run: RunT,
    *,
    profile: ProfileT,
    on_run_end: RunEndHook[RunT] | None = None,
    decider: Decider[RunT, StepT] | None = None,
    host: ObjectiveHost[RunT, StepT] | None = None,
    catalog: ActionCatalog | None = None,
) -> Iterator[EngineEvent]:
    """Generator form of :func:`execute_run`: identical side effects, but yields each newly
    persisted progress event as ``("event", payload)`` so an SSE endpoint can stream live
    step progress. Events are tailed from a per-run sequence cursor, so the live stream and
    a polled timeline stay consistent.

    An objective run (``drive_mode == "objective"``) needs ``decider`` and ``host``; ``catalog``
    defaults to :data:`~slimx_agent.contracts.BUILTIN_ACTIONS`. A plan run ignores all three, and
    an objective-only action type in it is an unsupported type, as in 0.21.0."""
    objective: _ObjectiveDrive[RunT, StepT, ContextT, ProfileT] | None = None
    writer: RunStore[RunT, StepT, ContextT] = store
    if drive_mode(run) == contracts.DRIVE_OBJECTIVE:
        if decider is None or host is None:
            raise DriveConfigurationError("an objective run needs a decider and an objective host")
        objective = _ObjectiveDrive(
            store, registry, decider, host, catalog or contracts.BUILTIN_ACTIONS, profile
        )
        writer = objective.store
    else:
        registry = _plan_registry(registry)
    settled = ("completed", "skipped") if objective is None else _SETTLED_OBJECTIVE
    cursor = store.next_sequence(run.id) - 1

    def drain() -> Iterator[EngineEvent]:
        nonlocal cursor
        for payload in store.drained_events(run.id, cursor):
            cursor = payload["sequence"]
            yield "event", payload

    if run.status in TERMINAL_RUN_STATUSES:
        return
    if objective is not None:
        # Before any write: the lease, the host's protocol (its mandate) and the loop state.
        objective.preflight(run)
        if not objective.reconcile(run):
            yield from drain()
            return
    writer.set_run_status(run, "running")
    yield from drain()
    drive_started = _now()

    # A re-fetching loop (not a snapshot iteration) so actions appended mid-run — a decider's
    # proposals, a research_iterate plan extension — join this same drive: each pass re-reads
    # the action log and takes the first action that is not yet settled. Termination is
    # structural: every pass settles or re-parks an action, asks the decider (bounded by the
    # stop conditions and the engine ceilings), or exits.
    read_plan = getattr(store, "read_plan", None) if objective is None else None
    complete_plan = getattr(store, "complete_plan", None) if read_plan is not None else None
    while True:
        current = store.get_run(run.id)
        if current is not None and current.status in ("paused", "cancelled"):
            yield from drain()
            return
        window: PlanWindow[StepT] | None = (
            read_plan(current or run)
            if read_plan is not None and complete_plan is not None
            else None
        )
        if window is None:
            steps = store.get_steps(run.id)
            step = next((s for s in steps if s.status not in settled), None)
        else:
            if not isinstance(window, PlanWindow):
                raise DriveConfigurationError("malformed incremental plan read")
            steps, step = [], window.step
            if step is None:
                if current is None or current.status != "running":
                    yield from drain()
                    return
                assert complete_plan is not None
                committed = complete_plan(current, window.revision)
                if type(committed) is not bool:
                    raise DriveConfigurationError("malformed plan completion acknowledgement")
                if not committed:
                    continue
                if on_run_end is not None:
                    on_run_end(current, "completed")
                yield from drain()
                return
        if objective is not None and not objective._matches_publication(steps):
            objective._pause(
                current or run,
                PAUSE_DECIDER_FAILED,
                "Saved actions differ from the ordered decision journal. Restore the complete batch.",
            )
            yield from drain()
            return
        if step is None:
            if objective is None:
                break  # the fixed plan decider: every planned row is done — complete the run
            decided = objective.decide(current or run, steps, drive_started)
            yield from drain()
            if decided is _Control.CONTINUE:
                continue
            if decided is _Control.COMPLETE:
                break
            return
        if step.status not in contracts.STEP_STATUSES:
            # Fail closed: every gate below keys on exact statuses, so an unrecognized one would
            # otherwise reach dispatch with neither the permission nor the approval gate applied.
            raise UnknownStepStatus(step.id, step.status)
        if objective is not None:
            acted = objective.act(current or run, step, steps, drive_started)
            yield from drain()
            if acted is _Control.CONTINUE:
                continue
            return
        if step.status == "failed":
            # The step was already failed when this pass read it: an earlier drive's failure on
            # a run the host re-opened, or a failure the host wrote itself. The run fails either
            # way; the terminal event and the hook fire only if that failure was never reported,
            # so a re-drive neither duplicates them nor ends a run silently.
            if _run_failure_reported(store, run.id, step.id):
                store.set_run_status(run, "failed")
            else:
                _fail_run(store, run, step.id, on_run_end)
            yield from drain()
            return
        # Tool-permission gate — runs FIRST. Before the budget gate, because an honest skip does
        # no work and is free: an exhausted budget must not pause a run whose remaining steps
        # would only be skipped. Before the approval gate, so an ungranted external tool is
        # skipped rather than stopping the run for an approval it could never satisfy. The fresh
        # run's grants are authoritative, and an already-approved step is re-checked too:
        # approval never bypasses a grant that is missing or was revoked.
        if step.status in ("pending", "awaiting_approval", "approved"):
            permit_reason = policies.permission_block_reason(step, current or run)
            if permit_reason is not None:
                _skip_step(store, run, step.id, step.type, permit_reason)
                yield from drain()
                continue
        elif step.status == "running":
            # An interrupted drive left this step running. Whether it may be re-entered at most
            # once is the store's decision (the ``running`` transition); whether it is still
            # PERMITTED is this gate's. A missing grant refuses the re-entry without a skip,
            # because the earlier attempt may already have run.
            permit_reason = policies.permission_block_reason(step, current or run)
            if permit_reason is not None:
                raise RunningStepNotPermitted(step.id, permit_reason)
        # Budget gate — before any WORK on the next step, so after the permission gate has
        # skipped whatever would do none. Exhaustion is an honest PAUSE (event with the reason,
        # then the paused status), never a silent truncation: the user raises the budget and
        # re-executes, or accepts the partial result.
        budget_reason = _budget_exhausted_reason(
            current or run, steps, drive_started, executed=window.executed if window else None
        )
        if budget_reason is not None:
            store.append_event(
                run.id, contracts.BUDGET_EXHAUSTED, payload={"reason": budget_reason}
            )
            store.set_run_status(run, "paused")
            store.append_event(run.id, contracts.RUN_PAUSED, payload={"reason": budget_reason})
            yield from drain()
            return
        # Approval gate — deterministic, host-enforced policy. Read the run fresh so a
        # mid-run policy/auto_approve toggle is honored. ``approval_policy is None`` keeps
        # the exact legacy behavior (gate only planner-flagged steps; ``auto_approve``
        # clears them); a set policy uses the effect-level predicate over the step's legacy plan
        # tier, so hard gates stop even in Auto-complete while additive steps run.
        policy = current.approval_policy if current is not None else run.approval_policy
        auto_approve = current.auto_approve if current is not None else run.auto_approve
        # Scoped pre-approval (0.14): duck-typed run attribute, read fresh so a mid-run
        # grant/revoke is honored on the very next step. Normalized: only allowlisted
        # read-only types in a real list can ever clear a gate.
        preapproved_tools = policies.normalize_preapproved(
            getattr(current if current is not None else run, "preapproved_tools", None)
        )
        if step.status in ("pending", "awaiting_approval"):
            classification, reason, stop = resolve_gate(
                step,
                policy=policy,
                auto_approve=auto_approve,
                preapproved_tools=preapproved_tools,
            )
            if stop:
                if step.status == "pending":
                    gate_for_approval(store, run, step, reason=reason)
                store.set_run_status(run, "awaiting_approval")
                yield from drain()
                return
            # Not stopping: if the step was gated (planner-flagged, already awaiting, or a
            # hard gate cleared by scoped pre-approval), record the auto-approval that clears
            # it — the trail shows WHY it proceeded.
            preapproved_gate = (
                classification == policies.HARD_GATED and step.type in preapproved_tools
            )
            if step.requires_approval or step.status == "awaiting_approval" or preapproved_gate:
                store.set_step_state(step.id, "approved")
                payload: dict[str, object] = {"auto": True}
                if policy is not None:
                    payload |= {"policy": policy, "classification": classification}
                if preapproved_gate:
                    payload["preapproved"] = True
                store.append_event(
                    run.id, contracts.APPROVAL_GRANTED, step_id=step.id, payload=payload
                )

        ran = run_step(store, registry, run, step, profile=profile)
        yield from drain()
        if ran.status == "awaiting_approval":
            # A host-side two-stage action prepared a new generation while this handler was
            # admitted. End this drive at the durable review boundary. A later drive re-reads the
            # new action and applies normal manual/automatic policy, matching in-process parity.
            return
        if ran.status == "failed":
            _fail_run(store, run, ran.id, on_run_end)
            yield from drain()
            return

    # A pause/cancel can land while the LAST step runs (e.g. during a join fan-out);
    # re-read before declaring completion so it is honored instead of overwritten.
    final = store.get_run(run.id)
    if final is not None and final.status in ("paused", "cancelled"):
        yield from drain()
        return
    writer.set_run_status(run, "completed")
    writer.append_event(run.id, contracts.RUN_COMPLETED)
    if on_run_end is not None:
        on_run_end(run, "completed")
    yield from drain()


def _plan_registry[ContextT, RunT, StepT, ProfileT](
    registry: ToolRegistry[ContextT, RunT, StepT, ProfileT],
) -> ToolRegistry[ContextT, RunT, StepT, ProfileT]:
    """The registry a plan run dispatches through: the host's own, minus objective-only action
    types (a plan step of such a type fails as unsupported, exactly as in 0.21.0)."""
    hidden = set(contracts.OBJECTIVE_ONLY_ACTION_TYPES) & set(registry.step_types)
    if not hidden:
        return registry
    filtered: ToolRegistry[ContextT, RunT, StepT, ProfileT] = ToolRegistry()
    for step_type in registry.step_types:
        handler = registry.resolve(step_type)
        if step_type not in hidden and handler is not None:
            filtered.register(step_type, handler)
    return filtered


def run_step[RunT: RunView, StepT: StepView, ContextT, ProfileT](
    store: RunStore[RunT, StepT, ContextT],
    registry: ToolRegistry[ContextT, RunT, StepT, ProfileT],
    run: RunT,
    step: StepT,
    *,
    profile: ProfileT,
    unexpected_is_unknown: bool = False,
    _before_invoke: Callable[[], tuple[ContextT, RunT, StepT]] | None = None,
) -> StepT:
    """Execute one step. Returns the step as ``completed``/``failed``/``skipped``, or re-read
    at a gate after a prepared action; raises :class:`StepOutcomeUnknown` untouched.

    ``unexpected_is_unknown`` (objective mode): an exception the handler did not declare is an
    unknown outcome — nothing terminal is written and :class:`StepOutcomeUnknown` is raised —
    instead of a failure the decider could observe and propose again."""
    step_id = step.id
    store.set_step_state(step_id, "running")
    store.append_event(run.id, contracts.STEP_STARTED, step_id=step_id, payload={"type": step.type})

    # Objective dispatch validates after the running transition and event callbacks.
    # A withheld call has a known no-entry outcome, outside the handler error path.
    dispatch = _before_invoke() if _before_invoke is not None else None
    if dispatch is not None:
        _, run, step = dispatch
    handler = registry.resolve(step.type)
    if handler is None:
        return _fail_step(store, run, step_id, step.type, f"Unsupported step type {step.type!r}")

    try:
        output_refs = handler(
            dispatch[0] if dispatch is not None else store.handler_context, run, step, profile
        )
    except StepActionPrepared:
        # The host committed a new action generation and re-parked the step. Re-read it rather
        # than writing a false completed/skipped/failed state; the outer loop will apply policy
        # to that exact prepared generation (automatic receipt or human gate).
        fresh = store.get_step(step_id)
        return fresh if fresh is not None else step
    except StepOutcomeUnknown:
        # No authoritative outcome reached the engine: write nothing terminal and retry nothing.
        # Ending the drive leaves the step exactly where the host's durable records put it.
        raise
    except StepNotApplicable as exc:
        return _skip_step(store, run, step_id, step.type, str(exc))
    except StepExecutionError as exc:
        return _fail_step(store, run, step_id, step.type, str(exc))
    except Exception as exc:
        store.rollback()
        if unexpected_is_unknown:
            if isinstance(exc, LeaseLost):
                raise
            raise StepOutcomeUnknown(
                f"step {step_id!r} raised an undeclared exception; its outcome is unknown "
                f"({_short_error(exc)})"
            ) from exc
        return _fail_step(store, run, step_id, step.type, _short_error(exc))

    fresh_step = store.set_step_state(
        step_id, "completed", error=None, output_refs=output_refs or None
    )
    store.append_event(
        run.id,
        contracts.STEP_COMPLETED,
        step_id=step_id,
        payload={"type": fresh_step.type, **(output_refs or {})},
    )
    return fresh_step


class _Control(Enum):
    """What the main loop does after an objective-mode decision or action."""

    CONTINUE = "continue"
    COMPLETE = "complete"
    STOP = "stop"


class _DispatchChanged(Exception):
    """The approved generation no longer describes the next invocation."""


class _HostCallbackFailed(Exception):
    """An objective-host seam raised after the drive started: the drive pauses with
    ``host_error`` naming the callback."""

    def __init__(self, callback: str, error: Exception) -> None:
        super().__init__(f"the host's {callback} callback failed ({_short_error(error)})")
        self.callback = callback
        self.error = error


class _FencedStore[RunT: RunView, StepT: StepView, ContextT]:
    """The store an objective drive writes through: every write is preceded by a lease check,
    so a lost lease means no further write. Reads pass straight through."""

    def __init__(self, store: RunStore[RunT, StepT, ContextT], check: Callable[[], None]) -> None:
        self._store = store
        self._check = check

    @property
    def handler_context(self) -> ContextT:
        return self._store.handler_context

    def get_run(self, run_id: HostId) -> RunT | None:
        return self._store.get_run(run_id)

    def get_steps(self, run_id: HostId) -> list[StepT]:
        return self._store.get_steps(run_id)

    def get_step(self, step_id: HostId) -> StepT | None:
        return self._store.get_step(step_id)

    def set_run_status(self, run: RunT, status: str) -> RunT:
        self._check()
        return self._store.set_run_status(run, status)

    def set_step_state(
        self,
        step_id: HostId,
        status: str,
        *,
        error: str | None | UnsetType = UNSET,
        output_refs: OutputRefs | None | UnsetType = UNSET,
    ) -> StepT:
        self._check()
        return self._store.set_step_state(step_id, status, error=error, output_refs=output_refs)

    def rollback(self) -> None:
        self._store.rollback()

    def append_event(
        self,
        run_id: HostId,
        type: str,
        *,
        step_id: HostId | None = None,
        payload: dict[str, Any] | None = None,
        commit: bool = True,
    ) -> object:
        self._check()
        return self._store.append_event(
            run_id, type, step_id=step_id, payload=payload, commit=commit
        )

    def next_sequence(self, run_id: HostId) -> int:
        return self._store.next_sequence(run_id)

    def drained_events(self, run_id: HostId, after_sequence: int) -> list[EventPayload]:
        return self._store.drained_events(run_id, after_sequence)


class _ObjectiveDrive[RunT: RunView, StepT: StepView, ContextT, ProfileT]:
    """The objective-mode halves of the loop: deciding and acting under a mandate.

    Loop state that must survive a resume — decision count, last progress signature, how many
    signatures in a row were unchanged, consecutive rejected finishes, which actions already ran
    under which signature, which actions were retried, and the digests each ask or admission was
    bound to — is restored once per drive from the run's own events and step log. The decider is
    always asked afresh.
    """

    def __init__(
        self,
        store: RunStore[RunT, StepT, ContextT],
        registry: ToolRegistry[ContextT, RunT, StepT, ProfileT],
        decider: Decider[RunT, StepT],
        host: ObjectiveHost[RunT, StepT],
        catalog: ActionCatalog,
        profile: ProfileT,
    ) -> None:
        self.reader = store
        self.store: _FencedStore[RunT, StepT, ContextT] = _FencedStore(store, host.check_lease)
        self.registry = registry
        self.decider = decider
        self.host = host
        self.catalog = catalog
        self.profile = profile
        self.decisions = 0
        self.open_attempt = ""
        self.legacy_gap = False
        self.strategy = ""
        self.recovery_error = ""
        self.guidance_due: tuple[str, list[str]] | None = None
        self.drive_decisions = 0
        self.drive_actions = 0
        self.last_signature: str | None = None
        # Optional host evidence of changes outside actions, separate from progress: a
        # command's own metadata-only changes must not keep a stalled run alive.
        self.world: str | None = None
        # A reset must survive a pause before the next decision is journaled.
        self.world_changed = False
        self.unchanged = 0
        self.rejected_finishes = 0
        self.deferred_finishes = 0
        # Digest of each settled action's observation text, for the derived progress signature.
        self.content_digests: dict[str, str] = {}
        # Epochs of the log (see ``_advance_epochs``): step id -> epoch, the current epoch, and
        # the last event sequence numbered.
        self.epochs: dict[str, int] = {}
        self.epoch = 0
        self.epoch_seen = 0
        # Every settled outcome seen in this run (``_entry``), so a repeat opens no epoch.
        self.outcomes: set[str] = set()
        # The host's last usage report (read only when a token or cost budget is set).
        self.last_usage: Usage | None = None
        # A finish the host deferred, or accepted before an interrupted completion (id, summary):
        # once queued actions settle, ask for a fresh host verdict without a new decision.
        self.pending_finish: tuple[str, str] | None = None
        # The host's reason for not accepting the last finish, shown to the decider next.
        self.finish_verdict = ""
        self.ran: set[str] = set()
        # The reflection turn (``DecisionContext.reflection``): whether the current stall already
        # had one (a further stall pauses), the one owed to the next decision, and the actions
        # the engine did not run because they repeated what already ran (they change nothing and
        # are left out of the progress signature).
        self.reflected = False
        self.reflect_next = ""
        self.unrun: set[str] = set()
        # The digests of every action that ran in this run (any signature): a reflection turn
        # that proposes only those again pauses at once, without running them.
        self.ran_digests: set[str] = set()
        # Empty listings the decider has seen, by action digest: whether the world has held still
        # since before the read, as far as the host could tell. Any observed change, guidance and
        # a new drive end the hold; without fingerprints there is no entry (``_repeats``).
        self.empty_listings: dict[str, bool] = {}
        # Dict insertion order is the publication order. A proposal ID belongs to one
        # decision only. A durable settlement must never become pending again.
        self.proposed: dict[str, tuple[str, str]] = {}
        self.settled: dict[str, str] = {}
        self.published_batch = False
        self.retried: set[str] = set()
        self.retried_this_drive: set[str] = set()
        self.bindings: dict[str, tuple[str, str]] = {}
        self.prerequisites: dict[str, tuple[str, ...]] = {}
        self.superseded: list[HostId] = []
        # Steps guidance superseded: never evaluated or dispatched again, whatever status a host
        # later writes on them.
        self.closed: dict[str, str] = {}
        # What the log says about each step's current generation: ``started`` (dispatched and
        # neither settled nor reset since: re-parked after a prepare, it holds a prepared effect)
        # or ``unknown`` (its outcome was left unknown, so whatever the host resolved it to, the
        # log cannot tell whether it prepared anything). A retry or a settled outcome clears it.
        self.generation: dict[str, str] = {}
        # The sequence of the last recorded decision: what settled after it is reported to the
        # decider as its observations.
        self.decided_through = 0

    # --- setup --------------------------------------------------------------------------

    def preflight(self, run: RunT) -> None:
        """Before the drive writes anything: the lease, the host's mandate (which also proves the
        host speaks the objective protocol) and the loop state from the run's own records."""
        self.host.check_lease()
        self._effective(run)
        self.host.check_lease()
        strategy = type(self.decider)
        key = getattr(self.decider, "recovery_key", None)
        try:
            binding = key(run.id) if callable(key) else key
        except OSError:
            self.recovery_error = (
                "Could not read the strategy checkpoint. Restore access and resume."
            )
            return
        except (DecisionFailed, ValueError, TypeError):
            self.recovery_error = (
                "Incompatible strategy checkpoint. Restore a compatible checkpoint."
            )
            return
        identity = binding or f"{strategy.__module__}.{strategy.__qualname__}"
        if not isinstance(identity, str):
            self.recovery_error = "The strategy recovery key must be a stable string."
            return
        self.strategy = hashlib.sha256(identity.encode()).hexdigest()
        steps = self.reader.get_steps(run.id)
        by_id = {str(s.id): s for s in steps}
        for event in self.reader.drained_events(run.id, 0):
            payload = event.get("payload_json") or event.get("payload") or {}
            if not isinstance(payload, dict):
                continue
            kind = event.get("type")
            if (
                kind in (contracts.DECISION_MADE, contracts.RUN_PAUSED)
                and "world_fingerprint" in payload
            ):
                world = payload["world_fingerprint"]
                self.world = world if isinstance(world, str) else None
                if kind == contracts.RUN_PAUSED and payload.get("world_changed") is True:
                    self._reset_stall()
            step_id = event.get("agent_step_id")
            if is_decision_attempt(kind, payload):
                self.decisions += 1
            if kind == contracts.DECISION_STARTED:
                self.legacy_gap = False
                self.pending_finish = None
                self.open_attempt = payload.get("attempt_id", "")
                if (
                    payload.get("version") != 1
                    or payload.get("strategy") != self.strategy
                    or payload.get("iteration") != self.decisions
                    or not self.open_attempt
                ):
                    self.recovery_error = (
                        "Incompatible strategy, settings or decision journal. Restore the original "
                        "strategy and journal or start a new run."
                    )
                    return
            elif kind in (contracts.DECISION_MADE, contracts.FINISH_REQUESTED):
                if payload.get("reverified") is not True:
                    if payload.get("attempt_id", "") != self.open_attempt:
                        self.recovery_error = "Unmatched decision attempt. Restore the run journal."
                        return
                    self.legacy_gap = False
                    ids = payload.get("guidance_ids")
                    if ids:
                        self.guidance_due = (payload["decision_id"], ids)
                    self.superseded.clear()
                if kind == contracts.FINISH_REQUESTED:
                    self.pending_finish = (payload["decision_id"], payload["summary"])
                    continue
                self.open_attempt = ""
                self._restore_decision(payload, by_id)
                sequence = event.get("sequence")
                # A re-verification is not a decision: what settled before it is still new to the
                # decider.
                if (
                    isinstance(sequence, int)
                    and not isinstance(sequence, bool)
                    and payload.get("reverified") is not True
                ):
                    self.decided_through = sequence
            elif kind == contracts.GUIDANCE_APPLIED:
                self.guidance_due = None
            elif (
                kind == contracts.RUN_PAUSED
                and not self.open_attempt
                and payload.get("reason_code") == PAUSE_DECISION_UNOBSERVED
            ):
                self.legacy_gap = True
            elif kind == contracts.RUN_PAUSED and payload.get("reason_code") == (
                PAUSE_OUTCOME_UNKNOWN
            ):
                paused_step = payload.get("step_id")
                if isinstance(paused_step, str):
                    self.generation[paused_step] = _GENERATION_UNKNOWN
            elif step_id is None:
                continue
            elif kind == contracts.ACTION_RETRIED:
                key = str(step_id)
                self.retried.add(key)
                self.generation.pop(key, None)
                # A later read generation may itself have been interrupted. Legacy
                # retry events have no payload. Trust the original published row
                # and the catalog, never a claimed type or a retry marker alone.
                row = by_id.get(key)
                if (
                    key in self.settled
                    and key in self.proposed
                    and row is not None
                    and row.status == "running"
                    and payload.get("type", row.type) == row.type
                    and payload.get("reason_code", "outcome_unknown") == "outcome_unknown"
                    and self._bound_row(row)
                    and self._is_read(descriptor := self.catalog.get(row.type))
                    and self._replay_safe(descriptor, policies.step_arguments(row))
                ):
                    self.settled.pop(key)
            elif kind == contracts.STEP_STARTED:
                self.generation[str(step_id)] = _GENERATION_STARTED
            elif kind in (contracts.STEP_COMPLETED, contracts.STEP_FAILED):
                self.settled[str(step_id)] = _SETTLED_EVENTS[kind]
                self.generation.pop(str(step_id), None)
            elif kind in (contracts.STEP_SKIPPED, contracts.MANDATE_REFUSED):
                reason = payload.get("reason_code")
                self.closed[str(step_id)] = reason if isinstance(reason, str) else ""
                self.bindings.pop(str(step_id), None)
                if payload.get("reason_code") == REASON_NOT_RUN_REPEATED:
                    self.unrun.add(str(step_id))
                elif payload.get("reason_code") == SUPERSEDED_BY_GUIDANCE:
                    self.superseded.append(step_id)
            elif str(step_id) not in self.closed and (
                kind == contracts.MANDATE_ASKED
                or (kind == contracts.APPROVAL_GRANTED and payload.get("policy") == "mandate")
            ):
                bound = (payload.get("mandate_digest"), payload.get("action_digest"))
                if all(isinstance(part, str) for part in bound):
                    self.bindings[str(step_id)] = (str(bound[0]), str(bound[1]))

        if self.recovery_error:
            return
        if not self._matches_publication(steps, recovery=True):
            self.recovery_error = "Saved actions differ from the ordered decision journal. Restore the complete batch."
            return
        # This drive is an epoch of its own: the world may have changed since the last one.
        self._advance_epochs(run, steps)
        self.epoch += 1

    def reconcile(self, run: RunT) -> bool:
        """Resolve the journal before the loop drains even one pending row. Only a settled
        queue can start a decision. A cut before publication leaves its new rows inert."""
        if self.recovery_error:
            self._pause(run, PAUSE_DECIDER_FAILED, self.recovery_error)
            return False
        if self.guidance_due:
            try:
                decision_id, ids = self.guidance_due
                pending = {item.id for item in self._guidance(run)}
                self._acknowledge(run, decision_id, ids, pending=pending)
            except _HostCallbackFailed as failed:
                self._host_error(run, failed)
                return False
        for step in self.reader.get_steps(run.id):
            if step.status not in _NOT_STARTED:
                continue  # in particular a running action still belongs to the outcome ledger
            key = str(step.id)
            origin = getattr(step, "origin", None)
            if key in self.unrun or key in self.closed:
                self._restore_closed(run, step)
            elif key in self.proposed or origin in ("host", "check"):
                continue
            elif self.open_attempt and self.pending_finish is None and origin in (None, "decider"):
                # Under the single-writer contract an untagged row in this interval can
                # only come from the proposal sink. Never discard a different named origin.
                self._close(
                    run,
                    step,
                    PAUSE_DECISION_UNOBSERVED,
                    "Skipped an unpublished proposal from an interrupted decision.",
                )
            elif (
                self.legacy_gap or origin == "decider" or (self.open_attempt and origin is not None)
            ):
                self._pause(
                    run,
                    PAUSE_DECISION_UNOBSERVED,
                    "Unattributed proposal. Reconcile the journal or start a new run.",
                )
                return False
        return True

    def _acknowledge(
        self, run: RunT, decision_id: str, ids: list[str], *, pending: set[str] | None = None
    ) -> None:
        remaining = ids if pending is None else [key for key in ids if key in pending]
        if remaining:
            self._call(
                "guidance_applied", lambda: self.host.guidance_applied(run, remaining, decision_id)
            )
        self.store.append_event(
            run.id,
            contracts.GUIDANCE_APPLIED,
            payload={"guidance_ids": ids, "decision_id": decision_id},
        )
        self.ran.clear()

    def _restore_decision(self, payload: dict[str, Any], steps: Mapping[str, StepT]) -> None:
        if payload.get("world_changed") is True:
            self._reset_stall()
        verdict = payload.get("verdict")
        self.finish_verdict = verdict if isinstance(verdict, str) else ""
        if payload.get("reverified") is True:
            if payload.get("kind") != FINISH or any(
                key in payload
                for key in ("action_ids", "action_digests", "action_types", "dependencies_v1")
            ):
                self.recovery_error = (
                    "Invalid finish verification record. Restore the decision journal."
                )
                return
            # The host's verdict on a finish the engine asked again: not a decision.
            if payload.get("deferred") is True:
                self.deferred_finishes += 1
            elif payload.get("accepted") is True:
                # The drive may have stopped after this event but before RUN_COMPLETED.
                # Keep the finish to verify against fresh evidence on resume, not a new
                # model decision or an assumption that the old acceptance still holds.
                self.rejected_finishes = self.deferred_finishes = 0
            else:
                self.pending_finish = None
                if payload.get("accepted") is False:
                    self.rejected_finishes += 1
                    self.deferred_finishes = 0
            return
        self.pending_finish = None
        if payload.get("kind") == FINISH and (
            payload.get("deferred") is True or payload.get("accepted") is True
        ):
            summary = payload.get("summary")
            self.pending_finish = (
                str(payload.get("decision_id", "")),
                summary if isinstance(summary, str) else "",
            )
        guided = payload.get("guidance_applied") is True
        if guided:
            self.ran.clear()
        self.published_batch = payload.get("kind") == ACT and "attempt_id" in payload
        signature = payload.get("signature")
        if isinstance(signature, str):
            self.last_signature = signature
        elif (
            payload.get("kind") == ACT
            and payload.get("repeated") is True
            and "signature" not in payload
            and "attempt_id" not in payload
            and "dependencies_v1" not in payload
        ):
            # Older hosts journaled rejected repeats without a signature. Their
            # IDs can only close the matching rows, never authorize dispatch.
            signature = ""
        if self.published_batch or any(
            key in payload
            for key in ("action_ids", "action_digests", "action_types", "dependencies_v1")
        ):
            ids, digests = payload.get("action_ids"), payload.get("action_digests")
            types = payload.get("action_types")
            if (
                not isinstance(signature, str)
                or not isinstance(ids, list)
                or not isinstance(digests, list)
                or len(ids) != len(digests)
                or any(not isinstance(key, str) or not key or key in self.proposed for key in ids)
                or len(set(ids)) != len(ids)
                or any(not isinstance(value, str) or not value for value in digests)
                or (ids and payload.get("kind", ACT) != ACT)
                or (
                    "action_types" in payload
                    and (
                        not isinstance(types, list)
                        or len(types) != len(ids)
                        or any(
                            not isinstance(label, str)
                            or (key in steps and label != steps[key].type)
                            for key, label in zip(ids, types, strict=True)
                        )
                    )
                )
            ):
                self.recovery_error = (
                    "Invalid action publication. Restore the complete decision journal."
                )
                return
            if "dependencies_v1" in payload:
                try:
                    edges = dependencies.decode(ids, payload["dependencies_v1"])
                except ValueError:
                    self.recovery_error = "Incomplete dependency journal."
                    return
                self.prerequisites.update(zip(ids, edges, strict=True))
            for action_id, digest in zip(ids, digests, strict=True):
                self.proposed[str(action_id)] = (signature, digest)
                step = steps.get(str(action_id))
                if step is not None and step.status in ("completed", "failed"):
                    self.ran.add(f"{signature}|{digest}")
                    self.ran_digests.add(digest)
                    # As when it ran: a later result replaces what an earlier one said.
                    self.empty_listings.pop(digest, None)
                    refs = getattr(step, "output_refs", None)
                    if isinstance(payload.get("world_fingerprint"), str) and (
                        empty_workspace_listing(self.catalog.get(step.type), step.status, refs)
                    ):
                        self.empty_listings[digest] = False
        unchanged = payload.get("unchanged")
        self.unchanged = unchanged if isinstance(unchanged, int) else 0
        # The reflection state as the drive had it: progress or guidance clears it, a reflection
        # turn sets it, and repeated actions the engine did not run owe the next decision a
        # reflection unless the stall already had one (then the drive paused). A reflection
        # owed and not yet given when the drive stopped is given on resume.
        if guided or (self.unchanged == 0 and not payload.get("reflection")):
            self.reflected = False
        if payload.get("reflection"):
            self.reflected = True
        repeated = payload.get("repeated") is True
        if repeated:
            rejected = payload.get("action_ids")
            if not isinstance(rejected, list) or not rejected:
                self.recovery_error = "Missing repeated proposal identities. Restore the journal."
                return
            self.unrun.update(str(key) for key in rejected)
        self.reflect_next = PAUSE_REPEATED_ACTION if repeated and not self.reflected else ""
        if repeated:
            self.reflected = True
        if payload.get("kind") == FINISH and payload.get("deferred") is True:
            self.deferred_finishes += 1
        elif payload.get("kind") == FINISH and payload.get("accepted") is False:
            self.rejected_finishes += 1
            self.deferred_finishes = 0
        else:
            self.rejected_finishes = self.deferred_finishes = 0

    def _effective(self, run: RunT) -> Mandate:
        """The host's mandate capped by the run's stored approval policy (read fresh)."""
        return self.host.mandate(run).effective(getattr(run, "approval_policy", None))

    # --- host seams ---------------------------------------------------------------------

    def _call[T](self, callback: str, call: Callable[[], T]) -> T:
        """One objective-host seam call: the lease first; a lost lease and a refused admission
        pass through; any other exception pauses the drive with ``host_error``."""
        self.host.check_lease()
        try:
            return call()
        except (LeaseLost, AdmissionRefused):
            raise
        except Exception as exc:
            raise _HostCallbackFailed(callback, exc) from exc

    def _mandate(self, run: RunT) -> Mandate:
        return self._call("mandate", lambda: self._effective(run))

    def _guidance(self, run: RunT) -> tuple[Guidance, ...]:
        return self._call("guidance", lambda: tuple(self.host.pending_guidance(run)))

    def _resolve_claims(self, run: RunT, step: StepT) -> ResourceClaims | None:
        """The host's claims for an indirect write, resolved afresh before every dispatch. A host
        without the seam cannot establish them, so the action asks."""
        resolver = getattr(self.host, "resolve_claims", None)
        if resolver is None:
            return None

        def call() -> ResourceClaims | None:
            claims = resolver(run, step)
            if claims is not None and not isinstance(claims, ResourceClaims):
                raise TypeError("resolve_claims must return ResourceClaims or None")
            return claims

        return self._call("resolve_claims", call)

    def _newly_persisted(self, held: Sequence[StepT], actions: Sequence[StepT]) -> bool:
        """Publish only a complete, ordered batch of fresh pending actions."""
        ids = {str(action.id) for action in actions}
        return len(held) == len(ids) == len(actions) and all(
            row.status == "pending"
            and str(row.id) == str(action.id)
            and str(row.id) not in self.proposed
            and action_digest(row.type, policies.step_arguments(row))
            == action_digest(action.type, policies.step_arguments(action))
            for row, action in zip(held, actions, strict=True)
        )

    def _signature(self, run: RunT, steps: Sequence[StepT]) -> str:
        """The host's progress signature, or — when it reports none — one derived from the log:
        the distinct actions that settled, with their outcomes, so new observations count as
        progress and an identical repeat does not."""
        reported = self._call("progress", lambda: self.host.progress_signature(run))
        if reported is None:
            return self._derived_signature(run, steps)
        if not isinstance(reported, ProgressSignature):
            raise _HostCallbackFailed(
                "progress", TypeError("progress_signature must return ProgressSignature or None")
            )
        return reported.digest()

    def _world(self, run: RunT) -> str | None:
        """Optional, host-computed world evidence. No seam or no fingerprint keeps the
        existing outcome-based stall behavior; a bad seam is a host error."""
        probe = getattr(self.host, "world_fingerprint", None)
        if probe is None:
            return None

        def call() -> str | None:
            value = probe(run)
            if value is not None and (not isinstance(value, str) or not value):
                raise TypeError("world_fingerprint must return a nonempty str or None")
            return value

        return self._call("world_fingerprint", call)

    def _reset_stall(self) -> None:
        self.last_signature = None
        self.unchanged = 0
        self.reflected = False
        self.reflect_next = ""
        self.ran.clear()
        self.ran_digests.clear()

    def _sample_world(self, run: RunT) -> bool:
        """Take a fresh fingerprint; whether it is known to differ from the last one."""
        before, self.world = self.world, self._world(run)
        if before is None or self.world is None:
            self.empty_listings.clear()
            return False
        if before != self.world:
            self._release_listings()
        return before != self.world

    def _release_listings(self) -> None:
        self.empty_listings = dict.fromkeys(self.empty_listings, False)

    def _refresh_world(self, run: RunT) -> bool:
        changed = self._sample_world(run)
        if changed:
            self._reset_stall()
            self.world_changed = True
        return changed

    def _world_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {}
        if hasattr(self.host, "world_fingerprint"):
            payload["world_fingerprint"] = self.world
        if self.world_changed:
            payload["world_changed"] = True
        return payload

    def _repeats(self, digests: Sequence[str], ran: Callable[[str], bool]) -> bool:
        """Whether every proposed action repeats one that ran. World evidence decides for an
        empty listing, whatever the progress signature did; ``ran`` decides for the rest."""
        return bool(digests) and all(
            ran(digest) if self.world is None else self.empty_listings.get(digest, ran(digest))
            for digest in digests
        )

    def _derived_signature(self, run: RunT, steps: Sequence[StepT]) -> str:
        """The set of distinct settled actions: type, arguments, outcome, output references
        **without** the fresh observation reference (:data:`OBSERVATION_REF`, new on every run of
        an action), and a digest of what the action observed (the host's ``observation_text``).
        Reading an unchanged file again is therefore no progress; reading new content is. A read
        also carries the epoch it was observed in (:meth:`_advance_epochs`): reading the same
        content after something really changed is new information. Any other action never does:
        repeating it with the same outcome is no progress, whatever happened in between."""
        self._advance_epochs(run, steps)
        seen: set[str] = set()
        # An action the engine did not run, or one a host names a repeat of an identical earlier
        # action on an unchanged world (``repeat_of``), adds no outcome of its own: the repeat
        # counts as no progress whatever it reported.
        settled = (
            each
            for each in steps
            if each.status in _SETTLED_OBJECTIVE
            and str(each.id) not in self.unrun
            and not _repeats_earlier(each)
        )
        for step in settled:
            entry = self._entry(run, step)
            if self._observes(step):
                entry.append(self.epochs.get(str(step.id), 0))
            seen.add(json.dumps(entry, sort_keys=True, default=str))
        return "log:" + hashlib.sha256(json.dumps(sorted(seen)).encode("utf-8")).hexdigest()

    def _entry(self, run: RunT, step: StepT) -> list[Any]:
        """One settled action's outcome: type, arguments digest, status, output references
        without the fresh observation reference and the host's fingerprint of the world after
        it, and the digest of what it observed."""
        refs = getattr(step, "output_refs", None)
        kept = (
            {key: value for key, value in refs.items() if key not in _NOT_OUTCOME}
            if isinstance(refs, dict)
            else refs
        )
        arguments = policies.step_arguments(step)
        identity: Any = action_digest(step.type, arguments)
        empty = empty_workspace_search(
            self.catalog.get(step.type), step.status, refs if isinstance(refs, dict) else None
        )
        if empty and isinstance(arguments, Mapping) and isinstance(arguments.get("pattern"), str):
            # Only outcome bookkeeping uses this identity. Admissions, approvals and repeat
            # dispatch checks still bind the exact action and its original arguments.
            scope = {key: value for key, value in arguments.items() if key != "pattern"}
            scope.setdefault("path", ".")
            scope.setdefault("glob", "*")
            identity = "empty_workspace_search:" + action_digest(step.type, scope)
        else:
            empty = False
        return [
            step.type,
            identity,
            step.status,
            kept,
            # Query echoes in diagnostic text cannot turn certified zero hits into new data.
            "" if empty else self._content_digest(run, step),
        ]

    def _observes(self, step: StepT) -> bool:
        """A read that ran (fixed L0, ``read`` capability, not skipped): what it shows depends
        on the world, so the same content read in a later epoch is new information."""
        descriptor = self.catalog.get(step.type)
        return (
            step.status != "skipped"
            and descriptor is not None
            and descriptor.capability == READ
            and _fixed_l0(descriptor)
        )

    def _changes_world(self, step: StepT) -> bool:
        """Whether a settled action may have changed what a read shows: never a skip or a
        refusal, never a fixed-L0 action, never a command that reports it changed nothing
        (``workspace_changed: listed`` with no file changed, deleted or changed directly)."""
        if step.status == "skipped":
            return False
        descriptor = self.catalog.get(step.type)
        if descriptor is not None and _fixed_l0(descriptor):
            return False
        refs = getattr(step, "output_refs", None)
        return not (
            isinstance(refs, dict)
            and refs.get(WORKSPACE_CHANGED) == "listed"
            and refs.get("changed_count") == 0
            and refs.get("deleted_count") == 0
            and refs.get("direct_count", 0) == 0
        )

    def _advance_epochs(self, run: RunT, steps: Sequence[StepT]) -> None:
        """Number the epochs of the log. A new one begins only when something really changed:
        an action that may change the world settled with an outcome this run had not seen
        before (repeating a write, an edit or a command with the same outcome opens none), a
        pause or an ask (a member or time may intervene), and the start of every drive."""
        by_id = {str(step.id): step for step in steps}
        for event in self.reader.drained_events(run.id, self.epoch_seen):
            sequence = event.get("sequence")
            if isinstance(sequence, int) and not isinstance(sequence, bool):
                self.epoch_seen = max(self.epoch_seen, sequence)
            kind, step_id = event.get("type"), event.get("agent_step_id")
            if kind in _SETTLED_EVENTS and step_id is not None:
                self.epochs[str(step_id)] = self.epoch
                step = by_id.get(str(step_id))
                if step is None or step.status not in _SETTLED_OBJECTIVE:
                    continue
                outcome = json.dumps(self._entry(run, step), sort_keys=True, default=str)
                new = outcome not in self.outcomes
                self.outcomes.add(outcome)
                if new and self._changes_world(step):
                    self.epoch += 1
            elif kind in (contracts.RUN_PAUSED, contracts.MANDATE_ASKED):
                self.epoch += 1

    def _content_digest(self, run: RunT, step: StepT) -> str:
        """The digest of a settled action's observation text (cached: it never changes)."""
        key = str(step.id)
        if key not in self.content_digests:
            source = getattr(self.host, "observation_text", None)
            text = None
            if source is not None:
                text = self._call("observation_text", _bound(_checked_text, source, run, step))
            # ``surrogatepass``: host text may hold a lone surrogate (an undecodable file name,
            # say); the engine's own bookkeeping never raises on it.
            self.content_digests[key] = (
                hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest() if text else ""
            )
        return self.content_digests[key]

    def _observations(self, run: RunT, steps: Sequence[StepT]) -> tuple[Observation, ...]:
        """What every action settled since the last recorded decision produced, in the order the
        log settled them, rebuilt from the log so a resumed drive loses none."""
        settled: dict[str, dict[str, str]] = {}
        for event in self.reader.drained_events(run.id, self.decided_through):
            step_id = event.get("agent_step_id")
            kind = event.get("type")
            if step_id is None:
                continue
            payload = event.get("payload_json") or event.get("payload") or {}
            if not isinstance(payload, dict):
                payload = {}
            key = str(step_id)
            if kind in _SETTLED_EVENTS:
                entry = settled.pop(key, {})
                entry["status"] = _SETTLED_EVENTS[kind]
                detail = payload.get("error") if kind == contracts.STEP_FAILED else None
                if kind == contracts.STEP_SKIPPED:
                    detail = payload.get("reason")
                    code = payload.get("reason_code")
                    if isinstance(code, str):
                        entry["reason_code"] = code
                if isinstance(detail, str):
                    entry["detail"] = detail
                settled[key] = entry
            elif kind == contracts.MANDATE_REFUSED and key in settled:
                code = payload.get("reason_code")
                if isinstance(code, str):
                    settled[key]["reason_code"] = code
        by_id = {str(step.id): step for step in steps}
        source = getattr(self.host, "observation_text", None)
        found: list[Observation] = []
        for key, entry in settled.items():
            step = by_id.get(key)
            if step is None:
                continue
            refs = getattr(step, "output_refs", None)
            text = None
            if source is not None:
                text = self._call("observation_text", _bound(_checked_text, source, run, step))
            found.append(
                Observation(
                    step.id,
                    step.type,
                    entry["status"],
                    refs if isinstance(refs, dict) else None,
                    text=UntrustedText(text[:MAX_OBSERVATION_TEXT]) if text else None,
                    detail=entry.get("detail", "")[:_MAX_DETAIL_CHARS],
                    reason_code=entry.get("reason_code", ""),
                )
            )
        return tuple(found)

    def _availability(
        self, run: RunT, mandate: Mandate
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
        """The actions the decider may propose now, and the others with their reasons: a
        registered action is unavailable when the run or the mandate lacks its grant, or when the
        host's optional ``available_actions`` seam withholds it."""
        withheld: Mapping[str, str | None] = {}
        seam = getattr(self.host, "available_actions", None)
        if seam is not None:
            withheld = self._call("available_actions", lambda: _checked_availability(seam(run)))
        run_grants = policies.granted_tools(run)
        available: list[str] = []
        unavailable: list[tuple[str, str]] = []
        for descriptor in self.catalog.descriptors:
            if self.registry.resolve(descriptor.name) is None:
                continue
            grant = descriptor.grant
            reason = withheld.get(descriptor.name)
            if grant is not None and (grant not in run_grants or grant not in mandate.grants):
                unavailable.append((descriptor.name, policies.grant_missing_reason(grant)))
            elif reason:
                unavailable.append((descriptor.name, reason))
            else:
                available.append(descriptor.name)
        return tuple(available), tuple(unavailable)

    def _host_error(self, run: RunT, failed: _HostCallbackFailed) -> _Control:
        return self._pause(
            run,
            PAUSE_HOST_ERROR,
            f"The host's {failed.callback} callback failed; the run is paused.",
            {"callback": failed.callback, "error": type(failed.error).__name__},
        )

    # --- deciding -----------------------------------------------------------------------

    def decide(self, run: RunT, steps: Sequence[StepT], drive_started: float) -> _Control:
        """Stop conditions → pending guidance → one decider turn, recorded."""
        try:
            return self._decide(run, steps, drive_started)
        except _HostCallbackFailed as failed:
            return self._host_error(run, failed)

    def _reverify(self, run: RunT, decision_id: str, summary: str) -> _Control:
        """Ask the host again for its verdict on an unsettled finish, recorded on
        ``agent.decision.made`` with ``reverified`` (not counted as a decision)."""
        decision: Decision[StepT] = Decision(FINISH, decision_id, reason=summary)
        verdict = self._call(
            "finish", lambda: _checked_finish(self.host.verify_finish(run, decision))
        )
        payload: dict[str, object] = {
            "decision_id": decision_id,
            "kind": FINISH,
            "reverified": True,
            "accepted": verdict.accepted,
        }
        if verdict.deferred:
            payload["deferred"] = True
        if not verdict.accepted:
            payload["verdict"] = verdict.reason[:500]
        # Not a decision: ``decided_through`` stays, so the decider still sees what settled.
        self.store.append_event(run.id, contracts.DECISION_MADE, payload=payload)
        self.finish_verdict = "" if verdict.accepted else verdict.reason[:500]
        if verdict.accepted:
            self.pending_finish = None
            return self._finish_accepted(run)
        if verdict.deferred:
            return self._count_deferral(run)
        self.pending_finish = None
        self.rejected_finishes += 1
        self.deferred_finishes = 0
        if self.rejected_finishes >= MAX_REJECTED_FINISHES:
            return self._pause(
                run,
                PAUSE_FINISH_REJECTED,
                "The decider asked to finish and the host rejected it repeatedly.",
            )
        return _Control.CONTINUE

    def _count_deferral(self, run: RunT) -> _Control:
        """One more deferred verdict in a row; a host cannot defer forever."""
        self.deferred_finishes += 1
        if self.deferred_finishes >= MAX_DEFERRED_FINISHES:
            return self._pause(
                run,
                PAUSE_FINISH_DEFERRED,
                "The host deferred verifying the finish repeatedly; the run is paused.",
            )
        return _Control.CONTINUE

    def _open_actions(self, run: RunT, steps: Sequence[StepT]) -> _Control:
        return self._pause(
            run,
            PAUSE_OPEN_ACTIONS,
            "Unsettled actions need review before the run can finish.",
            {"action_ids": [str(s.id) for s in steps[:_MAX_PAYLOAD_IDS]]},
        )

    def _finish_accepted(self, run: RunT) -> _Control:
        steps = self.reader.get_steps(run.id)
        if not self._matches_publication(steps):
            return self._pause(
                run, PAUSE_DECIDER_FAILED, "The published batch changed before completion."
            )
        pending = [s for s in steps if s.status not in _SETTLED_OBJECTIVE]
        return self._open_actions(run, pending) if pending else _Control.COMPLETE

    def _decide(self, run: RunT, steps: Sequence[StepT], drive_started: float) -> _Control:
        mandate = self._mandate(run)
        guidance = self._guidance(run) if self.pending_finish is not None else None
        if self.pending_finish is not None and not guidance:
            # Settling an existing finish spends no model decision, token or cost budget.
            # Any new work the host queues still passes through act's execution gates;
            # a rejection returns here without a pending finish and needs decision budget.
            return self._reverify(run, *self.pending_finish)
        limit = self._decision_limit(run, mandate.budgets, drive_started)
        if limit is not None:
            return self._budget_pause(run, *limit)
        signature = self._signature(run, steps)
        if guidance is None:
            guidance = self._guidance(run)
        more_guidance = len(guidance) > _MAX_PAYLOAD_IDS
        guidance = guidance[:_MAX_PAYLOAD_IDS]
        self.pending_finish = None
        self._refresh_world(run)
        # A reflection turn owed (the decider proposed again what already ran, and it was not
        # run) comes first; it is the stall's one reflection.
        reflection, self.reflect_next = self.reflect_next, ""
        if guidance:
            # Guidance is new input: it resets the stall state, so it can clear a no-progress
            # pause and lets the decider repeat an action on the member's word.
            unchanged = 0
            reflection = ""
            self.reflected = False
            self._release_listings()
        else:
            unchanged = (
                self.unchanged + 1
                if self.last_signature is not None and signature == self.last_signature
                else 0
            )
            if unchanged == 0 and not reflection:
                self.reflected = False  # progress: a later stall gets its own reflection
            if unchanged >= mandate.budgets.no_progress_limit and not reflection:
                if self.reflected:
                    return self._no_progress_pause(run, PAUSE_NO_PROGRESS, unchanged)
                # Before pausing, one reflection turn: the decider weighs what the run has
                # shown and finishes, changes approach or says what blocks it.
                reflection = PAUSE_NO_PROGRESS
        if reflection:
            self.reflected = True
        available, unavailable = self._availability(run, mandate)
        context = DecisionContext(
            run_id=run.id,
            iteration=self.decisions + 1,
            attempt_id=uuid.uuid4().hex,
            mandate_digest=mandate.digest(),
            guidance=guidance,
            signature=signature,
            unchanged_signatures=unchanged,
            executed_actions=_executed(steps),
            superseded_action_ids=tuple(self.superseded),
            observations=self._observations(run, steps),
            available_actions=available,
            unavailable_actions=unavailable,
            finish_verdict=self.finish_verdict,
            first_of_drive=self.drive_decisions == 0,
            reflection=reflection,
            mandate_summary=describe_mandate(
                mandate,
                [d for d in self.catalog.descriptors if d.name in available],
                run_grants=policies.granted_tools(run),
                enforced_budgets=self._enforced_budgets(),
            ),
        )
        self.store.append_event(
            run.id,
            contracts.DECISION_STARTED,
            payload={
                "version": 1,
                "attempt_id": context.attempt_id,
                "iteration": context.iteration,
                "strategy": self.strategy,
            },
        )
        self.decisions += 1
        self.drive_decisions += 1
        self.host.check_lease()
        try:
            decision = self.decider.decide(run, context)
        except LeaseLost:
            raise
        except DeciderBudgetExhausted as exhausted:
            return self._budget_pause(
                run, PAUSE_BUDGET, str(exhausted.limit), str(exhausted.reason)[:500]
            )
        except DecisionFailed as failed:
            # What failed last (a parser's error, say), bounded and neutralized: model text
            # inside it reaches people only as a short excerpt.
            return self._pause(
                run,
                PAUSE_DECIDER_FAILED,
                "The decider could not decide; the run is paused.",
                {"detail": _bounded_detail(str(failed))},
            )
        except DecisionOutcomeUnknown:
            return self._pause(
                run,
                PAUSE_DECISION_UNOBSERVED,
                "Decision interrupted. Unpublished proposals will be skipped on resume.",
            )
        except Exception:  # noqa: BLE001 - a decider bug pauses the run, it never hangs it
            return self._pause(
                run, PAUSE_DECIDER_ERROR, "The decider raised an unexpected error; paused."
            )
        self.host.check_lease()
        current = self.store.get_run(run.id)
        if current is None or current.status in TERMINAL_RUN_STATUSES:
            return _Control.STOP
        if decision.kind not in DECISION_KINDS:
            return self._pause(
                run, PAUSE_DECIDER_FAILED, "The decider returned an unrecognized decision."
            )
        if decision_problem(decision.kind, decision.actions) is not None:
            # The same rule as the Decision type and the wire parser, for a decider that
            # bypassed both: only ``act`` carries actions.
            return self._pause(
                run, PAUSE_DECIDER_FAILED, "A finish or blocked decision carried actions; paused."
            )
        held = [
            s
            for s in self.reader.get_steps(run.id)
            if s.status not in _SETTLED_OBJECTIVE and str(s.id) not in self.closed
        ]
        if held and not decision.actions:
            return self._open_actions(run, held)
        edges = getattr(decision, "dependencies_v1", None)
        if (
            not self._newly_persisted(held, decision.actions)
            or not dependencies.matches(held, edges)
            or not dependencies.matches(decision.actions, edges)
        ):
            # Every proposed action must be a new pending row the host persisted (a proposal
            # sink's work), never an existing step or one the store does not hold.
            return self._pause(
                run,
                PAUSE_UNPERSISTED_ACTIONS,
                "Expected the exact ordered batch of new pending actions.",
            )
        self.superseded = []
        # The workspace can also change while the decider is waiting for its model. Check
        # again before closing any newly proposed action as a repeat of an earlier world.
        if self._refresh_world(run):
            unchanged, reflection = 0, ""
        digests = [action_digest(a.type, policies.step_arguments(a)) for a in decision.actions]
        repeated = not guidance and self._repeats(digests, lambda d: f"{signature}|{d}" in self.ran)
        # A reflection turn answered only with actions that already ran (whatever changed in
        # between) is a repeat too: the reflection was the stall's one more chance.
        repeated = repeated or (
            bool(reflection) and self._repeats(digests, self.ran_digests.__contains__)
        )
        payload: dict[str, object] = {
            "decision_id": decision.decision_id,
            "attempt_id": context.attempt_id,
            "iteration": context.iteration,
            "kind": decision.kind,
            "action_ids": [str(a.id) for a in decision.actions],
            "action_types": [a.type for a in decision.actions],
            "action_digests": digests,
            "signature": signature,
            "unchanged": unchanged,
            "independent": decision.independent,
            "guidance_applied": bool(guidance),
            **self._world_payload(),
        }
        if edges is not None:
            payload["dependencies_v1"] = [list(row) for row in edges]
            self.prerequisites.update(
                zip((str(a.id) for a in decision.actions), edges, strict=True)
            )
        if guidance:
            payload["guidance_ids"] = [item.id for item in guidance]
        if reflection:
            payload["reflection"] = reflection
        if decision.kind == ACT and repeated:
            payload["repeated"] = True
        rationale = getattr(decision, "rationale", "")
        if isinstance(rationale, str) and rationale.strip():
            payload["rationale"] = rationale.strip()[:MAX_RATIONALE_CHARS]
        accepted = deferred = False
        if decision.kind == FINISH and more_guidance:
            # Do not solicit a verdict on a claim that predates outstanding member input.
            payload["guidance_pending"] = True
            self.finish_verdict = ""
            self.rejected_finishes = self.deferred_finishes = 0
        elif decision.kind == FINISH:
            # Verification may itself queue work. Journal the claim before entering the host.
            payload["summary"] = decision.reason[:500]
            claim = {key: payload[key] for key in ("attempt_id", "decision_id", "summary")}
            if guidance:
                claim["guidance_ids"] = payload["guidance_ids"]
            self.store.append_event(run.id, contracts.FINISH_REQUESTED, payload=claim)
            verdict = self._call(
                "finish", lambda: _checked_finish(self.host.verify_finish(run, decision))
            )
            accepted, deferred = verdict.accepted, verdict.deferred
            payload["accepted"] = accepted
            if deferred:
                payload["deferred"] = True
            if not accepted:
                payload["verdict"] = verdict.reason[:500]
            self.finish_verdict = "" if accepted else verdict.reason[:500]
            self.pending_finish = (
                (decision.decision_id, decision.reason[:500]) if deferred else None
            )
        else:
            self.finish_verdict = ""
        self.store.append_event(run.id, contracts.DECISION_MADE, payload=payload)
        self.published_batch = decision.kind == ACT
        self.open_attempt = ""
        self.world_changed = False
        self.decided_through = self.reader.next_sequence(run.id) - 1
        if guidance:
            self._acknowledge(run, decision.decision_id, [item.id for item in guidance])
        self.last_signature = signature
        self.unchanged = unchanged
        for action, digest in zip(decision.actions, digests, strict=True):
            self.proposed[str(action.id)] = (signature, digest)
        if decision.kind == ACT:
            self.rejected_finishes = self.deferred_finishes = 0
            if not decision.actions:
                return self._pause(
                    run, PAUSE_NO_ACTION, "The decider proposed no action and did not finish."
                )
            if repeated:
                # Actions that already ran with nothing changed since are never run again: they
                # are closed (skipped) whether the run pauses now or reflects first.
                self._not_run(run, decision.actions)
                if self.reflected:
                    return self._no_progress_pause(run, PAUSE_REPEATED_ACTION, unchanged)
                # The stall's one reflection: the next decision is asked to reflect instead.
                self.reflected = True
                self.reflect_next = PAUSE_REPEATED_ACTION
            return _Control.CONTINUE
        if decision.kind == FINISH:
            if more_guidance:
                return _Control.CONTINUE
            if accepted:
                # Never complete over proposed actions that have not run (for example rows the
                # host persisted with this decision): a member decides what happens to them.
                return self._finish_accepted(run)
            if deferred:
                # Verification is queued (the host added the actions it needs): neither accepted
                # nor rejected, but a host cannot defer forever.
                return self._count_deferral(run)
            self.rejected_finishes += 1
            self.deferred_finishes = 0
            if self.rejected_finishes >= MAX_REJECTED_FINISHES:
                return self._pause(
                    run,
                    PAUSE_FINISH_REJECTED,
                    "The decider asked to finish and the host rejected it repeatedly.",
                )
            return _Control.CONTINUE
        assert decision.kind == BLOCKED
        self.rejected_finishes = self.deferred_finishes = 0
        extra: dict[str, object] | None = (
            {"detail": decision.reason.strip()[:500]} if decision.reason.strip() else None
        )
        return self._pause(
            run,
            PAUSE_DECIDER_BLOCKED,
            "The decider needs a member before it can continue.",
            extra,
        )

    def _enforced_budgets(self) -> tuple[str, ...]:
        """The usage budgets the host's last report lets the engine enforce."""
        usage = self.last_usage
        if usage is None:
            return ()
        return tuple(
            name
            for name, value in (("tokens", usage.tokens), ("cost", usage.cost))
            if value is not None
        )

    def _decision_limit(
        self, run: RunT, budgets: Budgets, drive_started: float
    ) -> tuple[str, str, str] | None:
        if self.drive_decisions >= ENGINE_MAX_DECISIONS_PER_DRIVE:
            return (
                PAUSE_ENGINE_CEILING,
                "engine_decisions",
                f"engine ceiling reached ({self.drive_decisions} decisions in this execution)",
            )
        wall = _wall_limit(budgets, drive_started)
        if wall is not None:
            return wall
        if budgets.max_decisions is not None and self.decisions >= budgets.max_decisions:
            return (
                PAUSE_BUDGET,
                "decisions",
                f"decision budget reached ({self.decisions}/{budgets.max_decisions} decisions)",
            )
        limit = self._usage_limit(run, budgets)
        if limit is not None:
            return limit
        # The host can know that no send is possible before we charge a strategy attempt.
        check = getattr(self.host, "decision_budget_limit", None)
        if check is not None:
            hold = self._call("decision_budget_limit", check)
            if hold is not None:
                return PAUSE_BUDGET, hold[0], hold[1]
        return None

    def _usage_limit(self, run: RunT, budgets: Budgets) -> tuple[str, str, str] | None:
        """Admit another model send only within the usage limits the host can report."""
        if budgets.max_tokens is None and budgets.max_cost is None:
            return None
        usage = self._call("usage", lambda: _checked_usage(self.host.usage(run)))
        self.last_usage = usage
        if usage is None:
            return None
        if (
            budgets.max_tokens is not None
            and usage.tokens is not None
            and usage.tokens >= budgets.max_tokens
        ):
            return (
                PAUSE_BUDGET,
                "tokens",
                f"token budget reached ({usage.tokens}/{budgets.max_tokens} tokens)",
            )
        if (
            budgets.max_cost is not None
            and usage.cost is not None
            and usage.cost >= budgets.max_cost
        ):
            return (
                PAUSE_BUDGET,
                "cost",
                f"cost budget reached ({usage.cost:.4f}/{budgets.max_cost:.4f})",
            )
        return None

    # --- acting -------------------------------------------------------------------------

    def act(self, run: RunT, step: StepT, steps: Sequence[StepT], drive_started: float) -> _Control:
        """Unknown outcome → guidance boundary → effect-level policy (permission first) → budget
        → admit → invoke → observe, for the next unfinished action in the log."""
        try:
            return self._act(run, step, steps, drive_started)
        except _HostCallbackFailed as failed:
            return self._host_error(run, failed)

    def _matches_publication(self, steps: Sequence[StepT], *, recovery: bool = False) -> bool:
        """Check the ordered journal against the queue in both directions.

        A missing row is excused only by its own durable terminal or skip event.
        Old hosts can have independent untagged work, and verification may queue
        host actions. Neither can stand in for a missing published proposal.
        """
        if not self.proposed and not self.published_batch:
            return True
        rows = {str(step.id): step for step in steps}
        if len(rows) != len(steps):
            return False
        if (
            self.published_batch
            and not self.open_attempt
            and any(
                key not in self.proposed
                and key not in self.closed
                and step.status not in _SETTLED_OBJECTIVE
                and getattr(step, "origin", None) not in ("host", "check")
                for key, step in rows.items()
            )
        ):
            return False
        if [key for key in rows if key in self.proposed] != [
            key for key in self.proposed if key in rows
        ]:
            return False
        for key in self.proposed:
            if key in self.closed or key in self.unrun:
                continue
            row = rows.get(key)
            if key in self.settled:
                # Check persisted evidence once at recovery. Do not repeatedly hash
                # every completed output while draining a long queue.
                if row is not None and (
                    row.status != self.settled[key] or (recovery and not self._bound_row(row))
                ):
                    return False
                continue
            if row is None or not self._bound_row(row):
                return False
        return True

    def _bound_row(self, row: StepT) -> bool:
        key = str(row.id)
        required = self.prerequisites.get(key)
        if getattr(row, "requires_v1", None) != (None if required is None else list(required)):
            return False
        published = self.proposed.get(key)
        return published is None or published[1] == action_digest(
            row.type, policies.step_arguments(row)
        )

    def _current_inputs(
        self, run: RunT, step: StepT, steps: Sequence[StepT], mandate: Mandate
    ) -> dict[str, StepT] | None:
        required = self.prerequisites.get(str(step.id))
        if not required:
            return {}
        by_id = {str(row.id): row for row in steps}
        producers = {}
        for key in required:
            row = by_id.get(key)
            if (
                row is None
                or row.status != "completed"
                or key in self.closed
                or not self._bound_row(row)
            ):
                return None
            descriptor = self.catalog.get(row.type)
            if descriptor is None or (
                descriptor.grant is not None
                and (
                    descriptor.grant not in policies.granted_tools(run)
                    or descriptor.grant not in mandate.grants
                )
            ):
                return None
            producers[key] = row
        return producers

    def _input_references(self, step_id: HostId, steps: Sequence[StepT]) -> str:
        # Capture the observed references by value. In-process rows can be mutated
        # through shared objects. Keep this local comparison out of wire receipts.
        required = self.prerequisites.get(str(step_id))
        if not required:
            return ""
        keys = set(required)
        return action_digest(
            "input_references",
            {
                str(row.id): getattr(row, "output_refs", None)
                for row in steps
                if str(row.id) in keys
            },
        )

    def _prerequisite_digest(
        self, run: RunT, step: StepT, steps: Sequence[StepT], mandate: Mandate, digest: str
    ) -> str | None:
        required = self.prerequisites.get(str(step.id))
        if not required:
            return digest
        current = getattr(self.host, "prerequisite_version", None)
        producers = self._current_inputs(run, step, steps, mandate)
        if current is None or producers is None:
            return None
        inputs = {}
        for key, producer in producers.items():
            version = self._call(
                "prerequisite_version", _bound(_checked_text, current, run, producer)
            )
            if not isinstance(version, str) or not version.strip():
                return None
            inputs[key] = (self.proposed[key][1], version)
        return action_digest("requires_v1", {"action": digest, "inputs": inputs})

    def _current_action(
        self,
        run_id: HostId,
        step_id: HostId,
        descriptor: ActionDescriptor,
        review: bool,
        status: str,
    ) -> tuple[RunT, StepT, Sequence[StepT]]:
        # The host can return detached snapshots. Never rely on mutations being
        # visible through the objects handed to an earlier callback.
        current = self.reader.get_run(run_id)
        rows = self.reader.get_steps(run_id)
        row = next((item for item in rows if item.status not in _SETTLED_OBJECTIVE), None)
        if (
            current is None
            or current.id != run_id
            or current.status != "running"
            or row is None
            or row.id != step_id
            or row.type != descriptor.name
            or row.status != status
            or row.requires_approval != review
            or not self._matches_publication(rows)
            or not self._bound_row(row)
        ):
            raise _DispatchChanged
        return current, row, rows

    def _act(
        self, run: RunT, step: StepT, steps: Sequence[StepT], drive_started: float
    ) -> _Control:
        run_id, step_id, review = run.id, step.id, step.requires_approval
        descriptor = self.catalog.get(step.type)
        arguments = getattr(step, "arguments", None)
        if step.status == "running":
            # Every action this drive starts is settled, retried or paused before the drive moves
            # on, so a ``running`` step was left by an earlier drive: its outcome is unknown, and
            # the engine never dispatches it again on its own.
            return self._unknown_outcome(run, step, descriptor, arguments)
        if str(step.id) in self.closed:
            return self._restore_closed(run, step)
        if step.status in _NOT_STARTED and self._guidance(run):
            # Guidance is taken at the next action boundary, never mid-action: every action that
            # has not started — pending, parked on an ask, or approved — is superseded and the
            # decider is asked again with it. An approval never carries over to a re-proposal:
            # that is a new step, bound to nothing.
            self._supersede(run, steps)
            return _Control.CONTINUE
        mandate = self._mandate(run)
        if descriptor is None or self.registry.resolve(step.type) is None:
            return self._refuse(run, step, REASON_UNREGISTERED)
        # Evaluated afresh at every dispatch, an approved action included: visible arguments that
        # do not match the descriptor are refused whatever was approved, and an indirect write's
        # claims are resolved again (they are part of the action digest).
        verdict = evaluate(
            descriptor,
            arguments,
            mandate,
            run_grants=policies.granted_tools(run),
            review_mark=step.requires_approval,
            resolved_claims=self._resolve_claims(run, step) if descriptor.host_claims else None,
        )
        if verdict.decision == REFUSE:
            return self._refuse(run, step, verdict.reason_code)
        if not self._bound_row(step):
            return self._pause(run, PAUSE_UNPERSISTED_ACTIONS, "A dependency binding changed.")
        original = verdict.action_digest
        references = self._input_references(step_id, steps)
        bound = self._prerequisite_digest(run, step, steps, mandate, original)
        if bound is None:
            self._close(
                run,
                step,
                "prerequisite_unmet",
                "A required action failed, was skipped or is no longer current.",
                requires=list(self.prerequisites[str(step.id)]),
            )
            return _Control.CONTINUE
        if original != bound:
            verdict = replace(verdict, action_digest=bound)
        limit = _action_limit(mandate.budgets, steps, drive_started, self.drive_actions)
        if limit is None and descriptor.capability == MODEL:
            # A host may queue model-backed verification. It is new model work, even when
            # proposed by budget-free re-verification rather than by another decider turn.
            limit = self._usage_limit(run, mandate.budgets)
        if limit is not None:
            return self._budget_pause(run, *limit)
        if step.status in ("pending", "awaiting_approval"):
            if verdict.decision == ASK:
                return self._ask(run, step, verdict)
            if not self._admit(run, step, verdict):
                return _Control.STOP
        elif self.bindings.get(str(step.id)) != (verdict.mandate_digest, verdict.action_digest):
            # ``approved`` under another mandate or another action (changed arguments, or changed
            # host-resolved claims): evaluate it again, and ask again when it is not automatic.
            if verdict.decision == ASK:
                return self._ask(run, step, verdict)
            if not self._admit(run, step, verdict, record_state=False):
                return _Control.STOP

        def before_invoke() -> tuple[ContextT, RunT, StepT]:
            # Acquire the handler context before the final reads. A host must still
            # compare its own receipt atomically with the effect at invocation.
            context = self._call("handler_context", lambda: self.store.handler_context)
            claims = self._resolve_claims(run, step) if descriptor.host_claims else None
            inputs = self._prerequisite_digest(run, step, steps, mandate, original)
            active = self._mandate(run)
            self.host.check_lease()
            fresh, consumer, rows = self._current_action(
                run_id, step_id, descriptor, review, "running"
            )
            confirmed = evaluate(
                descriptor,
                getattr(consumer, "arguments", None),
                active.effective(fresh.approval_policy),
                run_grants=policies.granted_tools(fresh),
                review_mark=consumer.requires_approval,
                resolved_claims=claims,
            )
            if (
                inputs != bound
                or active != mandate
                or confirmed.action_digest != original
                or replace(confirmed, action_digest=bound) != verdict
                or self._current_inputs(fresh, consumer, rows, active) is None
                or references != self._input_references(step_id, rows)
            ):
                raise _DispatchChanged
            return context, fresh, consumer

        reason = "The admitted action, its inputs or authority changed before invocation. Reconcile and resume."
        try:
            run, step, steps = self._current_action(run_id, step_id, descriptor, review, "approved")
        except _DispatchChanged:
            return self._pause(run, PAUSE_UNPERSISTED_ACTIONS, reason)
        if (
            original != bound
            and self._prerequisite_digest(run, step, steps, mandate, original) != bound
        ):
            self._close(run, step, "prerequisite_unmet", "A required input changed at admission.")
            return _Control.CONTINUE
        self.host.check_lease()
        if (
            step.id != step_id
            or step.type != descriptor.name
            or step.status != "approved"
            or not self._bound_row(step)
        ):
            return self._pause(run, PAUSE_UNPERSISTED_ACTIONS, reason)
        self.drive_actions += 1
        self.generation[str(step_id)] = _GENERATION_STARTED
        try:
            ran = run_step(
                self.store,
                self.registry,
                run,
                step,
                profile=self.profile,
                unexpected_is_unknown=True,
                _before_invoke=before_invoke,
            )
        except (_DispatchChanged, _HostCallbackFailed) as exc:
            # No handler was entered. Restore only our own running marker. This
            # is neither a terminal outcome nor an automatic invocation retry.
            held = self.reader.get_step(step_id)
            if held is not None and held.id == step_id and held.status == "running":
                self.store.set_step_state(step_id, "pending")
            if isinstance(exc, _HostCallbackFailed):
                raise
            return self._pause(run, PAUSE_UNPERSISTED_ACTIONS, reason)
        except StepOutcomeUnknown:
            return self._unknown_outcome(run, step, descriptor, arguments)
        if ran.status == "awaiting_approval":
            return _Control.STOP
        proposed = self.proposed.get(str(ran.id))
        if proposed is not None and ran.status in ("completed", "failed"):
            self.ran.add(f"{proposed[0]}|{proposed[1]}")
            self.ran_digests.add(proposed[1])
        if ran.status in ("completed", "failed", "skipped"):
            self.settled[str(ran.id)] = ran.status
            self.generation.pop(str(ran.id), None)
            refs = getattr(ran, "output_refs", None)
            observation = Observation(
                ran.id, ran.type, ran.status, refs if isinstance(refs, dict) else None
            )
            self._call("observe", lambda: self.host.observe(run, ran, observation))
            # Changes during an action are its outcome, not external progress. Remember the
            # resulting world without resetting the outcome-based stall counters.
            known = self.world is not None
            changed = self._sample_world(run)
            if proposed is not None and known and self.world is not None:
                self.empty_listings.pop(proposed[1], None)
                if empty_workspace_listing(descriptor, ran.status, observation.output_refs):
                    self.empty_listings[proposed[1]] = not changed
        return _Control.CONTINUE

    @staticmethod
    def _is_read(descriptor: ActionDescriptor | None) -> bool:
        return (
            descriptor is not None
            and descriptor.capability == READ
            and descriptor.level == EffectLevel.L0
        )

    def _unknown_outcome(
        self, run: RunT, step: StepT, descriptor: ActionDescriptor | None, arguments: object
    ) -> _Control:
        """An action whose outcome was not observed: a replay-safe one is retried once per action
        (counted across drives) under a new retry generation the host opens; anything else pauses
        with ``outcome_unknown`` and stays ``running`` until the host resolves it.

        The retry is recorded before the host is asked for it, so the once-per-action rule holds
        whatever becomes of the call (it may take effect and still fail to answer)."""
        # A replay-safe L0 read is retried once per drive, so a read left unknown by a stopped
        # process runs again on every resume instead of asking a member; any other replay-safe
        # action (model reasoning, say, which costs) once per action, across drives.
        tried = self.retried_this_drive if self._is_read(descriptor) else self.retried
        if self._replay_safe(descriptor, arguments) and str(step.id) not in tried:
            self.retried.add(str(step.id))
            self.retried_this_drive.add(str(step.id))
            self.generation.pop(str(step.id), None)  # the retry generation has not started
            self.store.append_event(
                run.id,
                contracts.ACTION_RETRIED,
                step_id=step.id,
                payload={"type": step.type, "reason_code": "outcome_unknown"},
            )
            self._call("retry", lambda: self.host.retry(run, step))
            return _Control.CONTINUE
        self.generation[str(step.id)] = _GENERATION_UNKNOWN
        return self._pause(
            run,
            PAUSE_OUTCOME_UNKNOWN,
            "An action's outcome was not observed; the host must resolve it before the run "
            "continues.",
            {"step_id": str(step.id), "type": step.type},
        )

    def _admit(
        self, run: RunT, step: StepT, verdict: Verdict, *, record_state: bool = True
    ) -> bool:
        """Bind an automatic verdict on the host, then record it. ``False``: parked instead."""
        step_id = step.id
        try:
            self._call("admit", lambda: self.host.admit(run, step, verdict))
        except AdmissionRefused:
            self._ask(run, step, replace(verdict, decision=ASK, reason_code=REASON_HOST_REFUSED))
            return False
        if step.id != step_id or not self._bound_row(step):
            self._pause(run, PAUSE_UNPERSISTED_ACTIONS, "The action changed during admission.")
            return False
        if record_state:
            self.store.set_step_state(step.id, "approved")
        self.store.append_event(
            run.id,
            contracts.APPROVAL_GRANTED,
            step_id=step.id,
            payload={
                "auto": True,
                "policy": "mandate",
                "level": int(verdict.level),
                "reason_code": verdict.reason_code,
                "mandate_digest": verdict.mandate_digest,
                "action_digest": verdict.action_digest,
            },
        )
        self.bindings[str(step.id)] = (verdict.mandate_digest, verdict.action_digest)
        return True

    def _replay_safe(self, descriptor: ActionDescriptor | None, arguments: object) -> bool:
        if descriptor is None or not isinstance(arguments, Mapping):
            return False
        try:
            if descriptor.check_arguments(dict(arguments)) is not None:
                return False
            return descriptor.profile(arguments).idempotency == Idempotency.REPLAY_SAFE
        except Exception:  # noqa: BLE001 - a faulty descriptor is never replay-safe
            return False

    def _restore_closed(self, run: RunT, step: StepT) -> _Control:
        """Restore a stale row using its journal disposition, including legacy skips."""
        key = str(step.id)
        if key in self.unrun:
            self._not_run(run, [step])
        elif self.closed[key] in (
            "",
            PAUSE_DECISION_UNOBSERVED,
            SUPERSEDED_BY_GUIDANCE,
            "prerequisite_unmet",
        ):
            # The skip event landed, but the row update did not. No mandate refusal occurred.
            self.store.set_step_state(step.id, "skipped", error=None)
        else:
            return self._refuse(run, step, self.closed[key])
        return _Control.CONTINUE

    def _close(self, run: RunT, step: StepT, code: str, reason: str, **detail: object) -> None:
        # Journal the disposition first. A stale approval cannot resurrect a closed action.
        if str(step.id) not in self.closed:
            self.store.append_event(
                run.id,
                contracts.STEP_SKIPPED,
                step_id=step.id,
                payload={"type": step.type, "reason": reason, "reason_code": code, **detail},
            )
        self.store.set_step_state(
            step.id, "skipped", error=reason if code == REASON_NOT_RUN_REPEATED else None
        )
        self.closed[str(step.id)] = REASON_SUPERSEDED if code == SUPERSEDED_BY_GUIDANCE else code
        self.bindings.pop(str(step.id), None)

    def _not_run(self, run: RunT, steps: Sequence[StepT]) -> None:
        """Close the actions a decision proposed again with nothing changed since they ran: they
        are skipped without running (``repeated_action``), the decider sees why, and they are
        left out of the progress signature (they changed nothing)."""
        for step in steps:
            self._close(run, step, REASON_NOT_RUN_REPEATED, _NOT_RUN_REASON)
            self.unrun.add(str(step.id))

    def _supersede(self, run: RunT, steps: Sequence[StepT]) -> None:
        """Close every action that has not started; a parked ask or an approval closes with it
        (the event records the status it was superseded from) and its binding is dropped, so the
        step is never dispatched again. A running action is untouched.

        ``prepared`` says what the log shows about the step's current generation: ``true`` when it
        was dispatched and then re-parked by a two-stage handler, so it holds a prepared effect
        the commit stage will now never apply and the host discards it; ``false`` when it never
        started (or was retried, which opens a fresh generation); ``null`` when its last dispatch
        had an unknown outcome the host then resolved back here, because the log alone cannot
        tell whether anything was prepared."""
        for waiting in steps:
            status = waiting.status
            if status not in _NOT_STARTED:
                continue
            step_id = str(waiting.id)
            generation = self.generation.get(step_id)
            prepared: bool | None = (
                True
                if generation == _GENERATION_STARTED
                else None
                if generation == _GENERATION_UNKNOWN
                else False
            )
            self._close(
                run,
                waiting,
                SUPERSEDED_BY_GUIDANCE,
                _SUPERSEDED_REASON[prepared],
                superseded_status=status,
                prepared=prepared,
            )
            self.superseded.append(waiting.id)

    def _refuse(self, run: RunT, step: StepT, reason_code: str) -> _Control:
        descriptor = self.catalog.get(step.type)
        if reason_code == REASON_GRANT_MISSING and descriptor is not None and descriptor.grant:
            text = policies.grant_missing_reason(descriptor.grant)
        else:
            text = reason_text(reason_code)
        self._close(run, step, reason_code, text)
        self.store.append_event(
            run.id,
            contracts.MANDATE_REFUSED,
            step_id=step.id,
            payload={"type": step.type, "reason_code": reason_code},
        )
        return _Control.CONTINUE

    def _ask(self, run: RunT, step: StepT, verdict: Verdict) -> _Control:
        """Park the action for a member, bound to the mandate and action digests it was asked
        under. An action already parked under the same digests writes nothing new."""
        bound = (verdict.mandate_digest, verdict.action_digest)
        if step.status != "awaiting_approval":
            gate_for_approval(self.store, run, step, reason=verdict.reason)
        if step.status != "awaiting_approval" or self.bindings.get(str(step.id)) != bound:
            self.store.append_event(
                run.id,
                contracts.MANDATE_ASKED,
                step_id=step.id,
                payload={
                    "type": step.type,
                    "reason_code": verdict.reason_code,
                    "level": int(verdict.level),
                    "mandate_digest": verdict.mandate_digest,
                    "action_digest": verdict.action_digest,
                },
            )
            self.bindings[str(step.id)] = bound
        self.store.set_run_status(run, "awaiting_approval")
        return _Control.STOP

    # --- pausing ------------------------------------------------------------------------

    def _pause(
        self, run: RunT, reason_code: str, reason: str, extra: dict[str, object] | None = None
    ) -> _Control:
        # A decider or host can return after cancellation. A failure is not authority to
        # resurrect that terminal run as paused. The host still fences the write atomically.
        current = self.store.get_run(run.id)
        if current is None or current.status in TERMINAL_RUN_STATUSES:
            return _Control.STOP
        self.store.set_run_status(run, "paused")
        self.store.append_event(
            run.id,
            contracts.RUN_PAUSED,
            payload={
                "reason": reason,
                "reason_code": reason_code,
                **(extra or {}),
                **self._world_payload(),
            },
        )
        return _Control.STOP

    def _budget_pause(self, run: RunT, reason_code: str, limit: str, reason: str) -> _Control:
        self.store.append_event(
            run.id, contracts.BUDGET_EXHAUSTED, payload={"reason": reason, "limit": limit}
        )
        return self._pause(run, reason_code, reason, {"limit": limit})

    def _no_progress_pause(self, run: RunT, reason_code: str, unchanged: int) -> _Control:
        self.store.append_event(
            run.id,
            contracts.NO_PROGRESS,
            payload={"reason_code": reason_code, "unchanged": unchanged},
        )
        reason = (
            "The decider proposed actions that already ran without anything changing."
            if reason_code == PAUSE_REPEATED_ACTION
            else "Nothing changed over the last decisions (files, failing checks, phase)."
        )
        return self._pause(run, reason_code, reason)


_UNPRINTABLE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _bounded_detail(text: str, limit: int = 300) -> str:
    """``text`` for a pause's ``detail``: no control characters, no fence markers, bounded."""
    cleaned = _UNPRINTABLE.sub("", text).replace("<<<", "< < <").replace(">>>", "> > >")
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "…"


def _bound[T](
    check: Callable[[object], T], seam: Callable[..., object], *arguments: object
) -> Callable[[], T]:
    """A zero-argument call of a host seam whose answer ``check`` validates."""
    return lambda: check(seam(*arguments))


def _checked_text(answer: object) -> str | None:
    """The host's ``observation_text`` answer: text or ``None``."""
    if answer is not None and not isinstance(answer, str):
        raise TypeError("observation_text must return text or None")
    return answer


def _checked_finish(answer: object) -> FinishVerdict:
    """The host's ``verify_finish`` answer, as a verdict."""
    if not isinstance(answer, FinishVerdict):
        raise TypeError("verify_finish must return a FinishVerdict")
    return answer


def _checked_availability(answer: object) -> Mapping[str, str | None]:
    """The host's ``available_actions`` answer: action names to a reason or ``None``."""
    if not isinstance(answer, Mapping) or not all(
        isinstance(name, str) and (reason is None or isinstance(reason, str))
        for name, reason in answer.items()
    ):
        raise TypeError("available_actions must map action names to a reason or None")
    return answer


def _checked_usage(report: object) -> Usage | None:
    """The host's usage report, held to the one rule (:func:`~slimx_agent.objective.usage_problem`)
    again here, so a duck-typed or altered report cannot slip a negative total under a budget.
    A violation raises inside the ``usage`` callback: a ``host_error`` pause."""
    if report is None:
        return None
    if not isinstance(report, Usage):
        raise TypeError("usage must return Usage or None")
    problem = usage_problem(report.tokens, report.cost)
    if problem is not None:
        raise ValueError(problem)
    return report


def _executed(steps: Sequence[StepView]) -> int:
    return sum(1 for s in steps if s.status in ("completed", "failed"))


def _wall_limit(budgets: Budgets, drive_started: float) -> tuple[str, str, str] | None:
    if budgets.max_wall_seconds is None:
        return None
    elapsed = _now() - drive_started
    if elapsed >= budgets.max_wall_seconds:
        reason = (
            f"time budget reached ({int(elapsed)}s of {budgets.max_wall_seconds}s for this "
            "execution)"
        )
        return PAUSE_BUDGET, "wall_seconds", reason
    return None


def _action_limit(
    budgets: Budgets, steps: Sequence[StepView], drive_started: float, drive_actions: int
) -> tuple[str, str, str] | None:
    if drive_actions >= ENGINE_MAX_ACTIONS_PER_DRIVE:
        return (
            PAUSE_ENGINE_CEILING,
            "engine_actions",
            f"engine ceiling reached ({drive_actions} actions in this execution)",
        )
    if budgets.max_actions is not None:
        executed = _executed(steps)
        if executed >= budgets.max_actions:
            return (
                PAUSE_BUDGET,
                "actions",
                f"action budget reached ({executed}/{budgets.max_actions} actions executed)",
            )
    return _wall_limit(budgets, drive_started)


def _fail_run[RunT: RunView, StepT: StepView](
    store: RunStore[RunT, StepT, object],
    run: RunT,
    step_id: HostId,
    on_run_end: RunEndHook[RunT] | None,
) -> None:
    """End the run as failed: the terminal event, the status, then the hook, as one unit."""
    store.append_event(run.id, contracts.RUN_FAILED, step_id=step_id, commit=False)
    store.set_run_status(run, "failed")
    if on_run_end is not None:
        on_run_end(run, "failed")


def _run_failure_reported[RunT: RunView, StepT: StepView](
    store: RunStore[RunT, StepT, object], run_id: HostId, step_id: HostId
) -> bool:
    """Whether the run's durable log already holds ``agent.run.failed`` for this step.

    Step ids are compared as text: a host may hold a UUID while its wire payload carries a string.
    """
    wanted = str(step_id)
    return any(
        event.get("type") == contracts.RUN_FAILED and str(event.get("agent_step_id")) == wanted
        for event in store.drained_events(run_id, 0)
    )


def _budget_exhausted_reason(
    run: RunView, steps: Sequence[StepView], drive_started: float, *, executed: int | None = None
) -> str | None:
    """Why the run's budget forbids executing the next step, or ``None`` while within budget.

    Budgets are duck-typed run attributes (see ``contracts.RUN_BUDGET_FIELDS``); absent/None/
    non-positive values mean unbounded, so budget-less hosts and legacy rows never pause.
    ``budget_max_steps`` counts EXECUTED steps (completed or failed — skips did no work);
    ``budget_max_wall_seconds`` is wall clock for THIS drive only (a resume starts fresh)."""
    max_steps = getattr(run, "budget_max_steps", None)
    if isinstance(max_steps, int) and max_steps > 0:
        if executed is None:
            executed = _executed(steps)
        if executed >= max_steps:
            return f"step budget reached ({executed}/{max_steps} steps executed)"
    max_wall = getattr(run, "budget_max_wall_seconds", None)
    if isinstance(max_wall, int) and max_wall > 0:
        elapsed = _now() - drive_started
        if elapsed >= max_wall:
            return f"time budget reached ({int(elapsed)}s of {max_wall}s for this execution)"
    return None


def resolve_gate(
    step: StepView,
    *,
    policy: str | None,
    auto_approve: bool,
    preapproved_tools: object = None,
) -> tuple[str | None, str, bool]:
    """Decide whether execution stops at ``step``. Returns ``(classification, reason, stop)``.

    Legacy path (``policy is None``): only planner-flagged steps gate, and ``auto_approve``
    clears them — byte-for-byte the old behavior. Otherwise the step's legacy plan tier and the
    stored policy's automatic effect level decide, through the one predicate in
    :mod:`slimx_agent.mandate`. ``preapproved_tools`` (the run's duck-typed scoped
    pre-authorization) can clear only an allowlisted L1 read —
    :func:`policies.normalize_preapproved` enforces membership, so a stored value outside the
    allowlist (or a junk non-list value) can never clear a gate."""
    if policy is None:
        return None, "", bool(step.requires_approval) and not auto_approve
    classification, reason = policies.classify_step(step)
    preapproved = step.type in policies.normalize_preapproved(preapproved_tools)
    stop = policies.requires_stop(
        policy, classification, step.requires_approval, preapproved=preapproved
    )
    return classification, reason, stop


def gate_for_approval[RunT: RunView, StepT: StepView](
    store: RunStore[RunT, StepT, object], run: RunT, step: StepT, *, reason: str = ""
) -> None:
    """Park a step at the human gate and record why."""
    store.set_step_state(step.id, "awaiting_approval")
    payload: dict[str, object] = {"title": step.title}
    if reason:
        payload["reason"] = reason
    store.append_event(run.id, contracts.APPROVAL_REQUIRED, step_id=step.id, payload=payload)


def _fail_step[RunT: RunView, StepT: StepView](
    store: RunStore[RunT, StepT, object], run: RunT, step_id: HostId, step_type: str, message: str
) -> StepT:
    step = store.set_step_state(step_id, "failed", error=message)
    store.append_event(
        run.id,
        contracts.STEP_FAILED,
        step_id=step_id,
        payload={"type": step_type, "error": message},
    )
    return step


def _skip_step[RunT: RunView, StepT: StepView](
    store: RunStore[RunT, StepT, object], run: RunT, step_id: HostId, step_type: str, reason: str
) -> StepT:
    step = store.set_step_state(step_id, "skipped", error=None)
    store.append_event(
        run.id,
        contracts.STEP_SKIPPED,
        step_id=step_id,
        payload={"type": step_type, "reason": reason},
    )
    return step


def _short_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:500]
