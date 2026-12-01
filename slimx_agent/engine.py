"""The agent run engine: one drive loop for plan and objective runs.

Every pass re-reads the run and its action log (steps), then:

1. honors a pause or cancel;
2. takes the next unfinished action from the log, or — when none is left — asks the run's
   **decider** for more. In plan mode the decider is fixed: the next planned row, and
   completion when none remains (byte-for-byte the 0.21.0 loop). In objective mode it is
   host-supplied (:class:`~slimx_agent.objective.Decider`), after the engine checks its stop
   conditions (budgets, the progress signature) and takes pending member guidance;
3. evaluates that action: permission first (a missing grant is an honest skip and is free),
   then the budget, then approval — plan mode through the stored policy's tiers, objective
   mode through the mandate's effect-level policy (auto / ask / refuse);
4. admits it (objective mode: the host binds the automatic verdict) and invokes it through the
   :class:`~slimx_agent.tools.ToolRegistry` (the ONLY path to a tool implementation);
5. observes the outcome and continues.

Invariants hosts rely on: gate ordering; fresh run re-reads so mid-run pause/cancel/policy
changes are honored (including during the LAST action); legacy ``approval_policy IS NULL``
behavior; event payload shapes; no terminal step state without an authoritative outcome (a
prepared action generation re-enters the gates, an unknown outcome ends the drive untouched —
except a replay-safe objective action, retried once under a new retry generation and recorded);
an unrecognized status is refused rather than dispatched ungated; a step left ``running`` whose
grant is gone is refused rather than re-entered or skipped; in objective mode the lease is
checked before every decision and dispatch, and one action is in flight at a time.

The engine holds no model transport, persistence or host capability — hosts provide those via
the store, the registry's handlers, the decider and the objective host — and may observe run
completion/failure through ``on_run_end``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from enum import Enum

from slimx_agent import contracts, policies
from slimx_agent.actions import ActionCatalog, ActionDescriptor, Idempotency
from slimx_agent.mandate import (
    ASK,
    REASON_GRANT_MISSING,
    REASON_HOST_REFUSED,
    REASON_UNREGISTERED,
    REFUSE,
    Budgets,
    Mandate,
    Verdict,
    evaluate,
    reason_text,
)
from slimx_agent.objective import (
    ACT,
    BLOCKED,
    DECISION_KINDS,
    FINISH,
    PAUSE_BUDGET,
    PAUSE_DECIDER_BLOCKED,
    PAUSE_DECIDER_FAILED,
    PAUSE_NO_ACTION,
    PAUSE_NO_PROGRESS,
    PAUSE_REPEATED_ACTION,
    AdmissionRefused,
    Decider,
    DecisionContext,
    DecisionFailed,
    DriveConfigurationError,
    ObjectiveHost,
    Observation,
    action_digest,
)
from slimx_agent.store import EventPayload, HostId, RunStore, RunView, StepView
from slimx_agent.tools import (
    StepActionPrepared,
    StepExecutionError,
    StepNotApplicable,
    StepOutcomeUnknown,
    ToolRegistry,
)

# Run statuses a run cannot transition out of.
TERMINAL_RUN_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})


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

# Bounds on the small strings an objective drive copies into event payloads.
_MAX_PAYLOAD_IDS = 64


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
    defaults to :data:`~slimx_agent.contracts.BUILTIN_ACTIONS`. Plan runs ignore all three."""
    objective: _ObjectiveDrive[RunT, StepT, ContextT, ProfileT] | None = None
    if drive_mode(run) == contracts.DRIVE_OBJECTIVE:
        if decider is None or host is None:
            raise DriveConfigurationError("an objective run needs a decider and an objective host")
        objective = _ObjectiveDrive(
            store, registry, decider, host, catalog or contracts.BUILTIN_ACTIONS, profile
        )
    settled = ("completed", "skipped") if objective is None else ("completed", "skipped", "failed")
    cursor = store.next_sequence(run.id) - 1

    def drain() -> Iterator[EngineEvent]:
        nonlocal cursor
        for payload in store.drained_events(run.id, cursor):
            cursor = payload["sequence"]
            yield "event", payload

    if run.status in TERMINAL_RUN_STATUSES:
        return
    store.set_run_status(run, "running")
    yield from drain()
    drive_started = _now()

    # A re-fetching loop (not a snapshot iteration) so actions appended mid-run — a decider's
    # proposals, a research_iterate plan extension — join this same drive: each pass re-reads
    # the action log and takes the first action that is not yet settled. Termination is
    # structural: every pass settles or re-parks an action, asks the decider (bounded by the
    # stop conditions), or exits.
    while True:
        current = store.get_run(run.id)
        if current is not None and current.status in ("paused", "cancelled"):
            yield from drain()
            return
        steps = store.get_steps(run.id)
        step = next((s for s in steps if s.status not in settled), None)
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
        budget_reason = _budget_exhausted_reason(current or run, steps, drive_started)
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
        # clears them); a set policy uses the effect-level predicate over the step's tier, so
        # hard gates stop even in Auto-complete while additive steps run without a manual click.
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
    store.set_run_status(run, "completed")
    store.append_event(run.id, contracts.RUN_COMPLETED)
    if on_run_end is not None:
        on_run_end(run, "completed")
    yield from drain()


def run_step[RunT: RunView, StepT: StepView, ContextT, ProfileT](
    store: RunStore[RunT, StepT, ContextT],
    registry: ToolRegistry[ContextT, RunT, StepT, ProfileT],
    run: RunT,
    step: StepT,
    *,
    profile: ProfileT,
) -> StepT:
    """Execute one step. Returns the step as ``completed``/``failed``/``skipped``, or re-read
    at a gate after a prepared action; raises :class:`StepOutcomeUnknown` untouched."""
    step_id = step.id
    store.set_step_state(step_id, "running")
    store.append_event(run.id, contracts.STEP_STARTED, step_id=step_id, payload={"type": step.type})

    handler = registry.resolve(step.type)
    if handler is None:
        return _fail_step(store, run, step_id, step.type, f"Unsupported step type {step.type!r}")

    try:
        output_refs = handler(store.handler_context, run, step, profile)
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
    except Exception as exc:  # noqa: BLE001 — service bugs fail the step, not the request
        store.rollback()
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


class _ObjectiveDrive[RunT: RunView, StepT: StepView, ContextT, ProfileT]:
    """The objective-mode halves of the loop: deciding and acting under a mandate.

    Loop state that must survive a resume (decision count, last progress signature, how many
    signatures in a row were unchanged, the actions already proposed under each signature) is
    restored once per drive from the run's own ``agent.decision.made`` events; nothing else is
    kept between drives, and the decider is always asked afresh.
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
        self.store = store
        self.registry = registry
        self.decider = decider
        self.host = host
        self.catalog = catalog
        self.profile = profile
        self.restored = False
        self.decisions = 0
        self.last_signature: str | None = None
        self.unchanged = 0
        self.proposed: set[str] = set()
        self.retried: set[HostId] = set()
        self.superseded: list[HostId] = []

    # --- deciding -----------------------------------------------------------------------

    def decide(self, run: RunT, steps: Sequence[StepT], drive_started: float) -> _Control:
        """Stop conditions → pending guidance → one decider turn, recorded."""
        self.host.check_lease()
        mandate = self.host.mandate(run)
        self._restore(run.id)
        limit = self._decision_limit(run, mandate.budgets, drive_started)
        if limit is not None:
            return self._budget_pause(run, *limit)
        signature = self.host.progress_signature(run).digest()
        unchanged = (
            self.unchanged + 1
            if self.last_signature is not None and signature == self.last_signature
            else 0
        )
        if unchanged >= mandate.budgets.no_progress_limit:
            return self._no_progress_pause(run, PAUSE_NO_PROGRESS, unchanged)
        guidance = tuple(self.host.pending_guidance(run))
        context = DecisionContext(
            run_id=run.id,
            iteration=self.decisions + 1,
            mandate_digest=mandate.digest(),
            guidance=guidance,
            signature=signature,
            unchanged_signatures=unchanged,
            executed_actions=_executed(steps),
            superseded_action_ids=tuple(self.superseded),
        )
        try:
            decision = self.decider.decide(run, context)
        except DecisionFailed:
            return self._pause(
                run, PAUSE_DECIDER_FAILED, "The decider could not decide; the run is paused."
            )
        if decision.kind not in DECISION_KINDS:
            return self._pause(
                run, PAUSE_DECIDER_FAILED, "The decider returned an unrecognized decision."
            )
        self.superseded = []
        digests = [action_digest(a.type, policies.step_arguments(a)) for a in decision.actions]
        keys = {f"{signature}|{digest}" for digest in digests}
        repeated = bool(keys) and keys <= self.proposed
        payload: dict[str, object] = {
            "decision_id": decision.decision_id,
            "iteration": self.decisions + 1,
            "kind": decision.kind,
            "action_ids": [str(a.id) for a in decision.actions][:_MAX_PAYLOAD_IDS],
            "action_types": [a.type for a in decision.actions][:_MAX_PAYLOAD_IDS],
            "action_digests": digests[:_MAX_PAYLOAD_IDS],
            "signature": signature,
            "unchanged": unchanged,
            "independent": decision.independent,
        }
        accepted = False
        if decision.kind == FINISH:
            accepted = self.host.verify_finish(run, decision).accepted
            payload["accepted"] = accepted
        self.store.append_event(run.id, contracts.DECISION_MADE, payload=payload)
        if guidance:
            ids = [item.id for item in guidance]
            self.host.guidance_applied(run, ids, decision.decision_id)
            self.store.append_event(
                run.id,
                contracts.GUIDANCE_APPLIED,
                payload={
                    "guidance_ids": ids[:_MAX_PAYLOAD_IDS],
                    "decision_id": decision.decision_id,
                },
            )
        self.decisions += 1
        self.last_signature = signature
        self.unchanged = unchanged
        self.proposed |= keys
        if decision.kind == ACT:
            if not decision.actions:
                return self._pause(
                    run, PAUSE_NO_ACTION, "The decider proposed no action and did not finish."
                )
            if repeated:
                return self._no_progress_pause(run, PAUSE_REPEATED_ACTION, unchanged)
            return _Control.CONTINUE
        if decision.kind == FINISH:
            return _Control.COMPLETE if accepted else _Control.CONTINUE
        assert decision.kind == BLOCKED
        return self._pause(
            run, PAUSE_DECIDER_BLOCKED, "The decider needs a member before it can continue."
        )

    def _restore(self, run_id: HostId) -> None:
        if self.restored:
            return
        self.restored = True
        for event in self.store.drained_events(run_id, 0):
            if event.get("type") != contracts.DECISION_MADE:
                continue
            payload = event.get("payload_json") or event.get("payload") or {}
            if not isinstance(payload, dict):
                continue
            self.decisions += 1
            signature = payload.get("signature")
            if isinstance(signature, str):
                self.last_signature = signature
                digests = payload.get("action_digests")
                if isinstance(digests, list):
                    self.proposed |= {f"{signature}|{d}" for d in digests if isinstance(d, str)}
            unchanged = payload.get("unchanged")
            self.unchanged = unchanged if isinstance(unchanged, int) else 0

    def _decision_limit(
        self, run: RunT, budgets: Budgets, drive_started: float
    ) -> tuple[str, str] | None:
        wall = _wall_limit(budgets, drive_started)
        if wall is not None:
            return wall
        if budgets.max_decisions is not None and self.decisions >= budgets.max_decisions:
            return (
                "decisions",
                f"decision budget reached ({self.decisions}/{budgets.max_decisions} decisions)",
            )
        if budgets.max_tokens is None and budgets.max_cost is None:
            return None
        usage = self.host.usage(run)
        if usage is None:
            return None
        if (
            budgets.max_tokens is not None
            and usage.tokens is not None
            and usage.tokens >= budgets.max_tokens
        ):
            return "tokens", f"token budget reached ({usage.tokens}/{budgets.max_tokens} tokens)"
        if (
            budgets.max_cost is not None
            and usage.cost is not None
            and usage.cost >= budgets.max_cost
        ):
            return "cost", f"cost budget reached ({usage.cost:.4f}/{budgets.max_cost:.4f})"
        return None

    # --- acting -------------------------------------------------------------------------

    def act(self, run: RunT, step: StepT, steps: Sequence[StepT], drive_started: float) -> _Control:
        """Guidance boundary → permission → budget → effect-level policy → admit → invoke →
        observe, for the next unfinished action in the log."""
        if step.status == "pending" and self.host.pending_guidance(run):
            # Guidance is taken at the next action boundary, never mid-action: the actions that
            # have not started yet are superseded and the decider is asked again with it.
            self._supersede(run, steps)
            return _Control.CONTINUE
        mandate = self.host.mandate(run)
        descriptor = self.catalog.get(step.type)
        arguments = policies.step_arguments(step)
        verdict: Verdict | None = None
        if step.status in ("pending", "awaiting_approval", "approved"):
            if descriptor is None or self.registry.resolve(step.type) is None:
                return self._refuse(run, step, REASON_UNREGISTERED)
            verdict = evaluate(
                descriptor,
                arguments,
                mandate,
                run_grants=policies.granted_tools(run),
                review_mark=step.requires_approval,
            )
            if verdict.decision == REFUSE:
                return self._refuse(run, step, verdict.reason_code)
        elif step.status == "running":
            reason = self._running_refusal(run, descriptor, mandate)
            if reason is not None:
                raise RunningStepNotPermitted(step.id, reason)
        limit = _action_limit(mandate.budgets, steps, drive_started)
        if limit is not None:
            return self._budget_pause(run, *limit)
        if step.status in ("pending", "awaiting_approval"):
            assert verdict is not None
            if verdict.decision == ASK:
                return self._ask(run, step, verdict, mandate)
            self.host.check_lease()
            try:
                self.host.admit(run, step, verdict)
            except AdmissionRefused:
                refused = Verdict(ASK, REASON_HOST_REFUSED, verdict.level, verdict.idempotency)
                return self._ask(run, step, refused, mandate)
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
                    "mandate_digest": mandate.digest(),
                },
            )
        else:
            self.host.check_lease()
        try:
            ran = run_step(self.store, self.registry, run, step, profile=self.profile)
        except StepOutcomeUnknown:
            if not self._replay_safe(descriptor, arguments) or step.id in self.retried:
                raise
            self.retried.add(step.id)
            self.host.retry(run, step)
            self.store.append_event(
                run.id,
                contracts.ACTION_RETRIED,
                step_id=step.id,
                payload={"type": step.type, "reason_code": "outcome_unknown"},
            )
            return _Control.CONTINUE
        if ran.status == "awaiting_approval":
            return _Control.STOP
        if ran.status in ("completed", "failed", "skipped"):
            refs = getattr(ran, "output_refs", None)
            self.host.observe(
                run,
                ran,
                Observation(ran.id, ran.type, ran.status, refs if isinstance(refs, dict) else None),
            )
        return _Control.CONTINUE

    def _running_refusal(
        self, run: RunT, descriptor: ActionDescriptor | None, mandate: Mandate
    ) -> str | None:
        if descriptor is None:
            return "the action has no registered descriptor"
        grant = descriptor.grant
        if grant is not None and (
            grant not in policies.granted_tools(run) or grant not in mandate.grants
        ):
            return policies.grant_missing_reason(grant)
        return None

    def _replay_safe(self, descriptor: ActionDescriptor | None, arguments: object) -> bool:
        if descriptor is None:
            return False
        visible = arguments if isinstance(arguments, dict) else None
        if visible is not None and descriptor.check_arguments(visible) is not None:
            visible = None
        return descriptor.profile(visible).idempotency == Idempotency.REPLAY_SAFE

    def _supersede(self, run: RunT, steps: Sequence[StepT]) -> None:
        for pending in steps:
            if pending.status != "pending":
                continue
            self.store.set_step_state(pending.id, "skipped", error=None)
            self.store.append_event(
                run.id,
                contracts.STEP_SKIPPED,
                step_id=pending.id,
                payload={
                    "type": pending.type,
                    "reason": "Superseded: member guidance arrived before this action started.",
                    "reason_code": "superseded_by_guidance",
                },
            )
            self.superseded.append(pending.id)

    def _refuse(self, run: RunT, step: StepT, reason_code: str) -> _Control:
        descriptor = self.catalog.get(step.type)
        if reason_code == REASON_GRANT_MISSING and descriptor is not None and descriptor.grant:
            text = policies.grant_missing_reason(descriptor.grant)
        else:
            text = reason_text(reason_code)
        _skip_step(self.store, run, step.id, step.type, text)
        self.store.append_event(
            run.id,
            contracts.MANDATE_REFUSED,
            step_id=step.id,
            payload={"type": step.type, "reason_code": reason_code},
        )
        return _Control.CONTINUE

    def _ask(self, run: RunT, step: StepT, verdict: Verdict, mandate: Mandate) -> _Control:
        if step.status == "pending":
            gate_for_approval(self.store, run, step, reason=verdict.reason)
            self.store.append_event(
                run.id,
                contracts.MANDATE_ASKED,
                step_id=step.id,
                payload={
                    "type": step.type,
                    "reason_code": verdict.reason_code,
                    "level": int(verdict.level),
                    "mandate_digest": mandate.digest(),
                },
            )
        self.store.set_run_status(run, "awaiting_approval")
        return _Control.STOP

    # --- pausing ------------------------------------------------------------------------

    def _pause(self, run: RunT, reason_code: str, reason: str) -> _Control:
        self.store.set_run_status(run, "paused")
        self.store.append_event(
            run.id, contracts.RUN_PAUSED, payload={"reason": reason, "reason_code": reason_code}
        )
        return _Control.STOP

    def _budget_pause(self, run: RunT, limit: str, reason: str) -> _Control:
        self.store.append_event(
            run.id, contracts.BUDGET_EXHAUSTED, payload={"reason": reason, "limit": limit}
        )
        self.store.set_run_status(run, "paused")
        self.store.append_event(
            run.id,
            contracts.RUN_PAUSED,
            payload={"reason": reason, "reason_code": PAUSE_BUDGET, "limit": limit},
        )
        return _Control.STOP

    def _no_progress_pause(self, run: RunT, reason_code: str, unchanged: int) -> _Control:
        self.store.append_event(
            run.id,
            contracts.NO_PROGRESS,
            payload={"reason_code": reason_code, "unchanged": unchanged},
        )
        reason = (
            "The decider repeated actions that already ran without changing anything."
            if reason_code == PAUSE_REPEATED_ACTION
            else "Nothing changed over the last decisions (files, failing checks, phase)."
        )
        return self._pause(run, reason_code, reason)


def _executed(steps: Sequence[StepView]) -> int:
    return sum(1 for s in steps if s.status in ("completed", "failed"))


def _wall_limit(budgets: Budgets, drive_started: float) -> tuple[str, str] | None:
    if budgets.max_wall_seconds is None:
        return None
    elapsed = _now() - drive_started
    if elapsed >= budgets.max_wall_seconds:
        reason = (
            f"time budget reached ({int(elapsed)}s of {budgets.max_wall_seconds}s for this "
            "execution)"
        )
        return "wall_seconds", reason
    return None


def _action_limit(
    budgets: Budgets, steps: Sequence[StepView], drive_started: float
) -> tuple[str, str] | None:
    if budgets.max_actions is not None:
        executed = _executed(steps)
        if executed >= budgets.max_actions:
            return (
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
    run: RunView, steps: Sequence[StepView], drive_started: float
) -> str | None:
    """Why the run's budget forbids executing the next step, or ``None`` while within budget.

    Budgets are duck-typed run attributes (see ``contracts.RUN_BUDGET_FIELDS``); absent/None/
    non-positive values mean unbounded, so budget-less hosts and legacy rows never pause.
    ``budget_max_steps`` counts EXECUTED steps (completed or failed — skips did no work);
    ``budget_max_wall_seconds`` is wall clock for THIS drive only (a resume starts fresh)."""
    max_steps = getattr(run, "budget_max_steps", None)
    if isinstance(max_steps, int) and max_steps > 0:
        executed = sum(1 for s in steps if s.status in ("completed", "failed"))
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
    clears them — byte-for-byte the old behavior. Otherwise the step's tier (derived from its
    action descriptor) and the stored policy's automatic effect level decide, through the one
    predicate in :mod:`slimx_agent.mandate`. ``preapproved_tools`` (the run's duck-typed scoped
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
