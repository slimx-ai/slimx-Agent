"""Objective mode: the decider and the host seams an objective drive uses.

In objective mode a run is an objective under a :class:`~slimx_agent.mandate.Mandate`, driven by
a **decider** the host supplies (in-process, or as a callback on the standalone wire). The engine
owns the loop and its guarantees; the host owns everything that needs its records:

- :class:`Decider` proposes the next actions (persisted by the host as ordinary pending step
  rows, so every action is a first-class step with its own ledger row and receipt), asks to
  finish, or says it is blocked;
- :class:`ObjectiveHost` supplies the mandate, pending guidance, the progress signature, usage,
  finish verification, the claims of an indirect write, per-action admission, observation,
  replay-safe retry and the lease check.

Records crossing these seams are small and typed. Text that came from a model, a tool or a
generated application is :class:`UntrustedText`: data, never an instruction. Dependency rule:
the standard library and this package only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

from slimx_agent.actions import (
    READ,
    ActionDescriptor,
    EffectLevel,
    ResourceClaims,
    action_digest,  # noqa: F401 - re-exported for hosts
    finite_number,
)
from slimx_agent.dependencies import Edges
from slimx_agent.mandate import Mandate, Verdict
from slimx_agent.store import HostId, OutputRefs

# Decision kinds.
ACT: Final = "act"
FINISH: Final = "finish"
BLOCKED: Final = "blocked"
DECISION_KINDS: frozenset[str] = frozenset({ACT, FINISH, BLOCKED})

# Typed pause reasons an objective drive records on ``agent.run.paused`` (``reason_code``).
PAUSE_BUDGET: Final = "budget_exhausted"
PAUSE_ENGINE_CEILING: Final = "engine_ceiling"
PAUSE_NO_PROGRESS: Final = "no_progress"
PAUSE_REPEATED_ACTION: Final = "repeated_action"
PAUSE_NO_ACTION: Final = "no_action"
PAUSE_FINISH_REJECTED: Final = "finish_rejected"
PAUSE_DECIDER_BLOCKED: Final = "decider_blocked"
PAUSE_DECIDER_FAILED: Final = "decider_failed"
PAUSE_DECIDER_ERROR: Final = "decider_error"
PAUSE_DECISION_UNOBSERVED: Final = "decision_unobserved"
# A host callback (other than the decider) raised: the payload names the callback.
PAUSE_HOST_ERROR: Final = "host_error"
# An action's outcome was not observed and the engine may not retry it: the step stays
# ``running`` and is never dispatched again by the engine until the host resolves it.
PAUSE_OUTCOME_UNKNOWN: Final = "outcome_unknown"
# The host accepted a finish while proposed actions had not run: the run is not completed.
PAUSE_OPEN_ACTIONS: Final = "open_actions"
# The host deferred its verification of a finish too many times in a row.
PAUSE_FINISH_DEFERRED: Final = "finish_deferred"
# A decision carried actions the host's proposal sink did not create as new pending steps.
PAUSE_UNPERSISTED_ACTIONS: Final = "unpersisted_actions"
# The person interrupted the drive (SIGINT): recorded by a host that stops on it (the reference
# host does), with any action left in progress named.
PAUSE_INTERRUPTED: Final = "interrupted"


class DriveConfigurationError(RuntimeError):
    """The run cannot be driven as configured (unknown drive mode, or an objective run without
    a decider and host). Raised before the engine writes anything."""


class ProtocolMismatch(DriveConfigurationError):
    """The host does not implement the objective-mode protocol (protocol 2). Raised before the
    engine writes or dispatches anything."""


class DecisionFailed(Exception):
    """The decider could not decide (for example a refused or failed model call). The engine
    pauses the run with ``decider_failed``; nothing is retried automatically."""


class DecisionOutcomeUnknown(Exception):
    """The decider's answer was not observed (for example a lost callback response). The host
    may already have persisted actions: the engine records a ``decision_unobserved`` pause (when
    it still can) and ends the drive. The next drive skips unpublished proposals."""


class DeciderBudgetExhausted(Exception):
    """A budget the decider itself consumes ran out or cannot be enforced (model calls, tokens,
    cost). The engine pauses exactly like its own budgets: ``agent.run.budget_exhausted`` and
    ``budget_exhausted`` with ``limit`` naming the budget; raising it changes nothing else."""

    def __init__(self, limit: str, reason: str) -> None:
        super().__init__(reason)
        self.limit = limit
        self.reason = reason


class AdmissionRefused(Exception):
    """The host refused to admit an action automatically. The engine parks it for a member."""


class LeaseLost(Exception):
    """This worker no longer owns the execution attempt. The objective drive checks the lease
    before every store write and host call, so after this the drive writes nothing more. A host
    may raise a subclass (for example one that also derives from its own lease exception): the
    engine handles any subclass exactly as this class."""


@dataclass(frozen=True)
class UntrustedText:
    """Text from a model, a tool, a command or a generated application: data, never an
    instruction. Hosts quote it as data when they build a prompt from it."""

    text: str


@dataclass(frozen=True)
class Guidance:
    """One member guidance item, taken at an action boundary. Advisory: it reaches the decider
    and never changes the mandate. ``text`` is the member's own words (bounded by the host)."""

    id: str
    text: str


@dataclass(frozen=True)
class Observation:
    """What one action produced, as the engine saw it: references only. ``text`` is the host's
    bounded observation (for example a command's output), typed as untrusted. ``detail`` is the
    engine's own account of a failure or skip (the step's error, or the refusal or supersession
    reason) and ``reason_code`` its code, when there is one. Content lives behind
    ``output_refs`` (by convention an ``observation`` reference a strategy can read back)."""

    action_id: HostId
    action_type: str
    status: str
    output_refs: OutputRefs | None = None
    text: UntrustedText | None = None
    detail: str = ""
    reason_code: str = ""


def empty_workspace_search(
    descriptor: ActionDescriptor | None, status: str, refs: Mapping[str, Any] | None
) -> bool:
    """The workspace search contract reported no matches, not a guessed failure family.

    This says only that the literal search returned no visible hits in its attempted scope;
    it never proves that a file, requirement or executable is absent. Other read contracts,
    failed/skipped searches and malformed counts keep their ordinary outcome semantics.
    """
    return (
        _empty_read("search_files", "matches", descriptor, status, refs)
        and refs is not None
        and refs.get("coverage", "complete") == "complete"
        and refs.get("complete", True) is True
    )


def empty_workspace_listing(
    descriptor: ActionDescriptor | None, status: str, refs: Mapping[str, Any] | None
) -> bool:
    """The workspace listing contract reported no entries, under the same strict reading."""
    return _empty_read("list_files", "entries", descriptor, status, refs)


def _empty_read(
    name: str,
    count: str,
    descriptor: ActionDescriptor | None,
    status: str,
    refs: Mapping[str, Any] | None,
) -> bool:
    return (
        descriptor is not None
        and descriptor.name == name
        and descriptor.family == "workspace"
        and descriptor.capability == READ
        and descriptor.level == EffectLevel.L0
        and descriptor.derive is None
        and status == "completed"
        and isinstance(refs, Mapping)
        and type(refs.get(count)) is int
        and refs[count] == 0
    )


@dataclass(frozen=True)
class ProgressSignature:
    """The host's evidence of progress after a batch of actions.

    ``workspace_digest``: the working copy's content digest. ``failing_checks``: the identities
    of checks that currently fail. ``phase``: the host's coarse phase. ``evidence``: an optional
    digest of anything else the host counts as progress (for example distinct sources read), so
    legitimate exploration is not mistaken for a stall. The engine only compares digests.
    """

    workspace_digest: str
    failing_checks: frozenset[str] = frozenset()
    phase: str = ""
    evidence: str = ""

    def digest(self) -> str:
        canonical = json.dumps(
            {
                "workspace_digest": self.workspace_digest,
                "failing_checks": sorted(self.failing_checks),
                "phase": self.phase,
                "evidence": self.evidence,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# The largest token total a report may carry: a signed 64-bit counter, which is what hosts store.
# Beyond it a "total" is a bug, and an integer of thousands of digits could not even be written
# into a pause reason.
MAX_USAGE_TOKENS: Final = 2**63 - 1


def usage_problem(tokens: object, cost: object) -> str | None:
    """Why ``tokens``/``cost`` are not a cumulative usage report, or ``None``. The one rule for
    the in-process :class:`Usage`, the wire parser and the engine: each is ``None`` (not
    reported) or a non-negative total — ``tokens`` an integer no larger than
    :data:`MAX_USAGE_TOKENS`, ``cost`` a number that is finite as a float
    (:func:`~slimx_agent.actions.finite_number`: an integer too large for a float, such as
    ``10**400``, is refused, never an overflow). A boolean, a numeric string, NaN, an infinity or
    a negative total is refused: a negative total would sit below every budget and keep the run
    going. This never raises."""
    if tokens is not None and (
        isinstance(tokens, bool)
        or not isinstance(tokens, int)
        or not 0 <= tokens <= MAX_USAGE_TOKENS
    ):
        return "usage tokens must be a non-negative integer (at most 2**63 - 1) or null"
    if cost is not None:
        number = finite_number(cost)
        if number is None or number < 0:
            return "usage cost must be a finite non-negative number or null"
    return None


@dataclass(frozen=True)
class Usage:
    """Cumulative usage the host measured for the run (``None``: not reported). Validated at
    construction (:func:`usage_problem`); ``cost`` is held as a float."""

    tokens: int | None = None
    cost: float | None = None

    def __post_init__(self) -> None:
        problem = usage_problem(self.tokens, self.cost)
        if problem is not None:
            raise ValueError(problem)
        if self.cost is not None:
            # Safe: usage_problem proved the conversion finite.
            object.__setattr__(self, "cost", finite_number(self.cost))


@dataclass(frozen=True)
class FinishVerdict:
    """The host's verification of a finish request.

    Accepted: the run completes. Rejected: the loop continues (the decider sees why on its next
    turn); after :data:`MAX_REJECTED_FINISHES` rejections in a row the run pauses with
    ``finish_rejected``. ``deferred``: the host has queued verification (for example it just added
    a packaging or check action that must run first); neither accepted nor rejected, it does not
    count toward the rejections and the loop continues with the host's actions — but after
    :data:`MAX_DEFERRED_FINISHES` deferrals in a row the run pauses with ``finish_deferred``."""

    accepted: bool
    reason: str = ""
    deferred: bool = False

    def __post_init__(self) -> None:
        if self.accepted and self.deferred:
            raise ValueError("a finish verdict is accepted or deferred, never both")


MAX_REJECTED_FINISHES: Final = 3
MAX_DEFERRED_FINISHES: Final = 3
# The longest decision rationale the engine records.
MAX_RATIONALE_CHARS: Final = 280
# The longest observation text the engine hands a decider (the host bounds it first).
MAX_OBSERVATION_TEXT: Final = 16_000
# The output-reference key under which a handler names the stored content of what it observed.
# Such a reference is new on every run of an action, so the derived progress signature leaves
# it out and digests the host's observation text instead.
OBSERVATION_REF: Final = "observation"
# The output-reference key under which a handler names an identical earlier action that ran on a
# world it knows has not changed since (a command on an unchanged workspace): the action ran
# again, and the engine leaves it out of the progress signature, so it counts as no progress
# whatever it reported. Beside it, the earlier action's exit code and whether the output was
# ``identical``, ``different`` or ``unknown`` (only part of either was captured): facts the
# handler computed, for the decider.
REPEAT_OF_REF: Final = "repeat_of"
REPEAT_EXIT_REF: Final = "repeat_exit_code"
REPEAT_OUTPUT_REF: Final = "repeat_output"
# The output-reference key under which a host gives its own fingerprint of the world after an
# action (the reference host's workspace fingerprint after a command). It tells a decider which
# content a result belongs to; the derived progress signature leaves it out, so a fingerprint
# that moves while the action reports the same outcome is not progress by itself.
WORKSPACE_REF: Final = "workspace"
# The reason code of an action the engine did not run because the decider proposed it again
# with nothing changed since it ran (the decider is asked to reflect instead: see
# ``DecisionContext.reflection``).
REASON_NOT_RUN_REPEATED: Final = "repeated_action"


@dataclass(frozen=True)
class Proposal:
    """One action a strategy proposes: its type (an action name), exact arguments, a title and
    the strategy's reason for it. A :class:`ProposalSink` persists it as a step."""

    type: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    title: str = ""
    rationale: str = ""
    requires: tuple[int, ...] = ()


class ProposalSink[RunT, StepT](Protocol):
    """The one way a package-owned strategy's proposals become actions: the host persists them,
    in order, as new ``pending`` step rows tied to ``decision_id`` and returns those rows, which
    the ``act`` decision then carries. The engine refuses a decision carrying any action that is
    not such a new pending row (``unpersisted_actions``)."""

    def propose(
        self, run: RunT, decision_id: str, proposals: Sequence[Proposal], /
    ) -> Sequence[StepT]: ...


@dataclass(frozen=True)
class DecisionContext:
    """What the engine hands the decider for one turn: the loop's state, plus what a decider
    needs without host records of its own.

    ``observations``: what every action settled since the previous recorded decision produced
    (completed, failed or skipped, refusals and supersessions included), rebuilt from the run's
    log so a resumed drive loses none. ``available_actions``: the action names the decider may
    propose now (registered, granted by the run and the mandate, and not withheld by the host);
    ``unavailable_actions``: the others, each with its reason. ``mandate_summary``: the effective
    mandate in plain language, generated from the mandate by
    :func:`slimx_agent.mandate.describe_mandate`, so what the decider is told it may do is what
    the policy enforces."""

    run_id: HostId
    iteration: int
    mandate_digest: str
    guidance: tuple[Guidance, ...] = ()
    signature: str = ""
    unchanged_signatures: int = 0
    executed_actions: int = 0
    superseded_action_ids: tuple[HostId, ...] = ()
    observations: tuple[Observation, ...] = ()
    available_actions: tuple[str, ...] = ()
    unavailable_actions: tuple[tuple[str, str], ...] = ()
    mandate_summary: str = ""
    # The host's reason for not accepting the last finish (rejected, or verification queued),
    # until the next decision that is not a finish; empty otherwise.
    finish_verdict: str = ""
    # The first decision of this drive: what a decider remembers from earlier drives may be
    # stale (the world may have changed between drives).
    first_of_drive: bool = False
    # A reflection turn: the stall it answers (``no_progress``: nothing changed over the last
    # decisions; ``repeated_action``: the decider proposed again what already ran, and the
    # engine did not run it), empty otherwise. The decider should weigh what the run has shown
    # and finish, take a different action, or say what blocks it: one reflection per stall, and
    # a further stall pauses the run.
    reflection: str = ""
    # Run-scoped receipt for this attempt. Repair turns share it, never their send receipts.
    attempt_id: str = ""


@dataclass(frozen=True)
class Decision[StepT]:
    """The decider's answer.

    ``act`` carries the proposed actions, already persisted by the host as ``pending`` step rows
    in execution order; ``finish`` asks the host to verify and complete; ``blocked`` pauses the
    run for a member. Only ``act`` may carry actions: a ``finish`` or ``blocked`` decision with
    actions is refused here (:func:`decision_problem`), on the wire, and again by the engine.
    ``independent`` marks a batch whose actions could run in parallel: it is recorded, but this
    release runs every batch one action at a time. ``rationale`` is the decider's short account
    of why, for people following the work: untrusted text, recorded clipped to
    :data:`MAX_RATIONALE_CHARS`.
    """

    kind: str
    decision_id: str
    actions: tuple[StepT, ...] = ()
    reason: str = ""
    independent: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)
    rationale: str = ""
    dependencies_v1: Edges | None = None

    def __post_init__(self) -> None:
        problem = decision_problem(self.kind, self.actions)
        if problem is not None:
            raise ValueError(problem)


def decision_problem(kind: object, actions: Sequence[object]) -> str | None:
    """Why a decision of ``kind`` may not carry ``actions``, or ``None``. One rule for the
    in-process type, the wire parser and the engine: only ``act`` carries actions."""
    if kind != ACT and len(actions) > 0:
        return f"a {str(kind)[:32]!r} decision may not carry actions; only 'act' does"
    return None


class Decider[RunT, StepT](Protocol):
    """Proposes actions. A configurable strategy should also expose a stable string or
    ``recovery_key(run_id)`` covering its identity, settings and checkpoint format. Wrappers
    forward that key. Otherwise the engine binds only the qualified class name."""

    def decide(self, run: RunT, context: DecisionContext, /) -> Decision[StepT]: ...


class ObjectiveHost[RunT, StepT](Protocol):
    """The host seams an objective drive needs beyond the :class:`~slimx_agent.store.RunStore`.

    ``mandate`` is read fresh at every decision and action boundary, so a member's revision
    applies at the next boundary. ``resolve_claims`` returns what an indirect write (a descriptor
    with ``host_claims``) would change, or ``None`` when it cannot tell; it is called once per
    dispatch, the result is bound into the admitted action digest, and a host without it (or
    answering ``None``) makes the action ask. The engine cannot see what the handler then
    applies, so the host MUST execute exactly what it admitted: freeze the staged content at
    admission and refuse to run (an unknown outcome, or a declared failure when nothing was
    applied) if it differs; otherwise changed staged writes can be applied under an admission
    that named other files. ``admit`` binds an automatic verdict, whose mandate and action
    digests the host must check against its current state; it may refuse with
    :class:`AdmissionRefused`. ``retry`` puts a replay-safe action back to ``pending`` under a new
    retry generation and returns the fresh row. ``check_lease`` raises :class:`LeaseLost` when
    this worker no longer owns the attempt; the engine calls it before every store write and host
    call of an objective drive.

    Any other exception from a seam pauses the run with ``host_error`` (the payload names the
    callback), except while the drive starts: a mandate that cannot be read then ends the drive
    before anything is written.

    ``progress_signature`` may answer ``None``: the engine then derives one from the run's own
    log (the distinct actions that settled, with their outcomes). Optional seams:
    ``world_fingerprint(run) -> str | None`` lets an in-process host invalidate stale stall
    state when its world changes outside an action. It is sampled before a decision, after
    the decider returns, and after settled actions; action-caused changes alone do not reset
    progress. It also says how long an empty ``list_files`` result stands: the same listing is
    a repeat until a change is seen (across the read included), guidance or a new drive.
    Missing or unavailable fingerprints keep the existing outcome-based rule.
    ``available_actions(run) -> Mapping[str, str | None]`` withholds actions from the decider
    (name to reason; ``None`` or an absent name means available), and
    ``observation_text(run, step) -> str | None`` is the transcript source: the host's bounded,
    redacted text of what a settled step produced, which the engine hands the decider as
    untrusted :class:`Observation` text (clipped to :data:`MAX_OBSERVATION_TEXT`). Hosts that need
    only the essentials subclass :class:`BaseObjectiveHost`, which defaults every other seam.
    """

    def mandate(self, run: RunT, /) -> Mandate: ...

    def pending_guidance(self, run: RunT, /) -> Sequence[Guidance]: ...

    def guidance_applied(
        self, run: RunT, guidance_ids: Sequence[str], decision_id: str, /
    ) -> None: ...

    def progress_signature(self, run: RunT, /) -> ProgressSignature | None: ...

    def usage(self, run: RunT, /) -> Usage | None: ...

    def verify_finish(self, run: RunT, decision: Decision[StepT], /) -> FinishVerdict: ...

    def resolve_claims(self, run: RunT, step: StepT, /) -> ResourceClaims | None: ...

    def admit(self, run: RunT, step: StepT, verdict: Verdict, /) -> None: ...

    def observe(self, run: RunT, step: StepT, observation: Observation, /) -> None: ...

    def retry(self, run: RunT, step: StepT, /) -> StepT: ...

    def check_lease(self) -> None: ...


class BaseObjectiveHost[RunT, StepT]:
    """An :class:`ObjectiveHost` with defaults for every seam but the two a host must own: its
    ``mandate`` and its ``verify_finish``.

    Defaults: no guidance; no usage report; progress derived by the engine from the run's log;
    indirect writes unresolved (so they ask); admission accepted without a receipt; observations
    not recorded and no observation text; no replay-safe retry (the attempt pauses with
    ``host_error``); a lease that is never lost; every action available. Override what the host
    actually has."""

    def mandate(self, run: RunT, /) -> Mandate:
        raise NotImplementedError("an objective host must supply the run's mandate")

    def verify_finish(self, run: RunT, decision: Decision[StepT], /) -> FinishVerdict:
        raise NotImplementedError("an objective host must verify a finish itself")

    def pending_guidance(self, run: RunT, /) -> Sequence[Guidance]:
        return ()

    def guidance_applied(self, run: RunT, guidance_ids: Sequence[str], decision_id: str, /) -> None:
        return None

    def progress_signature(self, run: RunT, /) -> ProgressSignature | None:
        return None

    def usage(self, run: RunT, /) -> Usage | None:
        return None

    def resolve_claims(self, run: RunT, step: StepT, /) -> ResourceClaims | None:
        return None

    def admit(self, run: RunT, step: StepT, verdict: Verdict, /) -> None:
        return None

    def observe(self, run: RunT, step: StepT, observation: Observation, /) -> None:
        return None

    def retry(self, run: RunT, step: StepT, /) -> StepT:
        raise NotImplementedError("this host cannot open a retry generation")

    def check_lease(self) -> None:
        return None

    def available_actions(self, run: RunT, /) -> Mapping[str, str | None]:
        return {}

    def observation_text(self, run: RunT, step: StepT, /) -> str | None:
        return None
