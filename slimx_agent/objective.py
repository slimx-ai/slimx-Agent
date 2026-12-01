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
    ResourceClaims,
    action_digest,  # noqa: F401 - re-exported for hosts
    finite_number,
)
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
    it still can) and ends the drive; the next drive finds any persisted actions in the log and
    gates them like every other action."""


class AdmissionRefused(Exception):
    """The host refused to admit an action automatically. The engine parks it for a member."""


class LeaseLost(Exception):
    """This worker no longer owns the execution attempt. The objective drive checks the lease
    before every store write and host call, so after this the drive writes nothing more."""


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
    bounded observation (for example a command's output), typed as untrusted."""

    action_id: HostId
    action_type: str
    status: str
    output_refs: OutputRefs | None = None
    text: UntrustedText | None = None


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
    """The host's verification of a finish request. Not accepted: the loop continues (the host
    may have appended verification actions, or the decider sees why on its next turn); after
    :data:`MAX_REJECTED_FINISHES` rejections in a row the run pauses with ``finish_rejected``."""

    accepted: bool
    reason: str = ""


MAX_REJECTED_FINISHES: Final = 3


@dataclass(frozen=True)
class DecisionContext:
    """What the engine hands the decider for one turn. The decider reads the transcript (the
    run's durable action log) from its own host records; this carries the loop's state."""

    run_id: HostId
    iteration: int
    mandate_digest: str
    guidance: tuple[Guidance, ...] = ()
    signature: str = ""
    unchanged_signatures: int = 0
    executed_actions: int = 0
    superseded_action_ids: tuple[HostId, ...] = ()


@dataclass(frozen=True)
class Decision[StepT]:
    """The decider's answer.

    ``act`` carries the proposed actions, already persisted by the host as ``pending`` step rows
    in execution order; ``finish`` asks the host to verify and complete; ``blocked`` pauses the
    run for a member. Only ``act`` may carry actions: a ``finish`` or ``blocked`` decision with
    actions is refused here (:func:`decision_problem`), on the wire, and again by the engine.
    ``independent`` marks a batch whose actions could run in parallel: it is recorded, but this
    release runs every batch one action at a time.
    """

    kind: str
    decision_id: str
    actions: tuple[StepT, ...] = ()
    reason: str = ""
    independent: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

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
    """Proposes the next actions for an objective run. Host-supplied; model access stays there."""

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
    """

    def mandate(self, run: RunT, /) -> Mandate: ...

    def pending_guidance(self, run: RunT, /) -> Sequence[Guidance]: ...

    def guidance_applied(
        self, run: RunT, guidance_ids: Sequence[str], decision_id: str, /
    ) -> None: ...

    def progress_signature(self, run: RunT, /) -> ProgressSignature: ...

    def usage(self, run: RunT, /) -> Usage | None: ...

    def verify_finish(self, run: RunT, decision: Decision[StepT], /) -> FinishVerdict: ...

    def resolve_claims(self, run: RunT, step: StepT, /) -> ResourceClaims | None: ...

    def admit(self, run: RunT, step: StepT, verdict: Verdict, /) -> None: ...

    def observe(self, run: RunT, step: StepT, observation: Observation, /) -> None: ...

    def retry(self, run: RunT, step: StepT, /) -> StepT: ...

    def check_lease(self) -> None: ...
