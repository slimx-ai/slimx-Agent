"""Objective mode over the standalone wire (protocol 2): the decider and host are callbacks.

The standalone service holds no model credentials and no database, so in objective mode the
decider is the HOST's decider, reached through :meth:`HostClient.decide`, and every other
objective seam is a host callback too. Every answer is parsed strictly at this trust boundary.

- A host that answers the mandate callback with 404, 405 or 501 does not implement protocol 2:
  :class:`~slimx_agent.objective.ProtocolMismatch`, raised before the drive writes anything.
- A decision that is not observed — a transport failure, a host refusal, an answer outside the
  wire shape (a ``finish`` or ``blocked`` decision carrying actions included) — is
  :class:`~slimx_agent.objective.DecisionOutcomeUnknown`: the engine records a
  ``decision_unobserved`` pause (when the host still answers) and ends the drive. The host may
  already have persisted the proposed actions; the next drive finds them in the log and gates
  them like any other action.
- A host answer of ``{"kind": "failed"}`` is an honest :class:`DecisionFailed` (paused).
- An admission refused with 409 or 403 is :class:`AdmissionRefused` (parked for a member); any
  other admission failure pauses the run with ``host_error``. The admission body carries the
  verdict's mandate and action digests so the host can refuse a stale one.
- ``observe`` is a no-op here: the host recorded the outcome when it answered ``invoke``.
  ``check_lease`` is a no-op too: every callback carries the attempt's lease headers and the
  host fences each one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from slimx_agent import dependencies
from slimx_agent.actions import ResourceClaims
from slimx_agent.host_client import HostClient, HostError, HostProtocolError
from slimx_agent.http_store import RunSnapshot, StepSnapshot
from slimx_agent.mandate import Mandate, MandateInvalid, Verdict
from slimx_agent.objective import (
    DECISION_KINDS,
    AdmissionRefused,
    Decision,
    DecisionContext,
    DecisionFailed,
    DecisionOutcomeUnknown,
    FinishVerdict,
    Guidance,
    Observation,
    ProgressSignature,
    ProtocolMismatch,
    Usage,
    decision_problem,
    usage_problem,
)
from slimx_agent.runtime import ProfileView

_MAX_GUIDANCE_CHARS = 4_000


class RemoteDecider:
    """The host's decider, called back over the wire with the run's execution profile."""

    def __init__(self, client: HostClient, profile: ProfileView) -> None:
        self._client = client
        self._profile = profile

    def decide(self, run: RunSnapshot, context: DecisionContext, /) -> Decision[StepSnapshot]:
        wire = {
            "iteration": context.iteration,
            "mandate_digest": context.mandate_digest,
            "guidance_ids": [item.id for item in context.guidance],
            "signature": context.signature,
            "unchanged_signatures": context.unchanged_signatures,
            "executed_actions": context.executed_actions,
            "superseded_action_ids": [str(item) for item in context.superseded_action_ids],
            "observations": [
                {
                    "action_id": str(item.action_id),
                    "type": item.action_type,
                    "status": item.status,
                    "reason_code": item.reason_code,
                }
                for item in context.observations
            ],
            "available_actions": list(context.available_actions),
            "unavailable_actions": [
                {"name": name, "reason": reason} for name, reason in context.unavailable_actions
            ],
            "mandate_summary": context.mandate_summary,
            "finish_verdict": context.finish_verdict,
            "first_of_drive": context.first_of_drive,
            "reflection": context.reflection,
        }
        try:
            data = self._client.decide(run.id, wire, self._profile)
        except HostError as exc:
            raise DecisionOutcomeUnknown(f"the decision was not observed ({exc})") from exc
        if data.get("kind") == "failed":
            raise DecisionFailed(_text(data.get("reason"), "the host decider failed"))
        try:
            return _decision(data)
        except HostProtocolError as exc:
            raise DecisionOutcomeUnknown(f"the decision was not observed ({exc})") from exc


class RemoteObjectiveHost:
    """Every objective-mode host seam as a protocol-2 callback."""

    def __init__(self, client: HostClient) -> None:
        self._client = client

    def mandate(self, run: RunSnapshot, /) -> Mandate:
        try:
            data = self._client.get_mandate(run.id)
        except HostError as exc:
            if exc.status_code in (404, 405, 501):
                raise ProtocolMismatch(
                    "the host serves an objective run but does not implement the objective "
                    f"protocol (protocol 2): {exc.detail}"
                ) from exc
            raise
        try:
            return Mandate.from_wire(data)
        except MandateInvalid as exc:
            raise HostProtocolError(f"the mandate is malformed ({exc})") from exc

    def resolve_claims(self, run: RunSnapshot, step: StepSnapshot, /) -> ResourceClaims | None:
        """``files`` are file claims and ``trees`` tree claims. ``writes`` does not say which
        kind its paths are, so they are read as trees (fail closed)."""
        data = self._client.resolve_claims(run.id, step.id)
        if data is None:
            return None
        fields: dict[str, list[str]] = {}
        for key in ("files", "trees", "writes", "commands", "destinations"):
            value = data.get(key, [])
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise HostProtocolError(f"claims field {key!r} must be an array of strings")
            fields[key] = value
        return ResourceClaims(
            writes=tuple(fields["files"]),
            trees=(*fields["trees"], *fields["writes"]),
            commands=tuple(fields["commands"]),
            destinations=tuple(fields["destinations"]),
        )

    def pending_guidance(self, run: RunSnapshot, /) -> Sequence[Guidance]:
        items: list[Guidance] = []
        for item in self._client.pending_guidance(run.id):
            guidance_id, text = item.get("id"), item.get("text")
            if not isinstance(guidance_id, str) or not guidance_id or not isinstance(text, str):
                raise HostProtocolError("a guidance item needs a string id and text")
            items.append(Guidance(guidance_id, text[:_MAX_GUIDANCE_CHARS]))
        return items

    def guidance_applied(
        self, run: RunSnapshot, guidance_ids: Sequence[str], decision_id: str, /
    ) -> None:
        self._client.guidance_applied(run.id, list(guidance_ids), decision_id)

    def progress_signature(self, run: RunSnapshot, /) -> ProgressSignature:
        data = self._client.progress_signature(run.id)
        digest = data.get("workspace_digest")
        checks = data.get("failing_checks", [])
        phase = data.get("phase", "")
        evidence = data.get("evidence", "")
        if (
            not isinstance(digest, str)
            or not isinstance(checks, list)
            or not all(isinstance(item, str) for item in checks)
            or not isinstance(phase, str)
            or not isinstance(evidence, str)
        ):
            raise HostProtocolError("the progress signature does not match its wire shape")
        return ProgressSignature(digest, frozenset(checks), phase, evidence)

    def usage(self, run: RunSnapshot, /) -> Usage | None:
        data = self._client.usage(run.id)
        tokens, cost = data.get("tokens"), data.get("cost")
        problem = usage_problem(tokens, cost)
        if problem is not None:
            raise HostProtocolError(problem)
        if tokens is None and cost is None:
            return None
        return Usage(tokens, cost)

    def verify_finish(self, run: RunSnapshot, decision: Decision[StepSnapshot], /) -> FinishVerdict:
        data = self._client.finish(run.id, decision.decision_id)
        accepted, deferred = data.get("accepted"), data.get("deferred", False)
        if not isinstance(accepted, bool):
            raise HostProtocolError("the finish verdict needs a boolean 'accepted'")
        if not isinstance(deferred, bool) or (accepted and deferred):
            raise HostProtocolError("'deferred' must be a boolean and never set with 'accepted'")
        return FinishVerdict(accepted, _text(data.get("reason"), ""), deferred=deferred)

    def admit(self, run: RunSnapshot, step: StepSnapshot, verdict: Verdict, /) -> None:
        try:
            self._client.admit(
                run.id,
                step.id,
                {
                    "decision": verdict.decision,
                    "reason_code": verdict.reason_code,
                    "level": int(verdict.level),
                    "idempotency": str(verdict.idempotency),
                    "effect_class": verdict.effect_class,
                    "mandate_digest": verdict.mandate_digest,
                    "action_digest": verdict.action_digest,
                },
            )
        except HostError as exc:
            if exc.status_code in (403, 409):
                raise AdmissionRefused(exc.detail) from exc
            raise

    def observe(self, run: RunSnapshot, step: StepSnapshot, observation: Observation, /) -> None:
        """No callback: the host recorded this outcome when it answered the invocation."""

    def retry(self, run: RunSnapshot, step: StepSnapshot, /) -> StepSnapshot:
        return StepSnapshot.from_wire(self._client.retry_step(run.id, step.id))

    def prerequisite_version(self, run: RunSnapshot, producer: StepSnapshot, /) -> str | None:
        current = self._client.get_step(producer.id)
        if current is None:
            return None
        row = StepSnapshot.from_wire(current)
        version = current.get("verified_input_version_v1")
        if (
            row.id != producer.id
            or row.status != "completed"
            or row.output_refs != producer.output_refs
        ):
            return None
        return version if isinstance(version, str) else None

    def check_lease(self) -> None:
        """No callback: every protocol callback carries the attempt's lease headers."""


def _decision(data: Mapping[str, Any]) -> Decision[StepSnapshot]:
    kind = data.get("kind")
    decision_id = data.get("decision_id")
    actions = data.get("actions", [])
    independent = data.get("independent", False)
    if not isinstance(kind, str) or kind not in DECISION_KINDS:
        raise HostProtocolError("the decision kind is not act, finish or blocked")
    if not isinstance(decision_id, str) or not decision_id:
        raise HostProtocolError("the decision needs a non-empty decision_id")
    if not isinstance(actions, list) or not all(isinstance(item, dict) for item in actions):
        raise HostProtocolError("the decision actions must be an array of step snapshots")
    if not isinstance(independent, bool):
        raise HostProtocolError("the decision 'independent' flag must be a boolean")
    problem = decision_problem(kind, actions)
    if problem is not None:
        raise HostProtocolError(problem)
    rows = tuple(StepSnapshot.from_wire(item) for item in actions)
    edges = None
    if "dependencies_v1" in data:
        try:
            edges = dependencies.decode([row.id for row in rows], data["dependencies_v1"])
        except ValueError as exc:
            raise HostProtocolError(str(exc)) from exc
    if not dependencies.matches(rows, edges):
        raise HostProtocolError("decision and row dependencies disagree")
    return Decision(
        kind=kind,
        decision_id=decision_id,
        actions=rows,
        dependencies_v1=edges,
        reason=_text(data.get("reason"), ""),
        independent=independent,
        rationale=_text(data.get("rationale"), ""),
    )


def _text(value: object, default: str) -> str:
    return value[:500] if isinstance(value, str) and value.strip() else default
