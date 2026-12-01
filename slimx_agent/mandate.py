"""Mandates and the effect-level policy.

A **mandate** is what a member authorized an objective run to do: the brief it serves (by
digest), the member, the highest effect level admitted without asking, the grants, the resource
scope (sandbox, writable file globs, protected paths, allowed commands, off-machine
destinations), the pre-approved per-use reads, and typed budgets. Guidance never changes it; a
change is a revision the host records under a member's decision.

The **policy** gives every proposed action exactly one verdict:

- ``refuse`` — the arguments are invalid, or a required grant is missing (approval can never
  supply a grant);
- ``ask`` — park the exact action for a member: L3 or above (always), a per-use read without
  consent, a write outside the scope or to a protected path, a command or destination outside
  the scope, a level above the automatic level, or a review mark the mandate honors;
- ``auto`` — everything else: admitted under the member's recorded delegated authority.

:func:`level_gate` is the one predicate behind both this policy and the plan-mode tiers in
:mod:`slimx_agent.policies`. Dependency rule: the standard library and this package only.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from slimx_agent.actions import (
    ActionDescriptor,
    ArgumentMap,
    EffectLevel,
    Idempotency,
    ResourceClaims,
    command_allowed,
    normalized_path,
    path_matches,
)

# Verdicts.
AUTO: Final = "auto"
ASK: Final = "ask"
REFUSE: Final = "refuse"

# Reason codes (stable; hosts and events carry them).
REASON_ADMITTED: Final = "admitted"
REASON_INVALID_ARGUMENTS: Final = "invalid_arguments"
REASON_GRANT_MISSING: Final = "grant_missing"
REASON_HARD_GATE: Final = "hard_gate"
REASON_CONSENT_REQUIRED: Final = "consent_required"
REASON_OUT_OF_SCOPE: Final = "out_of_scope"
REASON_PROTECTED_PATH: Final = "protected_path"
REASON_COMMAND_NOT_IN_SCOPE: Final = "command_not_in_scope"
REASON_DESTINATION_NOT_IN_SCOPE: Final = "destination_not_in_scope"
REASON_EVERY_ACTION: Final = "every_action"
REASON_ABOVE_LEVEL: Final = "above_level"
REASON_REVIEW_MARK: Final = "review_mark"
REASON_UNREGISTERED: Final = "unregistered"
REASON_HOST_REFUSED: Final = "host_refused"

_REASON_TEXT: dict[str, str] = {
    REASON_ADMITTED: "Inside this run's mandate — admitted under the member's delegated authority.",
    REASON_INVALID_ARGUMENTS: "The action's arguments do not match its declared shape.",
    REASON_HARD_GATE: "External or unclassifiable effect — always asks a member.",
    REASON_CONSENT_REQUIRED: "Leaves this machine — asks a member unless pre-approved.",
    REASON_OUT_OF_SCOPE: "Writes outside the files this run may change — asks a member.",
    REASON_PROTECTED_PATH: "Changes a protected file such as a check — asks a member.",
    REASON_COMMAND_NOT_IN_SCOPE: "Runs a command this run was not given — asks a member.",
    REASON_DESTINATION_NOT_IN_SCOPE: "Reaches a destination outside this run's scope — asks.",
    REASON_EVERY_ACTION: "This run's policy asks a member before every action.",
    REASON_ABOVE_LEVEL: "Its effect is above what this run may do automatically — asks.",
    REASON_REVIEW_MARK: "Marked for review — asks a member.",
    REASON_UNREGISTERED: "No complete action descriptor or handler is registered for it.",
    REASON_HOST_REFUSED: "The host refused automatic admission — asks a member.",
}

MAX_AUTOMATIC_LEVEL: Final = EffectLevel.L2


class MandateInvalid(ValueError):
    """A mandate value is malformed; an objective run never drives under it."""


@dataclass(frozen=True)
class ResourceScope:
    """Where a mandate's automatic authority reaches.

    ``sandbox`` is the host's identity for the run's working copy (the host checks it; the
    engine carries it in the digest). ``file_globs`` are the sandbox-relative paths writes may
    touch (``*`` and ``**`` both cross ``/``). ``protected_paths`` always ask, even inside the
    globs (checks, tests, their configuration). ``allowed_commands`` are argv prefixes, or
    ``"*"`` for any command in the host's attested isolated runner. ``destinations`` are the
    off-machine destinations admitted without asking.
    """

    sandbox: str | None = None
    file_globs: tuple[str, ...] = ("**",)
    protected_paths: tuple[str, ...] = ()
    allowed_commands: tuple[str, ...] = ()
    destinations: tuple[str, ...] = ()


@dataclass(frozen=True)
class Budgets:
    """Typed objective-run limits (AGENT-LIMIT). ``None`` means unbounded.

    ``max_actions`` counts executed actions (completed or failed; honest skips are free);
    ``max_wall_seconds`` bounds one drive; ``max_decisions`` counts decider turns;
    ``max_tokens``/``max_cost`` apply when the host reports usage; ``no_progress_limit`` is how
    many consecutive unchanged progress signatures pause the run.
    """

    max_actions: int | None = 60
    max_decisions: int | None = None
    max_wall_seconds: int | None = 1800
    max_tokens: int | None = None
    max_cost: float | None = None
    no_progress_limit: int = 2


DEFAULT_BUDGETS: Final = Budgets()


@dataclass(frozen=True)
class Mandate:
    """What a member authorized an objective run to do. See the module docstring."""

    brief_digest: str
    actor: str
    auto_level: EffectLevel | None
    grants: frozenset[str]
    scope: ResourceScope = field(default_factory=ResourceScope)
    budgets: Budgets = DEFAULT_BUDGETS
    consented: frozenset[str] = frozenset()
    honor_review_marks: bool = False

    def authority(self) -> dict[str, Any]:
        """The authority fields in canonical form. Budgets are limits, not authority: raising
        one is not a mandate revision and does not invalidate a pending ask."""
        return {
            "brief_digest": self.brief_digest,
            "actor": self.actor,
            "auto_level": None if self.auto_level is None else int(self.auto_level),
            "grants": sorted(self.grants),
            "scope": {
                "sandbox": self.scope.sandbox,
                "file_globs": sorted(self.scope.file_globs),
                "protected_paths": sorted(self.scope.protected_paths),
                "allowed_commands": sorted(self.scope.allowed_commands),
                "destinations": sorted(self.scope.destinations),
            },
            "consented": sorted(self.consented),
            "honor_review_marks": self.honor_review_marks,
        }

    def digest(self) -> str:
        """``sha256:<hex>`` of the canonical authority: the identity a member's decision binds."""
        canonical = json.dumps(self.authority(), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_wire(self) -> dict[str, Any]:
        budgets = self.budgets
        return {
            **self.authority(),
            "budgets": {
                "max_actions": budgets.max_actions,
                "max_decisions": budgets.max_decisions,
                "max_wall_seconds": budgets.max_wall_seconds,
                "max_tokens": budgets.max_tokens,
                "max_cost": budgets.max_cost,
                "no_progress_limit": budgets.no_progress_limit,
            },
        }

    @classmethod
    def from_wire(cls, data: object) -> Mandate:
        """Parse a mandate strictly. Unknown fields are refused: a field this engine does not
        understand could be a restriction it would otherwise ignore."""
        body = _object(data, "mandate")
        _known(body, "mandate", _MANDATE_FIELDS)
        level = body.get("auto_level")
        if level is not None and (
            isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= 2
        ):
            raise MandateInvalid("mandate auto_level must be 0, 1, 2 or null")
        scope = _object(body.get("scope", {}), "mandate scope")
        _known(scope, "mandate scope", _SCOPE_FIELDS)
        budgets = _object(body.get("budgets", {}), "mandate budgets")
        _known(budgets, "mandate budgets", _BUDGET_FIELDS)
        honor = body.get("honor_review_marks", False)
        if not isinstance(honor, bool):
            raise MandateInvalid("mandate honor_review_marks must be a boolean")
        sandbox = scope.get("sandbox")
        if sandbox is not None and not isinstance(sandbox, str):
            raise MandateInvalid("mandate scope sandbox must be a string or null")
        return cls(
            brief_digest=_text(body.get("brief_digest"), "brief_digest"),
            actor=_text(body.get("actor"), "actor"),
            auto_level=None if level is None else EffectLevel(level),
            grants=frozenset(_texts(body.get("grants", []), "grants")),
            scope=ResourceScope(
                sandbox=sandbox,
                file_globs=tuple(_texts(scope.get("file_globs", ["**"]), "file_globs")),
                protected_paths=tuple(_texts(scope.get("protected_paths", []), "protected")),
                allowed_commands=tuple(_texts(scope.get("allowed_commands", []), "commands")),
                destinations=tuple(_texts(scope.get("destinations", []), "destinations")),
            ),
            budgets=Budgets(
                max_actions=_limit(budgets, "max_actions", DEFAULT_BUDGETS.max_actions),
                max_decisions=_limit(budgets, "max_decisions", DEFAULT_BUDGETS.max_decisions),
                max_wall_seconds=_limit(
                    budgets, "max_wall_seconds", DEFAULT_BUDGETS.max_wall_seconds
                ),
                max_tokens=_limit(budgets, "max_tokens", DEFAULT_BUDGETS.max_tokens),
                max_cost=_cost(budgets.get("max_cost")),
                no_progress_limit=_no_progress_limit(budgets.get("no_progress_limit", 2)),
            ),
            consented=frozenset(_texts(body.get("consented", []), "consented")),
            honor_review_marks=honor,
        )

    def write_verdict(self, paths: Iterable[str]) -> str | None:
        """The ask reason for writing ``paths`` under this mandate, or ``None`` when all are in
        scope. Hosts apply a command's file delta through this same rule."""
        return _write_reason(tuple(paths), self.scope)


_MANDATE_FIELDS = frozenset(
    {
        "brief_digest",
        "actor",
        "auto_level",
        "grants",
        "scope",
        "budgets",
        "consented",
        "honor_review_marks",
    }
)
_SCOPE_FIELDS = frozenset(
    {"sandbox", "file_globs", "protected_paths", "allowed_commands", "destinations"}
)
_BUDGET_FIELDS = frozenset(
    {
        "max_actions",
        "max_decisions",
        "max_wall_seconds",
        "max_tokens",
        "max_cost",
        "no_progress_limit",
    }
)


@dataclass(frozen=True)
class Verdict:
    """The policy's answer for one action under one mandate."""

    decision: str
    reason_code: str
    level: EffectLevel
    idempotency: Idempotency
    effect_class: str = ""

    @property
    def reason(self) -> str:
        return reason_text(self.reason_code)


def reason_text(reason_code: str) -> str:
    """The plain-language sentence for a reason code (the code itself when it has none)."""
    return _REASON_TEXT.get(reason_code, reason_code)


def level_gate(
    level: EffectLevel,
    *,
    auto_level: EffectLevel | None,
    per_use_consent: bool,
    consented: bool,
    review_mark: bool,
) -> str | None:
    """The reason code an action must stop for a member, or ``None`` when it is admitted.

    The single effect-level predicate: L3 and above always stop; a per-use read stops without
    consent; with no automatic level everything stops; above the automatic level stops; a
    review mark stops. Scope and grants are checked before it by :func:`evaluate`.
    """
    if level >= EffectLevel.L3:
        return REASON_HARD_GATE
    if per_use_consent and not consented:
        return REASON_CONSENT_REQUIRED
    if auto_level is None:
        return REASON_EVERY_ACTION
    if level > min(auto_level, MAX_AUTOMATIC_LEVEL):
        return REASON_ABOVE_LEVEL
    if review_mark:
        return REASON_REVIEW_MARK
    return None


def evaluate(
    descriptor: ActionDescriptor,
    arguments: ArgumentMap | None,
    mandate: Mandate,
    *,
    run_grants: Iterable[str],
    review_mark: bool = False,
) -> Verdict:
    """The verdict for one proposed action. ``run_grants`` are the run's own grants: a grant
    counts only when both the run and the mandate hold it."""
    if arguments is not None:
        problem = descriptor.check_arguments(dict(arguments))
        if problem is not None:
            ceiling = descriptor.profile(None)
            return Verdict(REFUSE, REASON_INVALID_ARGUMENTS, ceiling.level, ceiling.idempotency)
    profile = descriptor.profile(arguments)

    def verdict(decision: str, code: str) -> Verdict:
        return Verdict(decision, code, profile.level, profile.idempotency, profile.effect_class)

    if descriptor.grant is not None and (
        descriptor.grant not in set(run_grants) or descriptor.grant not in mandate.grants
    ):
        return verdict(REFUSE, REASON_GRANT_MISSING)
    if profile.level >= EffectLevel.L3:
        return verdict(ASK, REASON_HARD_GATE)
    scope_code = _scope_reason(profile.claims, arguments, mandate.scope)
    if scope_code is not None:
        return verdict(ASK, scope_code)
    code = level_gate(
        profile.level,
        auto_level=mandate.auto_level,
        per_use_consent=descriptor.per_use_consent,
        consented=descriptor.preapprovable and descriptor.name in mandate.consented,
        review_mark=review_mark and mandate.honor_review_marks,
    )
    if code is not None:
        return verdict(ASK, code)
    return verdict(AUTO, REASON_ADMITTED)


def _scope_reason(
    claims: ResourceClaims, arguments: ArgumentMap | None, scope: ResourceScope
) -> str | None:
    reason = _write_reason(claims.writes, scope)
    if reason is not None:
        return reason
    if claims.commands and not command_allowed(arguments or {}, scope.allowed_commands):
        return REASON_COMMAND_NOT_IN_SCOPE
    if any(destination not in scope.destinations for destination in claims.destinations):
        return REASON_DESTINATION_NOT_IN_SCOPE
    return None


def _write_reason(paths: tuple[str, ...], scope: ResourceScope) -> str | None:
    for raw in paths:
        path = normalized_path(raw)
        if path is None:
            return REASON_OUT_OF_SCOPE
        if path_matches(path, scope.protected_paths):
            return REASON_PROTECTED_PATH
        if not path_matches(path, scope.file_globs):
            return REASON_OUT_OF_SCOPE
    return None


# --------------------------------------------------------------------------- strict parsing


def _object(value: object, what: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise MandateInvalid(f"{what} must be an object")
    return value


def _known(body: Mapping[str, object], what: str, allowed: frozenset[str]) -> None:
    unknown = sorted(str(key) for key in body if key not in allowed)
    if unknown:
        raise MandateInvalid(f"{what} has unknown fields: {', '.join(unknown)}")


def _text(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MandateInvalid(f"mandate {what} must be a non-empty string")
    return value


def _texts(value: object, what: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise MandateInvalid(f"mandate {what} must be an array of strings")
    return list(value)


def _limit(body: Mapping[str, object], key: str, default: int | None) -> int | None:
    if key not in body:
        return default
    value = body[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise MandateInvalid(f"mandate budget {key} must be a positive integer or null")
    return value


def _cost(value: object) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
    ):
        raise MandateInvalid("mandate budget max_cost must be a finite non-negative number")
    return float(value)


def _no_progress_limit(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise MandateInvalid("mandate budget no_progress_limit must be a positive integer")
    return value
