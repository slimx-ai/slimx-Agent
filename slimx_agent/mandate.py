"""Mandates and the effect-level policy.

A **mandate** is what a member authorized an objective run to do: the brief it serves (by
digest), the member, the highest effect level admitted without asking, the grants, the resource
scope (sandbox, writable file globs, protected paths, allowed commands, off-machine
destinations), the pre-approved per-use reads, and typed budgets. Guidance never changes it; a
change is a revision the host records under a member's decision.

Scope fails closed: an omitted or empty scope puts nothing in scope, so every write and every
claimed command or destination asks. A host that wants the whole working copy states
``file_globs=("**",)`` explicitly, together with its protected paths.

The run's stored ``approval_policy`` caps it: the **effective** automatic level is the lower of
the mandate's and the policy's (:meth:`Mandate.effective`), so an ``every_action`` run is never
admitted automatically, whatever its mandate says.

The **policy** gives every proposed action exactly one verdict, checked in this order:

- ``refuse`` — a required grant is missing from the run or the mandate (approval never supplies
  one); the arguments are visible and do not match the descriptor, or name a file whose path is
  not in its exact canonical form (for every descriptor, before any ask, so an approval can never
  make them dispatchable); the host resolved an indirect write to such a path
  (``invalid_claims``); the descriptor raised while evaluating them;
- ``ask`` — park the exact action for a member: L3 or above (always); claims that cannot be
  established (arguments not visible, a required kind of claim missing, an indirect write the
  host could not resolve, a derived level above the declared one); a write outside the scope
  or to a protected path, by the rule of its kind (a file, or a tree that may be a directory:
  see :class:`~slimx_agent.actions.ResourceClaims`); a claimed command or destination outside
  the scope; a per-use read
  without consent at its derived level; no automatic level; a level above the effective
  automatic level; a review mark the effective mandate honors;
- ``auto`` — everything else: admitted under the member's recorded delegated authority.

Every verdict carries the effective mandate's digest and the action's digest (for an indirect
write, over the host-resolved claims too), so a host can bind its receipt to both and refuse a
race between reading the mandate and admitting.

:func:`level_gate` is the one predicate behind both this policy and the plan-mode tiers in
:mod:`slimx_agent.policies`. Dependency rule: the standard library and this package only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Final

from slimx_agent.actions import (
    EXACT_COMMAND,
    ActionDescriptor,
    ActionProfile,
    ArgumentMap,
    ClaimError,
    EffectLevel,
    Idempotency,
    ResourceClaims,
    action_digest,
    command_allowed,
    file_protected,
    finite_number,
    path_matches,
    path_problem,
    tree_in_scope,
    tree_protected,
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
REASON_CLAIMS_UNESTABLISHED: Final = "claims_unestablished"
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
REASON_DESCRIPTOR_ERROR: Final = "descriptor_error"
REASON_INVALID_CLAIMS: Final = "invalid_claims"
REASON_SUPERSEDED: Final = "superseded"

_REASON_TEXT: dict[str, str] = {
    REASON_ADMITTED: "Inside this run's mandate — admitted under the member's delegated authority.",
    REASON_INVALID_ARGUMENTS: "The action's arguments do not match its declared shape.",
    REASON_HARD_GATE: "A shared, external or unclassifiable effect — always asks a member.",
    REASON_CLAIMS_UNESTABLISHED: "What this action would change could not be established — asks.",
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
    REASON_DESCRIPTOR_ERROR: "The action's descriptor could not evaluate it — refused.",
    REASON_INVALID_CLAIMS: "The host named a file in a form other than its exact one — refused.",
    REASON_SUPERSEDED: "Superseded by member guidance — it never runs; the decider may propose it.",
}

MAX_AUTOMATIC_LEVEL: Final = EffectLevel.L2

# The highest effect level each stored approval policy admits automatically (``None``: none) and
# whether it honors a planner's per-step review mark. Unknown policy strings behave like
# ``manual``; in objective mode a missing (legacy) policy also behaves like ``manual``.
POLICY_AUTO_LEVEL: Mapping[str, EffectLevel | None] = {
    "manual": EffectLevel.L0,
    "review_checkpoints": EffectLevel.L0,
    "auto_complete": EffectLevel.L2,
    "every_action": None,
}
_HONORS_REVIEW_MARKS: frozenset[str] = frozenset({"manual", "review_checkpoints", "every_action"})


def policy_auto_level(policy: str | None) -> tuple[EffectLevel | None, bool]:
    """``(automatic level, honors review marks)`` for a stored policy (unknown → ``manual``)."""
    if policy is not None and policy in POLICY_AUTO_LEVEL:
        return POLICY_AUTO_LEVEL[policy], policy in _HONORS_REVIEW_MARKS
    return POLICY_AUTO_LEVEL["manual"], True


class MandateInvalid(ValueError):
    """A mandate value is malformed; an objective run never drives under it."""


@dataclass(frozen=True)
class ResourceScope:
    """Where a mandate's automatic authority reaches.

    ``sandbox`` is the host's identity for the run's working copy (the host checks it; the engine
    carries it in the digest). ``file_globs`` are the sandbox-relative paths writes may touch
    (``*`` and ``**`` both cross ``/``); a tree claim is in scope only under a glob that covers
    everything beneath it (``**``, or a literal directory followed by ``/**``). Writes that
    ``protected_paths`` cover always ask, even inside the globs (checks, tests, their
    configuration); there an all-``*`` segment (``**/``) may also match no directory, a file
    claim asks when it or any directory above it matches, and a tree claim asks whenever a
    protected pattern could reach anything beneath it. ``allowed_commands`` are argv
    prefixes, or ``"*"`` for any command in the host's attested isolated runner.
    ``destinations`` are the off-machine destinations admitted without asking.

    Every field defaults to empty, and empty means nothing: ``ResourceScope()`` admits no write,
    no command and no destination without asking. There is no implicit ``"**"``. Globs and
    protected paths are matched against exact canonical paths, so they must be canonical
    patterns themselves (:func:`~slimx_agent.actions.path_problem`): a protected ``./tests/**``
    would otherwise protect nothing.
    """

    sandbox: str | None = None
    file_globs: tuple[str, ...] = ()
    protected_paths: tuple[str, ...] = ()
    allowed_commands: tuple[str, ...] = ()
    destinations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        sandbox: object = self.sandbox
        if sandbox is not None and not isinstance(sandbox, str):
            raise MandateInvalid("mandate scope sandbox must be a string or null")
        for name in ("file_globs", "protected_paths", "allowed_commands", "destinations"):
            object.__setattr__(self, name, _names(getattr(self, name), f"scope {name}"))
        for name in ("file_globs", "protected_paths"):
            for pattern in getattr(self, name):
                problem = path_problem(pattern, pattern=True)
                if problem is not None:
                    raise MandateInvalid(f"mandate scope {name}: {problem} ({pattern[:64]!r})")


@dataclass(frozen=True)
class Budgets:
    """Typed objective-run limits (AGENT-LIMIT). ``None`` means no mandate limit; the engine's
    own per-drive ceilings (``engine.ENGINE_MAX_ACTIONS_PER_DRIVE`` and
    ``engine.ENGINE_MAX_DECISIONS_PER_DRIVE``) still apply.

    ``max_actions`` counts executed actions (completed or failed; honest skips are free);
    ``max_wall_seconds`` bounds one drive (each execution starts its own clock; it is not a
    lifetime limit for the run); ``max_decisions`` counts decider turns;
    ``max_tokens``/``max_cost`` apply when the host reports usage; ``no_progress_limit`` is how
    many consecutive unchanged progress signatures pause the run.
    """

    max_actions: int | None = 60
    max_decisions: int | None = None
    max_wall_seconds: int | None = 1800
    max_tokens: int | None = None
    max_cost: float | None = None
    no_progress_limit: int = 3

    def __post_init__(self) -> None:
        for name in ("max_actions", "max_decisions", "max_wall_seconds", "max_tokens"):
            value: object = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise MandateInvalid(f"mandate budget {name} must be a positive integer or null")
        cost: object = self.max_cost
        if cost is not None:
            number = finite_number(cost)  # an integer too large for a float is refused, not raised
            if number is None or number < 0:
                raise MandateInvalid("mandate budget max_cost must be a finite non-negative number")
            object.__setattr__(self, "max_cost", number)
        limit: object = self.no_progress_limit
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise MandateInvalid("mandate budget no_progress_limit must be a positive integer")


DEFAULT_BUDGETS: Final = Budgets()


@dataclass(frozen=True)
class Mandate:
    """What a member authorized an objective run to do. See the module docstring. Validated at
    construction exactly like :meth:`from_wire`. ``scope`` is required: a caller states it, and
    an empty :class:`ResourceScope` puts nothing in scope."""

    brief_digest: str
    actor: str
    auto_level: EffectLevel | None
    grants: frozenset[str]
    scope: ResourceScope
    budgets: Budgets = DEFAULT_BUDGETS
    consented: frozenset[str] = frozenset()
    honor_review_marks: bool = False

    def __post_init__(self) -> None:
        for name in ("brief_digest", "actor"):
            text: object = getattr(self, name)
            if not isinstance(text, str) or not text.strip():
                raise MandateInvalid(f"mandate {name} must be a non-empty string")
        level: object = self.auto_level
        if level is not None and (
            not isinstance(level, EffectLevel) or level > MAX_AUTOMATIC_LEVEL
        ):
            raise MandateInvalid("mandate auto_level must be L0, L1, L2 or None")
        object.__setattr__(self, "grants", frozenset(_names(self.grants, "grants")))
        object.__setattr__(self, "consented", frozenset(_names(self.consented, "consented")))
        scope: object = self.scope
        budgets: object = self.budgets
        marks: object = self.honor_review_marks
        if not isinstance(scope, ResourceScope):
            raise MandateInvalid("mandate scope must be a ResourceScope")
        if not isinstance(budgets, Budgets):
            raise MandateInvalid("mandate budgets must be Budgets")
        if not isinstance(marks, bool):
            raise MandateInvalid("mandate honor_review_marks must be a boolean")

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

    def effective(self, policy: str | None) -> Mandate:
        """This mandate capped by the run's stored approval policy: the lower automatic level of
        the two, and review marks honored when either honors them. A legacy (``None``) or
        unknown policy caps like ``manual``."""
        policy_level, policy_marks = policy_auto_level(policy)
        level = (
            None
            if self.auto_level is None or policy_level is None
            else min(self.auto_level, policy_level)
        )
        return replace(
            self, auto_level=level, honor_review_marks=self.honor_review_marks or policy_marks
        )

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
        understand could be a restriction it would otherwise ignore. An omitted ``scope``, or an
        omitted field inside it, is empty: nothing is in scope, so every write and command asks."""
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
        limits: dict[str, Any] = {key: budgets[key] for key in _BUDGET_FIELDS if key in budgets}
        return cls(
            brief_digest=_text(body.get("brief_digest"), "brief_digest"),
            actor=_text(body.get("actor"), "actor"),
            auto_level=None if level is None else EffectLevel(level),
            grants=frozenset(_texts(body.get("grants", []), "grants")),
            scope=ResourceScope(
                sandbox=_optional_text(scope.get("sandbox"), "scope sandbox"),
                file_globs=tuple(_texts(scope.get("file_globs", []), "file_globs")),
                protected_paths=tuple(_texts(scope.get("protected_paths", []), "protected")),
                allowed_commands=tuple(_texts(scope.get("allowed_commands", []), "commands")),
                destinations=tuple(_texts(scope.get("destinations", []), "destinations")),
            ),
            budgets=Budgets(**limits),
            consented=frozenset(_texts(body.get("consented", []), "consented")),
            honor_review_marks=_boolean(body.get("honor_review_marks", False)),
        )

    def write_verdict(self, paths: Iterable[str]) -> str | None:
        """The ask reason for writing the **files** ``paths`` under this mandate, or ``None`` when
        all are in scope: the policy's file rule, which hosts apply to a command's observed file
        delta (a ``run_command`` with ``apply``; its ``cwd`` names where it runs and is not a
        claim). A path that is not in its exact canonical form is never in scope."""
        return _file_reason(paths, self.scope)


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
    """The policy's answer for one action under one (effective) mandate."""

    decision: str
    reason_code: str
    level: EffectLevel
    idempotency: Idempotency
    effect_class: str = ""
    mandate_digest: str = ""
    action_digest: str = ""

    @property
    def reason(self) -> str:
        return reason_text(self.reason_code)


def reason_text(reason_code: str) -> str:
    """The plain-language sentence for a reason code (the code itself when it has none)."""
    return _REASON_TEXT.get(reason_code, reason_code)


LEVEL_MEANINGS: Mapping[EffectLevel, str] = {
    EffectLevel.L0: "reads and reasoning that stay inside this run",
    EffectLevel.L1: "reads of configured or remote sources, and computation",
    EffectLevel.L2: "draft writes to this run's own working copy and artifacts",
    EffectLevel.L3: "changes other people see, external preparations, unclassified effects",
    EffectLevel.L4: "changes to external systems or devices",
    EffectLevel.L5: "autonomous repeated external changes",
}

# The budgets a host can enforce only when it reports usage.
USAGE_BUDGETS: Final = frozenset({"tokens", "cost"})

# What :func:`describe_mandate` says about one action, by the category its rule falls in. The
# property tests check every category against :func:`evaluate`.
RULE_REFUSED: Final = "refused"
RULE_ASKED: Final = "always asked"
RULE_CONSENT: Final = "asked each use"
RULE_FREE: Final = "runs without asking"
RULE_SCOPED: Final = "runs without asking when in scope"
RULE_DERIVED: Final = "depends on its arguments"
RULE_HOST_CLAIMS: Final = "depends on what the host resolves"


def _listed(names: Iterable[str], none: str) -> str:
    items = sorted(names)
    return ", ".join(items) if items else none


def action_rule(
    descriptor: ActionDescriptor, mandate: Mandate, *, run_grants: Iterable[str] | None = None
) -> tuple[str, str]:
    """The category and the sentence :func:`describe_mandate` gives one action under ``mandate``
    (valid arguments, no review mark): the same order of rules as :func:`evaluate`."""
    grants = set(mandate.grants) if run_grants is None else set(run_grants) & mandate.grants
    if descriptor.grant is not None and descriptor.grant not in grants:
        return RULE_REFUSED, f"refused: it needs the {descriptor.grant} grant"
    auto = mandate.auto_level
    if descriptor.host_claims:
        if auto is None or descriptor.level >= EffectLevel.L3 or descriptor.level > auto:
            return RULE_ASKED, "always asked"
        sentence = (
            "runs without asking only when the host can tell what it writes and that is in "
            "scope; otherwise asked"
        )
        return RULE_HOST_CLAIMS, sentence
    if descriptor.derive is not None:
        if auto is None:
            return RULE_ASKED, "always asked"
        sentence = (
            f"its level depends on its arguments (up to L{int(descriptor.level)}): it runs "
            f"without asking only when that level is at most L{int(auto)} and what it writes, "
            "runs or reaches is in scope; otherwise asked"
        )
        return RULE_DERIVED, sentence
    if auto is None or descriptor.level >= EffectLevel.L3:
        return RULE_ASKED, f"always asked (L{int(descriptor.level)})"
    code = level_gate(
        descriptor.level,
        auto_level=auto,
        per_use_consent=descriptor.per_use_consent,
        consented=(
            descriptor.preapprovable
            and descriptor.level == EffectLevel.L1
            and descriptor.name in mandate.consented
        ),
        review_mark=False,
    )
    if code == REASON_CONSENT_REQUIRED:
        return RULE_CONSENT, "asked each use (it needs consent and is not pre-approved)"
    if code is not None:
        return (
            RULE_ASKED,
            f"always asked (L{int(descriptor.level)} is above your automatic level)",
        )
    if descriptor.declares_claims:
        sentence = (
            "runs without asking when what it writes, runs or reaches is in scope (below); "
            "otherwise asked"
        )
        return RULE_SCOPED, sentence
    return RULE_FREE, "runs without asking"


def describe_mandate(
    mandate: Mandate,
    actions: Iterable[ActionDescriptor] | None = None,
    *,
    run_grants: Iterable[str] | None = None,
    enforced_budgets: Iterable[str] = (),
) -> str:
    """The mandate in plain language, for the decider and for people: what runs without asking,
    what is asked, what is refused. Generated from the mandate's own fields and the host's
    actions by this one function, saying only what :func:`evaluate` enforces (each action's rule
    follows :func:`action_rule`). ``enforced_budgets`` names the usage budgets (``tokens``,
    ``cost``) the host can enforce: the others are not listed, because they would not hold.
    Omit actions to describe the stored grants. An explicit offer lists only grants
    its descriptors use and both the run and mandate hold.
    Pass the effective mandate (:meth:`Mandate.effective`)."""
    lines = [f"You act under a mandate given by {mandate.actor}."]
    level = mandate.auto_level
    if level is None:
        lines.append("Every action is asked of a member before it runs.")
    else:
        lines.append(
            f"Your automatic level is L{int(level)}: an action runs without asking only when its "
            f"effect level is at most L{int(level)} and everything it writes, runs or reaches is "
            "in the scope below; some reads also need consent each use. L3 and above are always "
            "asked."
        )
        lines.append(
            "Levels: "
            + "; ".join(f"L{int(each)} {LEVEL_MEANINGS[each]}" for each in EffectLevel)
            + "."
        )
    described = sorted(() if actions is None else actions, key=lambda descriptor: descriptor.name)
    visible = mandate.grants
    if actions is not None:
        # Reuse the same grants for the summary and each rule, even for one-shot inputs.
        run_grants = mandate.grants if run_grants is None else frozenset(run_grants)
        visible = (visible & run_grants).intersection(
            d.grant for d in described if d.grant is not None
        )
    if described:
        lines.append("Actions:")
        lines.extend(
            f"- {d.name} ({d.label}): {action_rule(d, mandate, run_grants=run_grants)[1]}"
            for d in described
        )
    lines.append(f"Grants: {_listed(visible, 'none')}. An action needing another grant is refused.")
    scope = mandate.scope
    lines.append(
        "Files you may change without asking: "
        + _listed(scope.file_globs, "none (every write is asked)")
        + "."
    )
    if scope.protected_paths:
        lines.append(
            "Protected (always asked, directories above them included for staged trees): "
            + _listed(scope.protected_paths, "")
            + "."
        )
    if "*" in scope.allowed_commands:
        lines.append("Commands: the mandate allows any command line without asking.")
    else:
        prefixes = [c for c in scope.allowed_commands if not c.startswith(EXACT_COMMAND)]
        exact = [
            c[len(EXACT_COMMAND) :] for c in scope.allowed_commands if c.startswith(EXACT_COMMAND)
        ]
        allowed = []
        if prefixes:
            allowed.append("those whose first words are " + _listed(prefixes, ""))
        if exact:
            allowed.append(
                "exactly "
                + _listed(exact, "")
                + " (nothing appended, no added environment, run from the workspace root; the "
                "files it changes are still judged by the file scope above)"
            )
        lines.append(
            "Commands without asking: "
            + ("; ".join(allowed) if allowed else "nothing (every command is asked)")
            + " (arguments may be single-quoted); a command line with other shell syntax "
            "(pipes, ;, &&, $, globs, double quotes) is asked."
        )
    lines.append(
        "Off-machine destinations without asking: " + _listed(scope.destinations, "none") + "."
    )
    if mandate.consented:
        lines.append(f"Pre-approved reads: {_listed(mandate.consented, '')}.")
    if mandate.honor_review_marks:
        lines.append("A step marked for review is asked of a member.")
    lines.append(
        "Arguments that do not match an action's schema, or name a path in a form other than "
        "its exact one, are refused."
    )
    budgets = mandate.budgets
    enforced = set(enforced_budgets)
    limits = [
        f"{value} {label}"
        for value, label in (
            (budgets.max_actions, "actions"),
            (budgets.max_decisions, "decisions"),
            (budgets.max_wall_seconds, "seconds per execution"),
            (budgets.max_tokens if "tokens" in enforced else None, "tokens"),
        )
        if value is not None
    ]
    if budgets.max_cost is not None and "cost" in enforced:
        limits.append(f"a cost of {budgets.max_cost:g}")
    lines.append("Budgets: " + (", ".join(limits) if limits else "no mandate limit") + ".")
    return "\n".join(lines)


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
    consent; with no automatic level everything stops; above the automatic level (never above
    L2) stops; a review mark stops. Grants, claims and scope are checked before it by
    :func:`evaluate`.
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
    resolved_claims: ResourceClaims | None = None,
) -> Verdict:
    """The verdict for one proposed action under an (already effective) mandate.

    ``run_grants`` are the run's own grants: a grant counts only when both the run and the
    mandate hold it. ``arguments`` is ``None`` when the engine cannot see them. Arguments it can
    see that do not match the descriptor are refused, for every descriptor, before any ask: an
    approval can never make them dispatchable. ``resolved_claims`` are the host's claims for an
    indirect write (``descriptor.host_claims``), part of the action digest; ``None`` leaves them
    unestablished. A descriptor that raises while evaluating is refused
    (``descriptor_error``), never an abort."""
    mandate_digest = mandate.digest()
    try:
        return _evaluate(
            descriptor,
            arguments,
            mandate,
            mandate_digest,
            run_grants=run_grants,
            review_mark=review_mark,
            resolved_claims=resolved_claims,
        )
    except Exception:  # noqa: BLE001 - a faulty descriptor refuses; it never aborts a drive
        level: object = getattr(descriptor, "level", None)
        return Verdict(
            REFUSE,
            REASON_DESCRIPTOR_ERROR,
            level if isinstance(level, EffectLevel) else EffectLevel.L5,
            Idempotency.MANUAL,
            "",
            mandate_digest,
        )


def _evaluate(
    descriptor: ActionDescriptor,
    arguments: ArgumentMap | None,
    mandate: Mandate,
    mandate_digest: str,
    *,
    run_grants: Iterable[str],
    review_mark: bool,
    resolved_claims: ResourceClaims | None,
) -> Verdict:
    digest = action_digest(
        descriptor.name,
        arguments,
        host_claims=descriptor.host_claims,
        resolved=resolved_claims,
    )
    seen: object = arguments  # an in-process host may hand over anything
    if seen is None:
        problem = None
    elif not isinstance(seen, Mapping):
        problem = "arguments must be an object"
    else:
        problem = descriptor.check_arguments(dict(seen))
    try:
        profile = descriptor.profile(arguments if problem is None else None)
    except ClaimError as exc:
        # An argument the extractor cannot read as a resource is never dropped: refused.
        problem = str(exc)
        profile = ActionProfile(descriptor.level, Idempotency.MANUAL, established=False)
    if problem is None and arguments is not None:
        # The paths the arguments name are checked as the exact strings the handler receives:
        # a spelling that is not canonical is refused, never rewritten.
        problem = _paths_problem((*profile.claims.writes, *profile.claims.trees))

    def verdict(decision: str, code: str) -> Verdict:
        return Verdict(
            decision,
            code,
            profile.level,
            profile.idempotency,
            profile.effect_class,
            mandate_digest,
            digest,
        )

    grants = set(run_grants)
    if descriptor.grant is not None and (
        descriptor.grant not in grants or descriptor.grant not in mandate.grants
    ):
        return verdict(REFUSE, REASON_GRANT_MISSING)
    if problem is not None:
        return verdict(REFUSE, REASON_INVALID_ARGUMENTS)
    claims, established = profile.claims, profile.established
    if descriptor.host_claims:
        claims = resolved_claims if resolved_claims is not None else ResourceClaims()
        established = resolved_claims is not None and not resolved_claims.lacks(
            descriptor.claim_kinds
        )
        if _paths_problem((*claims.writes, *claims.trees)) is not None:
            return verdict(REFUSE, REASON_INVALID_CLAIMS)
    if profile.level >= EffectLevel.L3:
        return verdict(ASK, REASON_HARD_GATE)
    if descriptor.declares_claims and not (arguments is not None and established):
        return verdict(ASK, REASON_CLAIMS_UNESTABLISHED)
    scope_code = _scope_reason(claims, mandate.scope)
    if scope_code is not None:
        return verdict(ASK, scope_code)
    code = level_gate(
        profile.level,
        auto_level=mandate.auto_level,
        per_use_consent=descriptor.per_use_consent,
        consented=(
            descriptor.preapprovable
            and profile.level == EffectLevel.L1
            and descriptor.name in mandate.consented
        ),
        review_mark=review_mark and mandate.honor_review_marks,
    )
    if code is not None:
        return verdict(ASK, code)
    return verdict(AUTO, REASON_ADMITTED)


def _scope_reason(claims: ResourceClaims, scope: ResourceScope) -> str | None:
    reason = _file_reason(claims.writes, scope) or _tree_reason(claims.trees, scope)
    if reason is not None:
        return reason
    if any(
        not command_allowed(command, scope.allowed_commands, settings=claims.command_settings)
        for command in claims.commands
    ):
        return REASON_COMMAND_NOT_IN_SCOPE
    if any(destination not in scope.destinations for destination in claims.destinations):
        return REASON_DESTINATION_NOT_IN_SCOPE
    return None


def _paths_problem(paths: Iterable[object]) -> str | None:
    """The first reason a claimed file path is not in its exact canonical form, or ``None``."""
    for path in paths:
        problem = path_problem(path)
        if problem is not None:
            return problem
    return None


def _file_reason(paths: Iterable[str], scope: ResourceScope) -> str | None:
    """The file rule, for the policy and :meth:`Mandate.write_verdict` alike: a spelling that is
    not canonical is never in scope; a file a protected pattern covers asks ``protected_path``
    (:func:`~slimx_agent.actions.file_protected`); otherwise a file is in scope only when it
    matches a ``file_globs`` pattern."""
    for path in paths:
        if path_problem(path) is not None:
            return REASON_OUT_OF_SCOPE
        if file_protected(path, scope.protected_paths):
            return REASON_PROTECTED_PATH
        if not path_matches(path, scope.file_globs):
            return REASON_OUT_OF_SCOPE
    return None


def _tree_reason(paths: Iterable[str], scope: ResourceScope) -> str | None:
    """The tree rule: a tree a protected pattern could reach at or beneath it asks
    ``protected_path`` (:func:`~slimx_agent.actions.tree_protected`, failing closed); otherwise a
    tree is in scope only when a ``file_globs`` pattern provably covers everything beneath it
    (:func:`~slimx_agent.actions.tree_in_scope`)."""
    for path in paths:
        if path_problem(path) is not None:
            return REASON_OUT_OF_SCOPE
        if tree_protected(path, scope.protected_paths):
            return REASON_PROTECTED_PATH
        if not tree_in_scope(path, scope.file_globs):
            return REASON_OUT_OF_SCOPE
    return None


# --------------------------------------------------------------------------- strict parsing


def _names(value: object, what: str) -> tuple[str, ...]:
    """A collection of names as a tuple; a bare string or a non-string member is refused."""
    if isinstance(value, str) or not isinstance(value, (list, tuple, set, frozenset)):
        raise MandateInvalid(f"mandate {what} must be a collection of names")
    if not all(isinstance(item, str) for item in value):
        raise MandateInvalid(f"mandate {what} must hold only strings")
    return tuple(value)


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


def _optional_text(value: object, what: str) -> str | None:
    if value is None or isinstance(value, str):
        return value
    raise MandateInvalid(f"mandate {what} must be a string or null")


def _boolean(value: object) -> bool:
    if not isinstance(value, bool):
        raise MandateInvalid("mandate honor_review_marks must be a boolean")
    return value


def _texts(value: object, what: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise MandateInvalid(f"mandate {what} must be an array of strings")
    return list(value)
