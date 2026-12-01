"""Deterministic run policies — the portable halves of the agent's two orthogonal gates.

* **Approval policy** (`classify_step` / `requires_stop`): whether a *permitted* step stops for a
  member. From 0.22.0 both are views of one effect-level predicate
  (:func:`slimx_agent.mandate.level_gate`): each stored ``approval_policy`` maps to the highest
  automatically admitted effect level (:data:`POLICY_AUTO_LEVEL`), L3 and above always stop, and
  a plan-mode step's tier is derived from its action descriptor, never stored beside it.
* **Tool policy** (`required_grant` / `permission_block_reason` / `normalize_grants`): whether a
  step is *permitted at all* for a run, based on its per-run grant list.

ControlRoom's ``services/agent/{approval_policy,tool_policy}.py`` re-export this module. Steps
and runs are read through :class:`~slimx_agent.store.StepView` / :class:`~slimx_agent.store.RunView`
so no ORM dependency exists here. Stored grant and pre-approval values are untrusted: anything
other than a list/tuple/set of strings grants nothing.

Recorded semantics, unchanged for every stored policy: ``manual`` and ``review_checkpoints``
share one predicate (review-tier, hard-gated and planner-flagged steps stop; auto-safe steps
run). ``every_action`` (0.22.0, AGENT-POLICY-001) is the strict policy: no automatic level.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from slimx_agent.actions import (
    AUTO_SAFE,
    EXTERNAL,
    HARD_GATED,
    MODEL,
    ORCHESTRATION,
    PERSISTENT,
    READ,
    REVIEW_RECOMMENDED,
    WRITE,
    ActionDescriptor,
    EffectLevel,
)
from slimx_agent.contracts import BUILTIN_ACTIONS, GRANTABLE_TOOLS
from slimx_agent.mandate import level_gate
from slimx_agent.store import RunView, StepView

__all__ = [
    "AUTO_SAFE",
    "CAPABILITY_BY_TYPE",
    "EXTERNAL",
    "GRANT_LABELS",
    "HARD_GATED",
    "MODEL",
    "ORCHESTRATION",
    "PERSISTENT",
    "POLICY_AUTO_LEVEL",
    "PREAPPROVABLE_STEP_TYPES",
    "READ",
    "REVIEW_RECOMMENDED",
    "WRITE",
    "classify_step",
    "grant_missing_reason",
    "granted_tools",
    "normalize_grants",
    "normalize_preapproved",
    "permission_block_reason",
    "policy_auto_level",
    "required_grant",
    "requires_stop",
    "step_arguments",
]

# Tier defaults. They must be true of EVERY action in the tier, because ``classify_step`` shows
# them at the approval gate. What a particular action does belongs in its descriptor's reason.
_REASON_BY_TIER: dict[str, str] = {
    AUTO_SAFE: "Additive, reversible step — runs automatically in Auto-complete.",
    REVIEW_RECOMMENDED: "A meaningful checkpoint — a good place to review before it runs.",
    HARD_GATED: "Safety checkpoint — always requires approval, even in Auto-complete.",
}

# Derived read-only views of the built-in catalog (no second table exists).
_TIER_BY_TYPE: Mapping[str, str] = {d.name: d.tier() for d in BUILTIN_ACTIONS.descriptors}
_GRANT_BY_TYPE: Mapping[str, str] = {
    d.name: d.grant for d in BUILTIN_ACTIONS.descriptors if d.grant is not None
}
CAPABILITY_BY_TYPE: Mapping[str, str] = {d.name: d.capability for d in BUILTIN_ACTIONS.descriptors}
# Step types a member may pre-authorize for the rest of ONE run ("approve all web research"):
# exactly the L1 per-use-consent reads. Writes, commits and plugins can never be pre-approved.
PREAPPROVABLE_STEP_TYPES: frozenset[str] = frozenset(
    d.name for d in BUILTIN_ACTIONS.descriptors if d.preapprovable
)

# The highest effect level each stored policy admits automatically (``None``: none), and whether
# it honors a planner's per-step review mark. Unknown policy strings behave like ``manual``.
POLICY_AUTO_LEVEL: Mapping[str, EffectLevel | None] = {
    "manual": EffectLevel.L0,
    "review_checkpoints": EffectLevel.L0,
    "auto_complete": EffectLevel.L2,
    "every_action": None,
}
_HONORS_REVIEW_MARKS: frozenset[str] = frozenset({"manual", "review_checkpoints", "every_action"})

# A plan-mode tier's representative effect level for the shared predicate. A classification
# outside the three tiers keeps its 0.21.0 meaning (only a review mark stops it).
_TIER_LEVEL: Mapping[str, EffectLevel] = {
    AUTO_SAFE: EffectLevel.L0,
    REVIEW_RECOMMENDED: EffectLevel.L2,
    HARD_GATED: EffectLevel.L3,
}


def policy_auto_level(policy: str) -> tuple[EffectLevel | None, bool]:
    """``(automatic level, honors review marks)`` for a stored policy (unknown → ``manual``)."""
    if policy in POLICY_AUTO_LEVEL:
        return POLICY_AUTO_LEVEL[policy], policy in _HONORS_REVIEW_MARKS
    return POLICY_AUTO_LEVEL["manual"], True


def step_arguments(step: object) -> Mapping[str, Any] | None:
    """A step's arguments when the host exposes them (``arguments``), else ``None``."""
    value = getattr(step, "arguments", None)
    return value if isinstance(value, Mapping) else None


def classify_step(step: StepView) -> tuple[str, str]:
    """Classify a step into a plan-mode tier with a plain-language reason (deterministic).

    The tier derives from the descriptor's effect profile for the step's visible arguments; an
    action whose level depends on unseen or invalid arguments receives its most restrictive
    tier. A type outside the catalog is review-recommended (and cannot dispatch anyway)."""
    descriptor = BUILTIN_ACTIONS.get(step.type)
    if descriptor is None:
        return REVIEW_RECOMMENDED, f"Unrecognized step type {step.type!r} — review before it runs."
    tier = descriptor.tier(_valid_arguments(descriptor, step))
    return tier, descriptor.reason or _REASON_BY_TIER[tier]


def _valid_arguments(descriptor: ActionDescriptor, step: object) -> Mapping[str, Any] | None:
    arguments = step_arguments(step)
    if arguments is None or descriptor.check_arguments(dict(arguments)) is not None:
        return None
    return arguments


def requires_stop(
    policy: str, classification: str, requires_approval: bool, *, preapproved: bool = False
) -> bool:
    """Whether execution must stop at this step for the given policy.

    One predicate (:func:`slimx_agent.mandate.level_gate`) over the tier's representative level:
    auto-safe is L0, review-recommended L2, hard-gated L3 — except that a pre-approved hard gate
    (allowlisted L1 reads only) is an L1 read with consent. So ``auto_complete`` (automatic
    level L2) stops only for hard gates and runs a pre-approved read; ``review_checkpoints`` and
    ``manual`` (L0, review marks honored) stop for review-tier, hard-gated and flagged steps;
    ``every_action`` stops for everything; any other policy string behaves like ``manual``.
    """
    auto_level, honors_marks = policy_auto_level(policy)
    review_mark = requires_approval and honors_marks
    if classification not in _TIER_LEVEL:
        return review_mark or auto_level is None
    level, per_use, consented = _TIER_LEVEL[classification], False, False
    if classification == HARD_GATED and preapproved:
        level, per_use, consented = EffectLevel.L1, True, True
    gate = level_gate(
        level,
        auto_level=auto_level,
        per_use_consent=per_use,
        consented=consented,
        review_mark=review_mark,
    )
    return gate is not None


def normalize_preapproved(value: object) -> frozenset[str]:
    """The pre-approvable step types a stored run value may clear — never anything else.

    Only a list/tuple/set of strings counts (a junk string or mapping pre-approves nothing),
    and membership is intersected with :data:`PREAPPROVABLE_STEP_TYPES`, so a stored value can
    never lower the gate of a write, plugin, or device action.
    """
    return frozenset(_string_members(value) & PREAPPROVABLE_STEP_TYPES)


# User-facing label per grant key, for honest UI/skip copy.
GRANT_LABELS: dict[str, str] = {
    "web_search": "Web search",
    "code_read": "Codebase (read-only)",
    "code_write": "Edit code (sandboxed patches)",
    "spawn_agents": "Sub-agents",
    "mcp_tools": "Connector tools (MCP)",
    "evidence_write": "Save notes & tags",
    "netops_read": "Network telemetry (read-only)",
    "netops_write": "Apply network changes",
    "plugin_tools": "Trusted tool plugins",
    "data_read": "Data sources (read-only SQL)",
}


def required_grant(step_type: str) -> str | None:
    """The grant key ``step_type`` needs to run, or ``None`` when it needs no explicit grant."""
    descriptor = BUILTIN_ACTIONS.get(step_type)
    return descriptor.grant if descriptor is not None else None


def granted_tools(run: RunView) -> set[str]:
    """The set of tool grants on a run. ``None`` (legacy) or a malformed value grants nothing."""
    return _string_members(run.allowed_tools_json)


def permission_block_reason(step: StepView, run: RunView) -> str | None:
    """Why ``step`` is not permitted for ``run``, or ``None`` if it is.

    Returns ``None`` for any step needing no grant. For a gated step, returns a plain-language
    reason when the run did not grant the required tool — the executor turns that into an honest
    skip, never a hard failure and never a silent run.
    """
    grant = required_grant(step.type)
    if grant is None:
        return None
    if grant in granted_tools(run):
        return None
    return grant_missing_reason(grant)


def grant_missing_reason(grant: str) -> str:
    """The honest skip text for a missing grant."""
    label = GRANT_LABELS.get(grant, grant)
    return (
        f"'{label}' was not enabled for this run — skipping (turn it on in the run's Tools to use "
        "it)."
    )


def normalize_grants(raw: Iterable[str] | None) -> list[str] | None:
    """Validate a client-supplied grant list: drop unknown/blank keys, dedupe, keep a stable order.

    ``None`` passes through as ``None`` (legacy — no optional tools), which is distinct from ``[]``
    (explicitly no tools). Both behave identically at runtime; preserving the distinction keeps a
    programmatic/legacy caller byte-for-byte unchanged.
    """
    if raw is None:
        return None
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        key = str(item).strip()
        if key and key in GRANTABLE_TOOLS and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _string_members(value: object) -> set[str]:
    """The string members of a stored list-like value; anything else contributes nothing."""
    if not isinstance(value, (list, tuple, set, frozenset)):
        return set()
    return {item for item in value if isinstance(item, str)}
