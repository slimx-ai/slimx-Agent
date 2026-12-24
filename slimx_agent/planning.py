"""The earlier planning names, kept for code that imports them; new code uses ``planner``.

``slimx_agent.planner`` owns the plan schema, prompt, checks and repairs. The names here are its
own objects, or thin calls into it for a host that only knows its grants. There is no step limit:
a host that wants one passes ``max_proposed_steps`` to :class:`slimx_agent.planner.PlanRequest`
or to :func:`slimx_agent.planner.validate_plan`.

Only the completion self-check below is this module's own.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from slimx_agent import policies
from slimx_agent.contracts import ALLOWED_STEP_TYPES, BUILTIN_ACTIONS
from slimx_agent.planner.check import repair_plan_data as _repair_plan_data
from slimx_agent.planner.check import validate_plan as _validate_plan
from slimx_agent.planner.contract import PlanContext, PlanRequest, StepOption
from slimx_agent.planner.prompt import render
from slimx_agent.planner.schema import (
    AgentPlan,
    AgentPlanStep,
    PlanGenerationError,
    PlanValidationError,
    SlimXAgentPlan,
    SlimXAgentPlanStep,
    SlimXResearchCheck,
)

__all__ = [
    "NEVER_ADVERTISED_STEP_TYPES",
    "AgentPlan",
    "AgentPlanStep",
    "PlanGenerationError",
    "PlanValidationError",
    "SlimXAgentPlan",
    "SlimXAgentPlanStep",
    "SlimXOutcomeVerdict",
    "SlimXResearchCheck",
    "advertised_step_types",
    "build_planner_prompt",
    "build_self_check_prompt",
    "repair_plan_data",
    "validate_plan",
]

# Step types the portable prompt never advertises, even when granted: they need structured
# params a free-form plan cannot carry reliably (mcp_call, plugin_tool), must never be invented
# by a model (netops writes), or need a run mode this prompt does not know (research_iterate).
# They enter plans through templates or APIs instead.
NEVER_ADVERTISED_STEP_TYPES: frozenset[str] = frozenset(
    {"mcp_call", "plugin_tool", "netops_apply", "netops_auto_apply", "research_iterate"}
)


def repair_plan_data(data: object) -> object:
    """:func:`slimx_agent.planner.repair_plan_data`, keeping every ``input_refs`` key."""
    return _repair_plan_data(data)


def validate_plan(data: object) -> AgentPlan:
    """:func:`slimx_agent.planner.validate_plan` against the shared vocabulary only."""
    return _validate_plan(data)


def advertised_step_types(allowed_tools: Iterable[str] | None = None) -> tuple[str, ...]:
    """The step types the portable prompt offers for a run with ``allowed_tools`` granted.

    A type is advertised only when it is not in :data:`NEVER_ADVERTISED_STEP_TYPES` and its
    required grant (``policies.required_grant``) is absent or granted — the same grant map the
    engine's permission gate enforces, so the prompt never offers a step that would only be
    skipped. Order follows ``ALLOWED_STEP_TYPES``."""
    grants = {grant for grant in allowed_tools or () if isinstance(grant, str)}
    return tuple(
        step_type
        for step_type in ALLOWED_STEP_TYPES
        if step_type not in NEVER_ADVERTISED_STEP_TYPES
        and ((grant := policies.required_grant(step_type)) is None or grant in grants)
    )


def build_planner_prompt(
    goal: str,
    *,
    feedback: str | None = None,
    review_context: str | None = None,
    allowed_tools: Iterable[str] | None = None,
    prior_results: bool = False,
    evidence_hint: str | None = None,
) -> str:
    """The ordinary planner prompt for a host that only knows its grants: each step type is
    described by the package's own action catalog."""
    summaries = {item.name: item.summary for item in BUILTIN_ACTIONS.descriptors}
    request = PlanRequest(
        goal=goal,
        shape="steps",
        max_proposed_steps=None,
        offered=tuple(
            StepOption(step_type, summaries.get(step_type, ""))
            for step_type in advertised_step_types(allowed_tools)
        ),
        context=PlanContext(
            feedback=feedback,
            review=review_context,
            prior_results=prior_results,
            evidence=evidence_hint,
        ),
    )
    return render(request).text


# --- Completion self-check (v3 autonomy) ----------------------------------------------------
# Defaulted dataclass for the structured verdict a completed run is checked against its goal
# with (AGENT_AUTO_ITERATE). Defaults make weak local models construct; ``satisfied=True`` is
# the fail-safe — a malformed verdict never triggers an iteration.


@dataclass
class SlimXOutcomeVerdict:
    satisfied: bool = True
    gaps: list[str] = field(default_factory=list)


def build_self_check_prompt(goal: str, result_text: str) -> str:
    return (
        "You verify whether an AI agent's result satisfies the user's goal. Output JSON ONLY, "
        "matching the schema: satisfied (boolean), gaps (list of strings). Set satisfied=true "
        "unless something MATERIAL the goal asked for is missing. List at most 3 concrete, "
        "actionable gaps (an unanswered part of the goal, missing analysis, unsupported claims). "
        "Never invent scope beyond the goal.\n\n"
        f"Goal: {goal}\n\nResult:\n{result_text}"
    )
