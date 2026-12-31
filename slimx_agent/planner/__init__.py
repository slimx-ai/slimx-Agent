"""The planner: one owner for what a plan is, how it is asked for and how a reply becomes one.

Plain data in, plain data out. A host builds a :class:`PlanRequest`, sends what :func:`render`
returns through its own model call, and gives the reply to :func:`read`; a refused reply raises
:class:`PlanValidationError`, whose text is the feedback for another attempt. A build then goes
through :func:`repair_build`, a research checkpoint through :func:`extend`, and a Progressive
document through ``slimx_agent.planner.graph``.

The host keeps everything that acts: model calls and their retries, cancellation, capacity,
privacy, readiness, grants, approval, storage and history. A plan authorizes nothing.

There is no default step limit. ``PlanRequest.max_proposed_steps`` is the caller's explicit limit
on what a model may write in one reply; steps added, derived, copied or stored are never counted.
"""

from slimx_agent.planner.build import repair_build
from slimx_agent.planner.check import (
    extend,
    read,
    repair_plan_data,
    validate_plan,
    with_research_checkpoint,
)
from slimx_agent.planner.contract import (
    CONTRACT,
    BuildChecks,
    BuildFacts,
    PlanContext,
    PlanContractError,
    PlanRequest,
    RequirementLimits,
    StepOption,
    UnavailableStep,
)
from slimx_agent.planner.prompt import (
    PlanPrompt,
    attached_documents_section,
    build_research_check_prompt,
    constraints_section,
    conversation_thread_section,
    render,
)
from slimx_agent.planner.review import MissingEvidence, PlanChange, PlanReview, read_review
from slimx_agent.planner.schema import (
    AgentPlan,
    AgentPlanStep,
    PlanGenerationError,
    PlanValidationError,
    RetryablePlanValidationError,
    SlimXResearchCheck,
    ordered_build_proposal,
    reply_schema,
)

__all__ = [
    "CONTRACT",
    "AgentPlan",
    "AgentPlanStep",
    "BuildChecks",
    "BuildFacts",
    "MissingEvidence",
    "PlanChange",
    "PlanContext",
    "PlanContractError",
    "PlanGenerationError",
    "PlanPrompt",
    "PlanRequest",
    "PlanReview",
    "PlanValidationError",
    "RequirementLimits",
    "RetryablePlanValidationError",
    "SlimXResearchCheck",
    "StepOption",
    "UnavailableStep",
    "attached_documents_section",
    "build_research_check_prompt",
    "constraints_section",
    "conversation_thread_section",
    "extend",
    "ordered_build_proposal",
    "read",
    "read_review",
    "render",
    "repair_build",
    "repair_plan_data",
    "reply_schema",
    "validate_plan",
    "with_research_checkpoint",
]
