"""What a planner model is asked to return, and the plan it becomes.

Two families on purpose. The ``SlimX*`` dataclasses are reply shapes for a structured-output call;
a provider that enforces a grammar gets the JSON schema of :func:`reply_schema` instead.
``AgentPlan`` and ``AgentPlanStep`` validate what came back: an unknown step type, a missing
field or an over-long proposal is refused here and never trusted from the model.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationInfo, field_validator, model_validator

from slimx_agent.contracts import ALLOWED_STEP_TYPES
from slimx_agent.planner.contract import PlanRequest, RequirementLimits

#: The validation context key that carries a caller's proposal limit (``planner.check``).
PROPOSED_LIMIT = "max_proposed_steps"


# --- Schema sent to SlimX structured output (dataclasses, like SlimXTagSuggestions) ---
#
# Every field carries a default ON PURPOSE: a small local model (e.g. llama3.2) frequently
# omits a field, and SlimX constructs the dataclass positionally — without defaults that
# raises ``TypeError: __init__() missing ... arguments`` and the whole plan call fails. With
# defaults the model's output always *constructs*; the real requirements (allowed step type,
# step count) are then enforced by the strict Pydantic ``AgentPlan`` below.


@dataclass
class SlimXAgentPlanStep:
    title: str = ""
    type: str = "model_call"
    instruction: str = ""
    expected_output: str = ""
    requires_approval: bool = False
    # Executable step data. SlimX's schema generation declares exactly the dataclass fields and
    # ``additionalProperties: false``, and its coercion copies only declared fields — so every
    # field the validated ``AgentPlanStep`` accepts must ALSO be declared here or a valid model
    # response silently loses its file paths, file bodies, check commands, and references before
    # validation ever sees them.
    params: dict[str, Any] | None = None
    input_refs: dict[str, list[str]] | None = None


@dataclass
class SlimXAgentPlan:
    steps: list[SlimXAgentPlanStep] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)


@dataclass
class SlimXInterpretedPlan:
    """An uncertain Automatic request. Only the closed result code may inform a hold."""

    intended_result: str = ""
    steps: list[SlimXAgentPlanStep] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)


@dataclass
class SlimXApplicationPlan(SlimXAgentPlan):
    """The requested result of work on an existing application."""

    deliverable: str = ""
    change_check: str = ""
    check_after_reload: bool = False


@dataclass
class SlimXBuildPlan:
    """The plan of a new build whose planner also proposes its requirements.

    Build-only on purpose: every other planning call keeps ``SlimXAgentPlan``, so its schema and
    the capacity charged for it do not change. The two lists are declared before ``steps`` so the
    file instructions can refer to them. Declaration order alone does not make a constrained
    decoder write them first; the enforced schema also requires both for that. The host
    salvages and bounds what comes back.
    """

    requirements: list[str] = field(default_factory=list)
    # The numbers (1 for the first) of the requirements that say what a person enters is still
    # there after the page is loaded again.
    kept_after_reload: list[int] = field(default_factory=list)
    not_included: list[str] = field(default_factory=list)
    steps: list[SlimXAgentPlanStep] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)


@dataclass
class SlimXResearchCheck:
    satisfied: bool = True
    summary: str = ""
    findings: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    next_steps: list[SlimXAgentPlanStep] = field(default_factory=list)


class AgentPlanStep(BaseModel):
    title: str
    type: str
    instruction: str = ""
    expected_output: str = ""
    requires_approval: bool = False
    input_refs: dict[str, list[str]] | None = None
    # Structured per-step params the executor needs (e.g. write_file's path/content). Kept permissive
    # (the executor validates per step type); persisted to AgentStep.params_json.
    params: dict[str, Any] | None = None

    @field_validator("type")
    @classmethod
    def _type_in_allowlist(cls, value: str) -> str:
        if value not in ALLOWED_STEP_TYPES:
            allowed = ", ".join(ALLOWED_STEP_TYPES)
            raise ValueError(f"Unsupported step type {value!r}; allowed: {allowed}")
        return value

    @model_validator(mode="before")
    @classmethod
    def _instruction_inside_params_is_the_steps_instruction(cls, data: Any) -> Any:
        # A provider that is only shown the schema (JSON mode) can put a step's text inside
        # ``params``, beside the file's path. Nothing reads it there. The step's instruction is
        # what the plan
        # shows, what is reviewed and what the writer is given, so that writer was told the
        # step's title alone. A planned step is validated here, also when a continued or revised
        # run copies stored steps, so the text is moved here: one copy exists, and a step that
        # has its own instruction keeps it.
        if not isinstance(data, dict) or str(data.get("instruction") or "").strip():
            return data
        params = data.get("params")
        if not isinstance(params, dict):
            return data
        nested = params.get("instruction")
        if not isinstance(nested, str) or not nested.strip():
            return data
        kept = {key: value for key, value in params.items() if key != "instruction"}
        return {**data, "instruction": nested.strip(), "params": kept}

    @model_validator(mode="after")
    def _model_steps_need_an_instruction(self) -> AgentPlanStep:
        # model_call / compare_models execute the instruction AS the prompt — an empty one is
        # guaranteed to fail at run time ("model_call requires an instruction"), so reject it
        # at plan time where the retry-with-feedback loop can get the model to fill it in.
        if self.type in ("model_call", "compare_models") and not self.instruction.strip():
            raise ValueError(
                f"{self.type} steps must include a non-empty 'instruction' — the exact "
                "prompt/task text the model should run"
            )
        return self


class AgentPlan(BaseModel):
    assumptions: list[str] = []
    steps: list[AgentPlanStep]

    @field_validator("steps")
    @classmethod
    def _steps_bounded(
        cls, value: list[AgentPlanStep], info: ValidationInfo
    ) -> list[AgentPlanStep]:
        if not value:
            raise ValueError("Plan must contain at least one step")
        limit = (info.context or {}).get(PROPOSED_LIMIT)
        if limit is not None and len(value) > limit:
            raise ValueError(f"Plan has too many steps ({len(value)} > {limit})")
        return value


class PlanValidationError(Exception):
    """The model returned a plan that fails structural validation (-> 422)."""


class RetryablePlanValidationError(PlanValidationError):
    """A completed proposal has a mechanical defect; the same request can be tried again."""


class PlanGenerationError(Exception):
    """The planner model call itself failed or returned no data (-> 502)."""

    def __init__(self, message: str, *, failure: dict[str, Any] | None = None):
        super().__init__(message)
        self.failure = failure or {}


_STEP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "type": {"type": "string"},
        "instruction": {"type": "string"},
        "expected_output": {"type": "string"},
        "requires_approval": {"type": "boolean"},
        "params": {"anyOf": [{"type": "object", "additionalProperties": {}}, {"type": "null"}]},
        "input_refs": {
            "anyOf": [
                {
                    "type": "object",
                    "additionalProperties": {"type": "array", "items": {"type": "string"}},
                },
                {"type": "null"},
            ]
        },
    },
    "required": [],
    "additionalProperties": False,
}


def _bounds(**limits: int | None) -> dict[str, int]:
    return {name: limit for name, limit in limits.items() if limit is not None}


def build_output_schema(
    advertised: tuple[str, ...] | list[str],
    *,
    require_files: bool,
    max_proposed_steps: int | None = None,
    requirements: RequirementLimits | None = None,
) -> dict[str, Any]:
    """The JSON schema of a build plan for a provider that enforces one while the model writes.

    Each write names a real execution target. The remaining branches use exactly the types the
    host offers. Permissions and action material are still resolved by the host, and file contents
    belong to execution. ``requirements`` makes a short requirement list structural on the wire.
    """
    from slimx_agent.planner.files import INTERFACE_NAME

    interfaces = {"type": "array", "items": {"type": "string", "pattern": INTERFACE_NAME}}
    text = {"type": "string", "minLength": 1}
    count = _bounds(maxItems=max_proposed_steps)
    write = {
        "type": "object",
        "properties": {
            "type": {"enum": ["write_file"]},
            "params": {
                "type": "object",
                "properties": {
                    "path": {
                        **text,
                        "description": "Unique relative output filename. One create per file.",
                    },
                    "required_input_paths": {
                        "type": "array",
                        "items": text,
                        "description": "Only existing files that this step must read. "
                        "Omit for a new standalone file.",
                    },
                    "file_operation": {"enum": ["create", "update"]},
                    "provides": interfaces,
                    "uses": interfaces,
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            "instruction": text,
            "title": text,
        },
        "required": ["type", "params", "instruction"],
        "additionalProperties": False,
    }
    other = copy.deepcopy(_STEP_SCHEMA)
    other_types = [t for t in advertised if t != "write_file"]
    other["properties"]["type"] = {"enum": other_types}
    other["required"] = ["type", "instruction"]
    properties: dict[str, Any] = {}
    if requirements is not None:
        # Kept ahead of ``steps``, and all three required: the grammar llama.cpp builds from a
        # JSON schema (what Ollama decodes ``format`` with) emits the required properties first,
        # in declaration order, and the optional ones after them, so an optional list would be
        # written after the steps or skipped. The marks and ``not_included`` may be empty. At
        # least one requirement is asked for; the host still accepts a plan whose requirements
        # all prove unusable.
        items_bound = _bounds(maxItems=requirements.max_items)
        properties = {
            "requirements": {
                "type": "array",
                "minItems": 1,
                **items_bound,
                "items": {
                    "type": "string",
                    "minLength": requirements.min_chars,
                    **_bounds(maxLength=requirements.max_chars),
                },
            },
            # Numbers, not texts: a copy of a requirement could differ from it, a number cannot.
            "kept_after_reload": {
                "type": "array",
                **items_bound,
                "items": {
                    "type": "integer",
                    "minimum": 1,
                    **_bounds(maximum=requirements.max_items),
                },
            },
            "not_included": {
                "type": "array",
                **_bounds(maxItems=requirements.max_left_out),
                "items": {
                    "type": "string",
                    **_bounds(maxLength=requirements.left_out_max_chars),
                },
            },
        }
    # A build with no other step that can create files must name one: ``steps`` then holds only
    # file specifications, and optional evidence, reviews and checks keep their order around them.
    # A host that offers nothing but ``write_file`` has no such steps, and nothing could match a
    # choice of no types.
    items = write if require_files or not other_types else {"anyOf": [write, other]}
    properties["steps"] = {"type": "array", "items": items, "minItems": 1, **count}
    properties["assumptions"] = {"type": "array", "items": {"type": "string"}}
    if require_files and other_types:
        around = {"type": "array", **count, "items": other}
        properties["before_files"] = properties["after_files"] = around
    return {
        "type": "object",
        "properties": properties,
        "required": [*(name for name in properties if name in _REQUIREMENT_LISTS), "steps"],
        "additionalProperties": False,
    }


_REQUIREMENT_LISTS = ("requirements", "kept_after_reload", "not_included")


def reply_schema(request: PlanRequest) -> dict[str, Any] | type:
    """What the model must return for ``request``: a JSON schema, or a dataclass to describe it."""
    if request.shape == "graph":
        from slimx_agent.planner.graph import PLAN_SCHEMA

        return copy.deepcopy(PLAN_SCHEMA)
    if request.ask_intended_result:
        return SlimXInterpretedPlan
    if not request.names_files:
        if request.shape == "change":
            return SlimXApplicationPlan
        return SlimXBuildPlan if request.requirements is not None else SlimXAgentPlan
    schema = build_output_schema(
        request.offered_types,
        require_files=request.build.must_write_files,
        max_proposed_steps=request.max_proposed_steps,
        requirements=request.requirements,
    )
    if request.shape == "change":
        decided = request.build.deliverable
        schema["properties"] = {
            "deliverable": {"enum": [decided] if decided else ["update", "documentation"]},
            "change_check": {"type": "string"},
            "check_after_reload": {"type": "boolean"},
            **schema["properties"],
        }
        schema["required"] = ["deliverable", "change_check", *schema["required"]]
    return schema


def ordered_build_proposal(data: Any) -> Any:
    """Render the native file proposal in execution order for normal host validation."""
    if not isinstance(data, dict) or not ("before_files" in data or "after_files" in data):
        return data
    groups = [data.get("before_files", []), data.get("steps"), data.get("after_files", [])]
    if not all(isinstance(group, list) for group in groups):
        raise PlanValidationError("The proposed steps and optional steps must be arrays.")
    if not groups[1]:
        raise PlanValidationError("The build needs file specifications in steps.")
    return {**data, "steps": [step for group in groups for step in group]}
