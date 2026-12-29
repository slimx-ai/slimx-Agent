"""SlimX-Agent contracts: the stable vocabulary shared by every agent surface.

The single source of truth for the built-in action descriptors (and the step-type names derived
from them), run modes, drive modes, approval policies, tool grants, step statuses and the durable
event vocabulary. Hosts import them from here. A host may keep thin re-export modules for its
older import paths (ControlRoom does), but it owns no second copy of the vocabulary.

**Descriptors, not a maintained list.** From 0.22.0 every dispatchable tool is a complete
:class:`~slimx_agent.actions.ActionDescriptor` in :data:`BUILTIN_ACTIONS` (or in a host catalog
extended from it). Each states two things separately:

- its **effect level** — what it really does, which governs objective mode;
- for the plan vocabulary, its **legacy plan tier** and plan-gate reason, which govern
  plan mode exactly as before.

The step-type tuples below are views derived from the catalog. :data:`ALLOWED_STEP_TYPES` is the
plan vocabulary. An objective-only action such as ``run_command`` is not
part of it, so a model plan cannot contain one and a plan step of that type fails as an
unsupported type.

**Execution is an action.** ``run_check`` (one host-allowlisted check) and the objective-only
``run_command`` are actions whose effect class the mandate governs. The host supplies their
handlers and must attest the isolation of the runner that executes them; this package runs no
command itself.

**Dependency rule:** this module imports only the standard library and this package — no ORM, no
web framework, no host modules — so every surface, including a host's models and UI-facing code,
can depend on it. A guard test enforces this.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from slimx_agent.actions import (
    AUTO_SAFE,
    CLAIM_COMMANDS,
    CLAIM_WRITES,
    EXTERNAL,
    HARD_GATED,
    MAX_COMMAND_WALL_SECONDS,
    MODEL,
    ORCHESTRATION,
    PERSISTENT,
    READ,
    REVIEW_RECOMMENDED,
    RUN_COMMAND_SCHEMA,
    WRITE,
    ActionCatalog,
    ActionDescriptor,
    EffectLevel,
    Idempotency,
    check_command_claims,
    path_claims,
    run_command_arguments_error,
    run_command_profile,
    tree_claims,
)

# --------------------------------------------------------------------------- grants
# Grant keys a run may list in ``allowed_tools_json`` to opt into an optional or external tool.
# One grant can gate several actions. Core assisted actions and workspace knowledge need none.
GRANTABLE_TOOLS: tuple[str, ...] = (
    "web_search",
    "code_read",
    "code_write",
    "spawn_agents",
    "mcp_tools",
    "evidence_write",
    "netops_read",
    "netops_write",
    "plugin_tools",
    "data_read",
)

_L0, _L1, _L2, _L3, _L4 = (
    EffectLevel.L0,
    EffectLevel.L1,
    EffectLevel.L2,
    EffectLevel.L3,
    EffectLevel.L4,
)
_SAFE, _KEYED, _MANUAL = (
    Idempotency.REPLAY_SAFE,
    Idempotency.IDEMPOTENCY_KEYED,
    Idempotency.MANUAL,
)
_A, _R, _H = AUTO_SAFE, REVIEW_RECOMMENDED, HARD_GATED
_FAN_OUT_REASON = (
    "Runs several models (slower/costlier and may use extra providers) — a good place to review."
)

# Strict argument schemas for the built-ins that reach scoped resources. Objective mode checks
# them; a host presents the decider's arguments, never its own private step markers.
_WRITE_FILE_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "minLength": 1, "maxLength": 1024},
        "content": {"type": "string"},
        "file_operation": {"type": "string", "enum": ["create", "update"]},
        "new_files": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 1024},
            "maxItems": 64,
        },
    },
    "required": ["path"],
    "additionalProperties": False,
}
_STAGE_FILES_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "paths": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 1024},
            "minItems": 1,
            "maxItems": 256,
        }
    },
    "required": ["paths"],
    "additionalProperties": False,
}
_RUN_CHECK_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {"command": {"type": "string", "minLength": 1, "maxLength": 4096}},
    "required": ["command"],
    "additionalProperties": False,
}
# An indirect write takes only the reference to what it applies; the host resolves its claims.
_APPLY_PATCH_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {"proposal_step_id": {"type": "string", "minLength": 1, "maxLength": 128}},
    "additionalProperties": False,
}


def _d(
    name: str,
    label: str,
    family: str,
    capability: str,
    level: EffectLevel,
    idempotency: Idempotency,
    plan_tier: str,
    grant: str | None = None,
    reason: str = "",
    *,
    per_use_consent: bool = False,
) -> ActionDescriptor:
    return ActionDescriptor(
        name=name,
        label=label,
        family=family,
        capability=capability,
        level=level,
        idempotency=idempotency,
        plan_tier=plan_tier,
        grant=grant,
        reason=reason,
        per_use_consent=per_use_consent,
    )


# The built-in descriptors. ``plan_tier`` and ``reason`` reproduce the 0.21.0 plan gate exactly
# (tests/test_policy_matrix.py records them independently). ``level`` is the real effect from the
# EffectLevel definitions; where it differs from the plan tier the comment says why.
_BUILTIN: tuple[ActionDescriptor, ...] = (
    # Assisted workflow: model reasoning and local reads whose records stay in the run.
    _d("model_call", "Model call", "assisted", MODEL, _L0, _SAFE, _A),
    _d(
        "compare_models", "Compare models", "assisted", MODEL, _L1, _SAFE, _R, None, _FAN_OUT_REASON
    ),
    _d("rag_retrieve", "Retrieve from documents", "assisted", READ, _L0, _SAFE, _A),
    _d("knowledge_retrieve", "Retrieve from knowledge", "assisted", READ, _L0, _SAFE, _A),
    _d("attach_context", "Attach context", "assisted", READ, _L0, _SAFE, _A),
    _d("create_synthesis", "Write synthesis", "assisted", MODEL, _L0, _SAFE, _A),
    _d("compose_report", "Compose report", "assisted", MODEL, _L0, _SAFE, _A),
    # Saves evidence other members see on the project board: L3 (plan tier auto-safe).
    _d("save_evidence", "Save evidence", "assisted", PERSISTENT, _L3, _MANUAL, _A),
    # Project evidence: bounded local reads of the active project.
    _d("project_inventory", "Project inventory", "evidence", READ, _L0, _SAFE, _A),
    _d("evidence_query", "Query evidence", "evidence", READ, _L0, _SAFE, _A),
    _d("document_read", "Read document", "evidence", READ, _L0, _SAFE, _A),
    _d("conversation_search", "Search conversations", "evidence", READ, _L0, _SAFE, _A),
    # Shared project writes other members and their runs see: L3 (plan tier review).
    _d(
        "create_note",
        "Create note",
        "evidence_write",
        PERSISTENT,
        _L3,
        _MANUAL,
        _R,
        "evidence_write",
        "Saves a note in this project — additive and reversible; review what it writes.",
    ),
    _d(
        "add_tag",
        "Add tag",
        "evidence_write",
        WRITE,
        _L3,
        _MANUAL,
        _R,
        "evidence_write",
        "Adds a label to an existing highlight or comment in this project — additive and "
        "reversible; review what it changes.",
    ),
    # The host binds the exact annotation set to the authorized source at admission.
    # An indirect write cannot accept arbitrary labels, source ids or text as arguments.
    ActionDescriptor(
        name="apply_annotations",
        label="Apply annotations",
        family="evidence_write",
        capability=PERSISTENT,
        level=_L3,
        idempotency=_MANUAL,
        plan_tier=_R,
        grant="evidence_write",
        reason="Saves reversible highlights and labels in this project. Review the proposed batch.",
        arguments_schema={"type": "object", "properties": {}, "additionalProperties": False},
        host_claims=True,
    ),
    _d(
        "create_work_item",
        "Create task",
        "task",
        PERSISTENT,
        _L3,
        _MANUAL,
        _R,
        "evidence_write",
        "Creates a task in this project — additive and reversible; review what it writes.",
    ),
    _d(
        "link_work_item",
        "Link task",
        "task",
        WRITE,
        _L3,
        _MANUAL,
        _R,
        "evidence_write",
        "Links an existing task to a document or conversation in this project — additive and "
        "reversible; review what it changes.",
    ),
    _d("work_items_read", "Read tasks", "task_read", READ, _L0, _SAFE, _A),
    _d(
        "promote_to_knowledge",
        "Promote to knowledge",
        "knowledge_write",
        PERSISTENT,
        _L3,
        _MANUAL,
        _R,
        "evidence_write",
        "Promotes this run's synthesis into the project Knowledge Base — additive and "
        "reversible; review what becomes curated knowledge.",
    ),
    # External: public-web reads need per-use consent (pre-approvable); connector calls may
    # commit an external effect.
    _d(
        "web_search",
        "Web search",
        "external",
        EXTERNAL,
        _L1,
        _SAFE,
        _H,
        "web_search",
        "Sends your query to an external web-search service — always asks first, even in "
        "Auto-complete.",
        per_use_consent=True,
    ),
    _d(
        "web_fetch",
        "Fetch web page",
        "external",
        EXTERNAL,
        _L1,
        _SAFE,
        _H,
        "web_search",
        "Fetches one public web page (read-only) — always asks first, even in Auto-complete, "
        "unless you pre-approved web research for this run.",
        per_use_consent=True,
    ),
    _d(
        "mcp_call",
        "Connector tool",
        "external",
        EXTERNAL,
        _L4,
        _MANUAL,
        _H,
        "mcp_tools",
        "Calls a connector tool that may write to an external system — always requires "
        "approval, even in Auto-complete.",
    ),
    # Code reads of the configured source, which may be a remote repository: L1 (plan tier
    # auto-safe).
    _d("code_search", "Search code", "code", READ, _L1, _SAFE, _A, "code_read"),
    _d("code_read", "Read code", "code", READ, _L1, _SAFE, _A, "code_read"),
    # The run's own working copy.
    ActionDescriptor(
        name="write_file",
        label="Write file",
        family="build",
        capability=WRITE,
        level=_L2,
        idempotency=_KEYED,
        plan_tier=_R,
        reason="Writes a file into this run's sandboxed workspace — review what it writes.",
        arguments_schema=_WRITE_FILE_SCHEMA,
        claims=path_claims,
        claim_kinds=frozenset({CLAIM_WRITES}),
    ),
    _d(
        "package_artifact",
        "Package artifact",
        "build",
        WRITE,
        _L2,
        _MANUAL,
        _R,
        None,
        "Packages this run's workspace files as a downloadable artifact — review what it includes.",
    ),
    _d("propose_patch", "Propose patch", "code_build", MODEL, _L0, _SAFE, _A, "code_read"),
    # Applies a staged patch: its arguments cannot show what it writes, so the host resolves the
    # staged paths at admission and the mandate checks them.
    ActionDescriptor(
        name="apply_patch_sandbox",
        label="Apply patch",
        family="code_build",
        capability=WRITE,
        level=_L2,
        idempotency=_KEYED,
        plan_tier=_R,
        grant="code_write",
        reason="Applies the proposed patch inside this run's sandbox — review the change first.",
        arguments_schema=_APPLY_PATCH_SCHEMA,
        host_claims=True,
        claim_kinds=frozenset({CLAIM_WRITES}),
    ),
    ActionDescriptor(
        name="run_check",
        label="Run check",
        family="code_build",
        capability=WRITE,
        level=_L2,
        idempotency=_MANUAL,
        plan_tier=_R,
        grant="code_write",
        reason="Runs one allowlisted check command inside this run's sandbox — review before it "
        "executes.",
        arguments_schema=_RUN_CHECK_SCHEMA,
        claims=check_command_claims,
        claim_kinds=frozenset({CLAIM_COMMANDS}),
    ),
    # Bundles the diff as an artifact: a draft write, L2 (plan tier auto-safe).
    _d("package_patch", "Package patch", "code_build", WRITE, _L2, _MANUAL, _A, "code_write"),
    # Copies repository files into the run's working copy: a draft write, L2 (plan tier
    # auto-safe). A staged path may be a whole directory, so its claims are trees.
    ActionDescriptor(
        name="stage_files",
        label="Stage files",
        family="code_build",
        capability=READ,
        level=_L2,
        idempotency=_MANUAL,
        plan_tier=_A,
        grant="code_read",
        arguments_schema=_STAGE_FILES_SCHEMA,
        claims=tree_claims,
        claim_kinds=frozenset({CLAIM_WRITES}),
    ),
    _d("review_patch", "Review patch", "code_build", MODEL, _L0, _SAFE, _A, "code_read"),
    # Sub-agents: spawning creates and plans a child run others can see: L1 (plan tier
    # auto-safe); joining runs the children (each under its own gates).
    _d(
        "spawn_run",
        "Spawn sub-agent",
        "orchestration",
        ORCHESTRATION,
        _L1,
        _MANUAL,
        _A,
        "spawn_agents",
    ),
    _d(
        "join_runs",
        "Run sub-agents",
        "orchestration",
        ORCHESTRATION,
        _L1,
        _MANUAL,
        _R,
        "spawn_agents",
        "Runs the spawned sub-agents, each its own series of model calls (slower/costlier) — "
        "a good place to review.",
    ),
    # NetOps: read-only telemetry, and device changes behind netops_write.
    _d(
        "netops_collect",
        "Collect network telemetry",
        "netops",
        READ,
        _L1,
        _SAFE,
        _R,
        "netops_read",
        "Reads network telemetry from your devices (read-only, leaves this machine) — a good "
        "place to review.",
    ),
    _d(
        "netops_apply",
        "Apply network change",
        "netops_write",
        WRITE,
        _L4,
        _MANUAL,
        _H,
        "netops_write",
        "Changes a network device — always requires approval, even in Auto-complete.",
    ),
    # Changes a device: an external commit, L4 (plan tier review, host-fenced auto-remediation).
    _d(
        "netops_auto_apply",
        "Auto-remediate network",
        "netops_write",
        WRITE,
        _L4,
        _MANUAL,
        _R,
        "netops_write",
        "Applies a bounded low-risk change to a network device, with automatic rollback if "
        "validation fails — review before it runs.",
    ),
    _d(
        "plugin_tool",
        "Plugin tool",
        "plugin",
        EXTERNAL,
        _L3,
        _MANUAL,
        _H,
        "plugin_tools",
        "Runs admin-installed plugin code the platform cannot classify — always requires "
        "approval, even in Auto-complete.",
    ),
    _d(
        "research_iterate",
        "Research checkpoint",
        "research",
        MODEL,
        _L0,
        _MANUAL,
        _A,
        None,
        "Reviews findings and may extend the plan; every added step still passes the "
        "permission and approval gates.",
    ),
    _d(
        "data_catalog",
        "Data catalog",
        "data",
        READ,
        _L1,
        _SAFE,
        _R,
        "data_read",
        "Lists the allowed tables and columns of a connected data source (read-only, leaves "
        "this machine) — a good place to review.",
    ),
    _d(
        "data_query",
        "Data query",
        "data",
        READ,
        _L1,
        _SAFE,
        _R,
        "data_read",
        "Runs one read-only query against a connected data source (leaves this machine) — a "
        "good place to review.",
    ),
    # Computes in the data bridge (configured infrastructure): L1 (plan tier auto-safe).
    _d("analyze_data", "Analyze data", "data", READ, _L1, _SAFE, _A, "data_read"),
    # Objective-only (not in the plan vocabulary): one command in the host's isolated runner.
    # Its effect class derives from its parameters: sandbox_compute (offline, results only),
    # working_copy_write (offline, file delta applied) or egress (dependency fetch, admitted
    # only by an explicit scope). The engine derives the effect class; the host owns what an
    # environment may carry: its runner contract refuses credential and loader names (such as
    # LD_PRELOAD), and the engine keeps no environment denylist of its own.
    ActionDescriptor(
        name="run_command",
        label="Run command",
        family="execution",
        capability=WRITE,
        level=_L2,
        idempotency=_MANUAL,
        grant="code_write",
        arguments_schema=RUN_COMMAND_SCHEMA,
        derive=run_command_profile,
        claim_kinds=frozenset({CLAIM_COMMANDS}),
        extra_check=run_command_arguments_error,
        description="Run one command in the host's command runner, from the workspace root or "
        "cwd. Give argv (preferred) or a command line. Without apply: true the command's file "
        "changes are discarded; with it they are kept when the mandate allows those files.",
        returns="the exit code, whether it timed out, the files it changed and whether they were "
        "kept, and its combined output",
        limits=f"wall time up to {MAX_COMMAND_WALL_SECONDS} s (the runner may cap it lower); "
        "output is capped; env takes plain variables, never credentials",
    ),
)

BUILTIN_ACTIONS: ActionCatalog = ActionCatalog(GRANTABLE_TOOLS, _BUILTIN)

# --------------------------------------------------------------------------- step-type views
# The plan vocabulary follows registration order. Objective-only actions are listed separately.
ASSISTED_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("assisted")
EVIDENCE_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("evidence")
EVIDENCE_WRITE_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("evidence_write")
TASK_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("task")
TASK_READ_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("task_read")
KNOWLEDGE_WRITE_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("knowledge_write")
EXTERNAL_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("external")
CODE_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("code")
BUILD_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("build")
CODE_BUILD_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("code_build")
ORCHESTRATION_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("orchestration")
NETOPS_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("netops")
NETOPS_WRITE_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("netops_write")
PLUGIN_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("plugin")
RESEARCH_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("research")
DATA_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("data")
# The planner and plan mode accept only these.
ALLOWED_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.plan_names
# Every built-in action name, and those objective mode alone may dispatch.
ACTION_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.names
OBJECTIVE_ONLY_ACTION_TYPES: tuple[str, ...] = tuple(
    name for name in ACTION_TYPES if name not in ALLOWED_STEP_TYPES
)

# --------------------------------------------------------------------------- step statuses
# The closed step-status vocabulary the engine understands. The permission and approval gates
# key on these exact values, so a step in any other status is refused (``UnknownStepStatus``)
# instead of reaching dispatch ungated, and the standalone store refuses such a snapshot.
STEP_STATUSES: frozenset[str] = frozenset(
    {"pending", "awaiting_approval", "approved", "running", "completed", "failed", "skipped"}
)

# --------------------------------------------------------------------------- run budgets
# Plan-mode run budgets (0.9). Duck-typed run attributes, all optional — an absent or ``None``
# field means unbounded, so pre-budget hosts and legacy rows are byte-for-byte unchanged.
# ``budget_max_steps`` bounds how many steps may EXECUTE across the whole run (completed or
# failed — honest skips are free); ``budget_max_wall_seconds`` bounds ONE execution drive's wall
# clock. Objective-mode runs carry typed budgets on their mandate instead
# (``slimx_agent.mandate.Budgets``) under engine ceilings. Exhaustion is never silent: the engine
# emits BUDGET_EXHAUSTED and pauses the run; the host can raise the budget and execute again.
RUN_BUDGET_FIELDS: tuple[str, ...] = ("budget_max_steps", "budget_max_wall_seconds")

# --------------------------------------------------------------------------- modes & policies
# What kind of agent run this is — drives the planner prompt, allowed step types, and the UI.
AGENT_MODES: tuple[str, ...] = ("assisted_workflow", "build_agent", "research_agent")

# How the engine chooses the next action. ``plan``: the next planned row (0.21.0 behavior).
# ``objective``: a host-supplied decider proposes actions under the run's mandate. A run with no
# ``drive_mode`` attribute is a plan run.
DRIVE_PLAN = "plan"
DRIVE_OBJECTIVE = "objective"
DRIVE_MODES: tuple[str, ...] = (DRIVE_PLAN, DRIVE_OBJECTIVE)

# Deterministic, backend-enforced approval policy, each mapped onto an automatic effect level
# (``slimx_agent.mandate.POLICY_AUTO_LEVEL``). ``manual`` and ``review_checkpoints`` admit L0
# automatically and honor planner review marks (they share one predicate, as in 0.21.0);
# ``auto_complete`` admits up to L2 and ignores review marks; ``every_action`` (0.22.0) has no
# automatic level, so every action stops for a member. ``None`` on a run means the legacy
# planner-flag behavior in plan mode. In objective mode the stored policy caps the mandate's
# automatic level. L3 and above always stop.
APPROVAL_POLICIES: tuple[str, ...] = (
    "manual",
    "review_checkpoints",
    "auto_complete",
    "every_action",
)

# --------------------------------------------------------------------------- event types
# Canonical durable event types, kept in one place so routes, executor, UI reducers, and tests
# agree. Convention: payloads carry only small references (ids, paths, counts, digests) — never
# model output, retrieved chunks, traces, evidence text or guidance text. Events are append-only
# with a unique per-run ``sequence`` so a run can be replayed and a live stream resumed.
RUN_CREATED = "agent.run.created"
PLAN_CREATED = "agent.plan.created"
PLAN_APPROVED = "agent.plan.approved"
STEP_CREATED = "agent.step.created"
STEP_STARTED = "agent.step.started"
STEP_COMPLETED = "agent.step.completed"
STEP_FAILED = "agent.step.failed"
STEP_SKIPPED = "agent.step.skipped"
APPROVAL_REQUIRED = "agent.approval.required"
APPROVAL_GRANTED = "agent.approval.granted"
ARTIFACT_CREATED = "agent.artifact.created"
EVIDENCE_LINKED = "agent.evidence.linked"
RUN_COMPLETED = "agent.run.completed"
RUN_FAILED = "agent.run.failed"
RUN_PAUSED = "agent.run.paused"
RUN_CANCELLED = "agent.run.cancelled"
RUN_RESUMED = "agent.run.resumed"
# System-map inference: a model-declared element of the system the goal implies. Always
# source="agent_declared" — an inference, never tool- or test-confirmed.
SYSTEM_ELEMENT = "agent.system.element"
MAP_EXTRACTED = "agent.map.extracted"
# A file was written into the per-run sandbox (path + size; never the bytes).
FILE_WRITTEN = "agent.file.written"
# Sub-agents were created and planned / executed (child run ids and statuses only).
RUN_SPAWNED = "agent.run.spawned"
RUN_JOINED = "agent.run.joined"
# The plan grew mid-run (counts only), and a run budget ran out (the engine paused honestly).
PLAN_EXTENDED = "agent.plan.extended"
BUDGET_EXHAUSTED = "agent.run.budget_exhausted"
# A member pre-authorized named READ-ONLY external types for the rest of one run.
APPROVAL_PREAUTHORIZED = "agent.approval.preauthorized"
# compose_report progress (index/total/heading — never section text).
REPORT_SECTION = "agent.report.section"
# Detached execution: a run was enqueued for a background worker, or a stale job reclaimed.
RUN_ENQUEUED = "agent.run.enqueued"
RUN_RECLAIMED = "agent.run.reclaimed"
# Objective mode (0.22.0). DECISION_MADE: the decider proposed actions, asked to finish or said
# it is blocked (ids, kinds, action digests, progress-signature digest; never model text).
# GUIDANCE_APPLIED: pending member guidance reached a decision (guidance ids only).
# MANDATE_ASKED / MANDATE_REFUSED: the policy parked an action for a member (with the mandate
# and action digests the ask binds), or refused it. MANDATE_REVISED: the host recorded a
# member's mandate revision (host-emitted). NO_PROGRESS: the progress signature stayed unchanged
# or an action that already ran was proposed again, and the run paused. ACTION_RETRIED: a
# replay-safe action whose outcome was not observed was retried (once per action).
# BUDGET_REVISED: the host recorded a member's change to the run's budgets, which are outside
# the mandate digest (old and new values; host-emitted). OUTCOME_RESOLVED: a member said
# whether an action whose outcome was unknown happened (host-emitted, with who decided).
# The start charges an attempt. A finish request survives a cut inside host verification.
DECISION_STARTED = "agent.decision.started"
FINISH_REQUESTED = "agent.finish.requested"
DECISION_MADE = "agent.decision.made"
GUIDANCE_APPLIED = "agent.guidance.applied"
MANDATE_ASKED = "agent.mandate.asked"
MANDATE_REFUSED = "agent.mandate.refused"
MANDATE_REVISED = "agent.mandate.revised"
NO_PROGRESS = "agent.run.no_progress"
ACTION_RETRIED = "agent.action.retried"
BUDGET_REVISED = "agent.budget.revised"
OUTCOME_RESOLVED = "agent.outcome.resolved"

EVENT_TYPES: tuple[str, ...] = (
    RUN_CREATED,
    PLAN_CREATED,
    PLAN_APPROVED,
    STEP_CREATED,
    STEP_STARTED,
    STEP_COMPLETED,
    STEP_FAILED,
    STEP_SKIPPED,
    APPROVAL_REQUIRED,
    APPROVAL_GRANTED,
    ARTIFACT_CREATED,
    EVIDENCE_LINKED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_PAUSED,
    RUN_CANCELLED,
    RUN_RESUMED,
    SYSTEM_ELEMENT,
    MAP_EXTRACTED,
    FILE_WRITTEN,
    RUN_SPAWNED,
    RUN_JOINED,
    PLAN_EXTENDED,
    BUDGET_EXHAUSTED,
    APPROVAL_PREAUTHORIZED,
    REPORT_SECTION,
    RUN_ENQUEUED,
    RUN_RECLAIMED,
    DECISION_STARTED,
    FINISH_REQUESTED,
    DECISION_MADE,
    GUIDANCE_APPLIED,
    MANDATE_ASKED,
    MANDATE_REFUSED,
    MANDATE_REVISED,
    NO_PROGRESS,
    ACTION_RETRIED,
    BUDGET_REVISED,
    OUTCOME_RESOLVED,
)
