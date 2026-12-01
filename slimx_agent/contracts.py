"""SlimX-Agent contracts: the stable vocabulary shared by every agent surface.

The single source of truth for the built-in action descriptors (and the step-type names derived
from them), run modes, drive modes, approval policies, tool grants, step statuses and the durable
event vocabulary. Hosts import them from here. A host may keep thin re-export modules for its
older import paths (ControlRoom does), but it owns no second copy of the vocabulary.

**Descriptors, not a closed list.** From 0.22.0 every dispatchable tool is a complete
:class:`~slimx_agent.actions.ActionDescriptor` in :data:`BUILTIN_ACTIONS` (or in a host catalog
extended from it). The descriptor states the action's effect level, grant, idempotency class,
resource claims, argument schema, label and approval reason; the policy evaluates those, and the
step-type tuples below are views derived from the catalog, never maintained lists. The real
purpose of the former closed vocabulary is kept: nothing undeclared is dispatched in objective
mode, and an unknown type still fails honestly in plan mode.

**Execution is an action.** ``run_check`` (one host-allowlisted check) and the general
``run_command`` are ordinary actions whose effect class the mandate governs. The host supplies
their handlers and must attest the isolation of the runner that executes them; this package runs
no command itself.

**Dependency rule:** this module imports only the standard library and this package — no ORM, no
web framework, no host modules — so every surface, including a host's models and UI-facing code,
can depend on it. A guard test enforces this.
"""

from __future__ import annotations

from slimx_agent.actions import (
    EXTERNAL,
    MODEL,
    ORCHESTRATION,
    PERSISTENT,
    READ,
    RUN_COMMAND_SCHEMA,
    WRITE,
    ActionCatalog,
    ActionDescriptor,
    EffectLevel,
    Idempotency,
    path_claims,
    run_command_arguments_error,
    run_command_profile,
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
_FAN_OUT_REASON = (
    "Runs several models (slower/costlier and may use extra providers) — a good place to review."
)


def _d(
    name: str,
    label: str,
    family: str,
    capability: str,
    level: EffectLevel,
    idempotency: Idempotency,
    grant: str | None = None,
    reason: str = "",
    *,
    per_use_consent: bool = False,
    writes_paths: bool = False,
) -> ActionDescriptor:
    return ActionDescriptor(
        name=name,
        label=label,
        family=family,
        capability=capability,
        level=level,
        idempotency=idempotency,
        grant=grant,
        reason=reason,
        per_use_consent=per_use_consent,
        claims=path_claims if writes_paths else None,
    )


# The built-in descriptors. Each reproduces its 0.21.0 step type's tier, grant, capability class
# and approval reason exactly (tests/test_policy_matrix.py records them independently).
_BUILTIN: tuple[ActionDescriptor, ...] = (
    # Assisted workflow: model reasoning and local reads, always available.
    _d("model_call", "Model call", "assisted", MODEL, _L0, _SAFE),
    _d("compare_models", "Compare models", "assisted", MODEL, _L1, _SAFE, None, _FAN_OUT_REASON),
    _d("rag_retrieve", "Retrieve from documents", "assisted", READ, _L0, _SAFE),
    _d("knowledge_retrieve", "Retrieve from knowledge", "assisted", READ, _L0, _SAFE),
    _d("attach_context", "Attach context", "assisted", READ, _L0, _SAFE),
    _d("create_synthesis", "Write synthesis", "assisted", MODEL, _L0, _SAFE),
    # The long-form composer: one outline call, then one model call per section.
    _d("compose_report", "Compose report", "assisted", MODEL, _L0, _SAFE),
    # Additive and self-skipping without an anchor: kept at its 0.21.0 automatic gate.
    _d("save_evidence", "Save evidence", "assisted", PERSISTENT, _L0, _MANUAL),
    # Project evidence: bounded local reads of the active project.
    _d("project_inventory", "Project inventory", "evidence", READ, _L0, _SAFE),
    _d("evidence_query", "Query evidence", "evidence", READ, _L0, _SAFE),
    _d("document_read", "Read document", "evidence", READ, _L0, _SAFE),
    _d("conversation_search", "Search conversations", "evidence", READ, _L0, _SAFE),
    # Project-evidence writes: additive, reversible, behind the evidence_write grant.
    _d(
        "create_note",
        "Create note",
        "evidence_write",
        PERSISTENT,
        _L2,
        _MANUAL,
        "evidence_write",
        "Saves a note in this project — additive and reversible; review what it writes.",
    ),
    _d(
        "add_tag",
        "Add tag",
        "evidence_write",
        WRITE,
        _L2,
        _MANUAL,
        "evidence_write",
        "Adds a label to an existing highlight or comment in this project — additive and "
        "reversible; review what it changes.",
    ),
    _d(
        "create_work_item",
        "Create task",
        "task",
        PERSISTENT,
        _L2,
        _MANUAL,
        "evidence_write",
        "Creates a task in this project — additive and reversible; review what it writes.",
    ),
    _d(
        "link_work_item",
        "Link task",
        "task",
        WRITE,
        _L2,
        _MANUAL,
        "evidence_write",
        "Links an existing task to a document or conversation in this project — additive and "
        "reversible; review what it changes.",
    ),
    _d("work_items_read", "Read tasks", "task_read", READ, _L0, _SAFE),
    _d(
        "promote_to_knowledge",
        "Promote to knowledge",
        "knowledge_write",
        PERSISTENT,
        _L2,
        _MANUAL,
        "evidence_write",
        "Promotes this run's synthesis into the project Knowledge Base — additive and "
        "reversible; review what becomes curated knowledge.",
    ),
    # External: public-web reads need per-use consent (pre-approvable); connector calls may
    # commit an external effect and always ask.
    _d(
        "web_search",
        "Web search",
        "external",
        EXTERNAL,
        _L1,
        _SAFE,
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
        "mcp_tools",
        "Calls a connector tool that may write to an external system — always requires "
        "approval, even in Auto-complete.",
    ),
    # Read-only code tools over the host's configured code root.
    _d("code_search", "Search code", "code", READ, _L0, _SAFE, "code_read"),
    _d("code_read", "Read code", "code", READ, _L0, _SAFE, "code_read"),
    # The run's sandbox.
    _d(
        "write_file",
        "Write file",
        "build",
        WRITE,
        _L2,
        _KEYED,
        None,
        "Writes a file into this run's sandboxed workspace — review what it writes.",
        writes_paths=True,
    ),
    _d(
        "package_artifact",
        "Package artifact",
        "build",
        WRITE,
        _L2,
        _MANUAL,
        None,
        "Packages this run's workspace files as a downloadable artifact — review what it includes.",
    ),
    _d("propose_patch", "Propose patch", "code_build", MODEL, _L0, _SAFE, "code_read"),
    _d(
        "apply_patch_sandbox",
        "Apply patch",
        "code_build",
        WRITE,
        _L2,
        _KEYED,
        "code_write",
        "Applies the proposed patch inside this run's sandbox — review the change first.",
        writes_paths=True,
    ),
    _d(
        "run_check",
        "Run check",
        "code_build",
        WRITE,
        _L2,
        _MANUAL,
        "code_write",
        "Runs one allowlisted check command inside this run's sandbox — review before it executes.",
    ),
    _d("package_patch", "Package patch", "code_build", WRITE, _L0, _MANUAL, "code_write"),
    # Copies allowlisted repository files into the run's own sandbox: kept at its 0.21.0 gate.
    _d("stage_files", "Stage files", "code_build", READ, _L0, _MANUAL, "code_read"),
    _d("review_patch", "Review patch", "code_build", MODEL, _L0, _SAFE, "code_read"),
    # Sub-agents: spawning only plans a child; joining runs the children.
    _d(
        "spawn_run", "Spawn sub-agent", "orchestration", ORCHESTRATION, _L0, _MANUAL, "spawn_agents"
    ),
    _d(
        "join_runs",
        "Run sub-agents",
        "orchestration",
        ORCHESTRATION,
        _L1,
        _MANUAL,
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
        "netops_write",
        "Changes a network device — always requires approval, even in Auto-complete.",
    ),
    # Bounded auto-remediation, fenced host-side by a flag and a low-risk change allowlist: kept
    # at its 0.21.0 review gate rather than the external-commit level its effect suggests.
    _d(
        "netops_auto_apply",
        "Auto-remediate network",
        "netops_write",
        WRITE,
        _L2,
        _MANUAL,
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
        "data_read",
        "Runs one read-only query against a connected data source (leaves this machine) — a "
        "good place to review.",
    ),
    _d("analyze_data", "Analyze data", "data", READ, _L0, _SAFE, "data_read"),
    # General command execution in the host's isolated runner. Its effect class derives from
    # its parameters: sandbox_compute (offline, results only), working_copy_write (offline,
    # file delta applied) or egress (dependency fetch, admitted only by an explicit scope).
    ActionDescriptor(
        name="run_command",
        label="Run command",
        family="execution",
        capability=WRITE,
        level=EffectLevel.L2,
        idempotency=Idempotency.MANUAL,
        grant="code_write",
        reason=(
            "Runs one command in this run's isolated runner; a dependency fetch also leaves "
            "this machine — review before it runs."
        ),
        arguments_schema=RUN_COMMAND_SCHEMA,
        derive=run_command_profile,
        extra_check=run_command_arguments_error,
    ),
)

BUILTIN_ACTIONS: ActionCatalog = ActionCatalog(GRANTABLE_TOOLS, _BUILTIN)

# --------------------------------------------------------------------------- step-type views
# Derived from the catalog (order = registration order); kept for hosts and the planner.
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
EXECUTION_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.family("execution")
# Every built-in action name. A host catalog may extend it; dispatch still needs a handler.
ALLOWED_STEP_TYPES: tuple[str, ...] = BUILTIN_ACTIONS.names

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
# (``slimx_agent.mandate.Budgets``). Exhaustion is never silent: the engine emits
# BUDGET_EXHAUSTED and pauses the run so the user can raise the budget and continue.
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

# Deterministic, backend-enforced approval policy, each mapped onto the effect-level policy
# (``slimx_agent.policies.POLICY_AUTO_LEVEL``). ``manual`` and ``review_checkpoints`` admit L0
# automatically and honor planner review marks (they share one predicate, as in 0.21.0);
# ``auto_complete`` admits up to L2 and ignores review marks; ``every_action`` (0.22.0) has no
# automatic level, so every action stops for a member. ``None`` on a run means the legacy
# planner-flag behavior. L3 and above always stop.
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
# MANDATE_ASKED / MANDATE_REFUSED: the effect-level policy parked an action for a member, or
# refused it (reason code, level, mandate digest). MANDATE_REVISED: the host recorded a member's
# mandate revision (host-emitted). NO_PROGRESS: the progress signature stayed unchanged or an
# action repeated, and the run paused. ACTION_RETRIED: a replay-safe action whose outcome was not
# observed was retried under a new retry generation.
DECISION_MADE = "agent.decision.made"
GUIDANCE_APPLIED = "agent.guidance.applied"
MANDATE_ASKED = "agent.mandate.asked"
MANDATE_REFUSED = "agent.mandate.refused"
MANDATE_REVISED = "agent.mandate.revised"
NO_PROGRESS = "agent.run.no_progress"
ACTION_RETRIED = "agent.action.retried"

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
    DECISION_MADE,
    GUIDANCE_APPLIED,
    MANDATE_ASKED,
    MANDATE_REFUSED,
    MANDATE_REVISED,
    NO_PROGRESS,
    ACTION_RETRIED,
)
