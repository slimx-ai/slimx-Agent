"""SlimX-Agent: the portable agent core of the SlimX platform.

This package owns:

- the dependency-light **contracts** every agent surface shares — the built-in action
  descriptors (and the step-type names derived from them), tool grants, run and drive modes,
  approval policies, and the durable event vocabulary (``contracts``, ``actions``);
- **mandates** and the effect-level policy that answers auto / ask / refuse for every action
  (``mandate``), and the plan-mode views of it behind the permission and approval gates
  (``policies``);
- the typed engine boundary — the ``RunStore`` protocol with its run/step views (``store``),
  the ``ToolRegistry`` dispatch boundary and step-outcome vocabulary (``tools``), the objective
  ``Decider`` and ``ObjectiveHost`` seams (``objective``) — and the **execution engine** itself
  (``engine``): one drive loop for plan runs and objective runs;
- the host-facing ``AgentRuntime`` protocol and ``RunProfile`` (``runtime``);
- the provider-independent **delegation** contract for external agent harnesses and its runner
  (``delegation``): a request, events, a result with truthful control and observation labels, a
  per-action policy derived from the mandate, and a workspace delta the host computes itself;
- the **context policy** (``context``): what one request is about, whether its change is clear,
  what may be remembered, and which sources fit one model call, for a chat and a run alike;
- the **planner** (``planner``; needs pydantic): the plan schema, prompt, checks and repairs behind
  one versioned request, with ``planning`` kept as thin calls into it;
- the optional **standalone service** (``service``): the engine loop in its own container,
  driving a host's callback API (install the ``service`` extra).

It deliberately does NOT own persistence, model transport, credentials, authorization, command
execution, or any host capability (evidence, synthesis, RAG, MCP, sandboxes, runners): hosts keep
those behind tool handlers, the decider and the callback API. ControlRoom consumes the contracts,
policies, engine and planner directly, and sends every planning call itself. No agent framework
(LangChain/LangGraph/CrewAI/AutoGen/OpenAI-Agents-SDK) is, or may ever become, a dependency of
this package.
"""

from slimx_agent.actions import (
    ActionCatalog,
    ActionDescriptor,
    EffectLevel,
    Idempotency,
    IncompleteDescriptor,
    ResourceClaims,
)
from slimx_agent.contracts import (
    AGENT_MODES,
    ALLOWED_STEP_TYPES,
    APPROVAL_POLICIES,
    BUILTIN_ACTIONS,
    DRIVE_MODES,
    EVENT_TYPES,
    GRANTABLE_TOOLS,
    STEP_STATUSES,
)
from slimx_agent.engine import RunningStepNotPermitted, UnknownStepStatus
from slimx_agent.mandate import Budgets, Mandate, MandateInvalid, ResourceScope, Verdict
from slimx_agent.model import (
    ModelCapabilities,
    ModelPort,
    ModelRefused,
    ModelReply,
    ModelRequest,
    ModelUsage,
)
from slimx_agent.objective import (
    AdmissionRefused,
    BaseObjectiveHost,
    Decider,
    Decision,
    DecisionContext,
    DecisionFailed,
    DecisionOutcomeUnknown,
    DriveConfigurationError,
    FinishVerdict,
    Guidance,
    LeaseLost,
    ObjectiveHost,
    Observation,
    ProgressSignature,
    Proposal,
    ProposalSink,
    ProtocolMismatch,
    UntrustedText,
    Usage,
)
from slimx_agent.runtime import AgentRunConflict, AgentRuntime, ProfileView, RunProfile
from slimx_agent.store import UNSET, RunStore, RunView, StepView
from slimx_agent.tools import (
    AgentRunContext,
    StepActionPrepared,
    StepExecutionError,
    StepNotApplicable,
    StepOutcomeUnknown,
    ToolHandler,
    ToolRegistry,
)

__all__ = [
    "AGENT_MODES",
    "ALLOWED_STEP_TYPES",
    "APPROVAL_POLICIES",
    "BUILTIN_ACTIONS",
    "DRIVE_MODES",
    "EVENT_TYPES",
    "GRANTABLE_TOOLS",
    "STEP_STATUSES",
    "UNSET",
    "ActionCatalog",
    "ActionDescriptor",
    "AdmissionRefused",
    "AgentRunConflict",
    "AgentRunContext",
    "AgentRuntime",
    "BaseObjectiveHost",
    "Budgets",
    "Decider",
    "Decision",
    "DecisionContext",
    "DecisionFailed",
    "DecisionOutcomeUnknown",
    "DriveConfigurationError",
    "EffectLevel",
    "FinishVerdict",
    "Guidance",
    "Idempotency",
    "IncompleteDescriptor",
    "LeaseLost",
    "Mandate",
    "MandateInvalid",
    "ModelCapabilities",
    "ModelPort",
    "ModelRefused",
    "ModelReply",
    "ModelRequest",
    "ModelUsage",
    "ObjectiveHost",
    "Observation",
    "ProfileView",
    "ProgressSignature",
    "Proposal",
    "ProposalSink",
    "ProtocolMismatch",
    "ResourceClaims",
    "ResourceScope",
    "RunProfile",
    "RunStore",
    "RunView",
    "RunningStepNotPermitted",
    "StepActionPrepared",
    "StepExecutionError",
    "StepNotApplicable",
    "StepOutcomeUnknown",
    "StepView",
    "ToolHandler",
    "ToolRegistry",
    "UnknownStepStatus",
    "UntrustedText",
    "Usage",
    "Verdict",
    "__version__",
]

# The single maintained version source: pyproject reads it at build time
# (``[tool.setuptools.dynamic]``), and the health endpoint reports it.
__version__ = "0.25.0"
