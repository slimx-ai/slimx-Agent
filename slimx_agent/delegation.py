"""Delegation to external agent harnesses: the provider-independent contract and its runner.

Model integration and agent integration are different things. A model is called by SlimX's own
loop; an external **agent harness** (Claude Code, Codex, ...) brings its own loop, tools and
context, and SlimX does not translate its internal actions into steps. This module fixes what
crosses that boundary and nothing more:

- a :class:`DelegationRequest`: the objective, deliverables, the delegated workspace, context
  references, the host capabilities offered to the delegate (names and schemas), the authority it
  works under (rendered from the mandate), budgets, an optional session to resume and an optional
  model or agent variant;
- a stream of events (:data:`DelegateEvent`): started, progress, action, approval requested,
  usage, finished, failed, interrupted, and the runner's own records (decisions, guidance,
  budget stops);
- a :class:`DelegationResult` whose two labels are truthful for the session that actually ran:
  ``control`` (``per_action`` | ``escalations_only`` | ``environment_only``) and ``observation``
  (``per_action`` | ``final_only``);
- the :class:`ExternalAgent` seam an adapter implements, and its running
  :class:`DelegateSession` (guidance, interrupt, wait, close);
- :class:`DelegatePolicy`, the host's decision for each action a harness is about to take,
  derived from a :class:`~slimx_agent.mandate.Mandate` with the engine's own rule for each kind
  of claim;
- :func:`start_delegation` / :func:`run_delegation`, which snapshot the workspace, run the
  session under the policy and the budgets, and afterwards compute the source delta themselves
  from the directory, never from the harness's report;
- the budget seam with a parent run: :func:`effective_budget` never gives a delegate more than
  the mandate allows or the parent has :class:`RemainingBudget`, and the result's
  :class:`Consumption` is what the parent subtracts (:func:`remaining_after`), an unknown
  consumption making the parent's remainder unknown rather than untouched.

**The enforceable boundary is the environment.** A delegate works on a prepared copy of the
authorized source, in an isolated place with no credentials but its own, network limited to its
model endpoint, under resource and time limits: that is the surrounding container's job. Per
action governance is added where a harness offers it, and the result says which level applied. A
harness can change files without a tool call the host decides on (a shell command writes them),
so the runner's post-run delta check is the authority on what changed: a change the policy would
not have allowed is a violation and fails the delegation, with the delta kept for inspection.

What this module guarantees, and what it does not:

- reads are confined to the workspace **for the actions the host decides on**: a path outside it,
  a path not in its exact canonical form, or one that passes through a symbolic link is refused.
  A command's own reads and writes are invisible to the policy, which sees only its command line
  (``command_allowed``); the delta check judges what it wrote inside the workspace, and only the
  environment limits what it reads or writes elsewhere;
- an ``ask`` verdict becomes a refusal the delegate can read (``needs a person's approval: ...``)
  unless the host supplies an asker; nothing unclassifiable is ever allowed;
- the parent process environment reaches an adapter only through an explicit allowlist, and a
  credential-like name is refused in that allowlist. The adapter owns its provider's
  authentication; nothing here reads, stores or copies a credential, and the runner never writes
  into the workspace;
- everything inside the workspace is readable by the delegate and may be sent to its model
  provider: the host prepares a workspace without secrets.

Dependency rule: the standard library and this package only. No provider code lives here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import stat
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import Any, ClassVar, Final, Protocol, cast

from slimx_agent.actions import (
    EffectLevel,
    command_allowed,
    finite_number,
    path_problem,
    schema_error,
    unsupported_schema_keywords,
)
from slimx_agent.mandate import (
    REASON_COMMAND_NOT_IN_SCOPE,
    REASON_DESTINATION_NOT_IN_SCOPE,
    REASON_INVALID_ARGUMENTS,
    Mandate,
    level_gate,
    reason_text,
)
from slimx_agent.objective import usage_problem

# --------------------------------------------------------------------------- vocabulary

# The truth labels, weakest first. ``control``: whether the host decided each action
# (``per_action``), only the harness's escalations (``escalations_only``), or nothing beyond the
# environment it prepared (``environment_only``). ``observation``: whether the host saw each
# action as it happened (``per_action``) or only the final result (``final_only``).
CONTROL_PER_ACTION: Final = "per_action"
CONTROL_ESCALATIONS_ONLY: Final = "escalations_only"
CONTROL_ENVIRONMENT_ONLY: Final = "environment_only"
CONTROL_LABELS: tuple[str, ...] = (
    CONTROL_ENVIRONMENT_ONLY,
    CONTROL_ESCALATIONS_ONLY,
    CONTROL_PER_ACTION,
)
OBSERVATION_PER_ACTION: Final = "per_action"
OBSERVATION_FINAL_ONLY: Final = "final_only"
OBSERVATION_LABELS: tuple[str, ...] = (OBSERVATION_FINAL_ONLY, OBSERVATION_PER_ACTION)

# What an adapter's harness lets the host decide (``AgentCapabilities.approvals``).
APPROVALS_PER_ACTION: Final = "per_action"
APPROVALS_ESCALATIONS_ONLY: Final = "escalations_only"
APPROVALS_NONE: Final = "none"
APPROVALS: frozenset[str] = frozenset(
    {APPROVALS_PER_ACTION, APPROVALS_ESCALATIONS_ONLY, APPROVALS_NONE}
)

# Kinds of action a harness takes. ``read`` and ``internal`` (the harness's own bookkeeping: its
# task list, the output of its own background command) are classified so the policy can confine
# reads and let bookkeeping through; ``other`` is anything an adapter cannot classify: refused.
READ: Final = "read"
FILE_CHANGE: Final = "file_change"
COMMAND: Final = "command"
WEB: Final = "web"
TOOL_CALL: Final = "tool_call"
SUBAGENT: Final = "subagent"
INTERNAL: Final = "internal"
OTHER: Final = "other"
ACTION_KINDS: frozenset[str] = frozenset(
    {READ, FILE_CHANGE, COMMAND, WEB, TOOL_CALL, SUBAGENT, INTERNAL, OTHER}
)

# How a usage figure is known.
REPORTED: Final = "reported"
ESTIMATED: Final = "estimated"
LOWER_BOUND: Final = "lower_bound"
UNKNOWN: Final = "unknown"
USAGE_BASES: frozenset[str] = frozenset({REPORTED, ESTIMATED, LOWER_BOUND, UNKNOWN})

# Delegation statuses.
COMPLETED: Final = "completed"
FAILED: Final = "failed"
INTERRUPTED: Final = "interrupted"
STATUSES: frozenset[str] = frozenset({COMPLETED, FAILED, INTERRUPTED})

# Outcomes of an observed action.
SUCCEEDED: Final = "succeeded"
ACTION_FAILED: Final = "failed"
OUTCOME_UNKNOWN: Final = "unknown"

# Typed error codes (``DelegateError.code``).
ERROR_MAX_TURNS: Final = "max_turns"
ERROR_BUDGET: Final = "budget_exhausted"
ERROR_EXECUTION: Final = "execution_error"
ERROR_API: Final = "api_error"
ERROR_AUTHENTICATION: Final = "authentication"
ERROR_HARNESS_UNAVAILABLE: Final = "harness_unavailable"
ERROR_START: Final = "start_failed"
ERROR_STRUCTURED_OUTPUT: Final = "structured_output"
ERROR_POLICY_VIOLATION: Final = "policy_violation"
ERROR_DID_NOT_STOP: Final = "did_not_stop"
ERROR_INTERNAL: Final = "internal"
ERROR_INSPECTION: Final = "inspection_incomplete"
ERROR_OVER_BUDGET: Final = "over_budget"

# The delegate policy's own reason codes (the mandate's codes are reused for scope and level).
REASON_ALLOWED: Final = "allowed"
REASON_OUTSIDE_WORKSPACE: Final = "outside_workspace"
REASON_NOT_CANONICAL: Final = "not_canonical"
REASON_SYMBOLIC_LINK: Final = "symbolic_link"
REASON_UNCLASSIFIED: Final = "unclassified"
REASON_CAPABILITY_NOT_OFFERED: Final = "capability_not_offered"
REASON_SUBAGENTS_REFUSED: Final = "subagents_refused"
REASON_HOST_ERROR: Final = "host_error"
REASON_ASKER_DENIED: Final = "asker_denied"
REASON_SPECIAL_FILE: Final = "special_file"
REASON_SYMLINK_ESCAPES: Final = "symlink_escapes"
REASON_ACTION_BUDGET: Final = "action_budget_exhausted"
REASON_RELATIVE_PATH: Final = "relative_path"
REASON_UNINSPECTABLE: Final = "uninspectable"
# The adapter broke the runner's contract (a host capability called without an approval, a
# runner record it forged); and a host capability called after the runner stopped the session.
REASON_ADAPTER_CONTRACT: Final = "adapter_contract"
REASON_STOPPED: Final = "delegation_stopped"
# The workspace itself was replaced (renamed away and recreated, or swapped for a link).
REASON_WORKSPACE_REPLACED: Final = "workspace_replaced"
_NOT_JSON: Final = "Its arguments are not plain JSON values."

_POLICY_TEXT: dict[str, str] = {
    REASON_OUTSIDE_WORKSPACE: "It reaches outside the delegated workspace.",
    REASON_NOT_CANONICAL: "It names a path that is not in its exact canonical form.",
    REASON_SYMBOLIC_LINK: "It names a path that passes through a symbolic link.",
    REASON_UNCLASSIFIED: "The host cannot classify this action, so it is refused.",
    REASON_CAPABILITY_NOT_OFFERED: "That host capability was not offered to this delegation.",
    REASON_SUBAGENTS_REFUSED: "This delegation may not start subagents.",
    REASON_HOST_ERROR: "The host could not evaluate this action, so it is refused.",
    REASON_ASKER_DENIED: "A person declined this action.",
    REASON_SPECIAL_FILE: "It left something that is neither a file nor a symbolic link.",
    REASON_SYMLINK_ESCAPES: "It left a symbolic link that points outside the workspace.",
    REASON_UNINSPECTABLE: "It left something the host could not inspect.",
    REASON_ACTION_BUDGET: (
        "This delegation's action budget is used up: finish, and summarise what is left to do."
    ),
    REASON_RELATIVE_PATH: (
        "It names a relative path; name the absolute path inside the workspace instead."
    ),
    REASON_ADAPTER_CONTRACT: "The host did not approve this call, so it is refused.",
    REASON_STOPPED: "This delegation was stopped, so no host capability runs any more.",
    REASON_WORKSPACE_REPLACED: (
        "The workspace itself was replaced during the run (renamed away and recreated, or "
        "swapped for a link), so nothing in it was compared."
    ),
}

ASK_PREFIX: Final = "needs a person's approval: "

# Bounds for text that enters the event log (characters).
MAX_SUMMARY: Final = 500
MAX_PROGRESS: Final = 4000
MAX_FINAL_TEXT: Final = 20000
MAX_ERROR_TEXT: Final = 1000
MAX_GUIDANCE: Final = 4000

# The variables a harness's tools may inherit by default. An adapter sets HOME and TMPDIR to its
# own private directories, never the parent's.
DEFAULT_ENV_ALLOWLIST: tuple[str, ...] = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TERM")

_CAPABILITY_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_CREDENTIAL_NAME = re.compile(
    r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|AUTH|COOKIE|SESSION", re.IGNORECASE
)
# Variables that change how programs are loaded or started, where network traffic goes, which
# certificates are trusted, or how an agent harness itself behaves (matched without regard to
# case). An allowlist naming one is refused unless the host names it again as unsafe, on purpose.
# Not exhaustive: the allowlist is the control, and this catches the well-known ways a variable
# turns a harmless command into another program or another destination.
_UNSAFE_VARIABLES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"^(?:LD_|DYLD_)|^(?:GCONV_PATH|GLIBC_TUNABLES)$", re.IGNORECASE),
        "changes how programs are loaded",
    ),
    (
        re.compile(
            r"^(?:NODE_|PYTHON|PERL|RUBY|GIT_|NPM_CONFIG_|PIP_|BASH_FUNC_)"
            r"|^(?:JAVA_TOOL_OPTIONS|_JAVA_OPTIONS|JDK_JAVA_OPTIONS|BASH_ENV|ENV|SHELLOPTS"
            r"|BASHOPTS|PS4|PROMPT_COMMAND|IFS|CDPATH)$",
            re.IGNORECASE,
        ),
        "changes how an interpreter, a shell or a tool starts",
    ),
    (re.compile(r"_PROXY$", re.IGNORECASE), "routes network traffic"),
    (
        re.compile(r"_URL$|_ENDPOINT$|^DOCKER_HOST$", re.IGNORECASE),
        "names a network endpoint",
    ),
    (
        re.compile(r"^SSL_CERT_(?:FILE|DIR)$|CA_BUNDLE|CA_CERTS", re.IGNORECASE),
        "changes which certificates are trusted",
    ),
    (
        re.compile(r"^(?:ANTHROPIC_|CLAUDE|OPENAI_|CODEX_)", re.IGNORECASE),
        "configures an agent harness, which its adapter owns",
    ),
)
# Variables whose value is where traffic goes: a proxy, or a base URL that replaces a provider's
# (``NO_PROXY`` lists hosts instead).
_TRAFFIC_VARIABLE = re.compile(r"^(?!NO_PROXY$).*(?:_PROXY|_BASE_URL)$", re.IGNORECASE)
_POLL_SECONDS: Final = 0.05

# A URL is named only when every parser reads it the same way: printable ASCII without a space or
# a backslash, a lower-case http or https scheme, and an authority of DNS labels with an optional
# port (no userinfo, no percent-encoding, no IPv6 literal, no IDN).
_URL_CHARACTERS = re.compile(r"^[\x21-\x7e]*$")
_AUTHORITY = re.compile(r"^([A-Za-z0-9.-]+)(?::([0-9]{1,5}))?$")
_DNS_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERIC_LABEL = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)$")
_OCTET = re.compile(r"^(?:0|[1-9][0-9]{0,2})$")
_DEFAULT_PORTS: Mapping[str, int] = {"http": 80, "https": 443}


def url_destination(url: object) -> str | None:
    """The destination an ``http(s)`` URL reaches (its host, or ``host:port`` off the scheme's
    default port), or ``None`` when the URL is not one every parser reads the same way.

    The host reads URLs with this function and a harness may read them with another parser (a
    WHATWG ``new URL()`` treats ``\\`` as a path separator, drops tabs and newlines anywhere, and
    reads ``2130706433``, ``0x7f.1`` or ``127.1`` as IPv4 addresses), so anything such a parser
    could read differently has no destination and is refused: characters outside printable ASCII,
    spaces, backslashes, a scheme other than lower-case ``http``/``https``, userinfo (``@``),
    percent-encoding or brackets in the authority, empty, leading or trailing-hyphen labels (a
    trailing dot included), punycode (``xn--``) labels, and a host whose last label is numeric
    unless it is a canonical dotted-quad IPv4 address (which a scope must then name exactly)."""
    if not isinstance(url, str) or not _URL_CHARACTERS.match(url) or "\\" in url:
        return None
    scheme = next((name for name in ("https", "http") if url.startswith(f"{name}://")), None)
    if scheme is None:
        return None
    rest = url[len(scheme) + 3 :]
    cut = [index for index in (rest.find("/"), rest.find("?"), rest.find("#")) if index >= 0]
    match = _AUTHORITY.match(rest[: min(cut, default=len(rest))])
    if match is None:
        return None
    host, port_text = match.group(1).lower(), match.group(2)
    labels = host.split(".")
    if any(not _DNS_LABEL.match(label) or label.startswith("xn--") for label in labels):
        return None
    if _NUMERIC_LABEL.match(labels[-1]) and (
        len(labels) != 4 or any(not _OCTET.match(label) or int(label) > 255 for label in labels)
    ):
        return None
    if port_text is None or int(port_text) == _DEFAULT_PORTS[scheme]:
        return host
    port = int(port_text)
    return f"{host}:{port}" if 0 < port <= 65535 else None


class DelegationError(Exception):
    """A delegation cannot be set up as requested (raised before anything runs)."""


class GuidanceRefused(Exception):
    """Guidance could not be handed to the delegate: the agent cannot take guidance while it runs,
    or its session has ended. Never silently dropped: the run records it and raises this."""


class DelegationUnsupported(Exception):
    """The agent does not offer what was asked of it (resume, an interrupt, host tools ...)."""


# --------------------------------------------------------------------------- request


@dataclass(frozen=True)
class HostCapability:
    """A host capability offered to the delegate. ``input_schema`` is plain JSON in the engine's
    JSON-schema subset (:data:`~slimx_agent.actions.SUPPORTED_SCHEMA_KEYWORDS`), so the host
    checks every call against it (an adapter is handed a copy); ``level`` is its effect level,
    which the policy's level gate reads."""

    name: str
    description: str
    input_schema: Mapping[str, Any]
    level: EffectLevel = EffectLevel.L1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _CAPABILITY_NAME.match(self.name):
            raise ValueError("a host capability name must be a lower-case identifier")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError(f"host capability {self.name!r} needs a description")
        schema: object = self.input_schema
        if not isinstance(schema, Mapping) or schema.get("type") != "object":
            raise ValueError(f"host capability {self.name!r}: the schema must describe an object")
        try:
            # Before anything walks it: within the copy's budget (an adapter is handed a copy).
            _json_copy(schema)
        except NotJson as exc:
            raise ValueError(
                f"host capability {self.name!r}: the schema is not plain JSON"
            ) from exc
        unsupported = unsupported_schema_keywords(schema)
        if unsupported:
            raise ValueError(
                f"host capability {self.name!r} uses unsupported schema keywords: "
                + ", ".join(unsupported)
            )
        level: object = self.level
        if not isinstance(level, EffectLevel):
            raise TypeError(f"host capability {self.name!r}: level must be an EffectLevel")


@dataclass(frozen=True)
class ContextReference:
    """A reference to context the delegate may use (a path inside the workspace, a document id, a
    URL the host already authorized). References, never content."""

    ref: str
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.ref, str) or not self.ref.strip():
            raise ValueError("a context reference must be a non-empty string")


def _limit(value: object, what: str, *, integer: bool, zero: bool = False) -> None:
    if value is None:
        return
    number = finite_number(value)
    if (
        number is None
        or (integer and not isinstance(value, int))
        or number < 0
        or (number == 0 and not zero)
    ):
        kind = "integer" if integer else "number"
        raise ValueError(
            f"{what} must be a {'non-negative' if zero else 'positive'} {kind} or null"
        )


@dataclass(frozen=True)
class DelegationBudget:
    """Limits for one delegated session (``None``: no limit of its own). ``max_turns`` and
    ``max_cost`` go to the adapter where its harness enforces them; the runner itself enforces
    ``max_wall_seconds``, interrupts once a reported ``max_tokens`` or ``max_cost`` is passed, and
    for ``max_actions`` refuses further actions where the agent asks before each one (otherwise
    it interrupts once more actions are observed). :func:`effective_budget` caps each by the
    mandate's budgets and by what the parent run has left."""

    max_turns: int | None = None
    max_wall_seconds: float | None = None
    max_tokens: int | None = None
    max_cost: float | None = None
    max_actions: int | None = None

    def __post_init__(self) -> None:
        _limit(self.max_turns, "max_turns", integer=True)
        _limit(self.max_wall_seconds, "max_wall_seconds", integer=False)
        _limit(self.max_tokens, "max_tokens", integer=True)
        _limit(self.max_cost, "max_cost", integer=False, zero=True)
        _limit(self.max_actions, "max_actions", integer=True)


# The figures a parent run's remaining budget and a delegation's consumption share.
TOKENS: Final = "tokens"
COST: Final = "cost"
WALL_SECONDS: Final = "wall_seconds"
ACTIONS: Final = "actions"
BUDGET_FIGURES: tuple[str, ...] = (TOKENS, COST, WALL_SECONDS, ACTIONS)


@dataclass(frozen=True)
class RemainingBudget:
    """What the parent run has left, in the units a delegation consumes (the engine integration
    passes it; a standalone delegation has none). ``None``: the parent sets no limit on that
    figure. A figure named in ``unknown`` is limited but its remainder cannot be told (an earlier
    consumption was unknown); its value is ``None`` and no delegation starts against it.
    Whether a delegate's own actions count against the parent's ``actions`` is the parent's
    choice: it passes ``actions`` only when they do."""

    tokens: int | None = None
    cost: float | None = None
    wall_seconds: float | None = None
    actions: int | None = None
    unknown: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        _limit(self.tokens, "remaining tokens", integer=True, zero=True)
        _limit(self.cost, "remaining cost", integer=False, zero=True)
        _limit(self.wall_seconds, "remaining wall_seconds", integer=False, zero=True)
        _limit(self.actions, "remaining actions", integer=True, zero=True)
        unknown: object = self.unknown
        if not isinstance(unknown, frozenset) or not unknown <= set(BUDGET_FIGURES):
            raise ValueError("unknown must be a frozenset of tokens, cost, wall_seconds, actions")
        if any(getattr(self, name) is not None for name in unknown):
            raise ValueError("a figure whose remainder is unknown carries no value")


@dataclass(frozen=True)
class DelegationRequest:
    """What a delegate is asked to do and under which authority.

    ``workspace`` is the absolute path of the prepared directory the delegate works in (its
    working directory). ``authority`` and ``mandate_digest`` are set by :func:`start_delegation`
    from the mandate itself, so the delegate's instructions and the policy never disagree.
    ``resume`` continues a session (its conversation, not its files): it is the
    ``resume_token`` an earlier result carried. ``workspace_identity`` is the host's name for
    this prepared workspace (ControlRoom passes the source snapshot's digest), which an adapter
    binds a session to, since a directory recreated at the same path cannot be told from the
    original. ``variant`` a model or agent variant; ``output_schema`` a JSON schema (plain JSON)
    for a structured final answer, where the harness supports one.
    """

    objective: str
    workspace: str
    deliverables: tuple[str, ...] = ()
    context: tuple[ContextReference, ...] = ()
    capabilities: tuple[HostCapability, ...] = ()
    budget: DelegationBudget = DelegationBudget()
    resume: str | None = None
    variant: str | None = None
    output_schema: Mapping[str, Any] | None = None
    authority: str = ""
    mandate_digest: str = ""
    workspace_identity: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.objective, str) or not self.objective.strip():
            raise ValueError("a delegation needs an objective")
        if not isinstance(self.workspace, str) or not os.path.isabs(self.workspace):
            raise ValueError("the delegated workspace must be an absolute path")
        object.__setattr__(self, "deliverables", tuple(self.deliverables))
        object.__setattr__(self, "context", tuple(self.context))
        object.__setattr__(self, "capabilities", tuple(self.capabilities))
        names = [capability.name for capability in self.capabilities]
        if len(names) != len(set(names)):
            raise ValueError("host capability names must be unique")
        for value, what in ((self.resume, "resume"), (self.variant, "variant")):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{what} must be a non-empty string or null")
        identity: object = self.workspace_identity
        if identity is not None and (
            not isinstance(identity, str)
            or not identity.strip()
            or len(identity) > 1024
            or not identity.isprintable()
        ):
            raise ValueError(
                "workspace_identity must be a non-empty printable string of at most 1024 "
                "characters, or null"
            )
        budget: object = self.budget
        if not isinstance(budget, DelegationBudget):
            raise TypeError("budget must be a DelegationBudget")
        if self.output_schema is not None:
            try:
                _json_object(self.output_schema)  # an adapter is handed a copy of it
            except NotJson as exc:
                raise ValueError("output_schema must be a plain JSON object or null") from exc


# --------------------------------------------------------------------------- actions


@dataclass(frozen=True)
class DelegateAction:
    """An action the harness is about to take, as its adapter classified it.

    ``reads``/``writes`` are absolute paths exactly as the harness gave them; the policy checks
    them and never rewrites them, and refuses a relative path (the harness resolves it against a
    current directory the host cannot know). ``command`` is a command line; ``destinations``
    are off-machine destinations (a host from :func:`url_destination`, or ``web_search``);
    ``capability`` and ``arguments`` name a host capability call. ``tool`` is the harness's own
    tool name and ``action_id`` its identity for this call (a tool-use id, for example).
    """

    kind: str
    tool: str
    action_id: str = ""
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    command: str | None = None
    destinations: tuple[str, ...] = ()
    capability: str | None = None
    arguments: Mapping[str, Any] | None = None
    summary: str = ""

    def describe(self) -> str:
        """A short, bounded and redacted description for logs. Only text is shown: a claim that
        is not text shows as :data:`NOT_TEXT`, never converted."""
        kind = _as_text(self.kind)
        summary = _as_text(self.summary)
        if summary:
            text = summary
        elif kind == COMMAND and self.command:
            text = f"run: {_shown(self.command)}"
        elif kind == FILE_CHANGE and self.writes:
            text = "change " + ", ".join(_as_text(path) or NOT_TEXT for path in self.writes)
        elif kind == READ and self.reads:
            text = "read " + ", ".join(_as_text(path) or NOT_TEXT for path in self.reads)
        elif kind == WEB and self.destinations:
            text = "reach " + ", ".join(_as_text(host) or NOT_TEXT for host in self.destinations)
        elif kind == TOOL_CALL and self.capability:
            text = f"call host capability {_shown(self.capability)}"
        else:
            text = f"{_shown(self.kind)}: {_shown(self.tool)}"
        return redact(text, MAX_SUMMARY)


@dataclass(frozen=True)
class ActionDecision:
    """The host's answer for one action: allow, deny with a reason the delegate reads, or allow
    with changed input (only where the adapter supports it; otherwise the adapter denies)."""

    allowed: bool
    reason: str = ""
    reason_code: str = ""
    updated_input: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        # Strict: a truthy non-boolean (1, "yes") never reads as an allow.
        allowed: object = self.allowed
        if not isinstance(allowed, bool):
            raise TypeError("ActionDecision.allowed must be True or False")
        reason: object = self.reason
        code: object = self.reason_code
        if not isinstance(reason, str) or not isinstance(code, str):
            raise TypeError("ActionDecision reason and reason_code must be strings")
        changed: object = self.updated_input
        if changed is not None and not isinstance(changed, Mapping):
            raise TypeError("ActionDecision.updated_input must be a mapping or None")

    @classmethod
    def allow(cls) -> ActionDecision:
        return cls(True, "", REASON_ALLOWED)

    @classmethod
    def deny(cls, reason: str, reason_code: str = "") -> ActionDecision:
        return cls(False, reason, reason_code)

    @classmethod
    def allow_with_input(cls, updated_input: Mapping[str, Any]) -> ActionDecision:
        return cls(True, "", REASON_ALLOWED, dict(updated_input))


type Decide = Callable[[DelegateAction], ActionDecision]
type Asker = Callable[[DelegateAction, str], ActionDecision]


@dataclass(frozen=True)
class CapabilityResult:
    """What a host capability returned to the delegate: text, or an error the delegate reads."""

    text: str
    is_error: bool = False


type Invoke = Callable[[str, Mapping[str, Any]], CapabilityResult]
type CapabilityHandler = Callable[[Mapping[str, Any]], object]


# --------------------------------------------------------------------------- events


@dataclass(frozen=True)
class DelegateUsage:
    """Usage of one session: total tokens and cost, each marked ``reported`` (the harness counted
    it), ``estimated`` (the harness computed it, cost from a price table for example),
    ``lower_bound`` (what was counted before the session ended without a final figure: the real
    figure is at least this) or ``unknown``. An unknown figure is ``None``, never invented."""

    tokens: int | None = None
    tokens_basis: str = UNKNOWN
    cost: float | None = None
    cost_basis: str = UNKNOWN

    def __post_init__(self) -> None:
        problem = usage_problem(self.tokens, self.cost)
        if problem is not None:
            raise ValueError(problem)
        for value, basis in ((self.tokens, self.tokens_basis), (self.cost, self.cost_basis)):
            if basis not in USAGE_BASES:
                raise ValueError(
                    "a usage basis must be reported, estimated, lower_bound or unknown"
                )
            if (value is None) != (basis == UNKNOWN):
                raise ValueError("a usage figure is None exactly when its basis is unknown")
        if self.cost is not None:
            object.__setattr__(self, "cost", finite_number(self.cost))


UNKNOWN_USAGE: Final = DelegateUsage()


def lower_bound(usage: DelegateUsage) -> DelegateUsage:
    """``usage`` with every known figure marked ``lower_bound``: what a session counted before it
    ended without a final figure (the cut-off turn's tokens and cost are missing)."""
    return DelegateUsage(
        usage.tokens,
        UNKNOWN if usage.tokens is None else LOWER_BOUND,
        usage.cost,
        UNKNOWN if usage.cost is None else LOWER_BOUND,
    )


@dataclass(frozen=True)
class Consumption:
    """What one delegation consumed, in the units of :class:`RemainingBudget`, so the parent run
    can subtract it (:func:`remaining_after`). ``usage`` keeps each figure's basis (reported,
    estimated, lower_bound, unknown); ``wall_seconds`` is measured by the runner, from the start
    to the end of the session's work (the span its wall limit is judged on; an adapter's
    clean-up afterwards, and the runner's own inspection, are not included); ``actions``
    counts the actions observed, and is ``None`` (unknown) when the agent does not observe each
    action. ``None`` everywhere means unknown, never zero; a lower bound is kept for display but
    counts as unknown for the parent (:attr:`unknown`), which must settle it."""

    usage: DelegateUsage = UNKNOWN_USAGE
    wall_seconds: float | None = None
    actions: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.usage, DelegateUsage):
            raise TypeError("usage must be a DelegateUsage")
        _limit(self.wall_seconds, "consumed wall_seconds", integer=False, zero=True)
        _limit(self.actions, "consumed actions", integer=True, zero=True)

    @property
    def unknown(self) -> frozenset[str]:
        """The figures whose consumption is not known exactly (unknown, or only a lower bound)."""
        usage = self.usage
        missing = {
            TOKENS: usage.tokens is None or usage.tokens_basis == LOWER_BOUND,
            COST: usage.cost is None or usage.cost_basis == LOWER_BOUND,
            WALL_SECONDS: self.wall_seconds is None,
            ACTIONS: self.actions is None,
        }
        return frozenset(name for name, absent in missing.items() if absent)


@dataclass(frozen=True)
class DelegateError:
    """A typed failure: ``code`` is one of the ``ERROR_*`` codes; ``message`` is bounded text."""

    code: str
    message: str = ""


@dataclass(frozen=True)
class StartedEvent:
    session: str
    agent: str
    agent_version: str = ""
    model: str = ""
    type: ClassVar[str] = "started"


@dataclass(frozen=True)
class ProgressEvent:
    text: str
    type: ClassVar[str] = "progress"


@dataclass(frozen=True)
class ActionEvent:
    """An action the harness took, as observed: ``outcome`` is ``succeeded``, ``failed`` or
    ``unknown``; ``exit_code`` is set only where the harness reported one; ``decided`` is the
    adapter's statement that the host was asked about this very action before it ran."""

    kind: str
    tool: str
    summary: str
    outcome: str = OUTCOME_UNKNOWN
    exit_code: int | None = None
    action_id: str = ""
    decided: bool = False
    type: ClassVar[str] = "action"


@dataclass(frozen=True)
class ApprovalRequestedEvent:
    """The harness asked for approval of an action, as it presents it."""

    kind: str
    tool: str
    summary: str
    action_id: str = ""
    type: ClassVar[str] = "approval_requested"


@dataclass(frozen=True)
class UsageEvent:
    """Cumulative usage of the session so far."""

    usage: DelegateUsage
    type: ClassVar[str] = "usage"


@dataclass(frozen=True)
class FinishedEvent:
    text: str
    structured_output: Any = None
    type: ClassVar[str] = "finished"


@dataclass(frozen=True)
class FailedEvent:
    error: DelegateError
    type: ClassVar[str] = "failed"


@dataclass(frozen=True)
class InterruptedEvent:
    reason: str = ""
    type: ClassVar[str] = "interrupted"


@dataclass(frozen=True)
class DecisionEvent:
    """The host's decision on one action (recorded by the runner)."""

    kind: str
    tool: str
    summary: str
    allowed: bool
    reason_code: str
    reason: str = ""
    action_id: str = ""
    type: ClassVar[str] = "decision"


@dataclass(frozen=True)
class GuidanceEvent:
    """Guidance a person sent while the delegate ran, and whether the adapter took it."""

    text: str
    delivered: bool
    reason: str = ""
    type: ClassVar[str] = "guidance"


@dataclass(frozen=True)
class BudgetEvent:
    """The runner stopped the session because a limit was reached."""

    limit: str
    value: float
    maximum: float
    type: ClassVar[str] = "budget_exhausted"


type DelegateEvent = (
    StartedEvent
    | ProgressEvent
    | ActionEvent
    | ApprovalRequestedEvent
    | UsageEvent
    | FinishedEvent
    | FailedEvent
    | InterruptedEvent
    | DecisionEvent
    | GuidanceEvent
    | BudgetEvent
)
EVENT_CLASSES: tuple[type, ...] = (
    StartedEvent,
    ProgressEvent,
    ActionEvent,
    ApprovalRequestedEvent,
    UsageEvent,
    FinishedEvent,
    FailedEvent,
    InterruptedEvent,
    DecisionEvent,
    GuidanceEvent,
    BudgetEvent,
)
# The events that end a session's work: the runner's clock at the latest of them is when the
# harness's work ended (the wall limit is judged there, not after the adapter's clean-up).
_TERMINAL_EVENTS: tuple[type, ...] = (FinishedEvent, FailedEvent, InterruptedEvent)
# The events that show the session still working: a decision it asked for, an approval request,
# an action it reported, a usage figure. Its work ends no earlier than the latest of them.
_WORK_EVENTS: tuple[type, ...] = (DecisionEvent, ApprovalRequestedEvent, ActionEvent, UsageEvent)
type Emit = Callable[[DelegateEvent], None]


class _EventEmitter:
    """The runner's recording and callback-delivery phases, behind the existing callable."""

    def __init__(self, record: Emit, deliver: Callable[[Callable[[], None] | None], None]) -> None:
        self._record, self._deliver = record, deliver

    def __call__(self, event: DelegateEvent) -> None:
        self._record(event)
        self._deliver(None)

    def publish(self, event: DelegateEvent, published: Callable[[], None]) -> None:
        recorded = False
        try:
            self._record(event)
            recorded = True
        finally:
            if not recorded:
                published()
        self._deliver(published)


def emit_with_publication(emit: Emit, event: DelegateEvent, published: Callable[[], None]) -> None:
    """Emit normally, acknowledging the recording phase before host callback delivery.

    Adapters that coordinate concurrent settlement may release their publication reservation
    in ``published``. It must not block or raise. The runner's emit invokes it after recording
    (including rejection of a forbidden event), outside the run lock and before ``on_event``.
    Existing ``emit(event)`` calls retain their behavior. A plain callable supplied directly to
    an adapter has no separate delivery phase: acknowledgement follows that callable's return.
    The hook also runs if recording raises, so an adapter cannot strand a reservation on error.
    """
    if isinstance(emit, _EventEmitter):
        emit.publish(event, published)
    else:
        try:
            emit(event)
        finally:
            published()


def event_to_dict(event: DelegateEvent) -> dict[str, Any]:
    """An event as a JSON-ready mapping, its ``type`` first."""
    return {"type": event.type, **dataclasses.asdict(event)}


@dataclass(frozen=True)
class EventRecord:
    """One event in the run's log, with its order and the seconds since the run started."""

    sequence: int
    elapsed: float
    event: DelegateEvent

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "elapsed": round(self.elapsed, 3),
            **event_to_dict(self.event),
        }


# --------------------------------------------------------------------------- result


@dataclass(frozen=True)
class Refusal:
    """An action the host refused, with the reason the delegate was given."""

    kind: str
    tool: str
    summary: str
    reason_code: str
    reason: str
    action_id: str = ""


@dataclass(frozen=True)
class FileState:
    """One path in a workspace snapshot. ``kind`` is ``file``, ``symlink``, ``other`` (a FIFO, a
    socket, a device) or ``error`` (what the runner could not inspect: a directory it cannot
    list, a file it cannot read, an entry that vanished while it looked); ``digest`` is
    ``sha256:<hex>`` of a file's content or a link's target text, or for an error what failed
    (``unlistable:<error>``, ``unreadable:<error>``, ``uninspectable:<error>``); ``target`` is
    a link's target."""

    kind: str
    digest: str
    executable: bool = False
    target: str = ""


@dataclass(frozen=True)
class FileChange:
    path: str
    change: str  # created | modified | deleted
    before: FileState | None
    after: FileState | None


@dataclass(frozen=True)
class WorkspaceDelta:
    """What changed in the workspace between two snapshots, as the runner computed it."""

    changes: tuple[FileChange, ...] = ()

    def paths(self, change: str) -> tuple[str, ...]:
        return tuple(item.path for item in self.changes if item.change == change)

    @property
    def created(self) -> tuple[str, ...]:
        return self.paths("created")

    @property
    def modified(self) -> tuple[str, ...]:
        return self.paths("modified")

    @property
    def deleted(self) -> tuple[str, ...]:
        return self.paths("deleted")

    def to_dict(self) -> dict[str, Any]:
        return {
            "changes": [
                {
                    "path": item.path,
                    "change": item.change,
                    "before": None if item.before is None else item.before.digest,
                    "after": None if item.after is None else item.after.digest,
                }
                for item in self.changes
            ]
        }


@dataclass(frozen=True)
class Violation:
    """A change in the delta the policy would not have allowed."""

    path: str
    change: str
    reason_code: str
    reason: str


@dataclass(frozen=True)
class DelegationResult:
    """The outcome of one delegated session.

    An adapter returns what it knows: status, summary, session, usage, error, structured output,
    and the ``control`` / ``observation`` it can claim for the session that ran. The runner then
    completes it from its own records (counts of observed actions by kind, what it refused, the
    violations its delta check found, what the session consumed) and lowers each label to what
    the agent's static capabilities and the runner's own evidence support. It never raises a
    label. ``resume_token`` is what a later request passes as ``resume`` to continue this
    session (``None`` when it cannot be resumed); the host keeps it with the workspace it
    belongs to, and ``resume_unavailable`` says why there is none when the agent could otherwise
    resume (a session record that could not be written, for example). ``over_budget`` names
    each limit the session went past (``tokens``, ``cost``, ``wall_seconds``, ``actions``): a
    final token or cost figure over its limit, or a limit already passed when the result arrived
    (:meth:`DelegationRun.wait`); ``unenforced_budgets`` the token or cost limits that could not
    be checked, because the figure is unknown or only a lower bound under its limit (a cost
    budget over a model the harness does not price, for example).
    """

    status: str
    summary: str = ""
    session: str | None = None
    usage: DelegateUsage = UNKNOWN_USAGE
    actions: Mapping[str, int] = field(default_factory=dict)
    control: str = CONTROL_ENVIRONMENT_ONLY
    observation: str = OBSERVATION_FINAL_ONLY
    refused: tuple[Refusal, ...] = ()
    violations: tuple[Violation, ...] = ()
    error: DelegateError | None = None
    structured_output: Any = None
    agent: str = ""
    model: str = ""
    consumed: Consumption = Consumption()
    over_budget: tuple[str, ...] = ()
    resume_token: str | None = None
    unenforced_budgets: tuple[str, ...] = ()
    resume_unavailable: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError("a delegation status must be completed, failed or interrupted")
        if self.control not in CONTROL_LABELS:
            raise ValueError("control must be per_action, escalations_only or environment_only")
        if self.observation not in OBSERVATION_LABELS:
            raise ValueError("observation must be per_action or final_only")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class DelegationOutcome:
    """What :func:`run_delegation` returns: the result, the delta the runner computed, the log."""

    result: DelegationResult
    delta: WorkspaceDelta
    events: tuple[EventRecord, ...]


# --------------------------------------------------------------------------- the adapter seam


@dataclass(frozen=True)
class AgentCapabilities:
    """What an adapter's harness offers, independent of any one session.

    ``approvals``: which actions the host can decide (``per_action``, ``escalations_only`` or
    ``none``); ``action_events``: whether individual actions are observed as they happen;
    ``changed_input``: whether an allowed action may run with input the host changed;
    ``model_endpoints``: URLs the harness sends its model traffic to in place of its provider's
    default (a gateway), each a destination the mandate must authorize before a session starts."""

    guidance: bool = False
    interrupt: bool = False
    resume: bool = False
    approvals: str = APPROVALS_NONE
    changed_input: bool = False
    action_events: bool = False
    host_tools: bool = False
    structured_output: bool = False
    model_endpoints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.approvals not in APPROVALS:
            raise ValueError("approvals must be per_action, escalations_only or none")
        endpoints: object = self.model_endpoints
        if not isinstance(endpoints, tuple) or not all(isinstance(u, str) for u in endpoints):
            raise TypeError("model_endpoints must be a tuple of URLs")

    @property
    def control_ceiling(self) -> str:
        """The strongest ``control`` label a session of this agent can truthfully carry."""
        if self.approvals == APPROVALS_PER_ACTION:
            return CONTROL_PER_ACTION
        if self.approvals == APPROVALS_ESCALATIONS_ONLY:
            return CONTROL_ESCALATIONS_ONLY
        return CONTROL_ENVIRONMENT_ONLY

    @property
    def observation_ceiling(self) -> str:
        """The strongest ``observation`` label a session of this agent can truthfully carry."""
        return OBSERVATION_PER_ACTION if self.action_events else OBSERVATION_FINAL_ONLY


class DelegateSession(Protocol):
    """A running delegated session. Every method may be called from any thread.

    ``send_guidance`` hands a person's text to the running delegate or raises
    :class:`GuidanceRefused`; ``interrupt`` asks it to stop its current work (the session then
    finishes ``interrupted``); ``wait`` returns the result, or ``None`` once ``timeout`` seconds
    pass first; ``close`` ends the harness process (``wait`` then returns promptly).
    """

    def send_guidance(self, text: str) -> None: ...

    def interrupt(self) -> None: ...

    def wait(self, timeout: float | None = None) -> DelegationResult | None: ...

    def close(self) -> None: ...


class ExternalAgent(Protocol):
    """An external agent harness behind an adapter.

    ``start`` begins one session for the request. ``decide`` is the host's callback for each
    action the harness is about to take: an adapter that cannot ask must not claim it did.
    ``emit`` receives the session's events. ``environment`` is the only part of the parent
    environment the harness's tools may receive. ``invoke`` routes a call of an offered host
    capability back to the host, which runs it only for a call it approved through ``decide``,
    with the same arguments, once. The runner does not trust the adapter to order its calls:
    an ``action_id`` names what was approved under it, an action event counts as decided only
    when it matches such an approval, and ``decision`` and ``budget_exhausted`` records come
    only from the runner (``docs/delegation.md``). Provider authentication and session state
    stay inside the adapter."""

    @property
    def name(self) -> str: ...

    @property
    def capabilities(self) -> AgentCapabilities: ...

    def start(
        self,
        request: DelegationRequest,
        decide: Decide,
        emit: Emit,
        *,
        environment: Mapping[str, str],
        invoke: Invoke,
    ) -> DelegateSession: ...


# --------------------------------------------------------------------------- redaction

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"xox[abposr]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b([A-Za-z0-9_\-]*(?:api[_-]?key|token|secret|password|passwd|authorization|"
    r"credential)[A-Za-z0-9_\-]*)(\s*[:=]\s*)(bearer\s+|basic\s+)?(\"[^\"]*\"|'[^']*'|\S+)"
)
REDACTED: Final = "[redacted]"
# What stands in for a value that should have been text and is not: it is never converted.
NOT_TEXT: Final = "[not text]"


def _shown(value: object) -> str:
    """``value`` when it is text, a flag or an exact built-in number (an integer up to 4096
    bits), printed by the built-in types' own methods; :data:`NOT_TEXT` for anything else."""
    text = _as_text(value)
    if text is not None:
        return text
    kind = type(value)
    if kind is bool:
        return "True" if value else "False"
    if kind is int and int.bit_length(cast(int, value)) <= _JSON_BITS:
        return int.__repr__(cast(int, value))
    if kind is float:
        return float.__repr__(cast(float, value))
    return NOT_TEXT


def redact(text: object, limit: int) -> str:
    """``text`` with credential-shaped values replaced and bounded to ``limit`` characters (a
    clipped text ends with ``…``). Only text and exact built-in numbers are shown: anything else
    is :data:`NOT_TEXT`, never converted (no ``str()`` or ``repr()`` of a value someone else
    supplied). A best effort for logs and never a boundary: the environment keeps credentials
    away from the delegate in the first place."""
    value = _shown(text)
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub(REDACTED, value)
    value = _SECRET_ASSIGNMENT.sub(
        lambda match: f"{match.group(1)}{match.group(2)}{match.group(3) or ''}{REDACTED}", value
    )
    if len(value) > limit:
        value = value[: max(limit - 1, 0)] + "…"
    return value


# The free text of each event, redacted and bounded to its limit when it is recorded.
_EVENT_TEXT: Mapping[tuple[type, str], int] = {
    (ProgressEvent, "text"): MAX_PROGRESS,
    (ActionEvent, "summary"): MAX_SUMMARY,
    (ApprovalRequestedEvent, "summary"): MAX_SUMMARY,
    (DecisionEvent, "summary"): MAX_SUMMARY,
    (FinishedEvent, "text"): MAX_FINAL_TEXT,
    (GuidanceEvent, "text"): MAX_GUIDANCE,
}


# Why a field of an adapter's event was not kept as it came (the default: it is not text).
_UNFIT: Mapping[str, str] = {
    "structured_output": "is not plain JSON (it is dropped)",
    "usage": "is not a valid usage (recorded as unknown)",
    "error": f"is not an error of text (recorded with {NOT_TEXT})",
}


def _sanitized(event: DelegateEvent) -> tuple[DelegateEvent, tuple[str, ...]]:
    """The event as the runner records it, and what in it broke the adapter's contract. It is a
    new event of the event's exact class, each field read once: its free text redacted and
    bounded, a usage made again (:func:`_held_usage`), an error made again
    (:func:`_held_error`), a structured output copied as plain JSON (:func:`_json_copy`), every
    other field as :func:`_scalar` keeps it. A field that is not what it should be (free text
    that is not text, a structured output that is not plain JSON) is never converted: it is
    recorded as :data:`NOT_TEXT` (``None`` for a structured output, an unknown usage) and named
    in the second value. Nothing the adapter still holds is part of the event: changing an
    emitted event's mappings or lists afterwards changes neither the log nor what ``on_event``
    was handed."""
    kind: Any = next(cls for cls in EVENT_CLASSES if issubclass(type(event), cls))
    held: dict[str, Any] = {}
    problems: list[str] = []
    for item in dataclasses.fields(kind):
        name = item.name
        value = getattr(event, name)
        limit = _EVENT_TEXT.get((kind, name))
        fits = True
        if limit is not None:
            held[name], fits = _free_text(value, limit)
        elif name == "structured_output":
            try:
                held[name] = _json_copy(value)
            except NotJson:
                held[name], fits = None, False
        elif name == "usage":
            usage = _held_usage(value)
            held[name], fits = (UNKNOWN_USAGE, False) if usage is None else (usage, True)
        elif name == "error":
            held[name], fits = _held_error(value)
        else:
            held[name], fits = _scalar(value)
        if not fits:
            why = _UNFIT.get(name, f"is not text (recorded as {NOT_TEXT})")
            problems.append(f"the adapter emitted a {kind.type} event whose {name} {why}")
    clean: DelegateEvent = kind(**held)
    return clean, tuple(problems)


# --------------------------------------------------------------------------- the policy


def _join(names: Collection[str]) -> str:
    return ", ".join(sorted(names))


def authority_summary(mandate: Mandate, capabilities: Sequence[HostCapability] = ()) -> str:
    """The plain-language authority a delegate works under, rendered from the mandate that
    :class:`DelegatePolicy` enforces, for the delegate's instructions."""
    scope = mandate.scope
    lines = [
        (
            "You work only inside the delegated workspace (your working directory). Reading or "
            "writing outside it is refused."
        ),
        (
            "Name every path as an exact absolute path inside the workspace: no relative path, "
            "no '.', '..' or empty segment, and not through a symbolic link."
        ),
    ]
    if scope.file_globs:
        lines.append(f"You may change files matching: {_join(scope.file_globs)}.")
    else:
        lines.append("You may not change any file without a person's approval.")
    if scope.protected_paths:
        lines.append(f"Never change these protected paths: {_join(scope.protected_paths)}.")
    if "*" in scope.allowed_commands:
        lines.append("You may run commands.")
    elif scope.allowed_commands:
        lines.append(
            "You may run only commands that start with: "
            + "; ".join(sorted(scope.allowed_commands))
            + " (no shell syntax such as pipes, redirection or ';')."
        )
    else:
        lines.append("You may not run commands.")
    if scope.destinations:
        lines.append(f"Network destinations you may reach: {_join(scope.destinations)}.")
    else:
        lines.append("You may not reach the network (no web fetch, no web search).")
    if capabilities:
        names = ", ".join(capability.name for capability in capabilities)
        lines.append(f"Host capabilities offered to you: {names}.")
    if mandate.auto_level is None:
        lines.append("Every action needs a person's approval.")
    lines.append(
        "The host checks each action. A refused action returns its reason: do not try to work "
        "around a refusal; finish and explain what you could not do."
    )
    return "\n".join(lines)


_KIND_LEVEL: Mapping[str, EffectLevel] = {
    READ: EffectLevel.L0,
    INTERNAL: EffectLevel.L0,
    SUBAGENT: EffectLevel.L0,
    WEB: EffectLevel.L1,
    TOOL_CALL: EffectLevel.L1,
    COMMAND: EffectLevel.L2,
    FILE_CHANGE: EffectLevel.L2,
}


def _reason(code: str) -> str:
    return _POLICY_TEXT.get(code) or reason_text(code)


def _refuse(code: str, text: str = "") -> ActionDecision:
    return ActionDecision.deny(text or _reason(code), code)


class DelegatePolicy:
    """The host's decision for each action a delegate is about to take, derived from a mandate.

    Pass the mandate already capped by the run's stored policy (:meth:`Mandate.effective`). For
    each action, in order:

    1. **refuse** what cannot be classified (``other``, an unknown kind, a missing claim); a
       relative path (the harness's current directory is not known to the host); a path outside
       the workspace, reads included, whatever the write scope; a path that is not in its exact
       canonical form or that passes through a symbolic link; a host capability that was
       not offered or whose arguments do not match its schema; a subagent when they are refused;
    2. **ask** by the engine's rule for each kind of claim: a written file through
       :meth:`Mandate.write_verdict` (out of scope, protected), a command through
       :func:`~slimx_agent.actions.command_allowed`, a destination through the scope's
       destinations; then the effect level through :func:`~slimx_agent.mandate.level_gate`
       (reads, bookkeeping and subagents L0, web L1, commands and file changes L2, a host
       capability its declared level);
    3. **allow** everything else.

    An ask is a refusal the delegate can read (``needs a person's approval: ...``) unless the
    host supplied an ``asker``, whose decision then stands; files a person approved this way are
    remembered, so the post-run delta check accepts them. A subagent's own actions are decided one
    by one like any other.

    Limits: paths are matched literally and case-sensitively, as in the engine. The symbolic-link
    check is made when the action is decided, so a link swapped in afterwards is caught only by
    the delta check (a link left in the workspace that points outside it is a violation). A
    command's own reads and writes are invisible here.
    """

    def __init__(
        self,
        mandate: Mandate,
        workspace: str | os.PathLike[str],
        *,
        capabilities: Sequence[HostCapability] = (),
        asker: Asker | None = None,
        allow_subagents: bool = True,
    ) -> None:
        root = os.path.realpath(os.fspath(workspace))
        if not os.path.isdir(root):
            raise DelegationError("the delegated workspace must be an existing directory")
        if root == os.path.dirname(root):
            raise DelegationError("the delegated workspace may not be a filesystem root")
        self.mandate = mandate
        self.root = root
        self._capabilities = {capability.name: capability for capability in capabilities}
        self._asker = asker
        self._allow_subagents = allow_subagents
        self._approved_writes: set[str] = set()
        self._lock = threading.Lock()

    @property
    def approved_writes(self) -> frozenset[str]:
        """Workspace-relative files a person approved writing during this delegation."""
        with self._lock:
            return frozenset(self._approved_writes)

    def relative(self, path: object) -> tuple[str | None, str | None]:
        """``(workspace-relative path, None)`` for an absolute path inside the workspace in its
        exact canonical form (``""`` for the workspace itself), else ``(None, reason code)``. A
        relative path is refused: what it names depends on the harness's current directory,
        which moves (a shell ``cd``, a subagent's working directory) and which the host cannot
        see."""
        if not isinstance(path, str) or not path:
            return None, REASON_NOT_CANONICAL
        if not path.startswith("/"):
            return None, REASON_RELATIVE_PATH
        if path == self.root:
            return "", None
        prefix = self.root + "/"
        if not path.startswith(prefix):
            return None, REASON_OUTSIDE_WORKSPACE
        relative = path[len(prefix) :]
        if path_problem(relative) is not None:
            return None, REASON_NOT_CANONICAL
        full = f"{self.root}/{relative}"
        if os.path.realpath(full) != full:
            return None, REASON_SYMBOLIC_LINK
        return relative, None

    def decide(self, action: DelegateAction) -> ActionDecision:
        """The decision for one action (see the class docstring), with a person's approval of
        its writes recorded at once. Never raises: an action the policy cannot evaluate is
        refused."""
        decision, approved = self.judge(action)
        self.record_approval(approved)
        return decision

    def judge(self, action: DelegateAction) -> tuple[ActionDecision, tuple[str, ...]]:
        """The decision for one action, and the workspace-relative files a person approved
        writing with it, not yet recorded: the runner records them (:meth:`record_approval`)
        only once it commits the decision, so an approval it then refuses (the session was
        stopped, or the action budget taken, while the person decided) never lets those files
        change. Never raises."""
        approved: list[str] = []
        try:
            decision = self._decide(action, approved)
        except Exception:  # noqa: BLE001 - an action the policy cannot evaluate is refused
            return _refuse(REASON_HOST_ERROR), ()
        return decision, tuple(approved) if decision.allowed else ()

    def record_approval(self, written: Sequence[str]) -> None:
        """Record files a person approved writing (:meth:`judge`), for the delta check."""
        if written:
            with self._lock:
                self._approved_writes.update(written)

    def _decide(self, action: DelegateAction, approved: list[str]) -> ActionDecision:
        kind: object = action.kind
        if not isinstance(kind, str) or kind not in ACTION_KINDS or kind == OTHER:
            return _refuse(REASON_UNCLASSIFIED)
        if (
            (kind == READ and not action.reads)
            or (kind == FILE_CHANGE and not action.writes)
            or (kind == COMMAND and not (isinstance(action.command, str) and action.command))
            or (kind == WEB and not action.destinations)
            or (kind == TOOL_CALL and not action.capability)
        ):
            return _refuse(REASON_UNCLASSIFIED)
        for path in action.reads:
            problem = self.relative(path)[1]
            if problem is not None:
                return _refuse(problem)
        written: list[str] = []
        for path in action.writes:
            relative, problem = self.relative(path)
            if problem is not None or not relative:
                return _refuse(problem or REASON_NOT_CANONICAL)
            written.append(relative)
        if kind == SUBAGENT and not self._allow_subagents:
            return _refuse(REASON_SUBAGENTS_REFUSED)
        level = _KIND_LEVEL[kind]
        if kind == TOOL_CALL:
            capability = self._capabilities.get(str(action.capability))
            if capability is None:
                return _refuse(REASON_CAPABILITY_NOT_OFFERED)
            arguments: object = {} if action.arguments is None else action.arguments
            if schema_error(capability.input_schema, arguments, "arguments") is not None:
                return _refuse(REASON_INVALID_ARGUMENTS, "Its arguments do not match the schema.")
            level = capability.level
        ask = self._ask_reason(action, written, level)
        if ask is None:
            return ActionDecision.allow()
        if self._asker is None:
            return ActionDecision.deny(ASK_PREFIX + reason_text(ask), ask)
        decision: object = self._asker(action, reason_text(ask))  # a host callable, unchecked
        if not isinstance(decision, ActionDecision):
            return _refuse(REASON_HOST_ERROR)
        allowed: object = decision.allowed  # re-checked: a decision can be built past __init__
        if not isinstance(allowed, bool):
            return _refuse(REASON_HOST_ERROR)
        if not allowed:
            return ActionDecision.deny(
                decision.reason or _reason(REASON_ASKER_DENIED), REASON_ASKER_DENIED
            )
        # Made again from one read of each field: the asker's own object could read otherwise
        # later. A changed input is copied by the runner, once, when it commits the decision.
        changed = decision.updated_input
        if changed is None:
            approved.extend(written)
        return ActionDecision(True, _exact(decision.reason), _exact(decision.reason_code), changed)

    def _ask_reason(
        self, action: DelegateAction, written: Sequence[str], level: EffectLevel
    ) -> str | None:
        scope = self.mandate.scope
        if written:
            reason = self.mandate.write_verdict(written)
            if reason is not None:
                return reason
        if action.command is not None and not command_allowed(
            action.command, scope.allowed_commands
        ):
            return REASON_COMMAND_NOT_IN_SCOPE
        if any(destination not in scope.destinations for destination in action.destinations):
            return REASON_DESTINATION_NOT_IN_SCOPE
        return _level_reason(self.mandate, level)

    def check_delta(self, delta: WorkspaceDelta) -> tuple[Violation, ...]:
        """Every change in ``delta`` the policy would not have allowed: a path that is not
        canonical; something that is neither a file nor a symbolic link; a symbolic link that
        points outside the workspace; and, unless a person approved that file during the run, a
        change the file rule (:meth:`Mandate.write_verdict`) or the level gate for a file change
        would have asked about."""
        approved = self.approved_writes
        level_reason = _level_reason(self.mandate, EffectLevel.L2)
        found: list[Violation] = []
        for item in delta.changes:
            after = item.after
            code: str | None
            if path_problem(item.path) is not None:
                code = REASON_NOT_CANONICAL
            elif after is not None and after.kind == "error":
                code = REASON_UNINSPECTABLE
            elif after is not None and after.kind == "other":
                code = REASON_SPECIAL_FILE
            elif (
                after is not None
                and after.kind == "symlink"
                and _link_escapes(self.root, item.path, after.target)
            ):
                code = REASON_SYMLINK_ESCAPES
            elif item.path in approved:
                code = None
            else:
                code = self.mandate.write_verdict([item.path]) or level_reason
            if code is not None:
                found.append(Violation(item.path, item.change, code, _reason(code)))
        return tuple(found)


def _level_reason(mandate: Mandate, level: EffectLevel) -> str | None:
    return level_gate(
        level,
        auto_level=mandate.auto_level,
        per_use_consent=False,
        consented=False,
        review_mark=False,
    )


def _link_escapes(root: str, path: str, target: str) -> bool:
    if os.path.isabs(target):
        resolved = os.path.normpath(target)
    else:
        resolved = os.path.normpath(os.path.join(root, os.path.dirname(path), target))
    return not (bool(target) and (resolved == root or resolved.startswith(root + "/")))


# --------------------------------------------------------------------------- snapshots


_NO_FOLLOW: Final[int] = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_FILE_READ: Final[int] = os.O_RDONLY | _NO_FOLLOW | getattr(os, "O_NONBLOCK", 0)
_DIRECTORY_READ: Final[int] = os.O_RDONLY | _NO_FOLLOW | getattr(os, "O_DIRECTORY", 0)


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def directory_identity(path: str | os.PathLike[str]) -> tuple[int, int] | None:
    """The device and inode of the directory ``path`` names, or ``None`` when it names no
    directory, or names one through a symbolic link as its last component."""
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return _identity(info) if stat.S_ISDIR(info.st_mode) else None


def _file_digest(name: str, expected: os.stat_result, directory: int, budget: list[int]) -> str:
    """The digest of the regular file the walk saw as ``name`` in the open ``directory``
    (``expected``, its ``lstat``): opened there without following a link and checked to be that
    same file, so an entry swapped for a link, a FIFO or another file after it was seen is an
    error, never hashed."""
    digest = hashlib.sha256()
    with os.fdopen(os.open(name, _FILE_READ, dir_fd=directory), "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or _identity(info) != _identity(expected):
            raise OSError("the entry changed while it was inspected")
        while chunk := handle.read(min(1 << 20, budget[0] + 1)):
            budget[0] -= len(chunk)
            if budget[0] < 0:
                return "unhashed:grew_past_budget"
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


@dataclass(frozen=True)
class SnapshotLimits:
    """Caps on one workspace inspection: directory depth, entries listed (files and directories)
    and actual bytes read. One extra entry or byte may be read to detect overflow; it is never
    hashed or retained as a complete state. Past a cap the inspection stops early and says so."""

    max_depth: int = 128
    max_entries: int = 200_000
    max_bytes: int = 4 << 30

    def __post_init__(self) -> None:
        for name in ("max_depth", "max_entries", "max_bytes"):
            _limit(getattr(self, name), name, integer=True, zero=True)


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """One inspection: the state of every path it could see, and ``incomplete``, why it could
    not see everything (empty when it did). Entries it could not inspect (a vanished file, an
    unlistable directory) are states of kind ``error``. ``root`` is the device and inode of the
    directory it listed as the workspace (``None`` when it could not open it)."""

    states: Mapping[str, FileState]
    incomplete: str = ""
    root: tuple[int, int] | None = None

    @property
    def complete(self) -> bool:
        return not self.incomplete

    @property
    def errors(self) -> tuple[str, ...]:
        return tuple(path for path, state in self.states.items() if state.kind == "error")


def _entry_stat(entry: os.DirEntry[str]) -> os.stat_result:
    return entry.stat(follow_symlinks=False)


def _state(
    entry: os.DirEntry[str], info: os.stat_result, budget: list[int], directory: int
) -> FileState:
    """The state of one non-directory entry of the open ``directory``; ``budget`` holds the
    bytes left to hash."""
    if stat.S_ISLNK(info.st_mode):
        target = os.readlink(entry.name, dir_fd=directory)
        text = target.encode("utf-8", "surrogateescape")
        return FileState("symlink", "sha256:" + hashlib.sha256(text).hexdigest(), target=target)
    if not stat.S_ISREG(info.st_mode):
        return FileState("other", f"mode:{stat.S_IFMT(info.st_mode)}")
    executable = bool(info.st_mode & 0o111)
    if info.st_size > budget[0]:
        return FileState("file", f"unhashed:{info.st_size}:{info.st_mtime_ns}", executable)
    try:
        digest = _file_digest(entry.name, info, directory, budget)
    except OSError as exc:
        # Not a state the delta can compare: a file rewritten while unreadable and given back
        # its size, time and mode would look unchanged. An inspection error, like an
        # unlistable directory.
        return FileState("error", f"unreadable:{type(exc).__name__}")
    return FileState("file", digest, executable)


def _open_workspace(path: str) -> int:
    """Open the raw absolute root one component at a time, never resolving away a link."""
    current = os.open(os.sep, _DIRECTORY_READ)
    try:
        for component in path.split(os.sep):
            if component:
                child = os.open(component, _DIRECTORY_READ, dir_fd=current)
                os.close(current)
                current = child
        return current
    except BaseException:
        os.close(current)
        raise


def inspect_workspace(
    workspace: str | os.PathLike[str],
    limits: SnapshotLimits | None = None,
    *,
    expected_root: tuple[int, int] | None = None,
) -> WorkspaceSnapshot:
    """Every path under ``workspace`` that is not a directory (relative, ``/``-separated), with
    its state, walked depth first without following symbolic links; ``.git`` and everything
    else is included. An entry that cannot be inspected is recorded as an ``error`` state, never
    raised; past a cap (``limits``) the inspection stops early and says why in ``incomplete``.
    Empty directories are not tracked.

    The walk is relative to descriptors all the way down, and never reads through a link. The
    raw root is opened from the filesystem root by no-follow components. When supplied,
    ``expected_root`` must match its opened device/inode before anything below it is read.
    Every other directory is opened once, relative to its parent's
    descriptor (which stays open while anything below it is walked) without following a link,
    and checked to be the directory its parent's listing showed (device and inode); files and
    links are read through their directory's descriptor, and a file must be the one the listing
    showed. Once the walk is done inside a directory, its name in its parent must still name it
    (the same device and inode, not a link). So a directory replaced before the walk reaches it,
    or while the walk is inside it, is an error at that entry, and nothing read below it is
    kept; one replaced after the walk has left it is not seen. The descriptors open at once are
    the current directory and its ancestors, at most ``max_depth + 1``, and one more while a
    directory is listed or a file read: at most ``max_depth + 2`` (130 under the default caps),
    and each directory is opened once, whatever the depth. The snapshot's ``root`` is the
    directory it listed."""
    caps = limits or SnapshotLimits()
    root = os.path.abspath(os.fspath(workspace))
    try:
        workspace_fd = _open_workspace(root)
    except OSError as exc:
        return WorkspaceSnapshot({"": FileState("error", f"unlistable:{type(exc).__name__}")})
    walk = _Walk(caps)
    try:
        listed_root = _identity(os.fstat(workspace_fd))
        if expected_root is not None and listed_root != expected_root:
            return WorkspaceSnapshot({}, "the workspace identity changed", listed_root)
        walk.run(workspace_fd, listed_root)
    finally:
        os.close(workspace_fd)
    states, reasons = walk.states, walk.reasons
    if walk.budget[0] < 0 or any(state.digest.startswith("unhashed:") for state in states.values()):
        reasons.append(f"its files hold more than {caps.max_bytes} bytes")
    return WorkspaceSnapshot(states, "; ".join(reasons), listed_root)


@dataclass
class _Held:
    """A directory the walk holds open: its path, depth and name in its parent, its descriptor
    and identity (as its parent's listing showed it), where its entries begin in the walk's
    record, and the subdirectories still to walk (taken from the end)."""

    prefix: str
    depth: int
    name: str
    descriptor: int
    identity: tuple[int, int]
    start: int
    below: list[tuple[str, tuple[int, int]]]


class _Walk:
    """One walk of :func:`inspect_workspace`: depth first, each directory opened once, relative
    to its parent's descriptor, which stays open while anything below it is walked."""

    def __init__(self, caps: SnapshotLimits) -> None:
        self.caps = caps
        self.states: dict[str, FileState] = {}
        self.paths: list[str] = []  # every path recorded, in order: a subtree is a run of it
        self.reasons: list[str] = []
        self.budget = [caps.max_bytes]
        self.entries = 0
        self.stopped = False

    def record(self, path: str, state: FileState) -> None:
        if path not in self.states:
            self.paths.append(path)
        self.states[path] = state

    def run(self, workspace: int, identity: tuple[int, int]) -> None:
        held = [_Held("", 0, "", workspace, identity, 0, [])]
        try:
            held[0].below = self.list(workspace, "", 0)
            while held and not self.stopped:
                current = held[-1]
                if current.below:
                    name, listed = current.below.pop()
                    child = self.enter(current, name, listed)
                    if child is not None:
                        held.append(child)
                    continue
                held.pop()
                if current.prefix:
                    try:
                        self.leave(current, held[-1].descriptor)
                    finally:
                        os.close(current.descriptor)
        finally:
            for directory in held:
                if directory.descriptor != workspace:
                    os.close(directory.descriptor)

    def enter(self, parent: _Held, name: str, listed: tuple[int, int]) -> _Held | None:
        """Open the subdirectory ``name`` of ``parent`` relative to its descriptor, without
        following a link, check it is the directory the listing showed, and list it."""
        prefix = f"{parent.prefix}/{name}" if parent.prefix else name
        try:
            descriptor = os.open(name, _DIRECTORY_READ, dir_fd=parent.descriptor)
        except OSError as exc:
            self.record(prefix, FileState("error", f"unlistable:{type(exc).__name__}"))
            return None
        try:
            same = _identity(os.fstat(descriptor)) == listed
        except OSError:
            same = False
        if not same:
            os.close(descriptor)
            self.record(prefix, FileState("error", "unlistable:replaced"))
            return None
        directory = _Held(prefix, parent.depth + 1, name, descriptor, listed, len(self.paths), [])
        try:
            directory.below = self.list(descriptor, prefix, directory.depth)
        except BaseException:
            os.close(descriptor)
            raise
        return directory

    def leave(self, directory: _Held, parent: int) -> None:
        """Once the walk is done inside ``directory``: its name in its parent must still name it
        (the same device and inode, not a link). One replaced while the walk was inside it is an
        error at that entry, and nothing recorded below it is kept."""
        try:
            info = os.stat(directory.name, dir_fd=parent, follow_symlinks=False)
            same = stat.S_ISDIR(info.st_mode) and _identity(info) == directory.identity
        except OSError:
            same = False
        if not same:
            for path in self.paths[directory.start :]:
                self.states.pop(path, None)
            del self.paths[directory.start :]
            self.record(directory.prefix, FileState("error", "unlistable:replaced"))

    def list(self, directory: int, prefix: str, depth: int) -> list[tuple[str, tuple[int, int]]]:
        """List the open ``directory``: record the state of each entry that is not a directory,
        and return its subdirectories (name, and identity as listed) in name order, to be walked
        from the end."""
        caps = self.caps
        try:
            with os.scandir(directory) as listing:
                remaining = max(caps.max_entries - self.entries, 0)
                entries = sorted(islice(listing, remaining + 1), key=lambda entry: entry.name)
        except OSError as exc:
            self.record(prefix, FileState("error", f"unlistable:{type(exc).__name__}"))
            return []
        below: list[tuple[str, tuple[int, int]]] = []
        for entry in entries:
            self.entries += 1
            if self.entries > caps.max_entries:
                self.reasons.append(f"it holds more than {caps.max_entries} entries")
                self.stopped = True
                break
            relative = f"{prefix}/{entry.name}" if prefix else entry.name
            try:
                info = _entry_stat(entry)
                if stat.S_ISDIR(info.st_mode):
                    if depth + 1 > caps.max_depth:
                        self.record(relative, FileState("error", "too_deep"))
                        message = f"a directory is nested more than {caps.max_depth} deep"
                        if message not in self.reasons:
                            self.reasons.append(message)
                    else:
                        below.append((entry.name, _identity(info)))
                    continue
                self.record(relative, _state(entry, info, self.budget, directory))
            except OSError as exc:
                self.record(relative, FileState("error", f"uninspectable:{type(exc).__name__}"))
        return below


def snapshot_workspace(
    workspace: str | os.PathLike[str], limits: SnapshotLimits | None = None
) -> dict[str, FileState]:
    """The states of :func:`inspect_workspace` (whether or not it was complete)."""
    return dict(inspect_workspace(workspace, limits).states)


def workspace_delta(
    before: Mapping[str, FileState], after: Mapping[str, FileState]
) -> WorkspaceDelta:
    """The created, modified and deleted paths between two snapshots, sorted by path."""
    changes: list[FileChange] = []
    for path in sorted(set(before) | set(after)):
        old, new = before.get(path), after.get(path)
        if old is None:
            changes.append(FileChange(path, "created", None, new))
        elif new is None:
            changes.append(FileChange(path, "deleted", old, None))
        elif old != new:
            changes.append(FileChange(path, "modified", old, new))
    return WorkspaceDelta(tuple(changes))


# --------------------------------------------------------------------------- the runner


def unsafe_variable(name: str) -> str | None:
    """Why passing the variable ``name`` to a harness is unsafe (it changes how programs load or
    start, where traffic goes, which certificates are trusted, or how the harness behaves), or
    ``None``."""
    for pattern, why in _UNSAFE_VARIABLES:
        if pattern.search(name):
            return why
    return None


def _names(names: Collection[str], what: str) -> tuple[str, ...]:
    if isinstance(names, str) or not isinstance(names, Collection):
        raise DelegationError(f"{what} is a collection of exact variable names, not one string")
    for name in names:
        if not isinstance(name, str) or not _ENV_NAME.match(name):
            raise DelegationError(f"{name!r} is not an environment variable name")
    return tuple(names)


def delegation_environment(
    allowlist: Collection[str] = DEFAULT_ENV_ALLOWLIST,
    environ: Mapping[str, str] | None = None,
    *,
    unsafe: Collection[str] = (),
) -> dict[str, str]:
    """The part of the parent environment an adapter may pass to its harness's tools: the exact
    names in ``allowlist`` that are set, and nothing else. A credential-like name is refused (the
    adapter owns its own authentication), and so is a name :func:`unsafe_variable` describes
    unless the host names it in ``unsafe`` as well, on purpose."""
    source = os.environ if environ is None else environ
    names = _names(allowlist, "the environment allowlist")
    deliberate = frozenset(_names(unsafe, "the unsafe variable list"))
    for name in names:
        if _CREDENTIAL_NAME.search(name):
            raise DelegationError(
                f"{name} looks like a credential; credentials never reach a delegate's tools "
                "(the adapter owns its own authentication)"
            )
        why = unsafe_variable(name)
        if why is not None and name not in deliberate:
            raise DelegationError(
                f"{name} {why}; name it among the unsafe variables too to pass it on purpose"
            )
    return {name: source[name] for name in names if name in source}


def _authorized_destination(what: str, url: str, mandate: Mandate) -> None:
    """Refuse ``url`` (where ``what`` sends traffic) unless the mandate's scope names its
    destination exactly."""
    destination = url_destination(url)
    if destination is None:
        raise DelegationError(f"{what} does not hold a URL every parser reads the same way")
    if destination not in mandate.scope.destinations:
        raise DelegationError(
            f"{what} sends traffic to {destination}, which the mandate does not authorize as a "
            "destination"
        )


def _capped[N: (int, float)](own: N | None, parent: N | None) -> N | None:
    if own is None:
        return parent
    if parent is None:
        return own
    return min(own, parent)


def effective_budget(
    budget: DelegationBudget, mandate: Mandate, remaining: RemainingBudget | None = None
) -> DelegationBudget:
    """``budget`` capped by the mandate's limits and, when the caller passes it, by what the
    parent run has ``remaining``: a delegate never gets more wall time, tokens, cost or actions
    than either allows. Each action the delegate takes counts as one of the mandate's
    ``max_actions`` (an action the host allowed, where the agent asks first; otherwise an action
    observed), and the result's ``consumed.actions`` is what the parent subtracts. A remaining
    figure that is unknown, or used up, refuses the delegation (:class:`DelegationError`): it
    cannot be bounded, or there is nothing left to give."""
    if remaining is not None:
        if remaining.unknown:
            names = ", ".join(sorted(remaining.unknown))
            raise DelegationError(
                f"the parent run's remaining {names} budget is unknown; settle it first"
            )
        spent = [
            name
            for name in BUDGET_FIGURES
            if getattr(remaining, name) is not None and getattr(remaining, name) <= 0
        ]
        if spent:
            raise DelegationError(f"the parent run has no {', '.join(spent)} budget left")
    left = remaining or RemainingBudget()
    limits = mandate.budgets
    wall = None if limits.max_wall_seconds is None else float(limits.max_wall_seconds)
    return DelegationBudget(
        max_turns=budget.max_turns,
        max_wall_seconds=_capped(_capped(budget.max_wall_seconds, wall), left.wall_seconds),
        max_tokens=_capped(_capped(budget.max_tokens, limits.max_tokens), left.tokens),
        max_cost=_capped(_capped(budget.max_cost, limits.max_cost), left.cost),
        max_actions=_capped(_capped(budget.max_actions, limits.max_actions), left.actions),
    )


def remaining_after(remaining: RemainingBudget, consumed: Consumption) -> RemainingBudget:
    """What the parent run has left after a delegation consumed ``consumed``: each limited figure
    minus the consumption (never below zero; an estimated cost is subtracted as it stands). A
    limited figure whose consumption is unknown, or only a lower bound, becomes unknown rather
    than untouched or under-charged; an unlimited figure stays unlimited, and an unknown one
    stays unknown."""
    unknown = set(remaining.unknown)
    inexact = consumed.unknown
    used: dict[str, float | int | None] = {
        TOKENS: consumed.usage.tokens,
        COST: consumed.usage.cost,
        WALL_SECONDS: consumed.wall_seconds,
        ACTIONS: consumed.actions,
    }
    left: dict[str, Any] = {}
    for name in BUDGET_FIGURES:
        value = getattr(remaining, name)
        spent = used[name]
        if value is None or name in unknown:
            left[name] = None
        elif spent is None or name in inexact:
            unknown.add(name)
            left[name] = None
        else:
            left[name] = max(value - spent, 0)
    return RemainingBudget(**left, unknown=frozenset(unknown))


def _weaker(claimed: str, ceiling: str, order: Sequence[str]) -> str:
    return order[min(order.index(claimed), order.index(ceiling))]


class NotJson(ValueError):
    """A value that is not plain JSON where only JSON may be compared (an action's claims, a
    host capability's arguments)."""


def _canonical(value: object) -> object:
    """The form two JSON values are compared in. It equates only what a JSON round trip may
    change: the order of keys, an integer key and its text (JSON keys are strings), a list and
    a tuple, and an integral float and its integer (``1.0`` and ``1``: a JavaScript harness
    writes ``1.0`` as ``1``). It does not equate ``true`` and ``1``, a string and a number
    (``"1"`` and ``1``), ``null`` and a missing key, or a non-integral float and anything else.
    A value that is not plain JSON (a ``Decimal``, bytes, a path, a set, a non-finite float, a
    key that is neither a string nor an integer, two keys with the same text) raises
    :class:`NotJson`: it matches nothing."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise NotJson("a non-finite number is not JSON")
        return int(value) if value.is_integer() else value
    if isinstance(value, Mapping):
        canonical: dict[str, object] = {}
        for key, item in value.items():
            if isinstance(key, bool) or not isinstance(key, (str, int)):
                raise NotJson(f"a key of type {type(key).__name__} is not JSON")
            if str(key) in canonical:
                raise NotJson("two keys with the same text are not JSON")
            canonical[str(key)] = _canonical(item)
        return canonical
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    raise NotJson(f"a value of type {type(value).__name__} is not JSON")


def _digest(value: object) -> str:
    """A stable digest of a JSON value in its canonical form (:func:`_canonical`), to compare
    what was approved with what is asked for or run. Raises :class:`NotJson`."""
    text = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


_JSON_DEPTH: Final = 100  # deeper than any value a harness sends; a cycle reaches it too
_JSON_VALUES: Final = 1_000_000  # the parts (keys included) one copy may visit
_JSON_BITS: Final = 4096  # an integer longer than this is no value a harness sends


class _Visits:
    """What one copy may still visit (:data:`_JSON_VALUES`), shared by all of its parts. A value
    whose parts are shared (``v = [v, v]``, again and again) is small in memory but exponential
    to walk: the copy is bounded by the work it does, not by the memory it found."""

    __slots__ = ("left",)

    def __init__(self) -> None:
        self.left = _JSON_VALUES

    def take(self, count: int = 1) -> None:
        self.left -= count
        if self.left < 0:
            raise NotJson(f"a value of more than {_JSON_VALUES} parts is not plain JSON here")


def _as_text(value: object) -> str | None:
    """``value`` as an exact ``str`` when it is text, else ``None``. A subclass of ``str`` is
    read through ``str``'s own method, which runs none of the subclass's code. Nothing else is
    ever converted: no ``str()``, ``repr()`` or format of a value someone else supplied, whose
    cost and result are theirs to choose."""
    return str.__str__(cast(str, value)) if issubclass(type(value), str) else None


def _exact[T](value: T) -> T:
    """``value`` as its exact built-in type when it is text or a number, any other value as it
    is: a subclass of ``str``, ``int`` or ``float`` may compare, hash or print differently each
    time it is read, and the copy cannot. Only the built-in types' own methods are called."""
    kind = type(value)
    if value is None or kind is bool:
        return value
    if issubclass(kind, str):
        return cast(T, str.__str__(cast(str, value)))
    if issubclass(kind, int):
        return cast(T, int.__int__(cast(int, value)))
    if issubclass(kind, float):
        return cast(T, float.__float__(cast(float, value)))
    return value


def _json_int(value: int) -> int:
    number = int.__int__(value)
    if number.bit_length() > _JSON_BITS:
        raise NotJson(f"an integer longer than {_JSON_BITS} bits is not plain JSON here")
    return number


def _json_copy(value: object, visits: _Visits | None = None) -> Any:
    """A copy of a plain JSON value that nobody else holds, read once: mappings become dicts,
    lists lists and tuples tuples, text and numbers their exact built-in types (:func:`_exact`).
    Nothing else is converted, so the copy is checked, digested and used exactly as the value
    read when it was copied, whatever its holder does with the original afterwards. What
    :func:`_canonical` refuses raises :class:`NotJson` here too, and so does a value nested
    deeper than 100 levels, an integer longer than 4096 bits, a mapping that cannot be read
    (one changed while it was copied), and a value of more than a million parts, keys included
    (:class:`_Visits`; ``visits`` is shared when the parts of one value are copied one by one).
    The copy never visits more than that many, so a value whose parts are shared is refused in
    bounded time, and nothing of it is ever printed."""
    try:
        return _copied(value, 0, visits or _Visits())
    except Exception as exc:
        if isinstance(exc, NotJson):
            raise
        raise NotJson("a value that could not be read") from exc


def _copied(value: object, depth: int, visits: _Visits) -> Any:
    visits.take()
    kind = type(value)
    if value is None or kind is bool:
        return value
    if issubclass(kind, str):
        return str.__str__(cast(str, value))
    if issubclass(kind, int):
        return _json_int(cast(int, value))
    if issubclass(kind, float):
        real = float.__float__(cast(float, value))
        if not math.isfinite(real):
            raise NotJson("a non-finite number is not JSON")
        return real
    if depth >= _JSON_DEPTH:
        raise NotJson(f"a value nested deeper than {_JSON_DEPTH} levels is not plain JSON")
    if issubclass(kind, Mapping):
        # One read of the whole mapping, never more pairs than the copy may still visit.
        pairs = list(islice(cast(Mapping[object, object], value).items(), visits.left + 1))
        visits.take(len(pairs))  # the keys
        copied: dict[str | int, Any] = {}
        texts: set[str] = set()
        for key, item in pairs:
            key_kind = type(key)
            name: str | int
            if issubclass(key_kind, str):
                text = str.__str__(cast(str, key))
                name = text
            elif issubclass(key_kind, int) and key_kind is not bool:
                number = _json_int(cast(int, key))
                name, text = number, int.__repr__(number)
            else:
                raise NotJson("a key that is neither text nor an integer is not JSON")
            if text in texts:
                raise NotJson("two keys with the same text are not JSON")
            texts.add(text)
            copied[name] = _copied(item, depth + 1, visits)
        return copied
    if issubclass(kind, (list, tuple)):
        items = list(islice(cast(Iterable[object], value), visits.left + 1))
        if len(items) > visits.left:
            visits.take(len(items))  # past the budget: refused before any item is copied
        copies = [_copied(item, depth + 1, visits) for item in items]
        return tuple(copies) if issubclass(kind, tuple) else copies
    raise NotJson("a value that is not text, a number, a flag, null, a list or a mapping")


def _json_object(value: object, visits: _Visits | None = None) -> dict[str, Any]:
    """:func:`_json_copy` of a JSON object: a host capability's arguments, a changed input."""
    if not issubclass(type(value), Mapping):
        raise NotJson("a value that is not a mapping is not a JSON object")
    return cast(dict[str, Any], _json_copy(value, visits))


def _json_items(value: object, visits: _Visits | None = None) -> tuple[Any, ...]:
    """:func:`_json_copy` of a JSON array, as a tuple: an action's paths or destinations."""
    copied = _json_copy(value, visits)
    if not isinstance(copied, (list, tuple)):
        raise NotJson("a value that is not a list is not a JSON array")
    return tuple(copied)


_CLAIMS_ARE_TEXT: Final = (
    "an action's kind, tool, id, summary, command, capability, paths and destinations are text"
)


def _claim(value: object) -> str:
    text = _as_text(value)
    if text is None:
        raise NotJson(_CLAIMS_ARE_TEXT)
    return text


def _claims(value: object, visits: _Visits) -> tuple[str, ...]:
    return tuple(_claim(item) for item in _json_items(value, visits))


def _held_action(action: DelegateAction) -> DelegateAction:
    """A copy of ``action`` that its adapter holds no reference to, each field read once: its
    text claims as exact ``str`` (its paths and destinations as tuples of them), its arguments
    copied as plain JSON (:func:`_json_copy`), all of it within one budget of parts. The adapter
    keeps the action it passed and may change its mappings and lists at any time, from any
    thread: what the runner judges, digests, counts and records is this copy. Raises
    :class:`NotJson` (a claim that is not text included)."""
    visits = _Visits()
    command, capability, arguments = action.command, action.capability, action.arguments
    return DelegateAction(
        _claim(action.kind),
        _claim(action.tool),
        _claim(action.action_id),
        reads=_claims(action.reads, visits),
        writes=_claims(action.writes, visits),
        command=None if command is None else _claim(command),
        destinations=_claims(action.destinations, visits),
        capability=None if capability is None else _claim(capability),
        arguments=None if arguments is None else _json_object(arguments, visits),
        summary=_claim(action.summary),
    )


def _handed(request: DelegationRequest) -> DelegationRequest:
    """The request as an adapter is handed it: its schemas are copies of their own
    (:func:`_json_copy`), so nothing the adapter does to them (adapting one to its SDK in place,
    say) changes the schemas the policy and the runner check host capability calls against."""
    schema = request.output_schema
    return replace(
        request,
        capabilities=tuple(
            replace(capability, input_schema=_json_object(capability.input_schema))
            for capability in request.capabilities
        ),
        output_schema=None if schema is None else _json_object(schema),
    )


def _stand_in(action: DelegateAction) -> DelegateAction:
    """What is recorded of an action whose claims are not plain JSON (it is refused): its kind,
    tool, id, capability and summary where each is text, and no other claim."""
    return DelegateAction(
        _as_text(action.kind) or "",
        _as_text(action.tool) or "",
        _as_text(action.action_id) or "",
        capability=_as_text(action.capability) or None,
        summary=_as_text(action.summary) or "",
    )


def _scalar(value: object) -> tuple[object, bool]:
    """A field of an event as the runner records it, and whether it was one an event may hold:
    text, a flag, ``None`` or a number, as its exact built-in type (:func:`_exact`). Anything
    else (an integer longer than 4096 bits included) is :data:`NOT_TEXT`, never converted."""
    kind = type(value)
    if value is None or kind is bool or issubclass(kind, (str, float)):
        return _exact(value), True
    if issubclass(kind, int):
        try:
            return _json_int(cast(int, value)), True
        except NotJson:
            return NOT_TEXT, False
    return NOT_TEXT, False


def _free_text(value: object, limit: int) -> tuple[str, bool]:
    """Free text as the runner records it, redacted and bounded, and whether it was text:
    anything else is :data:`NOT_TEXT` (:func:`_as_text`)."""
    text = _as_text(value)
    return (NOT_TEXT, False) if text is None else (redact(text, limit), True)


def _held_usage(usage: object) -> DelegateUsage | None:
    """``usage`` made again, each figure and basis read once as its exact type (:func:`_exact`),
    or ``None`` when it is not a valid :class:`DelegateUsage`: a subclass could report one
    figure to a budget check and another to the record."""
    if not issubclass(type(usage), DelegateUsage):
        return None
    held = cast(DelegateUsage, usage)
    try:
        return DelegateUsage(
            _exact(held.tokens),
            _exact(held.tokens_basis),
            _exact(held.cost),
            _exact(held.cost_basis),
        )
    except Exception:  # noqa: BLE001 - a usage that cannot be read is no usage
        return None


def _held_error(error: object) -> tuple[DelegateError, bool]:
    """``error`` made again, its code as text and its message redacted and bounded
    (:data:`MAX_ERROR_TEXT`), and whether it was a :class:`DelegateError` of text: what is not
    is :data:`NOT_TEXT`."""
    if not issubclass(type(error), DelegateError):
        return DelegateError(ERROR_INTERNAL, NOT_TEXT), False
    held = cast(DelegateError, error)
    code = _as_text(held.code)
    message, readable = _free_text(held.message, MAX_ERROR_TEXT)
    return DelegateError(NOT_TEXT if code is None else code, message), code is not None and readable


def _exception_name(exc: BaseException) -> str:
    return _as_text(type(exc).__name__) or "Exception"


def _exception_args(exc: BaseException) -> str:
    """The text arguments of an exception someone else raised (the first four), joined; nothing
    else of it is read."""
    try:
        args: object = exc.args
    except Exception:  # noqa: BLE001 - an exception whose arguments cannot be read has none
        return ""
    if type(args) is not tuple:
        return ""
    texts = (_as_text(arg) for arg in args[:4])
    return "; ".join(text for text in texts if text)


def exception_text(exc: BaseException) -> str:
    """What is recorded of an exception someone else raised (an adapter, a harness's SDK): its
    class's name and its text arguments, redacted and bounded (:data:`MAX_ERROR_TEXT`). Never
    its ``str()`` or ``repr()``, which run its own code at a cost it chooses: an argument whose
    parts are shared prints in exponential time."""
    name, text = _exception_name(exc), _exception_args(exc)
    return redact(f"{name}: {text}" if text else name, MAX_ERROR_TEXT)


def _held_result(handed: object) -> tuple[DelegationResult, tuple[str, ...]]:
    """The adapter's result as the runner keeps it, each field read once, and what in it broke
    the adapter's contract. Nothing the adapter still holds is kept: its usage and error are
    made again (:func:`_held_usage`, :func:`_held_error`), its structured output copied as plain
    JSON, its text read as text (:func:`_as_text`). What is not what it should be is never
    converted: a status that is not one is ``failed``, a control or observation label that is
    not one the lowest; free text that is not text, and a model, is :data:`NOT_TEXT`; a session
    or resume token that is not text is ``None``; a usage that is not one is unknown; a
    structured output that is not plain JSON is ``None``. Labels are lowered afterwards
    (:meth:`DelegationRun._settle`)."""
    if not issubclass(type(handed), DelegationResult):
        wrong = DelegateError(ERROR_INTERNAL, "the session handed back something not a result")
        failed = DelegationResult(FAILED, summary=wrong.message, error=wrong)
        return failed, ("the adapter's session handed back something that is not a result",)
    result = cast(DelegationResult, handed)
    problems: list[str] = []

    def unfit(name: str, why: str = f"is not text (recorded as {NOT_TEXT})") -> None:
        problems.append(f"the adapter's result has a {name} that {why}")

    def label(name: str, value: object, labels: Collection[str], lowest: str) -> str:
        text = _as_text(value)
        if text is None or text not in labels:
            unfit(name, f"is not one of its labels (taken as {lowest})")
            return lowest
        return text

    def optional(name: str, value: object) -> str | None:
        text = _as_text(value)
        if text is None and value is not None:
            unfit(name, "is not text (recorded as null)")
        return text

    status = label("status", result.status, STATUSES, FAILED)
    control = label("control", result.control, CONTROL_LABELS, CONTROL_ENVIRONMENT_ONLY)
    observation = label(
        "observation", result.observation, OBSERVATION_LABELS, OBSERVATION_FINAL_ONLY
    )
    summary, fits = _free_text(result.summary, MAX_FINAL_TEXT)
    if not fits:
        unfit("summary")
    unavailable, fits = _free_text(result.resume_unavailable, MAX_ERROR_TEXT)
    if not fits:
        unfit("resume_unavailable")
    model = _as_text(result.model)
    if model is None:
        unfit("model")
    agent = _as_text(result.agent)
    if agent is None:
        unfit("agent", "is not text (the agent's own name is recorded)")
    usage = _held_usage(result.usage)
    if usage is None:
        unfit("usage", _UNFIT["usage"])
    failure = result.error
    error: DelegateError | None = None
    if failure is not None:
        error, fits = _held_error(failure)
        if not fits:
            unfit("error", _UNFIT["error"])
    try:
        output = _json_copy(result.structured_output)
    except NotJson:
        output = None
        unfit("structured_output", _UNFIT["structured_output"])
    held = DelegationResult(
        status,
        summary=summary,
        session=optional("session", result.session),
        usage=UNKNOWN_USAGE if usage is None else usage,
        control=control,
        observation=observation,
        error=error,
        structured_output=output,
        agent=agent or "",
        model=NOT_TEXT if model is None else model,
        resume_token=optional("resume_token", result.resume_token),
        resume_unavailable=unavailable,
    )
    return held, tuple(problems)


def _named(paths: Sequence[str], shown: int = 5, longest: int = 200) -> str:
    """Paths for a message: each as a JSON string (so a file name cannot add text of its own;
    the workspace itself is ``"."``; a name past ``longest`` characters clipped with ``…``),
    the first ``shown``, then how many more."""
    clipped = (path if len(path) <= longest else path[: longest - 1] + "…" for path in paths)
    names = ", ".join(json.dumps(path or ".") for path in list(clipped)[:shown])
    more = len(paths) - shown
    return names if more <= 0 else f"{names} and {more} more"


def _incomplete(reason: str, errors: Sequence[str]) -> str:
    """Why an inspection could not see everything: the cap it stopped at, and the entries it
    could not inspect, named (:func:`_named`)."""
    parts = [reason] if reason else []
    if errors:
        parts.append(f"{len(errors)} entries could not be inspected: {_named(sorted(errors))}")
    return "; ".join(parts)


def _action_digest(action: DelegateAction) -> str:
    """What identifies an action beyond its id: its kind, tool and every claim it makes."""
    return _digest(
        {
            "kind": action.kind,
            "tool": action.tool,
            "reads": list(action.reads),
            "writes": list(action.writes),
            "command": action.command,
            "destinations": list(action.destinations),
            "capability": action.capability,
            "arguments": None if action.arguments is None else dict(action.arguments),
        }
    )


@dataclass
class _Approval:
    """What the runner allowed: the action's kind, tool and claims (``digest``), and for a host
    capability call the arguments that may run (``arguments``, the changed input when the host
    changed it). ``confirming``: allowed with changed input, so the next ask under the same id
    confirms the changed call instead of being a new action. ``reported`` and ``invoked``: an
    action event, or a capability run, has used it (each at most once)."""

    kind: str
    tool: str
    digest: str
    capability: str | None = None
    arguments: str | None = None
    confirming: bool = False
    reported: bool = False
    invoked: bool = False
    revoked: bool = False


class DelegationRun:
    """One running delegation, from :func:`start_delegation`. :meth:`send_guidance`,
    :meth:`interrupt` and :meth:`close` may be called from any thread while another thread waits
    in :meth:`wait`."""

    def __init__(
        self,
        agent: ExternalAgent,
        request: DelegationRequest,
        policy: DelegatePolicy,
        *,
        environment: Mapping[str, str],
        handlers: Mapping[str, CapabilityHandler],
        on_event: Callable[[EventRecord], None] | None,
        interrupt_grace: float,
        snapshot_limits: SnapshotLimits | None = None,
    ) -> None:
        self.agent = agent
        self.request = request
        self.policy = policy
        self.capabilities = agent.capabilities
        # The agent's name, read once, as text (anything else is never converted).
        self._agent_name = _as_text(agent.name) or NOT_TEXT
        self._limits = snapshot_limits
        # The workspace's identity is pinned here (the directory, not a link to one: device and
        # inode) and must still hold before and after the post-run walk (:meth:`_inspect`).
        self._root_identity = directory_identity(policy.root)
        before = inspect_workspace(policy.root, snapshot_limits, expected_root=self._root_identity)
        if (
            self._root_identity is None
            or before.root != self._root_identity
            or directory_identity(policy.root) != self._root_identity
        ):
            raise DelegationError("the workspace changed while it was inspected before the run")
        if not before.complete or before.errors:
            why = _incomplete(before.incomplete, before.errors)
            raise DelegationError(
                f"the workspace could not be fully inspected before the run: {why}"
            )
        self._before = before
        self._handlers = dict(handlers)
        self._offered = {capability.name: capability for capability in request.capabilities}
        self._on_event = on_event
        self._grace = interrupt_grace
        self._lock = threading.Lock()
        self._quiescent = threading.Condition(self._lock)
        # Admission and settlement share this lock: every admitted handler is drained before
        # the final workspace inspection, even if an adapter hands back its result early.
        self._handler_threads: dict[int, int] = {}
        self._waiting = threading.Lock()  # one wait() computes the outcome; others get it
        # Records for the host's on_event, delivered in their order by one thread at a time
        # (:meth:`_deliver`), never while this run holds a lock: a callback may call wait(),
        # send_guidance() or interrupt().
        self._undelivered: deque[EventRecord] = deque()
        self._delivering: int | None = None  # the thread delivering now
        self._settling: int | None = None  # the thread settling the outcome (delivers after)
        self._events: list[EventRecord] = []
        self._refused: list[Refusal] = []
        # What the runner approved, by action id (an id reused for another action is another
        # action), and the approved host capability calls (each may run once).
        self._approved: dict[str, list[_Approval]] = {}
        self._grants: list[_Approval] = []
        self._matched: set[int] = set()  # action events that match an approval of their id
        # The adapter broke the runner's contract (a capability run nobody approved, a runner
        # record it forged): the result then claims no per-action control.
        self._breaches: list[str] = []
        self._stopped = False  # the runner stopped the session for a budget, or it ended
        self._allowed = 0  # distinct actions the host allowed (the action budget counts them)
        self._observed = 0  # actions the agent reported as taken
        self._usage: DelegateUsage | None = None
        # The greatest cumulative token and cost figures the agent reported: the settled usage
        # is never below them (:meth:`_at_least_observed`).
        self._most_tokens: int | None = None
        self._most_cost: float | None = None
        self._budget_stop: BudgetEvent | None = None
        # When the session said its work ended: the latest terminal event it emitted (finished,
        # failed, interrupted), and the latest sign of work (a decision, an approval request, an
        # action, a usage figure), as this runner's clock read when each arrived.
        self._ended_at: float | None = None
        self._worked_at: float | None = None
        self._finished = False
        self._outcome: DelegationOutcome | None = None
        self._started = time.monotonic()
        self._session: DelegateSession | None = None
        self._start_error: DelegateError | None = None
        try:
            self._session = agent.start(
                _handed(request),
                self._decide,
                _EventEmitter(lambda event: self._agent_emit(event, deliver=False), self._deliver),
                environment=dict(environment),
                invoke=self._invoke,
            )
        except Exception as exc:  # noqa: BLE001 - a failed start is a failed delegation
            self._start_error = DelegateError(ERROR_START, exception_text(exc))
            self._emit(FailedEvent(self._start_error))

    # -- callbacks the adapter calls, from any thread -------------------------------------

    def _agent_emit(self, event: DelegateEvent, *, deliver: bool = True) -> None:
        """The emit the adapter gets. The runner's own records (``decision``,
        ``budget_exhausted``) cannot come from it: such an event is dropped and recorded as a
        breach of the runner's contract."""
        for record in (DecisionEvent, BudgetEvent):
            if issubclass(type(event), record):
                self._breach(
                    OTHER,
                    record.__name__,
                    f"the adapter emitted a {record.type} record, which only the runner makes",
                )
                return
        self._emit(event, deliver=deliver)

    def _breach(self, kind: str, tool: str, reason: str) -> None:
        """Record that the adapter broke the runner's contract: a refusal with reason code
        ``adapter_contract``, and no per-action control for the result."""
        with self._lock:
            self._breach_held(kind, tool, reason)

    def _breach_held(self, kind: str, tool: str, reason: str) -> None:
        """:meth:`_breach`, with the lock already held."""
        self._breaches.append(reason)
        self._refused.append(Refusal(kind, tool, reason, REASON_ADAPTER_CONTRACT, reason))

    def _note_most(self, usage: DelegateUsage) -> None:
        """Keep the greatest cumulative figures reported (with the lock held). A cumulative
        counter that goes down is the adapter contradicting itself: a breach."""
        if usage.tokens is not None:
            if self._most_tokens is not None and usage.tokens < self._most_tokens:
                said = f"its tokens figure went down from {self._most_tokens} to {usage.tokens}"
                self._breach_held(OTHER, "usage", said)
            self._most_tokens = max(usage.tokens, self._most_tokens or 0)
        if usage.cost is not None:
            if self._most_cost is not None and usage.cost < self._most_cost:
                said = f"its cost figure went down from {self._most_cost:g} to {usage.cost:g}"
                self._breach_held(OTHER, "usage", said)
            self._most_cost = max(usage.cost, self._most_cost or 0.0)

    def _at_least_observed(self, usage: DelegateUsage) -> DelegateUsage:
        """``usage`` with each figure no lower than the greatest cumulative one reported during
        the run: a final figure below it is replaced by it, as a ``lower_bound``, and recorded as
        a breach (the adapter contradicted itself); a final figure that is unknown takes it, as a
        ``lower_bound``. Budgets are judged on what this returns."""
        with self._lock:
            figures = (
                (TOKENS, usage.tokens, usage.tokens_basis, self._most_tokens),
                (COST, usage.cost, usage.cost_basis, self._most_cost),
            )
            settled: list[tuple[Any, str]] = []
            for name, value, basis, most in figures:
                if most is not None and (value is None or value < most):
                    if value is not None:
                        said = f"its final {name} figure ({value:g}) is below its earlier {most:g}"
                        self._breach_held(OTHER, "usage", said)
                    value, basis = most, LOWER_BOUND
                settled.append((value, basis))
        (tokens, tokens_basis), (cost, cost_basis) = settled
        return DelegateUsage(tokens, tokens_basis, cost, cost_basis)

    def _emit(self, event: DelegateEvent, *, deliver: bool = True) -> None:
        if not issubclass(type(event), EVENT_CLASSES):
            return
        clean, problems = _sanitized(event)
        for problem in problems:
            self._breach(OTHER, clean.type, problem)
        with self._lock:
            now = time.monotonic()
            record = EventRecord(len(self._events) + 1, now - self._started, clean)
            self._events.append(record)
            if isinstance(clean, _TERMINAL_EVENTS):
                self._ended_at = now
            if isinstance(clean, _WORK_EVENTS):
                self._worked_at = now
            if isinstance(clean, UsageEvent):
                self._usage = clean.usage
                self._note_usage(clean.usage)
                self._note_most(clean.usage)
            elif isinstance(clean, ActionEvent):
                self._observed += 1
                limit = self.request.budget.max_actions
                if limit is not None and self._observed > limit and self._budget_stop is None:
                    self._budget_stop = BudgetEvent(ACTIONS, self._observed, limit)
                # Decided only if it matches an approval under its id (kind and tool) that no
                # earlier event used: one approval covers one reported action.
                approval = self._unreported(clean)
                if clean.decided and approval is not None:
                    approval.reported = True
                    self._matched.add(record.sequence)
            if self._on_event is not None:
                self._undelivered.append(record)
        if deliver:
            self._deliver()

    def _deliver(self, published: Callable[[], None] | None = None) -> None:
        """Hand the recorded events to the host's ``on_event``, in their order, outside every
        lock of this run. One thread delivers at a time; another that finds it busy leaves its
        records to it. The thread settling the outcome delivers only after settlement, so a
        callback on it may call :meth:`wait` (which would otherwise wait for itself). A callback
        before settlement cannot wait for this run: it may be on the adapter's own call stack,
        so :meth:`wait` refuses instead of blocking its producer. Nobody
        waits for delivery: while another thread is still in a slow callback, :meth:`wait`
        returns and that thread delivers the last settlement events afterwards. Nothing is lost,
        and the outcome's own event log is complete: a host that needs every event reads
        ``outcome.events`` right after :meth:`wait`, not what ``on_event`` has collected."""
        if self._on_event is None:
            if published is not None:
                published()
            return
        me = threading.get_ident()
        with self._lock:
            deferred = (
                self._settling == me
                or me in self._handler_threads
                or self._delivering not in (None, me)
            )
            outer = self._delivering is None
            if not deferred:
                self._delivering = me
        if deferred:
            if published is not None:
                published()
            return
        try:
            # Claim delivery before releasing an adapter's publication reservation: its
            # settling thread must not take over this thread's queued callback in that gap.
            if published is not None:
                published()
            while True:
                with self._lock:
                    if not self._undelivered or self._settling == me:
                        # Given up in the same lock that saw the queue empty: a record appended
                        # after this is delivered by the thread that appended it.
                        if outer:
                            self._delivering = None
                        return
                    record = self._undelivered.popleft()
                try:
                    self._on_event(record)
                except Exception:  # noqa: BLE001, S110 - an observer cannot break the run
                    pass
        except BaseException:
            if outer:
                with self._lock:
                    self._delivering = None
            raise

    def _note_usage(self, usage: DelegateUsage) -> None:
        budget = self.request.budget
        if self._budget_stop is not None:
            return
        tokens, cost = usage.tokens, usage.cost
        if budget.max_tokens is not None and tokens is not None and tokens > budget.max_tokens:
            self._budget_stop = BudgetEvent("tokens", tokens, budget.max_tokens)
        elif budget.max_cost is not None and cost is not None and cost > budget.max_cost:
            self._budget_stop = BudgetEvent("cost", cost, budget.max_cost)

    def _unreported(self, event: ActionEvent) -> _Approval | None:
        """The approval under the event's id with its kind and tool that no event used yet."""
        for approval in self._approved.get(event.action_id, []) if event.action_id else []:
            usable = not (approval.revoked or approval.reported)
            if usable and (approval.kind, approval.tool) == (event.kind, event.tool):
                return approval
        return None

    def _earlier(self, action: DelegateAction, digest: str) -> _Approval | None:
        """The approval this ask continues, if any: the same action asked again under its id
        (still unused), or the confirmation of an input the host changed. Anything else under a
        reused id is a new action, judged and counted on its own."""
        approvals = self._approved.get(action.action_id, []) if action.action_id else []
        for approval in approvals:
            unused = not (approval.revoked or approval.reported or approval.invoked)
            if unused and approval.digest == digest:
                return approval
        for approval in approvals:
            same = (approval.kind, approval.tool) == (action.kind, action.tool)
            if same and approval.confirming and not approval.revoked:
                return approval
        return None

    def _halted(self) -> bool:
        """Whether the session may no longer act (call with the lock held): the runner stopped
        it for a budget, a token, cost or action count passed its limit, the wall clock passed
        ``max_wall_seconds``, or the session already emitted its terminal event (or ended)."""
        if self._stopped or self._budget_stop is not None or self._ended_at is not None:
            return True
        wall = self.request.budget.max_wall_seconds
        return wall is not None and time.monotonic() - self._started > wall

    def _decide(self, action: DelegateAction) -> ActionDecision:
        limit = self.request.budget.max_actions
        # One copy of the action, taken before anything is checked (:func:`_held_action`):
        # what is judged, digested, counted and recorded below is this copy, never the
        # adapter's action, whose mappings and lists it may change at any time.
        try:
            asked = _held_action(action)
            digest: str | None = _action_digest(asked)
        except NotJson:  # claims that are not plain JSON match nothing: refused below
            asked, digest = _stand_in(action), None
        with self._lock:
            halted = self._halted()
            earlier = None if digest is None else self._earlier(asked, digest)
            spent = limit is not None and earlier is None and self._allowed >= limit
        # An action already allowed (asked again, or confirming its changed input) is not
        # counted twice; an id reused for another action counts as the new action it is. Once
        # the session is stopped, or said it ended, nothing more is allowed. This first look
        # only spares the host a question; the commit below decides.
        approved_writes: tuple[str, ...] = ()
        if halted:
            decision = _refuse(REASON_STOPPED)
        elif digest is None:
            decision = _refuse(REASON_INVALID_ARGUMENTS, _NOT_JSON)
        elif spent:
            decision = _refuse(REASON_ACTION_BUDGET)
        else:
            # The policy, and the host's asker behind it, are handed a copy of their own:
            # nothing they do with it reaches what is recorded here.
            decision, approved_writes = self.policy.judge(_held_action(asked))
        summary = asked.describe()
        changed: dict[str, Any] | None = None
        if decision.allowed and decision.updated_input is not None:
            # The host's changed input, copied once: the adapter is handed the copy that is
            # digested here, and the asker keeps no reference to it.
            try:
                changed = _json_object(decision.updated_input)
            except NotJson:  # a changed input that is not plain JSON could never be matched
                decision, approved_writes = _refuse(REASON_INVALID_ARGUMENTS, _NOT_JSON), ()
            else:
                decision = replace(decision, updated_input=changed)
        runs = changed if changed is not None else asked.arguments
        runs_digest: str | None = None
        if decision.allowed and asked.kind == TOOL_CALL and asked.capability:
            runs_digest = _digest(runs)  # plain JSON: both are copies
        with self._lock:
            # Checked again with the commit, under one lock: while the host decided, another ask
            # may have taken the last action or approved this same action, and the session may
            # have been stopped. Nothing is reserved, so nothing has to be released; a person's
            # approval of files is recorded only for a decision committed as allowed.
            earlier = None if digest is None else self._earlier(asked, digest)
            if decision.allowed and self._halted():
                decision = _refuse(REASON_STOPPED)
            elif (
                decision.allowed
                and earlier is None
                and limit is not None
                and self._allowed >= limit
            ):
                decision = _refuse(REASON_ACTION_BUDGET)
            if decision.allowed:
                self.policy.record_approval(approved_writes)
            if not decision.allowed:
                if earlier is not None:
                    earlier.revoked = True  # asked again and refused: nothing of it may run
                self._refused.append(
                    Refusal(
                        asked.kind,
                        asked.tool,
                        summary,
                        decision.reason_code,
                        decision.reason,
                        asked.action_id,
                    )
                )
            elif earlier is not None:
                earlier.digest = digest or earlier.digest  # an earlier approval had a digest
            elif digest is not None:  # an allowed decision always has one
                self._allowed += 1
                approval = _Approval(asked.kind, asked.tool, digest)
                if asked.action_id:
                    self._approved.setdefault(asked.action_id, []).append(approval)
                if asked.kind == TOOL_CALL and asked.capability:
                    self._grants.append(approval)
                earlier = approval
            if decision.allowed and earlier is not None:
                earlier.confirming = changed is not None
                if asked.kind == TOOL_CALL and asked.capability:
                    earlier.capability = asked.capability
                    earlier.arguments = runs_digest
        self._emit(
            DecisionEvent(
                asked.kind,
                asked.tool,
                summary,
                decision.allowed,
                decision.reason_code,
                decision.reason,
                asked.action_id,
            )
        )
        return decision

    def _invoke(self, name: str, arguments: Mapping[str, Any]) -> CapabilityResult:
        """Run an offered host capability, only for a call the runner itself decided as allowed:
        the same capability with the same arguments (by digest; the changed input when the host
        changed it), each approval once, and not once the session is stopped or said it ended
        (:meth:`_halted`). The seam
        carries no action id (an SDK's in-process tool handler gets only the arguments), so the
        approval is matched by capability and arguments. A call without one is refused and
        recorded as a breach of the runner's contract by the adapter.

        The arguments are copied once, before anything is checked (:func:`_json_object`): the
        schema check, the approval's digest and the handler all get that copy, which the adapter
        holds no reference to, so changing the mapping it passed (from another thread, say)
        cannot make an approved call run with other arguments."""
        named: object = name
        if not isinstance(named, str):
            return CapabilityResult(_reason(REASON_CAPABILITY_NOT_OFFERED), is_error=True)
        name = _exact(named)
        capability = self._offered.get(name)
        handler = self._handlers.get(name)
        if capability is None or handler is None:
            return CapabilityResult(_reason(REASON_CAPABILITY_NOT_OFFERED), is_error=True)
        try:
            called: dict[str, Any] | None = _json_object(arguments)
        except NotJson:
            called = None  # arguments that are not plain JSON match no approval
        if called is not None:
            problem = schema_error(capability.input_schema, called, "arguments")
            if problem is not None:
                return CapabilityResult(problem, is_error=True)
        wanted = None if called is None else _digest(called)
        with self._lock:
            stopped = self._halted()
            grant = next(
                (
                    approval
                    for approval in self._grants
                    if wanted is not None
                    and approval.capability == name
                    and approval.arguments == wanted
                    and not (approval.invoked or approval.revoked)
                ),
                None,
            )
            if grant is not None and not stopped:
                grant.invoked = True
                thread = threading.get_ident()
                self._handler_threads[thread] = self._handler_threads.get(thread, 0) + 1
        if stopped:
            reason = _reason(REASON_STOPPED)
            with self._lock:
                self._refused.append(Refusal(TOOL_CALL, name, name, REASON_STOPPED, reason))
            return CapabilityResult(reason, is_error=True)
        if grant is None or called is None:
            how = "without an approval" if called is not None else "with arguments not plain JSON"
            self._breach(TOOL_CALL, name, f"host capability {name} was called {how}")
            return CapabilityResult(_reason(REASON_ADAPTER_CONTRACT), is_error=True)
        try:
            try:
                value = handler(called)  # the checked copy, never the adapter's reference
            except Exception as exc:  # noqa: BLE001 - a failing capability is an error result
                return CapabilityResult(
                    f"the host capability failed ({_exception_name(exc)})", True
                )
            if isinstance(value, CapabilityResult):
                return value
            if isinstance(value, str):
                return CapabilityResult(value)
            return CapabilityResult(json.dumps(value, sort_keys=True, default=str))
        finally:
            with self._quiescent:
                remaining = self._handler_threads[thread] - 1
                if remaining:
                    self._handler_threads[thread] = remaining
                else:
                    del self._handler_threads[thread]
                self._worked_at = time.monotonic()
                self._quiescent.notify_all()
            self._deliver()

    # -- host controls --------------------------------------------------------------------

    def send_guidance(self, text: str) -> None:
        """Hand a person's guidance to the running delegate. When the agent cannot take guidance
        while it runs, or the session has ended, the refusal is recorded and
        :class:`GuidanceRefused` raised: guidance is never silently dropped."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("guidance must be non-empty text")
        if len(text) > MAX_GUIDANCE:
            raise ValueError(f"guidance is limited to {MAX_GUIDANCE} characters")
        session = self._session
        reason = ""
        if not self.capabilities.guidance:
            reason = "this agent cannot take guidance while it runs"
        elif session is None or self._finished:
            reason = "the delegated session has ended"
        else:
            try:
                session.send_guidance(text)
            except GuidanceRefused as exc:
                said = _exception_args(exc)  # its text, never its str()
                reason = redact(said, MAX_ERROR_TEXT) if said else "the agent refused the guidance"
            except Exception as exc:  # noqa: BLE001 - reported as refused, never dropped
                reason = f"the agent could not take the guidance ({_exception_name(exc)})"
        # ``delivered`` means handed to the agent; an agent that later ends without taking it in
        # reports a second, undelivered event.
        self._emit(
            GuidanceEvent(text, delivered=not reason, reason=reason or "handed to the agent")
        )
        if reason:
            raise GuidanceRefused(reason)

    def interrupt(self) -> None:
        """Ask the delegate to stop its current work, where the agent supports it."""
        if not self.capabilities.interrupt:
            raise DelegationUnsupported(f"{self._agent_name} cannot be interrupted; close it")
        if self._session is not None and not self._finished:
            self._session.interrupt()

    def close(self) -> None:
        """End the harness process now."""
        if self._session is not None:
            self._session.close()

    # -- completion -----------------------------------------------------------------------

    def _limit_reached(self, now: float) -> BudgetEvent | None:
        """The limit to stop the session for at ``now``, if one is reached: a recorded token,
        cost or action stop, or the wall clock at ``max_wall_seconds``."""
        with self._lock:
            if self._budget_stop is not None:
                return self._budget_stop
        wall = self.request.budget.max_wall_seconds
        elapsed = now - self._started
        if wall is not None and elapsed >= wall:
            return BudgetEvent(WALL_SECONDS, round(elapsed, 3), wall)
        return None

    def _work_end(self) -> float | None:
        """When the session's work ended, once it said so (call with the lock held): the later
        of its latest terminal event and its latest decision, approval request, action or usage
        event, as this runner timestamped them; ``None`` before a terminal event. Work the
        adapter reports after saying it finished is counted (and its decisions are refused)."""
        if self._ended_at is None:
            return None
        return self._ended_at if self._worked_at is None else max(self._ended_at, self._worked_at)

    def _end(self, fallback: float) -> float:
        """When the session's work ended (:meth:`_work_end`), or ``fallback`` (when its result
        arrived, or the runner gave up on it) if it never said so. An adapter's clean-up after
        that (disconnecting, ending leftover processes, writing its records) is not the
        delegate's time."""
        with self._lock:
            ended = self._work_end()
        return fallback if ended is None else min(ended, fallback)

    def _counts(self, stop: BudgetEvent) -> bool:
        """Whether a stop is a budget stop: not a wall-clock stop that came after the session's
        work had already ended inside the limit (it is then only slow to hand back its result,
        and is still stopped, closed and given up on as usual)."""
        wall = self.request.budget.max_wall_seconds
        if stop.limit != WALL_SECONDS or wall is None:
            return True
        with self._lock:
            ended = self._work_end()
        return ended is None or ended - self._started > wall

    def _crossed(self, at: float) -> tuple[BudgetEvent, ...]:
        """The limits already passed at ``at`` (a ``time.monotonic()`` value, the session's
        end): a token, cost or action count the agent reported over its maximum during the run,
        and the wall clock past ``max_wall_seconds``. Every limit is inclusive: a figure exactly
        at its maximum is within it."""
        with self._lock:
            recorded = self._budget_stop
        crossed = [] if recorded is None else [recorded]
        wall = self.request.budget.max_wall_seconds
        elapsed = at - self._started
        if wall is not None and elapsed > wall:
            crossed.append(BudgetEvent(WALL_SECONDS, round(elapsed, 3), wall))
        return tuple(crossed)

    def _stop(self, session: DelegateSession) -> None:
        try:
            if self.capabilities.interrupt:
                session.interrupt()
            else:
                session.close()
        except Exception:  # noqa: BLE001, S110 - the close below still ends it
            pass

    def _await_result(self) -> tuple[DelegationResult, BudgetEvent | None, bool, float]:
        """The session's result, the budget stop the runner issued if any, whether the result
        is the session's own (``False`` when the runner had to make one up), and when the
        session's work ended (:meth:`_end`), where its limits are judged: a session that
        finishes between two polls cannot slip past a limit it crossed, and one whose adapter
        is slow to clean up is not charged for it."""
        session = self._session
        if session is None:
            error = self._start_error or DelegateError(ERROR_START, "the session did not start")
            failed = DelegationResult(FAILED, summary=error.message, error=error)
            return failed, None, False, time.monotonic()
        stopping: BudgetEvent | None = None  # why the runner is stopping the session, if it is
        stop: BudgetEvent | None = None  # the same, when it is a budget stop (:meth:`_counts`)
        stopped_at = 0.0
        closed_at: float | None = None
        while True:
            try:
                result = session.wait(timeout=_POLL_SECONDS)
            except Exception as exc:  # noqa: BLE001 - a failing session is a failed delegation
                end = self._end(time.monotonic())
                error = DelegateError(ERROR_INTERNAL, exception_text(exc))
                failed = DelegationResult(FAILED, summary="the session failed", error=error)
                return failed, stop, False, end
            if result is not None:
                return result, stop, True, self._end(time.monotonic())
            now = time.monotonic()
            if stopping is None:
                stopping = self._limit_reached(now)
                if stopping is not None:
                    if self._counts(stopping):
                        stop = stopping
                        with self._lock:
                            self._stopped = True  # no host capability runs after a budget stop
                        self._emit(stop)
                    self._stop(session)
                    stopped_at = now
            elif closed_at is None:
                if now - stopped_at >= self._grace:
                    try:
                        session.close()
                    except Exception:  # noqa: BLE001, S110 - judged by the next wait
                        pass
                    closed_at = now
            elif now - closed_at >= self._grace:
                message = (
                    "the session did not stop when asked"
                    if stop is not None
                    else "the session did not hand back its result after its work ended"
                )
                error = DelegateError(ERROR_DID_NOT_STOP, message)
                failed = DelegationResult(FAILED, summary=error.message, error=error)
                return failed, stop, False, self._end(now)

    def wait(self) -> DelegationOutcome:
        """Wait for the session, enforcing the wall-clock, token, cost and action budgets; then
        compute the delta from the workspace, check it against the policy, and return the
        outcome. Safe to call from several threads (one computes the outcome, the others get
        it). From the host's ``on_event`` it returns an already settled outcome; before settlement
        it raises :class:`DelegationError` to avoid waiting on the event's producer. Events while it settles
        reach ``on_event`` only after settlement (:meth:`_deliver`). It never waits for
        delivery, so when another thread is still delivering a slow callback, the last
        settlement events may reach ``on_event`` after this returns; the outcome's ``events``
        are complete, and are what a host that needs every event reads.

        The limits are judged when the session's work ended (:meth:`_work_end`): the later of
        its latest terminal event (``finished``, ``failed``, ``interrupted``) and its last
        decision, approval request, action or usage event, as this runner timestamped them, or,
        without a terminal event, when its result arrived or the runner gave up on it. An
        adapter's clean-up after that is not counted; ``consumed.wall_seconds`` is the same
        span. A session that ended after a limit was passed is over that limit, however fast its
        result then came: the limit is named in ``over_budget`` and recorded as a budget event,
        and a ``completed`` result becomes ``failed`` (``over_budget``). Admitted host handlers
        must return before final inspection; their completion counts as work, even after an
        adapter's terminal event. The host owns their cancellation/deadlines: this runner cannot
        terminate arbitrary Python callbacks, and settlement waits if one does not return.
        A handler cannot wait for its own delegation. Its event callbacks run after it returns,
        but still cannot wait before the outcome has settled.
        A session that stopped
        when the runner asked keeps ``interrupted`` (``budget_exhausted``), and names the limit
        in ``over_budget`` too. Either way what was consumed is reported, and the workspace is
        still inspected and its delta judged: the work happened."""
        me = threading.get_ident()
        with self._lock:
            if me in self._handler_threads:
                raise DelegationError("a host capability cannot wait for its own delegation")
            if self._delivering == me and self._outcome is None:
                raise DelegationError("an event callback cannot wait before delegation settlement")
        with self._waiting:
            if self._outcome is None:
                with self._lock:
                    self._settling = me
                try:
                    self._outcome = self._settle()
                finally:
                    with self._lock:
                        self._settling = None
            outcome = self._outcome
        # The events of the settlement reach on_event only now, outside every lock: a callback
        # may call wait() (it gets this outcome), send_guidance() or interrupt().
        self._deliver()
        return outcome

    def _settle(self) -> DelegationOutcome:
        handed, stop, _final, end = self._await_result()
        with self._quiescent:
            self._stopped = True  # no new capability can enter while admitted handlers drain
            while self._handler_threads:
                self._quiescent.wait()
            self._finished = True
            if self._worked_at is not None:
                end = max(end, self._worked_at)
        # The adapter's result is read once, here (:func:`_held_result`); what in it breaks the
        # adapter's contract is recorded as a breach.
        raw, problems = _held_result(handed)
        for problem in problems:
            self._breach(OTHER, "result", problem)
        delta, incomplete, replaced = self._inspect()
        violations = self.policy.check_delta(delta)
        if replaced:
            # Nothing in another tree is compared, and no deletion is reported: the workspace
            # itself is what changed.
            violations = (
                Violation(
                    ".",
                    "replaced",
                    REASON_WORKSPACE_REPLACED,
                    _reason(REASON_WORKSPACE_REPLACED),
                ),
            )
        with self._lock:
            last_usage = self._usage
        usage = raw.usage
        if usage == UNKNOWN_USAGE and last_usage is not None:
            # The last figure the agent reported stands in for a result that carried none, only
            # as a lower bound: a session whose result says nothing about usage has not reported
            # its total (and one the runner gave up on is missing its cut-off turn). No breach:
            # the agent did not contradict itself.
            usage = lower_bound(last_usage)
        usage = self._at_least_observed(usage)
        # Every limit passed by the session's end (the one the runner stopped it for included:
        # a recorded count, or the wall clock, which its end lies beyond).
        passed = self._crossed(end)
        for crossing in passed:
            if stop is None or stop.limit != crossing.limit:  # the stop was recorded when issued
                self._emit(crossing)
        over = self._over_budget(usage, {crossing.limit for crossing in passed})
        for crossing in passed:
            if crossing.limit not in {figure for figure, _ in over}:
                text = (
                    f"the {crossing.limit} ({crossing.value:g}) passed the budget "
                    f"({crossing.maximum:g})"
                )
                over.append((crossing.limit, text))
        with self._lock:
            events = tuple(self._events)
            refused = tuple(self._refused)
            matched = set(self._matched)
            breached = bool(self._breaches)
        counts: dict[str, int] = {}
        undecided = False
        for record in events:
            event = record.event
            if isinstance(event, ActionEvent):
                counts[event.kind] = counts.get(event.kind, 0) + 1
                # Decided only when it matched an approval of the runner's own (its id, kind
                # and tool, each approval once), whatever the event claims.
                undecided = undecided or record.sequence not in matched
        control = _weaker(raw.control, self.capabilities.control_ceiling, CONTROL_LABELS)
        if control == CONTROL_PER_ACTION and (undecided or breached):
            control = CONTROL_ENVIRONMENT_ONLY
        observation = _weaker(
            raw.observation, self.capabilities.observation_ceiling, OBSERVATION_LABELS
        )
        status, error = raw.status, raw.error
        if stop is not None and status == INTERRUPTED:
            error = DelegateError(
                ERROR_BUDGET, f"the {stop.limit} budget ({stop.maximum:g}) was reached"
            )
        if over and status == COMPLETED:
            status = FAILED
            error = DelegateError(ERROR_OVER_BUDGET, "; ".join(text for _, text in over))
        if violations:
            status = FAILED
            error = DelegateError(
                ERROR_POLICY_VIOLATION,
                f"{len(violations)} change(s) outside what the delegation allowed",
            )
        if replaced:
            error = DelegateError(ERROR_POLICY_VIOLATION, _reason(REASON_WORKSPACE_REPLACED))
        if incomplete:
            status = FAILED
            error = DelegateError(
                ERROR_INSPECTION,
                f"the workspace could not be fully inspected ({incomplete}); the delta and "
                f"{len(violations)} violation(s) cover what was inspected",
            )
        consumed = Consumption(
            usage=usage,
            # Never negative: the start is read before the session exists and the clock is
            # monotonic; a negative span would be a broken runner, which Consumption refuses.
            wall_seconds=round(end - self._started, 3),
            actions=sum(counts.values()) if observation == OBSERVATION_PER_ACTION else None,
        )
        result = replace(
            raw,
            status=status,
            usage=usage,
            actions=counts,
            control=control,
            observation=observation,
            refused=refused,
            violations=violations,
            error=error,
            agent=raw.agent or self._agent_name,
            consumed=consumed,
            over_budget=tuple(figure for figure, _ in over),
            unenforced_budgets=self._unenforced(usage, over),
        )
        return DelegationOutcome(result, delta, events)

    def _unenforced(self, usage: DelegateUsage, over: list[tuple[str, str]]) -> tuple[str, ...]:
        """The token or cost limits the final usage could not be checked against: the figure is
        unknown, or a lower bound that has not passed the limit (the parent's remainder for it
        becomes unknown too, :func:`remaining_after`)."""
        budget = self.request.budget
        flagged = {figure for figure, _ in over}
        return tuple(
            figure
            for figure, maximum, basis in (
                (TOKENS, budget.max_tokens, usage.tokens_basis),
                (COST, budget.max_cost, usage.cost_basis),
            )
            if maximum is not None and figure not in flagged and basis in (UNKNOWN, LOWER_BOUND)
        )

    def _inspect(self) -> tuple[WorkspaceDelta, str, bool]:
        """The delta against the pre-run snapshot, why the post-run inspection was incomplete
        (empty when it was not), and whether the workspace itself was replaced. Never raises.

        The workspace must still be the directory pinned before the run (device and inode, and
        not a link) before the walk, as the directory the walk listed, and after it; otherwise
        it was replaced or re-pointed, and no delta is computed from whatever the path names
        now. An inspection is incomplete when it stopped at a cap, or met an entry it could not
        inspect (an unlistable directory, an entry that vanished while it looked). A deletion it
        could not verify is not reported: after a cap none is (a path it did not reach cannot be
        told from a deleted one); after an error, none under the entry it could not inspect."""
        root = self.policy.root
        if directory_identity(root) != self._root_identity:
            return WorkspaceDelta(), "", True
        try:
            after = inspect_workspace(root, self._limits, expected_root=self._root_identity)
        except Exception as exc:  # noqa: BLE001 - the outcome is still returned
            return WorkspaceDelta(), f"the inspection failed ({_exception_name(exc)})", False
        if after.root != self._root_identity or directory_identity(root) != self._root_identity:
            return WorkspaceDelta(), "", True
        delta = workspace_delta(self._before.states, after.states)
        errors = after.errors
        if after.complete and not errors:
            return delta, "", False

        def unverified(change: FileChange) -> bool:
            if change.change != "deleted":
                return False
            if not after.complete:
                return True
            return any(
                not path or change.path == path or change.path.startswith(path + "/")
                for path in errors
            )

        kept = tuple(change for change in delta.changes if not unverified(change))
        return WorkspaceDelta(kept), _incomplete(after.incomplete, errors), False

    def _over_budget(self, usage: DelegateUsage, recorded: set[str]) -> list[tuple[str, str]]:
        """Each final usage figure over its limit, with a sentence naming its basis; recorded as
        a budget event unless one was already recorded for that figure (``recorded``). Cost
        reported only at the end is checked here, after the fact."""
        budget = self.request.budget
        found: list[tuple[str, str]] = []
        for figure, value, maximum, basis in (
            (TOKENS, usage.tokens, budget.max_tokens, usage.tokens_basis),
            (COST, usage.cost, budget.max_cost, usage.cost_basis),
        ):
            if value is None or maximum is None or value <= maximum:
                continue
            counted = f"at least {value:g}" if basis == LOWER_BOUND else f"{value:g}, {basis}"
            found.append((figure, f"the {figure} ({counted}) exceeded the budget ({maximum:g})"))
            if figure not in recorded:
                self._emit(BudgetEvent(figure, value, maximum))
        return found


def start_delegation(
    agent: ExternalAgent,
    request: DelegationRequest,
    mandate: Mandate,
    *,
    asker: Asker | None = None,
    handlers: Mapping[str, CapabilityHandler] | None = None,
    env_allowlist: Collection[str] = DEFAULT_ENV_ALLOWLIST,
    environ: Mapping[str, str] | None = None,
    on_event: Callable[[EventRecord], None] | None = None,
    allow_subagents: bool = True,
    interrupt_grace: float = 30.0,
    remaining: RemainingBudget | None = None,
    snapshot_limits: SnapshotLimits | None = None,
    unsafe_env: Collection[str] = (),
) -> DelegationRun:
    """Start one delegation and return its :class:`DelegationRun`.

    ``mandate`` is the (effective) authority the delegate works under: the request's
    ``authority`` and ``mandate_digest`` are set from it, and its budget is capped by it and by
    ``remaining``, what the parent run has left (:func:`effective_budget`; the result's
    ``consumed`` is what to subtract, :func:`remaining_after`). Every offered capability needs a
    host ``handler``. ``environ`` (default ``os.environ``) is read only through the exact names
    in ``env_allowlist``; a name :func:`unsafe_variable` describes must also be in
    ``unsafe_env``, and a proxy or base-URL variable, like each of the agent's
    ``model_endpoints``, must point at a destination the mandate's scope names. The workspace is
    inspected before the agent starts, under ``snapshot_limits``; an inspection that cannot see
    everything refuses to start."""
    root = os.path.realpath(request.workspace)
    if not os.path.isdir(root):
        raise DelegationError("the delegated workspace must be an existing directory")
    bound = dict(handlers or {})
    missing = [
        capability.name for capability in request.capabilities if capability.name not in bound
    ]
    if missing:
        raise DelegationError(f"no host handler for offered capabilities: {', '.join(missing)}")
    budget = effective_budget(request.budget, mandate, remaining)
    capabilities = agent.capabilities
    named = _as_text(agent.name) or NOT_TEXT  # never converted when it is not text
    if request.resume is not None and not capabilities.resume:
        raise DelegationUnsupported(f"{named} cannot resume a session")
    if request.output_schema is not None and not capabilities.structured_output:
        raise DelegationUnsupported(f"{named} cannot return structured output")
    if request.capabilities and not capabilities.host_tools:
        raise DelegationUnsupported(f"{named} cannot call host capabilities")
    environment = delegation_environment(env_allowlist, environ, unsafe=unsafe_env)
    for name, value in environment.items():
        if _TRAFFIC_VARIABLE.search(name):
            _authorized_destination(name, value, mandate)
    for endpoint in capabilities.model_endpoints:
        _authorized_destination(f"{named}'s model endpoint", endpoint, mandate)
    policy = DelegatePolicy(
        mandate,
        root,
        capabilities=request.capabilities,
        asker=asker,
        allow_subagents=allow_subagents,
    )
    prepared = replace(
        request,
        workspace=root,
        authority=authority_summary(mandate, request.capabilities),
        mandate_digest=mandate.digest(),
        budget=budget,
    )
    return DelegationRun(
        agent,
        prepared,
        policy,
        environment=environment,
        handlers=bound,
        on_event=on_event,
        interrupt_grace=interrupt_grace,
        snapshot_limits=snapshot_limits,
    )


def run_delegation(
    agent: ExternalAgent,
    request: DelegationRequest,
    mandate: Mandate,
    *,
    asker: Asker | None = None,
    handlers: Mapping[str, CapabilityHandler] | None = None,
    env_allowlist: Collection[str] = DEFAULT_ENV_ALLOWLIST,
    environ: Mapping[str, str] | None = None,
    on_event: Callable[[EventRecord], None] | None = None,
    allow_subagents: bool = True,
    interrupt_grace: float = 30.0,
    remaining: RemainingBudget | None = None,
    snapshot_limits: SnapshotLimits | None = None,
    unsafe_env: Collection[str] = (),
) -> DelegationOutcome:
    """Run one delegation to its end (:func:`start_delegation`, then
    :meth:`DelegationRun.wait`): the result (``failed`` when the delta holds a change the policy
    would not have allowed, when the workspace could not be fully inspected afterwards, or when
    a final usage figure is over its limit; ``consumed`` for the parent run to subtract), the
    delta the runner computed from the workspace, and the event log."""
    return start_delegation(
        agent,
        request,
        mandate,
        asker=asker,
        handlers=handlers,
        env_allowlist=env_allowlist,
        environ=environ,
        on_event=on_event,
        allow_subagents=allow_subagents,
        interrupt_grace=interrupt_grace,
        remaining=remaining,
        snapshot_limits=snapshot_limits,
        unsafe_env=unsafe_env,
    ).wait()


def path_inside(root: str | os.PathLike[str], path: str | os.PathLike[str]) -> bool:
    """Whether ``path``, after resolving symbolic links, is ``root`` or lies beneath it."""
    base = os.path.realpath(os.fspath(root))
    target = os.path.realpath(os.fspath(path))
    return target == base or target.startswith(base.rstrip("/") + "/")
