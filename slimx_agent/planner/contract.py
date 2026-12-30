"""The planner's versioned contract: what a host hands over, as plain data.

A host decides everything here before it asks: which step types may be planned, what is ready,
which text the model may see and how many steps it may write. The planner reads no configuration,
sends nothing and grants nothing. A plan it returns is a proposal; the host's permission, approval
and execution gates apply to it unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from slimx_agent.contracts import ALLOWED_STEP_TYPES

#: The version of :class:`PlanRequest` and of what the planner returns for it. A request that
#: names another version is refused instead of being read as this one.
CONTRACT = 1

#: ``steps``: an ordinary plan. ``build``: a plan that writes files. ``change``: a change to a
#: saved application. ``graph``: a Progressive document (``planner.graph``), not a step list.
Shape = Literal["steps", "build", "change", "graph"]
SHAPES: tuple[str, ...] = ("steps", "build", "change", "graph")


class PlanContractError(ValueError):
    """The host's request does not follow the contract (a host defect, never the model's)."""


@dataclass(frozen=True)
class StepOption:
    """A step type the model may plan, with the host's one line on when to use it."""

    type: str
    guidance: str = ""


@dataclass(frozen=True)
class UnavailableStep:
    """A step type the host knows but cannot run now, with its reason and remedy."""

    type: str
    reason_code: str
    remediation: str = ""


@dataclass(frozen=True)
class RequirementLimits:
    """The bounds of a requirement list the model is asked for. The host owns their values, and
    ``None`` is no bound: the reply is then limited by the call's own output alone."""

    max_items: int | None = None
    min_chars: int = 1
    max_chars: int | None = None
    max_left_out: int | None = None
    left_out_max_chars: int | None = None


@dataclass(frozen=True)
class PlanContext:
    """Text the prompt carries, already authorized, redacted and fitted by the host.

    Every field is optional. An absent one adds nothing to the prompt.
    """

    #: The task as the host resolved it (``graph`` only; the other shapes put it in ``goal``).
    brief: str | None = None
    criteria: tuple[str, ...] = ()
    starting_material: str | None = None
    conversation: str | None = None
    review: str | None = None
    tasks: str | None = None
    #: Titles the plan is steered to read, for documents whose text is not attached.
    pinned_documents: str | None = None
    attached_documents: str | None = None
    #: One line for each attached part that was left out, naming the step that can read it.
    unread_documents: tuple[str, ...] = ()
    prior_results: bool = False
    evidence: str | None = None
    skills: str | None = None
    model_team: str | None = None
    #: The saved application this plan changes: its description, or its manifest for ``change``.
    artifact: str | None = None
    repository: str | None = None
    #: A section made by :func:`slimx_agent.planner.constraints_section`.
    constraints: str = ""
    #: Why the previous proposal was refused, and what the member asked for since.
    feedback: str | None = None


@dataclass(frozen=True)
class BuildFacts:
    """What the host knows about the files of a ``build`` or ``change``."""

    required_paths: tuple[str, ...] = ()
    #: The request asks for one self-contained page.
    single_page: bool = False
    #: Guidance for a stack the host recognized in the request.
    stack_guidance: str = ""
    #: The output tokens one file answer may use, when the provider has such a limit.
    file_output_tokens: int | None = None
    #: No other offered step can create files, so the plan itself must name at least one.
    must_write_files: bool = False
    #: ``change`` only: the first attempt saved no file, so the original request is planned again.
    restart: bool = False
    #: ``change`` only: the manifest marks the entry page's scripts.
    entry_scripts: bool = False
    #: ``change`` only: the deliverable the host already decided, or ``None`` to let the model say.
    deliverable: str | None = None


@dataclass(frozen=True)
class PlanRequest:
    """One planning question. Build it once; use ``dataclasses.replace`` for each attempt."""

    goal: str
    shape: Shape
    #: How many steps the model may write in one reply. ``None`` means no count limit. It has no
    #: default on purpose: a limit is always the caller's explicit choice. Steps a host or this
    #: package adds, derives, copies or stored earlier are never counted against it.
    max_proposed_steps: int | None
    offered: tuple[StepOption, ...] = ()
    unavailable: tuple[UnavailableStep, ...] = ()
    context: PlanContext = field(default_factory=PlanContext)
    build: BuildFacts = field(default_factory=BuildFacts)
    #: Ask for the requirements the plan must meet, within these bounds.
    requirements: RequirementLimits | None = None
    #: Ask first what kind of result the member wants.
    ask_intended_result: bool = False
    #: An iterative run: plan the first phase and end with a research checkpoint.
    checkpoint: bool = False
    #: The provider enforces a JSON schema while the model writes.
    native_schema: bool = False
    #: The ``input_refs`` keys the host reads; any other key a model writes is removed, with a
    #: note in the plan's assumptions. ``None`` keeps every key as written.
    reference_keys: frozenset[str] | None = None
    contract: int = CONTRACT

    def __post_init__(self) -> None:
        if type(self.contract) is not int or self.contract != CONTRACT:
            raise PlanContractError(
                f"unsupported planner contract {self.contract!r}; this package speaks {CONTRACT}"
            )
        if self.shape not in SHAPES:
            raise PlanContractError(f"unknown plan shape {self.shape!r}")
        check_limit(self.max_proposed_steps)
        for option in self.offered:
            if option.type not in ALLOWED_STEP_TYPES:
                raise PlanContractError(f"unknown step type {option.type!r} was offered")

    @property
    def offered_types(self) -> tuple[str, ...]:
        return tuple(option.type for option in self.offered)

    @property
    def names_files(self) -> bool:
        """The enforced reply schema gives each file write its own shape."""
        return (
            self.native_schema
            and self.shape in ("build", "change")
            and not self.ask_intended_result
            and "write_file" in self.offered_types
        )


def check_limit(limit: int | None) -> None:
    """Refuse a proposal limit that is neither ``None`` nor a positive whole number."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise PlanContractError(
            f"max_proposed_steps must be None or a positive integer, not {limit!r}"
        )


def _not_a_placeholder(path: str, text: str) -> str | None:
    return None


def _no_destination(title: str, instruction: str) -> str | None:
    return None


@dataclass(frozen=True)
class BuildChecks:
    """Two pure questions only a host can answer, because they need its language parsers.

    Without them nothing is called a placeholder, and a write must name its file itself.
    """

    #: Why this text is not the source of its file, or ``None`` when it may be.
    placeholder: Callable[[str, str], str | None] = _not_a_placeholder
    #: The one relative file a step's title and instruction name, or ``None``.
    destination: Callable[[str, str], str | None] = _no_destination
