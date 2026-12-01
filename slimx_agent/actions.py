"""Action descriptors: the declared capability of every tool the engine may dispatch.

A tool is dispatchable only through a complete :class:`ActionDescriptor` registered in an
:class:`ActionCatalog` (plus a handler in the host's :class:`~slimx_agent.tools.ToolRegistry`).
The descriptor states what the action does, in terms the policy can evaluate without trusting
the model that proposed it:

- the **effect level** on the governance ladder (fixed, or derived from the arguments);
- the **grant** the run must hold (approval can never supply a missing grant);
- the **idempotency class** that decides recovery after an unobserved outcome;
- the **resources** it claims (files it writes, commands it runs, destinations it reaches);
- a JSON-schema subset for its **arguments**, and a display **label** and approval **reason**.

The built-in descriptors that reproduce the 0.21.0 step vocabulary live in
:mod:`slimx_agent.contracts`; this module holds the machinery only. Dependency rule: the
standard library only, like the rest of the core.
"""

from __future__ import annotations

import enum
import fnmatch
import posixpath
import re
import shlex
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

# --------------------------------------------------------------------------- vocabulary


class EffectLevel(enum.IntEnum):
    """The governance ladder an action's effect sits on.

    The built-in levels reproduce each 0.21.0 step type's reviewed gate exactly (see
    ``contracts``): a few run-local additive records sit at L0 because 0.21.0 ran them without
    review, and bounded NetOps auto-remediation keeps its host-fenced L2 gate. Reclassifying any
    of them is a policy change for a later version, never a silent edit.
    """

    L0 = 0  # contained: local reads, model reasoning, run-local additive records
    L1 = 1  # reviewable reach: configured read-only infrastructure, public-web reads, model
    #         fan-out, and contained execution in an attested isolated runner
    L2 = 2  # draft write: reversible writes to the run's sandbox or the member's project
    L3 = 3  # external prepare, or code the contract cannot classify
    L4 = 4  # external commit
    L5 = 5  # autonomous repeated commit: never admitted automatically


class Idempotency(enum.StrEnum):
    """How an action may be recovered when its outcome was not observed.

    ``replay_safe``: re-running it has no effect beyond the first run (reads, model reasoning,
    execution on an immutable snapshot); an objective-mode drive retries it once automatically,
    under a new retry generation, with an explicit record. ``idempotency_keyed``: the host can
    make a repeat harmless through its own key (for example a compare-and-swap write); the engine
    still ends the drive and the host resolves it. ``manual``: anything with an external or
    persistent effect; the drive ends and a member resolves it.
    """

    REPLAY_SAFE = "replay_safe"
    IDEMPOTENCY_KEYED = "idempotency_keyed"
    MANUAL = "manual"


# Plan-mode review tiers, derived from a descriptor (never stored next to it).
AUTO_SAFE: Final = "auto_safe"
REVIEW_RECOMMENDED: Final = "review_recommended"
HARD_GATED: Final = "hard_gated"

# Capability classes: informational UI vocabulary carried by every descriptor.
READ: Final = "read"
MODEL: Final = "model"
EXTERNAL: Final = "external"
WRITE: Final = "write"
PERSISTENT: Final = "persistent"
ORCHESTRATION: Final = "orchestration"
CAPABILITY_CLASSES: frozenset[str] = frozenset(
    {READ, MODEL, EXTERNAL, WRITE, PERSISTENT, ORCHESTRATION}
)

# Effect classes of the general ``run_command`` action (derived from its arguments).
SANDBOX_COMPUTE: Final = "sandbox_compute"
WORKING_COPY_WRITE: Final = "working_copy_write"
EGRESS: Final = "egress"

# The off-machine destination a dependency fetch reaches. A mandate admits it only when its
# scope names it; nothing else implies it.
PACKAGE_REGISTRIES: Final = "package_registries"

_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


class IncompleteDescriptor(ValueError):
    """A descriptor is missing a field the policy needs; it can never be registered."""


class InvalidArguments(ValueError):
    """An action's arguments do not match its descriptor; approval cannot repair them."""


@dataclass(frozen=True)
class ResourceClaims:
    """What an action reaches: sandbox-relative files it writes, command lines it executes, and
    off-machine destinations it contacts. Reads are not claims: reading is L0 and scope governs
    effects. ``writes`` may be empty for an action whose files are known only afterwards (a
    command's file delta): the host checks those with :meth:`Mandate.write_verdict`."""

    writes: tuple[str, ...] = ()
    commands: tuple[str, ...] = ()
    destinations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActionProfile:
    """One action's evaluated effect: its level, recovery class, claims and effect class."""

    level: EffectLevel
    idempotency: Idempotency
    claims: ResourceClaims = field(default_factory=ResourceClaims)
    effect_class: str = ""


type ArgumentMap = Mapping[str, Any]
# Derives an action's profile from its (already schema-checked) arguments. ``None`` means the
# arguments are not visible; the function must then return its most restrictive profile.
type ProfileFunction = Callable[[ArgumentMap | None], ActionProfile]


@dataclass(frozen=True)
class ActionDescriptor:
    """The declared capability of one tool. Frozen: a registered descriptor never changes."""

    name: str
    label: str
    family: str
    capability: str
    level: EffectLevel
    idempotency: Idempotency
    grant: str | None = None
    # The sentence the approval gate shows. Required for every gated descriptor; an empty
    # reason on an ungated one falls back to the tier's default text.
    reason: str = ""
    # Every use needs a member's decision or an explicit pre-approval (only L1 reads qualify).
    per_use_consent: bool = False
    arguments_schema: Mapping[str, Any] = field(default_factory=lambda: {"type": "object"})
    derive: ProfileFunction | None = None
    claims: Callable[[ArgumentMap], ResourceClaims] | None = None
    # A rule the schema subset cannot express (for example "exactly one of argv or command").
    extra_check: Callable[[ArgumentMap], str | None] | None = None

    def check_arguments(self, arguments: object) -> str | None:
        """Why ``arguments`` do not match this descriptor, or ``None`` when they do."""
        problem = schema_error(self.arguments_schema, arguments, "arguments")
        if problem is None and self.extra_check is not None and isinstance(arguments, Mapping):
            problem = self.extra_check(arguments)
        return problem

    def profile(self, arguments: ArgumentMap | None) -> ActionProfile:
        """The effect of this action with these arguments (``None``: not visible)."""
        if self.derive is not None:
            return self.derive(arguments)
        claims = (
            self.claims(arguments)
            if self.claims is not None and arguments is not None
            else ResourceClaims()
        )
        return ActionProfile(self.level, self.idempotency, claims)

    def tier(self, arguments: ArgumentMap | None = None) -> str:
        """The plan-mode review tier this action receives (derived, never stored)."""
        profile = self.profile(arguments)
        if profile.level >= EffectLevel.L3 or self.per_use_consent or profile.claims.destinations:
            return HARD_GATED
        if profile.level == EffectLevel.L0:
            return AUTO_SAFE
        return REVIEW_RECOMMENDED

    @property
    def preapprovable(self) -> bool:
        """Whether a member may pre-approve every use for one run: L1 per-use reads only."""
        return self.per_use_consent and self.level == EffectLevel.L1


class ActionCatalog:
    """Name → descriptor. Refuses incomplete descriptors and duplicate names.

    ``grants`` is the grant vocabulary a descriptor may require; anything else is incomplete.
    The catalog preserves registration order, which is the vocabulary order hosts display.
    """

    def __init__(
        self, grants: Collection[str], descriptors: Iterable[ActionDescriptor] = ()
    ) -> None:
        self._grants = frozenset(grants)
        self._descriptors: dict[str, ActionDescriptor] = {}
        for descriptor in descriptors:
            self.register(descriptor)

    def register(self, descriptor: ActionDescriptor) -> None:
        problem = _incompleteness(descriptor, self._grants)
        if problem is not None:
            raise IncompleteDescriptor(f"descriptor {descriptor.name!r}: {problem}")
        if descriptor.name in self._descriptors:
            raise ValueError(f"Action descriptor {descriptor.name!r} is already registered")
        self._descriptors[descriptor.name] = descriptor

    def extended(self, descriptors: Iterable[ActionDescriptor]) -> ActionCatalog:
        """A new catalog holding these descriptors after this catalog's own."""
        return ActionCatalog(self._grants, [*self._descriptors.values(), *descriptors])

    def get(self, name: str) -> ActionDescriptor | None:
        return self._descriptors.get(name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._descriptors)

    @property
    def descriptors(self) -> tuple[ActionDescriptor, ...]:
        return tuple(self._descriptors.values())

    def family(self, family: str) -> tuple[str, ...]:
        """The names in one family, in registration order."""
        return tuple(d.name for d in self._descriptors.values() if d.family == family)


def _incompleteness(descriptor: ActionDescriptor, grants: frozenset[str]) -> str | None:
    if not isinstance(descriptor.name, str) or not _NAME_PATTERN.match(descriptor.name):
        return "the name must be a lower-case identifier"
    if not isinstance(descriptor.label, str) or not descriptor.label.strip():
        return "a display label is required"
    if not isinstance(descriptor.family, str) or not descriptor.family.strip():
        return "a family is required"
    if descriptor.capability not in CAPABILITY_CLASSES:
        return "the capability class is not one of the contract's classes"
    # Read as plain objects: a host can construct a descriptor without a type checker.
    level: object = descriptor.level
    idempotency: object = descriptor.idempotency
    if not isinstance(level, EffectLevel):
        return "the effect level must be an EffectLevel"
    if not isinstance(idempotency, Idempotency):
        return "the idempotency class must be an Idempotency"
    if descriptor.grant is not None and descriptor.grant not in grants:
        return f"the grant {descriptor.grant!r} is not part of the grant vocabulary"
    if descriptor.per_use_consent and level != EffectLevel.L1:
        return "per-use consent applies to L1 reads only; L3 and above always ask"
    schema = descriptor.arguments_schema
    if not isinstance(schema, Mapping) or schema.get("type") != "object":
        return "the arguments schema must describe a JSON object"
    if descriptor.derive is not None and descriptor.claims is not None:
        return "declare either a profile function or a claims extractor, not both"
    if descriptor.tier() != AUTO_SAFE and not descriptor.reason.strip():
        return "a gated action needs its own approval reason"
    return None


# --------------------------------------------------------------------------- arguments

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "boolean": (bool,),
    "integer": (int,),
    "number": (int, float),
    "null": (type(None),),
}


def schema_error(schema: Mapping[str, Any], value: object, where: str) -> str | None:
    """Check ``value`` against a small JSON-schema subset: ``type``, ``properties``,
    ``required``, ``additionalProperties`` (boolean), ``items``, ``enum``, ``minItems``,
    ``minLength`` and ``minimum``. Booleans never count as integers or numbers."""
    expected = schema.get("type")
    if isinstance(expected, str):
        kinds = _JSON_TYPES.get(expected)
        if kinds is None:
            return f"{where}: the schema names an unknown type {expected!r}"
        if not isinstance(value, kinds) or (
            isinstance(value, bool) and expected in ("integer", "number")
        ):
            return f"{where} must be {expected}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{where} must be one of {list(schema['enum'])!r}"
    if isinstance(value, str) and len(value) < int(schema.get("minLength", 0)):
        return f"{where} is too short"
    minimum = schema.get("minimum")
    if (
        minimum is not None
        and isinstance(value, int | float)
        and not isinstance(value, bool)
        and value < minimum
    ):
        return f"{where} must be at least {minimum}"
    if isinstance(value, list):
        if len(value) < int(schema.get("minItems", 0)):
            return f"{where} needs at least {schema['minItems']} items"
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(value):
                problem = schema_error(items, item, f"{where}[{index}]")
                if problem is not None:
                    return problem
    if isinstance(value, dict):
        properties = schema.get("properties") or {}
        for key in schema.get("required") or ():
            if key not in value:
                return f"{where}.{key} is required"
        for key, item in value.items():
            if key in properties:
                problem = schema_error(properties[key], item, f"{where}.{key}")
                if problem is not None:
                    return problem
            elif schema.get("additionalProperties") is False:
                return f"{where}.{key} is not an accepted argument"
    return None


# --------------------------------------------------------------------------- scope matching


def normalized_path(path: str) -> str | None:
    """A sandbox-relative POSIX path, or ``None`` when it is absolute, empty or escapes."""
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        return None
    text = path.strip().replace("\\", "/")
    if text.startswith("/"):
        return None
    normal = posixpath.normpath(text)
    if normal == ".." or normal.startswith("../"):
        return None
    return normal


def path_matches(path: str, patterns: Sequence[str]) -> bool:
    """Whether a normalized path matches any glob (``*`` and ``**`` both cross ``/``)."""
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def command_line(arguments: ArgumentMap) -> tuple[str, bool]:
    """The displayed command and whether it is a shell line (``command``) or argv."""
    argv = arguments.get("argv")
    if isinstance(argv, list):
        return shlex.join(str(part) for part in argv), False
    return str(arguments.get("command") or ""), True


def command_allowed(arguments: ArgumentMap, allowed: Sequence[str]) -> bool:
    """Whether a command action is inside the allowed command prefixes.

    ``"*"`` admits any command (the isolated runner, not the command list, is the boundary).
    Otherwise an argv must start with the tokens of one allowed entry; a shell line is admitted
    only by ``"*"``, because a shell can chain anything after an allowed prefix.
    """
    if "*" in allowed:
        return True
    argv = arguments.get("argv")
    if not isinstance(argv, list) or not argv:
        return False
    tokens = [str(part) for part in argv]
    for entry in allowed:
        prefix = shlex.split(entry)
        if prefix and tokens[: len(prefix)] == prefix:
            return True
    return False


# --------------------------------------------------------------------------- built-in helpers


def path_claims(arguments: ArgumentMap) -> ResourceClaims:
    """Writes named by the conventional ``path``/``paths``/``new_files`` arguments."""
    found: list[str] = []
    path = arguments.get("path")
    if isinstance(path, str):
        found.append(path)
    for key in ("paths", "new_files"):
        values = arguments.get(key)
        if isinstance(values, list):
            found.extend(item for item in values if isinstance(item, str))
    return ResourceClaims(writes=tuple(found))


RUN_COMMAND_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "argv": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1},
        "command": {"type": "string", "minLength": 1},
        "cwd": {"type": "string"},
        "env": {"type": "object"},
        "wall_seconds": {"type": "integer", "minimum": 1},
        "network": {"type": "string", "enum": ["none", "fetch"]},
        "apply": {"type": "boolean"},
    },
    "additionalProperties": False,
}


def run_command_profile(arguments: ArgumentMap | None) -> ActionProfile:
    """``run_command``'s effect class, derived from its parameters.

    ``sandbox_compute`` (offline, results discarded) is L1 and replay-safe: it runs on an
    immutable snapshot. ``working_copy_write`` (offline, file delta applied) is L2.
    ``egress`` (dependency fetch) also claims :data:`PACKAGE_REGISTRIES`, which only an explicit
    mandate scope admits. Unseen arguments get the most restrictive profile.
    """
    if arguments is None:
        return ActionProfile(
            EffectLevel.L2,
            Idempotency.MANUAL,
            ResourceClaims(commands=("",), destinations=(PACKAGE_REGISTRIES,)),
            EGRESS,
        )
    shown, _shell = command_line(arguments)
    fetch = arguments.get("network") == "fetch"
    apply = arguments.get("apply") is True
    level = EffectLevel.L2 if apply else EffectLevel.L1
    if fetch:
        effect = EGRESS
    elif apply:
        effect = WORKING_COPY_WRITE
    else:
        effect = SANDBOX_COMPUTE
    idempotency = Idempotency.REPLAY_SAFE if effect == SANDBOX_COMPUTE else Idempotency.MANUAL
    claims = ResourceClaims(commands=(shown,), destinations=(PACKAGE_REGISTRIES,) if fetch else ())
    return ActionProfile(level, idempotency, claims, effect)


def run_command_arguments_error(arguments: ArgumentMap) -> str | None:
    """``run_command`` takes exactly one of ``argv`` or ``command``."""
    if ("argv" in arguments) == ("command" in arguments):
        return "arguments must name exactly one of argv or command"
    return None
