"""Action descriptors: the declared capability of every tool the engine may dispatch.

A tool is dispatchable in objective mode only through a complete :class:`ActionDescriptor`
registered in an :class:`ActionCatalog` (plus a handler in the host's
:class:`~slimx_agent.tools.ToolRegistry`). The descriptor states what the action does, in terms the
policy can evaluate without trusting the model that proposed it:

- the **effect level** on the governance ladder (fixed, or derived from the arguments, never
  above the declared level);
- the **grant** the run must hold (approval can never supply a missing grant);
- the **idempotency class** that decides recovery after an unobserved outcome;
- the **resources** it claims (files it writes, commands it runs, destinations it reaches), from
  its own arguments or, for an indirect write, from the host at admission;
- a JSON-schema subset for its **arguments** (unsupported keywords are refused) and a display
  **label**. A descriptor that claims resources from its arguments must close its schema at
  every depth — every position typed, every object ``additionalProperties: false`` (or, for a
  map, a schema for its values), every array with ``items``: :func:`open_schema_positions` —
  because only the keys its extractor knows are claimed. Its extractor must claim every
  property that names a path, nested properties and map keys included; a declared string the
  extractor ignores cannot be detected mechanically;
- for the 0.21.0 plan vocabulary only, the **legacy plan tier** and the plan-mode approval
  **reason**, carried explicitly so plan mode never moves when an effect level is corrected.

Fail closed: arguments that do not match the declared schema are refused, for every descriptor
and whatever a member approved, and so is a claimed file path that is not in its one exact,
canonical form (:func:`path_problem`): scope is checked against the very string the handler
receives, never a rewritten one. When a descriptor declares claims and they cannot be established
(arguments not visible, a required kind of claim missing, the host unable to resolve an indirect
write), the action asks a member; it is never admitted automatically.

The built-in descriptors live in :mod:`slimx_agent.contracts`; this module holds the machinery
only. Dependency rule: the standard library only, like the rest of the core.
"""

from __future__ import annotations

import enum
import fnmatch
import functools
import hashlib
import json
import math
import re
import shlex
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

# --------------------------------------------------------------------------- vocabulary


class EffectLevel(enum.IntEnum):
    """The governance ladder an action's real effect sits on (objective mode).

    L0 contained: local reads and model reasoning whose records stay inside the run.
    L1 reach: reads of configured or remote sources, public-web reads (per-use consent), model
    fan-out, child-run planning, execution in the host's attested isolated runner.
    L2 draft write: reversible writes to the run's own working copy and its artifacts.
    L3 shared or prepared: changes other members and their runs see (notes, tags, tasks,
    knowledge, evidence), an external prepare, or code the contract cannot classify.
    L4 external commit: a change to an external system or device.
    L5 autonomous repeated commit: never admitted automatically.

    L3 and above always ask a member. A built-in's level may differ from its 0.21.0 plan tier;
    the plan tier is carried separately (``ActionDescriptor.plan_tier``) so plan mode is
    unchanged.
    """

    L0 = 0
    L1 = 1
    L2 = 2
    L3 = 3
    L4 = 4
    L5 = 5


class Idempotency(enum.StrEnum):
    """How an action may be recovered when its outcome was not observed.

    ``replay_safe``: re-running it has no effect beyond the first run (reads, model reasoning,
    execution on an immutable snapshot); an objective-mode drive retries it once per action, under
    a new retry generation, with an explicit record. ``idempotency_keyed``: the host can make a
    repeat harmless through its own key (for example a compare-and-swap write). ``manual``:
    anything with an external or persistent effect. For both, an objective drive pauses with
    ``outcome_unknown`` and the engine itself never dispatches the step again — not in that drive
    and not in a later one, which finds it still ``running`` and pauses again — until the host
    resolves it from its records (a terminal state, or a new generation back at ``pending``).
    """

    REPLAY_SAFE = "replay_safe"
    IDEMPOTENCY_KEYED = "idempotency_keyed"
    MANUAL = "manual"


# Plan-mode review tiers (the 0.21.0 vocabulary), carried as a legacy descriptor field.
AUTO_SAFE: Final = "auto_safe"
REVIEW_RECOMMENDED: Final = "review_recommended"
HARD_GATED: Final = "hard_gated"
PLAN_TIERS: frozenset[str] = frozenset({AUTO_SAFE, REVIEW_RECOMMENDED, HARD_GATED})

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

# Kinds of resource claim a descriptor may require its arguments to yield.
CLAIM_WRITES: Final = "writes"
CLAIM_COMMANDS: Final = "commands"
CLAIM_DESTINATIONS: Final = "destinations"
CLAIM_KINDS: frozenset[str] = frozenset({CLAIM_WRITES, CLAIM_COMMANDS, CLAIM_DESTINATIONS})
# Every ``ResourceClaims`` field, in the order the action digest covers them.
_CLAIM_FIELDS: tuple[str, ...] = ("commands", "destinations", "trees", "writes")

# Effect classes of the general ``run_command`` action (derived from its arguments).
SANDBOX_COMPUTE: Final = "sandbox_compute"
WORKING_COPY_WRITE: Final = "working_copy_write"
EGRESS: Final = "egress"

# The off-machine destination a dependency fetch reaches. A mandate admits it only when its
# scope names it; nothing else implies it.
PACKAGE_REGISTRIES: Final = "package_registries"

# The longest wall time a command may request (the host runner may enforce less).
MAX_COMMAND_WALL_SECONDS: Final = 1800

_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
# Characters that make a command line a shell program rather than one argv.
_SHELL_CHARS = frozenset(";&|<>()$`\\\n\r!{}*?[]~#'\"")


class IncompleteDescriptor(ValueError):
    """A descriptor is missing a field the policy needs; it can never be registered."""


class ClaimError(ValueError):
    """A claim extractor or profile function met an argument it cannot read as a resource (for
    example a path entry that is not a string). The policy refuses the action as invalid
    arguments; an extractor never drops what it does not understand."""


@dataclass(frozen=True)
class ResourceClaims:
    """What an action reaches: sandbox-relative paths it writes, command lines it executes, and
    off-machine destinations it contacts. Reads are not claims: scope governs effects. A command
    line is matched against the mandate as one argv when it holds no shell syntax, and as a
    shell program otherwise (admitted only by ``"*"``).

    A written path is one of two kinds, and the descriptor's extractor (or the host, for an
    indirect write) says which. ``writes`` are **files**: the path itself is what changes.
    ``trees`` are paths that may be **directories** whose contents change (staging ``tests``, for
    example). The two follow different scope rules (:func:`file_protected`,
    :func:`tree_protected`, :func:`tree_in_scope`). The ``writes`` claim kind is satisfied by
    either.

    ``command_settings`` says what the action sets around its command lines besides their words:
    an added environment variable (``env NAME``) or a working directory other than the sandbox
    root (``cwd PATH``). An exact allowed command (:func:`exact_command`) admits a command only
    without any; a prefix entry ignores them. It is not a claim kind and not part of an action
    digest."""

    writes: tuple[str, ...] = ()
    commands: tuple[str, ...] = ()
    destinations: tuple[str, ...] = ()
    trees: tuple[str, ...] = ()
    command_settings: tuple[str, ...] = ()

    def lacks(self, kinds: Iterable[str]) -> bool:
        """Whether any of the required claim kinds is empty (``writes``: no file and no tree)."""
        return any(
            not (self.writes or self.trees) if kind == CLAIM_WRITES else not getattr(self, kind)
            for kind in kinds
        )


@dataclass(frozen=True)
class ActionProfile:
    """One action's evaluated effect: its level, recovery class, claims and effect class.

    ``established`` is false when the claims could not be derived from visible, valid arguments;
    such an action is out of scope until a member decides."""

    level: EffectLevel
    idempotency: Idempotency
    claims: ResourceClaims = field(default_factory=ResourceClaims)
    effect_class: str = ""
    established: bool = True


type ArgumentMap = Mapping[str, Any]
# Derives an action's profile from its (already schema-checked) arguments. ``None`` means the
# arguments are not visible; the function must then return its most restrictive profile, with
# ``established=False``, at exactly the descriptor's declared level.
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
    # Plan mode only (the 0.21.0 vocabulary): the legacy review tier and the approval sentence
    # the plan gate shows. ``None`` means the action is not part of the plan vocabulary: a plan
    # step of that type is an unrecognized type, exactly as in 0.21.0.
    plan_tier: str | None = None
    reason: str = ""
    # Every use needs a member's decision or an explicit pre-approval (fixed L1 reads only).
    per_use_consent: bool = False
    arguments_schema: Mapping[str, Any] = field(default_factory=lambda: {"type": "object"})
    derive: ProfileFunction | None = None
    claims: Callable[[ArgumentMap], ResourceClaims] | None = None
    # The claim kinds the arguments must yield (empty ones leave the claims unestablished).
    claim_kinds: frozenset[str] = frozenset()
    # An indirect write (for example applying a staged patch): its arguments cannot show what it
    # writes, so the host resolves the claims at admission (``ObjectiveHost.resolve_claims``).
    host_claims: bool = False
    # A rule the schema subset cannot express (for example "exactly one of argv or command").
    extra_check: Callable[[ArgumentMap], str | None] | None = None
    # What a decider is shown about the action, beside its schema and its effect: what it is for,
    # what it returns, and its operational limits (sizes, time). Plain text; empty means "not
    # described" (a decider then falls back to the label).
    description: str = ""
    returns: str = ""
    limits: str = ""

    @property
    def summary(self) -> str:
        """What the action is for: its description, or its label when it has none."""
        return self.description.strip() or self.label

    @property
    def declares_claims(self) -> bool:
        """Whether the action reaches scoped resources, so its claims must be established."""
        return self.claims is not None or self.derive is not None or self.host_claims

    @property
    def plan_vocabulary(self) -> bool:
        return self.plan_tier is not None

    def check_arguments(self, arguments: object) -> str | None:
        """Why ``arguments`` do not match this descriptor, or ``None`` when they do."""
        problem = schema_error(self.arguments_schema, arguments, "arguments")
        if problem is None and self.extra_check is not None and isinstance(arguments, Mapping):
            problem = self.extra_check(arguments)
        return problem

    def profile(self, arguments: ArgumentMap | None) -> ActionProfile:
        """The effect of this action with these (already checked) arguments.

        ``None`` means not visible: a claims-declaring action is then unestablished. A derived
        level above the declared level is a descriptor fault and is reported unestablished at the
        declared level. A derived profile missing a declared claim kind is unestablished, exactly
        like an extractor's."""
        if self.derive is not None:
            derived = self.derive(arguments)
            if derived.level > self.level:
                return ActionProfile(self.level, Idempotency.MANUAL, established=False)
            if derived.established and derived.claims.lacks(self.claim_kinds):
                return replace(derived, established=False)
            return derived
        if self.host_claims:
            return ActionProfile(self.level, self.idempotency, established=False)
        if self.claims is None:
            return ActionProfile(self.level, self.idempotency)
        if arguments is None:
            return ActionProfile(self.level, self.idempotency, established=False)
        claims = self.claims(arguments)
        return ActionProfile(
            self.level, self.idempotency, claims, established=not claims.lacks(self.claim_kinds)
        )

    @property
    def preapprovable(self) -> bool:
        """Whether a member may pre-approve every use for one run: fixed L1 per-use reads."""
        return self.per_use_consent and self.level == EffectLevel.L1 and self.derive is None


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

    @property
    def plan_names(self) -> tuple[str, ...]:
        """The plan vocabulary: descriptors that carry a legacy plan tier."""
        return tuple(d.name for d in self._descriptors.values() if d.plan_vocabulary)

    def family(self, family: str) -> tuple[str, ...]:
        """The names in one family, in registration order."""
        return tuple(d.name for d in self._descriptors.values() if d.family == family)


def _incompleteness(descriptor: ActionDescriptor, grants: frozenset[str]) -> str | None:
    if not isinstance(descriptor.name, str) or not _NAME_PATTERN.match(descriptor.name):
        return "the name must be a lower-case identifier"
    if not isinstance(descriptor.label, str) or not descriptor.label.strip():
        return "a display label is required"
    texts: tuple[object, ...] = (descriptor.description, descriptor.returns, descriptor.limits)
    if not all(isinstance(text, str) for text in texts):
        return "description, returns and limits must be text"
    if not isinstance(descriptor.family, str) or not descriptor.family.strip():
        return "a family is required"
    if descriptor.capability not in CAPABILITY_CLASSES:
        return "the capability class is not one of the contract's classes"
    # Read as plain objects: a host can construct a descriptor without a type checker.
    level: object = descriptor.level
    idempotency: object = descriptor.idempotency
    plan_tier: object = descriptor.plan_tier
    if not isinstance(level, EffectLevel):
        return "the effect level must be an EffectLevel"
    if not isinstance(idempotency, Idempotency):
        return "the idempotency class must be an Idempotency"
    if descriptor.grant is not None and descriptor.grant not in grants:
        return f"the grant {descriptor.grant!r} is not part of the grant vocabulary"
    if plan_tier is not None and plan_tier not in PLAN_TIERS:
        return "the plan tier must be auto_safe, review_recommended, hard_gated or None"
    if descriptor.per_use_consent and (level != EffectLevel.L1 or descriptor.derive is not None):
        return "per-use consent applies to fixed L1 reads only; L3 and above always ask"
    if (
        not isinstance(descriptor.claim_kinds, frozenset)
        or not descriptor.claim_kinds <= CLAIM_KINDS
    ):
        return "claim kinds must be a frozenset of writes, commands and destinations"
    sources = [descriptor.claims is not None, descriptor.derive is not None, descriptor.host_claims]
    if sum(sources) > 1:
        return "declare one source of claims: an extractor, a profile function or the host"
    if descriptor.claim_kinds and not descriptor.declares_claims:
        return "required claim kinds need a source of claims"
    schema = descriptor.arguments_schema
    if not isinstance(schema, Mapping) or schema.get("type") != "object":
        return "the arguments schema must describe a JSON object"
    unsupported = unsupported_schema_keywords(schema)
    if unsupported:
        return f"the arguments schema uses unsupported keywords: {', '.join(unsupported)}"
    if plan_tier in (REVIEW_RECOMMENDED, HARD_GATED) and not descriptor.reason.strip():
        return "a gated plan action needs its own approval reason"
    if descriptor.derive is not None:
        try:
            ceiling = descriptor.derive(None)
            faulty = ceiling.level != level or ceiling.established
        except Exception:  # noqa: BLE001 - a raising profile function is an incomplete descriptor
            faulty = True
        if faulty:
            return "a profile function must return the declared level, unestablished, for unseen arguments"
    if descriptor.claims is not None or descriptor.derive is not None:
        # Only the keys an extractor knows are claimed: an open position anywhere in the schema
        # would let another key carry a resource past the policy unseen.
        if schema.get("additionalProperties") is not False:
            return "a descriptor that claims from its arguments must close its schema (additionalProperties: false)"
        open_positions = open_schema_positions(schema)
        if open_positions:
            return (
                "a descriptor that claims from its arguments must close its schema at every "
                f"depth; open: {', '.join(open_positions[:8])}"
            )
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
SUPPORTED_SCHEMA_KEYWORDS: frozenset[str] = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "description",
    }
)


_COUNT_KEYWORDS: frozenset[str] = frozenset({"minLength", "maxLength", "minItems", "maxItems"})


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def finite_number(value: object) -> float | None:
    """``value`` as a finite float, or ``None`` when it is not one: not a number (a boolean is
    not), an integer too large for a float (``10**400`` overflows; it is never an error here),
    NaN or an infinity. The one numeric check for schema bounds, mandate budgets and usage."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _is_finite_number(value: object) -> bool:
    return finite_number(value) is not None


def unsupported_schema_keywords(schema: Mapping[str, Any]) -> list[str]:
    """Every keyword, keyword shape or keyword value the subset does not enforce, anywhere in
    ``schema``. A value of the wrong type (``minLength: "x"``) is refused here, at registration,
    so evaluation never meets it."""
    found: list[str] = []
    for key, value in schema.items():
        if key not in SUPPORTED_SCHEMA_KEYWORDS:
            found.append(key)
        elif key == "type" and (not isinstance(value, str) or value not in _JSON_TYPES):
            found.append("type (must name one JSON type)")
        elif key in _COUNT_KEYWORDS and not _is_count(value):
            found.append(f"{key} (must be a non-negative integer)")
        elif key in ("minimum", "maximum") and not _is_finite_number(value):
            found.append(f"{key} (must be a finite number)")
        elif key == "description" and not isinstance(value, str):
            found.append("description (must be a string)")
        elif key == "additionalProperties" and not isinstance(value, bool):
            found.extend(
                unsupported_schema_keywords(value)
                if isinstance(value, Mapping)
                else ["additionalProperties (must be a boolean or a schema)"]
            )
        elif key == "properties":
            if not isinstance(value, Mapping):
                found.append("properties (must be an object)")
            else:
                for sub in value.values():
                    found.extend(
                        unsupported_schema_keywords(sub)
                        if isinstance(sub, Mapping)
                        else ["properties (each must be a schema)"]
                    )
        elif key == "items":
            found.extend(
                unsupported_schema_keywords(value)
                if isinstance(value, Mapping)
                else ["items (must be a schema)"]
            )
        elif key == "enum" and not isinstance(value, list):
            found.append("enum (must be an array)")
        elif key == "required" and not (
            isinstance(value, list) and all(isinstance(item, str) for item in value)
        ):
            found.append("required (must be an array of names)")
    return found


def _same_json_value(left: object, right: object) -> bool:
    """JSON equality that never confuses a boolean with a number."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    return left == right


def schema_error(schema: Mapping[str, Any], value: object, where: str) -> str | None:
    """Check ``value`` against the supported JSON-schema subset (see
    :data:`SUPPORTED_SCHEMA_KEYWORDS`). A schema using anything else is refused, never ignored.
    Booleans never count as integers or numbers, nor match numeric enum values."""
    unsupported = unsupported_schema_keywords(schema)
    if unsupported:
        return f"{where}: the schema uses unsupported keywords: {', '.join(unsupported)}"
    expected = schema.get("type")
    if isinstance(expected, str):
        kinds = _JSON_TYPES[expected]
        if not isinstance(value, kinds) or (
            isinstance(value, bool) and expected in ("integer", "number")
        ):
            return f"{where} must be {expected}"
    if "enum" in schema and not any(_same_json_value(value, item) for item in schema["enum"]):
        return f"{where} must be one of {list(schema['enum'])!r}"
    if isinstance(value, str):
        if len(value) < int(schema.get("minLength", 0)):
            return f"{where} is too short"
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            return f"{where} is too long"
    if isinstance(value, int | float) and not isinstance(value, bool):
        minimum, maximum = schema.get("minimum"), schema.get("maximum")
        if minimum is not None and value < minimum:
            return f"{where} must be at least {minimum}"
        if maximum is not None and value > maximum:
            return f"{where} must be at most {maximum}"
    if isinstance(value, list):
        if len(value) < int(schema.get("minItems", 0)):
            return f"{where} needs at least {schema['minItems']} items"
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            return f"{where} allows at most {schema['maxItems']} items"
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
        extra = schema.get("additionalProperties")
        for key, item in value.items():
            if key in properties:
                problem = schema_error(properties[key], item, f"{where}.{key}")
            elif extra is False:
                problem = f"{where}.{key} is not an accepted argument"
            elif isinstance(extra, Mapping):
                problem = schema_error(extra, item, f"{where}.{key}")
            else:
                problem = None
            if problem is not None:
                return problem
    return None


def open_schema_positions(schema: Mapping[str, Any], where: str = "arguments") -> list[str]:
    """Every position in ``schema`` that could hold an object the schema does not describe: an
    untyped position (it accepts anything), an object without ``additionalProperties: false``
    or a schema for its extra values, or an array without ``items``. A descriptor that claims
    from its arguments must have none, at any depth, because its extractor claims only the
    keys it knows. A map whose extra values have a schema (``env``: names to strings) is
    allowed; its keys are not claimed, so an extractor must claim any key that names a path."""
    kind = schema.get("type")
    if kind is None:
        return [where]
    found: list[str] = []
    if kind == "object":
        extra = schema.get("additionalProperties")
        if isinstance(extra, Mapping):
            found.extend(open_schema_positions(extra, f"{where}.*"))
        elif extra is not False:
            found.append(where)
        for name, sub in (schema.get("properties") or {}).items():
            found.extend(open_schema_positions(sub, f"{where}.{name}"))
    elif kind == "array":
        items = schema.get("items")
        if isinstance(items, Mapping):
            found.extend(open_schema_positions(items, f"{where}[]"))
        else:
            found.append(f"{where}[]")
    return found


def action_digest(
    action_type: str,
    arguments: Mapping[str, Any] | None,
    *,
    host_claims: bool = False,
    resolved: ResourceClaims | None = None,
) -> str:
    """A stable digest of one action. Binds asks and admissions to the exact action and detects
    identical repeats; it is not the host's exact-action receipt digest.

    It covers the type and the arguments and, for an indirect write (``host_claims``), the claims
    the host resolved (``None``: unresolved). So a staged write whose resolved files change after
    an ask or an admission is a different action, evaluated again like changed arguments."""
    body: dict[str, Any] = {"type": action_type, "arguments": arguments}
    if host_claims:
        body["claims"] = (
            None
            if resolved is None
            else {
                field_name: sorted(str(item) for item in getattr(resolved, field_name))
                for field_name in _CLAIM_FIELDS
            }
        )
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- scope matching


_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def path_problem(path: object, *, pattern: bool = False) -> str | None:
    """Why ``path`` is not one exact, canonical sandbox-relative path (or, with ``pattern``, a
    scope glob), or ``None`` when it is.

    Scope is checked against the exact string the handler or host receives, so nothing is ever
    rewritten: a spelling that a filesystem, a shell or a normalizer could read as another path is
    refused instead — whitespace at either end, a backslash, a leading ``/``, an empty, ``.`` or
    ``..`` segment (which covers ``//`` and a trailing ``/``), NUL or any other control character.
    Unicode look-alikes of ``/`` and ``.`` need no rule: the matcher and POSIX both treat them as
    ordinary characters, so the string matched is the file touched.

    Limits hosts must honour (scope matching does not cover them):

    - matching is case-sensitive and exact to the code point: a host on a case-insensitive or
      Unicode-normalizing filesystem must canonicalize (case, NFC/NFD) before it claims a path;
    - ``*``, ``?``, ``[``, ``~``, a leading ``-`` and ``:(...)`` are legal in a canonical path, so a
      handler must treat a path literally: no shell, no git pathspec magic, ``--`` before paths;
    - reads are not path-checked: scope governs effects;
    - bidirectional-control and zero-width characters are not refused."""
    what = "a scope pattern" if pattern else "a path"
    if not isinstance(path, str) or not path:
        return f"{what} must be a non-empty string"
    if _CONTROL_CHARACTERS.search(path):
        return f"{what} must not contain NUL or control characters"
    if path != path.strip():
        return f"{what} must not start or end with whitespace"
    if "\\" in path:
        return f"{what} must separate segments with '/' only"
    if path.startswith("/"):
        return f"{what} must be relative to the sandbox"
    if any(segment in ("", ".", "..") for segment in path.split("/")):
        return f"{what} must not hold an empty, '.' or '..' segment or end with '/'"
    return None


def path_matches(path: str, patterns: Sequence[str]) -> bool:
    """Whether a canonical path matches any glob (``*`` and ``**`` both cross ``/``), compared
    as exact strings. This alone decides whether a file write is in scope (``file_globs``)."""
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


_GLOB_CHARACTERS: frozenset[str] = frozenset("*?[")


# Past this many optional (all-``*``) segments a protected pattern protects every path: the
# zero-directory forms grow as 2**n, and failing closed is cheaper than enumerating them.
_MAX_OPTIONAL_SEGMENTS: Final = 8


@functools.lru_cache(maxsize=1024)
def _protected_variants(pattern: str) -> tuple[str, ...]:
    """A protected pattern and the forms in which any segment made only of ``*`` (``**``,
    ``***`` …) followed by ``/`` matches no directory, so ``**/.env*`` also protects ``.env`` and
    ``src/**/x`` also protects ``src/x``. Only protection reads patterns this way (it widens what
    is protected); scope globs keep plain matching."""
    parts = pattern.split("/")
    optional = [i for i, part in enumerate(parts[:-1]) if len(part) >= 2 and set(part) == {"*"}]
    if len(optional) > _MAX_OPTIONAL_SEGMENTS:
        return ("*",)
    forms: set[str] = set()
    for mask in range(1 << len(optional)):
        dropped = {index for bit, index in enumerate(optional) if mask >> bit & 1}
        forms.add("/".join(part for i, part in enumerate(parts) if i not in dropped))
    return tuple(sorted(forms))


def _protected_match(path: str, pattern: str) -> bool:
    return any(fnmatch.fnmatchcase(path, form) for form in _protected_variants(pattern))


def file_protected(path: str, patterns: Sequence[str]) -> bool:
    """Whether a **file** claim touches something protected: the path itself, or any directory
    above it (each ``/``-prefix), matches a protected pattern, read with the zero-directory
    forms above. So ``.git/hooks/pre-commit`` is protected by ``**/.git``, ``src/secrets/key`` by
    ``src/**/secrets``, ``keys.d/id`` by ``*.d``, ``src/checks.py/x`` by ``src/checks.py``. Nothing
    else: ``src/main.py`` is not protected by ``**/.env*``, ``*.lock``, ``src/*.lock`` or
    ``tests/**``. Files are what ``write_file`` names, what a host resolves as ``files`` for an
    indirect write, and what :meth:`~slimx_agent.mandate.Mandate.write_verdict` receives."""
    segments = path.split("/")
    candidates = ["/".join(segments[: end + 1]) for end in range(len(segments))]
    return any(
        _protected_match(candidate, pattern) for pattern in patterns for candidate in candidates
    )


def _is_literal(text: str) -> bool:
    return not (_GLOB_CHARACTERS & set(text))


def tree_protected(path: str, patterns: Sequence[str]) -> bool:
    """Whether a **tree** claim (a path that may be a directory whose contents change, such as
    what ``stage_files`` stages) may touch something protected: whether a protected pattern
    could match the path or anything beneath it, failing closed when that cannot be ruled out.

    Split a pattern into its **literal prefix** (the ``/``-separated segments before the first
    segment holding ``*``, ``?`` or ``[``) and the rest. The tree is protected when:

    1. it matches the pattern (read with the zero-directory forms :func:`file_protected` uses);
       or
    2. its segments and the literal prefix agree as far as both go, and either the pattern has a
       glob after its prefix or the two differ in length. That covers a directory above
       everything the pattern protects (``tests`` under ``tests/**``; ``tests`` and
       ``tests/unit`` under ``tests/unit/**``; ``src`` under ``src/checks.py``), anything below a
       literal protected path (``src/checks.py/x``), and a path past the prefix that a glob
       crossing ``/`` might reach (``src/a`` under ``src/*.lock``).

    A pattern whose first segment holds a glob (``**/secrets.*``, ``*.lock``) has an empty
    literal prefix: anything beneath any tree may match it (``src/main.py/.env``), so it
    protects every tree claim. Where the literal prefixes differ the tree is provably
    disjoint."""
    segments = path.split("/")
    for pattern in patterns:
        if _protected_match(path, pattern):
            return True
        parts = pattern.split("/")
        literal: list[str] = []
        for part in parts:
            if _GLOB_CHARACTERS & set(part):
                break
            literal.append(part)
        common = min(len(segments), len(literal))
        if segments[:common] != literal[:common]:
            continue
        if len(literal) < len(parts) or len(segments) != len(literal):
            return True
    return False


def tree_in_scope(path: str, globs: Sequence[str]) -> bool:
    """Whether everything beneath a **tree** claim is in scope. A glob matching the directory
    name proves nothing about its contents, so only two glob shapes count: one made only of
    ``*`` (``**``: the whole working copy), and a fully literal directory followed by ``/`` and
    only ``*`` (``src/**``, ``src/pkg/*``), which covers that directory and every path beneath
    it. Any other tree claim is out of scope and asks; scope is never widened."""
    for glob in globs:
        head, slash, tail = glob.rpartition("/")
        if not slash:
            if set(glob) == {"*"}:
                return True
            continue
        if (
            set(tail) == {"*"}
            and _is_literal(head)
            and (path == head or path.startswith(head + "/"))
        ):
            return True
    return False


def _quoted_argv(command: str) -> list[str] | None:
    """The tokens of ``command`` when it is exactly ``shlex.join`` of them, else ``None``."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    return tokens if tokens and shlex.join(tokens) == command else None


EXACT_COMMAND: Final = "="


def exact_command(argv: Sequence[str]) -> str:
    """The allowed-command entry that admits exactly ``argv`` and nothing appended to it."""
    return EXACT_COMMAND + shlex.join(argv)


def command_allowed(command: str, allowed: Sequence[str], *, settings: Sequence[str] = ()) -> bool:
    """Whether one claimed command line is inside the allowed command prefixes.

    ``"*"`` admits any command (the host's attested isolated runner, not the list, is then the
    boundary). Otherwise a line without shell syntax must start with the tokens of one allowed
    entry; a line with shell syntax (``;``, ``&&``, pipes, substitutions, quotes, globs …) is a
    shell program and only ``"*"`` admits it, because it can chain anything after a prefix —
    except a line that is exactly the shell-quoted form of an argv (``shlex.join``, so every
    special character sits inside single quotes), which is matched by its tokens. An entry that
    starts with ``=`` (:func:`exact_command`) admits exactly its tokens, with nothing appended,
    and only when the action sets nothing around them (``settings``: no added environment, the
    default working directory): the exact invocation.
    """
    if "*" in allowed:
        return True
    if not isinstance(command, str) or not command.strip():
        return False
    if _SHELL_CHARS & set(command):
        # One exception: a line that is exactly the shell-quoted form of an argv (what
        # ``shlex.join`` writes for ``argv`` with a space or quote in an argument). Single
        # quotes disable every expansion, so it runs as those tokens and nothing else.
        quoted = _quoted_argv(command)
        if quoted is None:
            return False
        tokens = quoted
    else:
        tokens = command.split()
    for entry in allowed:
        exact = entry.startswith(EXACT_COMMAND)
        try:
            words = shlex.split(entry[len(EXACT_COMMAND) :] if exact else entry)
        except ValueError:
            continue
        if not words:
            continue
        if exact and tokens == words and not settings:
            return True
        if not exact and tokens[: len(words)] == words:
            return True
    return False


# --------------------------------------------------------------------------- built-in helpers


def _string_paths(arguments: ArgumentMap, key: str) -> list[str]:
    values = arguments[key]
    if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
        raise ClaimError(f"arguments.{key} must be an array of string paths")
    return list(values)


def path_claims(arguments: ArgumentMap) -> ResourceClaims:
    """**File** writes named by the conventional ``path`` (a string) and ``paths``/``new_files``
    (arrays of strings) arguments. Nothing is dropped: a present key whose value is not of that
    shape raises :class:`ClaimError`, which refuses the action as invalid arguments.

    Only these keys are claimed, so a descriptor using this extractor must close its schema
    (``additionalProperties: false``); the catalog refuses one that does not."""
    found: list[str] = []
    if "path" in arguments:
        path = arguments["path"]
        if not isinstance(path, str):
            raise ClaimError("arguments.path must be a string path")
        found.append(path)
    for key in ("paths", "new_files"):
        if key in arguments:
            found.extend(_string_paths(arguments, key))
    return ResourceClaims(writes=tuple(found))


def tree_claims(arguments: ArgumentMap) -> ResourceClaims:
    """**Tree** writes named by a ``paths`` array: each may be a directory whose contents the
    action changes (``stage_files`` stages whole directories). Same strictness as
    :func:`path_claims`."""
    if "paths" not in arguments:
        return ResourceClaims()
    return ResourceClaims(trees=tuple(_string_paths(arguments, "paths")))


def check_command_claims(arguments: ArgumentMap) -> ResourceClaims:
    """``run_check``: one host-allowlisted check command line."""
    command = arguments.get("command")
    return ResourceClaims(commands=(command,) if isinstance(command, str) else ())


RUN_COMMAND_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "argv": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 4096},
            "minItems": 1,
            "maxItems": 64,
        },
        "command": {"type": "string", "minLength": 1, "maxLength": 4096},
        "cwd": {"type": "string", "minLength": 1, "maxLength": 1024},
        "env": {"type": "object", "additionalProperties": {"type": "string"}},
        "wall_seconds": {"type": "integer", "minimum": 1, "maximum": MAX_COMMAND_WALL_SECONDS},
        "network": {"type": "string", "enum": ["none", "fetch"]},
        "apply": {"type": "boolean"},
    },
    "additionalProperties": False,
}


def run_command_profile(arguments: ArgumentMap | None) -> ActionProfile:
    """``run_command``'s effect class, derived from its parameters.

    ``sandbox_compute`` (offline, results only) is L1 and replay-safe: it runs on an immutable
    snapshot. ``working_copy_write`` (offline, file delta applied) is L2; the host checks the
    delta's paths with ``Mandate.write_verdict`` when it applies it — the file rule, because the
    delta lists files. ``cwd`` is a directory but not a claim: it only says where the command
    runs, and what it changes is judged by that delta. ``egress`` (dependency fetch) also claims
    :data:`PACKAGE_REGISTRIES`, which only an explicit mandate scope admits. Unseen arguments are
    the declared ceiling (L2), unestablished.
    """
    if arguments is None:
        return ActionProfile(
            EffectLevel.L2, Idempotency.MANUAL, effect_class=EGRESS, established=False
        )
    argv = arguments.get("argv")
    shown = (
        shlex.join(str(part) for part in argv)
        if isinstance(argv, list)
        else str(arguments.get("command") or "")
    )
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
    # What it sets around its words: an exact allowed command admits none of these.
    env, cwd = arguments.get("env"), arguments.get("cwd")
    settings: tuple[str, ...] = ()
    if isinstance(env, Mapping):
        settings += tuple(f"env {name}" for name in sorted(env))
    if isinstance(cwd, str) and cwd != ".":
        settings += (f"cwd {cwd}",)
    claims = ResourceClaims(
        commands=(shown,),
        destinations=(PACKAGE_REGISTRIES,) if fetch else (),
        command_settings=settings,
    )
    return ActionProfile(level, idempotency, claims, effect, established=bool(shown.strip()))


def run_command_arguments_error(arguments: ArgumentMap) -> str | None:
    """``run_command`` takes exactly one of ``argv`` or ``command``, a working directory inside
    the sandbox (``.`` for its root, otherwise one canonical path: :func:`path_problem`), and an
    environment of plain string names and values.

    Environment policy has one owner: the host's runner contract, which refuses credential and
    loader names (such as ``LD_PRELOAD``). The engine derives the effect class
    (:func:`run_command_profile`) and checks only the shape here; it keeps no denylist."""
    if ("argv" in arguments) == ("command" in arguments):
        return "arguments must name exactly one of argv or command"
    parts = arguments.get("argv") or [arguments.get("command")]
    if any("\x00" in str(part) for part in parts):
        return "arguments must not contain NUL bytes"
    cwd = arguments.get("cwd")
    if cwd is not None and cwd != ".":
        problem = path_problem(cwd)
        if problem is not None:
            return f"arguments.cwd: {problem}"
    env = arguments.get("env")
    if env is not None and not all(
        isinstance(key, str)
        and _ENV_KEY.match(key)
        and isinstance(value, str)
        and "\x00" not in value
        for key, value in env.items()
    ):
        return "arguments.env must map variable names to strings"
    return None
