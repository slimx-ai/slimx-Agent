"""Action descriptors, mandates and the effect-level policy (auto / ask / refuse)."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

from slimx_agent import actions, contracts, policies
from slimx_agent.actions import (
    ActionCatalog,
    ActionDescriptor,
    ActionProfile,
    EffectLevel,
    Idempotency,
    IncompleteDescriptor,
    ResourceClaims,
    schema_error,
)
from slimx_agent.mandate import (
    ASK,
    AUTO,
    REFUSE,
    Budgets,
    Mandate,
    MandateInvalid,
    ResourceScope,
    describe_mandate,
    evaluate,
    level_gate,
    reason_text,
)

L0, L1, L2, L3, L4, L5 = (EffectLevel(n) for n in range(6))
CATALOG = contracts.BUILTIN_ACTIONS
POLICIES = ("manual", "review_checkpoints", "auto_complete", "every_action", None)


def _mandate(**overrides: object) -> Mandate:
    values: dict[str, object] = {
        "brief_digest": "sha256:brief",
        "actor": "member-1",
        "auto_level": L2,
        "grants": frozenset(contracts.GRANTABLE_TOOLS),
        "scope": ResourceScope(
            file_globs=("src/**", "README.md"),
            protected_paths=("tests/**", "src/checks.py"),
            allowed_commands=("pytest", "npm test"),
            destinations=(),
        ),
    }
    values.update(overrides)
    return Mandate(**values)  # type: ignore[arg-type]


def _get(name: str) -> ActionDescriptor:
    descriptor = CATALOG.get(name)
    assert descriptor is not None
    return descriptor


# --------------------------------------------------------------------------- the catalog

# The built-ins whose objective effect level differs from their 0.21.0 plan tier (auto_safe ↔ L0,
# review ↔ L1/L2, hard ↔ L3+ or per-use consent), written out independently of contracts.py.
LEVEL_DIFFERS_FROM_PLAN_TIER: dict[str, tuple[str, EffectLevel]] = {
    "save_evidence": (actions.AUTO_SAFE, L3),
    "create_note": (actions.REVIEW_RECOMMENDED, L3),
    "add_tag": (actions.REVIEW_RECOMMENDED, L3),
    "apply_annotations": (actions.REVIEW_RECOMMENDED, L3),
    "create_work_item": (actions.REVIEW_RECOMMENDED, L3),
    "link_work_item": (actions.REVIEW_RECOMMENDED, L3),
    "promote_to_knowledge": (actions.REVIEW_RECOMMENDED, L3),
    "netops_auto_apply": (actions.REVIEW_RECOMMENDED, L4),
    "code_search": (actions.AUTO_SAFE, L1),
    "code_read": (actions.AUTO_SAFE, L1),
    "stage_files": (actions.AUTO_SAFE, L2),
    "package_patch": (actions.AUTO_SAFE, L2),
    "spawn_run": (actions.AUTO_SAFE, L1),
    "analyze_data": (actions.AUTO_SAFE, L1),
}


def _tier_implies(tier: str, descriptor: ActionDescriptor) -> bool:
    if tier == actions.AUTO_SAFE:
        return descriptor.level == L0
    if tier == actions.REVIEW_RECOMMENDED:
        return descriptor.level in (L1, L2)
    return descriptor.level >= L3 or descriptor.per_use_consent


def test_the_plan_vocabulary_is_0_24_0_and_run_command_is_objective_only():
    assert len(contracts.ALLOWED_STEP_TYPES) == 42
    assert contracts.ACTION_TYPES == (*contracts.ALLOWED_STEP_TYPES, "run_command")
    assert contracts.OBJECTIVE_ONLY_ACTION_TYPES == ("run_command",)
    assert _get("run_command").plan_tier is None
    for name in contracts.ALLOWED_STEP_TYPES:
        assert _get(name).plan_tier in (
            actions.AUTO_SAFE,
            actions.REVIEW_RECOMMENDED,
            actions.HARD_GATED,
        )


def test_every_level_that_differs_from_its_plan_tier_is_recorded():
    differs = {
        name: (_get(name).plan_tier, _get(name).level)
        for name in contracts.ALLOWED_STEP_TYPES
        if not _tier_implies(_get(name).plan_tier or "", _get(name))
    }
    assert differs == LEVEL_DIFFERS_FROM_PLAN_TIER


def test_shared_writes_and_device_changes_always_ask_in_objective_mode():
    mandate = _mandate()
    for name in (
        "save_evidence",
        "create_note",
        "add_tag",
        "apply_annotations",
        "create_work_item",
        "link_work_item",
        "promote_to_knowledge",
        "netops_auto_apply",
        "netops_apply",
        "mcp_call",
    ):
        verdict = evaluate(_get(name), {}, mandate, run_grants=contracts.GRANTABLE_TOOLS)
        assert (verdict.decision, verdict.reason_code) == (ASK, "hard_gate"), name


def _probe_descriptor(**change: object) -> ActionDescriptor:
    base: dict[str, object] = {
        "name": "probe",
        "label": "Probe",
        "family": "test",
        "capability": actions.READ,
        "level": L0,
        "idempotency": Idempotency.REPLAY_SAFE,
    }
    base.update(change)
    return ActionDescriptor(**base)  # type: ignore[arg-type]


def _derive_l2(arguments):
    if arguments is None:
        return ActionProfile(L2, Idempotency.MANUAL, established=False)
    return ActionProfile(L1, Idempotency.MANUAL, ResourceClaims(commands=("pytest",)))


def _schema_with(name: str, schema: dict[str, object]) -> dict[str, object]:
    return {"arguments_schema": {"type": "object", "properties": {name: schema}}}


CLOSED = {"type": "object", "additionalProperties": False}


def _derive_without_writes(arguments):
    """A host profile function that claims established effects but yields no writes."""
    if arguments is None:
        return ActionProfile(L2, Idempotency.MANUAL, established=False)
    return ActionProfile(L2, Idempotency.MANUAL, ResourceClaims(), established=True)


def test_a_derived_profile_missing_a_declared_claim_kind_is_unestablished():
    descriptor = _probe_descriptor(
        name="host_write",
        capability=actions.WRITE,
        level=L2,
        idempotency=Idempotency.MANUAL,
        derive=_derive_without_writes,
        claim_kinds=frozenset({"writes"}),
        arguments_schema=CLOSED,
    )
    ActionCatalog(contracts.GRANTABLE_TOOLS, [descriptor])
    assert descriptor.profile({}).established is False
    verdict = evaluate(descriptor, {}, _mandate(), run_grants=[])
    assert (verdict.decision, verdict.reason_code) == (ASK, "claims_unestablished")
    # Without a declared kind the same profile is established (it claims nothing).
    plain = _probe_descriptor(
        name="host_write", level=L2, idempotency=Idempotency.MANUAL, derive=_derive_without_writes
    )
    assert plain.profile({}).established is True


def test_a_descriptor_that_raises_while_evaluating_is_refused_never_an_abort():
    def broken(arguments):
        raise RuntimeError("extractor bug")

    descriptor = _probe_descriptor(
        claims=broken, claim_kinds=frozenset({"writes"}), arguments_schema=CLOSED
    )
    ActionCatalog(contracts.GRANTABLE_TOOLS, [descriptor])
    verdict = evaluate(descriptor, {}, _mandate(), run_grants=[])
    assert (verdict.decision, verdict.reason_code) == (REFUSE, "descriptor_error")
    assert verdict.mandate_digest == _mandate().digest() and verdict.level == L0
    assert "could not evaluate" in verdict.reason
    # Even a value no descriptor should hold refuses rather than raising.
    odd = _probe_descriptor(level="L2")  # never registrable
    assert evaluate(odd, {}, _mandate(), run_grants=[]).level == L5


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ({"name": "Bad Name"}, "lower-case identifier"),
        ({"label": " "}, "display label"),
        ({"family": ""}, "family"),
        ({"capability": "magic"}, "capability class"),
        ({"level": 2}, "EffectLevel"),
        ({"idempotency": "manual"}, "Idempotency"),
        ({"grant": "root"}, "grant vocabulary"),
        ({"plan_tier": "maybe"}, "plan tier"),
        ({"per_use_consent": True, "level": L2}, "fixed L1 reads only"),
        ({"per_use_consent": True, "level": L1, "derive": _derive_l2}, "fixed L1 reads only"),
        ({"claim_kinds": frozenset({"files"})}, "claim kinds"),
        ({"claim_kinds": frozenset({"writes"})}, "need a source of claims"),
        ({"derive": _derive_l2, "claims": actions.path_claims}, "one source of claims"),
        ({"host_claims": True, "claims": actions.path_claims}, "one source of claims"),
        ({"arguments_schema": {"type": "array"}}, "JSON object"),
        ({"arguments_schema": {"type": "object", "oneOf": []}}, "unsupported keywords: oneOf"),
        (
            {"arguments_schema": {"type": "object", "properties": {"p": {"pattern": "^a"}}}},
            "pattern",
        ),
        (
            {"arguments_schema": {"type": "object", "additionalProperties": 3}},
            "must be a boolean or a schema",
        ),
        (
            {"arguments_schema": {"type": "object", "additionalProperties": {"oneOf": []}}},
            "oneOf",
        ),
        ({"arguments_schema": {"type": ["object", "null"]}}, "JSON object"),
        (
            {"arguments_schema": {"type": "object", "properties": {"p": {"type": ["string"]}}}},
            "one JSON type",
        ),
        ({"plan_tier": actions.REVIEW_RECOMMENDED, "reason": ""}, "approval reason"),
        ({"level": L1, "derive": _derive_l2}, "declared level, unestablished"),
        (
            {
                "derive": lambda a: ActionProfile(L0, Idempotency.MANUAL),
            },
            "declared level, unestablished",
        ),
        ({"derive": lambda a: 1 / 0}, "declared level, unestablished"),
        (_schema_with("p", {"type": "string", "minLength": "x"}), "minLength (must be a non-neg"),
        (_schema_with("p", {"type": "string", "maxLength": True}), "maxLength (must be a non-neg"),
        (_schema_with("a", {"type": "array", "maxItems": -1}), "maxItems (must be a non-neg"),
        (_schema_with("a", {"type": "array", "minItems": 1.5}), "minItems (must be a non-neg"),
        (_schema_with("n", {"type": "integer", "maximum": "5"}), "maximum (must be a finite"),
        (_schema_with("n", {"type": "number", "minimum": float("nan")}), "minimum (must be a fin"),
        (_schema_with("n", {"type": "number", "description": 3}), "description (must be a str"),
    ],
)
def test_an_incomplete_descriptor_can_never_be_registered(change, needle):
    catalog = ActionCatalog(contracts.GRANTABLE_TOOLS)
    with pytest.raises(IncompleteDescriptor) as caught:
        catalog.register(_probe_descriptor(**change))
    assert needle in str(caught.value)
    assert catalog.names == ()


def test_a_host_extends_the_catalog_without_duplicates():
    extra = _probe_descriptor(name="read_sandbox_file")
    extended = CATALOG.extended([extra])
    assert extended.names[-1] == "read_sandbox_file"
    assert CATALOG.get("read_sandbox_file") is None
    assert extended.plan_names == contracts.ALLOWED_STEP_TYPES
    with pytest.raises(ValueError, match="already registered"):
        extended.register(extra)


@pytest.mark.parametrize(
    ("schema", "value", "needle"),
    [
        (
            {"type": "object", "properties": {"n": {"type": "integer", "maximum": 5}}},
            {"n": 6},
            "at most 5",
        ),
        (
            {"type": "object", "properties": {"s": {"type": "string", "maxLength": 3}}},
            {"s": "abcd"},
            "too long",
        ),
        ({"type": "object", "properties": {"e": {"enum": [1, 2]}}}, {"e": True}, "one of"),
        (
            {"type": "object", "properties": {"a": {"type": "array", "maxItems": 1}}},
            {"a": [1, 2]},
            "at most 1",
        ),
        ({"type": "object", "const": 1}, {}, "unsupported keywords: const"),
        ({"type": "object", "required": "a"}, {}, "required (must be an array of names)"),
        ({"type": "object", "properties": {"a": 1}}, {}, "each must be a schema"),
        ({"type": "object", "properties": []}, {}, "properties (must be an object)"),
        ({"type": "object", "items": 1}, {}, "items (must be a schema)"),
        ({"type": "object", "enum": "x"}, {}, "enum (must be an array)"),
        ({"type": "object", "required": ["a"]}, {}, "x.a is required"),
        ({"type": "number"}, False, "must be number"),
    ],
)
def test_the_schema_subset_enforces_or_refuses_every_keyword(schema, value, needle):
    problem = schema_error(schema, value, "x")
    assert problem is not None and needle in problem


def test_the_schema_subset_accepts_matching_values():
    assert schema_error({"type": "number"}, 1.5, "x") is None
    assert (
        schema_error({"type": "object", "properties": {"e": {"enum": [True]}}}, {"e": True}, "x")
        is None
    )
    assert (
        schema_error({"type": "object", "properties": {"a": {"type": "string"}}}, {"b": 1}, "x")
        is None
    )


@pytest.mark.parametrize(
    ("arguments", "effect", "level", "idempotency", "destinations"),
    [
        ({"argv": ["pytest", "-q"]}, actions.SANDBOX_COMPUTE, L1, Idempotency.REPLAY_SAFE, ()),
        (
            {"argv": ["ruff", "format", "."], "apply": True},
            actions.WORKING_COPY_WRITE,
            L2,
            Idempotency.MANUAL,
            (),
        ),
        (
            {"command": "npm ci", "network": "fetch"},
            actions.EGRESS,
            L1,
            Idempotency.MANUAL,
            (actions.PACKAGE_REGISTRIES,),
        ),
    ],
)
def test_run_command_derives_its_effect_class_from_its_parameters(
    arguments, effect, level, idempotency, destinations
):
    profile = _get("run_command").profile(arguments)
    assert (profile.effect_class, profile.level, profile.idempotency) == (
        effect,
        level,
        idempotency,
    )
    assert profile.claims.destinations == destinations
    assert profile.established


def test_unseen_run_command_arguments_are_its_unestablished_ceiling():
    ceiling = _get("run_command").profile(None)
    assert (ceiling.level, ceiling.established, ceiling.effect_class) == (L2, False, actions.EGRESS)


@pytest.mark.parametrize(
    ("arguments", "needle"),
    [
        ({}, "exactly one of argv or command"),
        ({"argv": ["a"], "command": "a"}, "exactly one of argv or command"),
        ({"argv": []}, "at least 1 items"),
        ({"argv": [""]}, "too short"),
        ({"argv": ["a"], "network": "everywhere"}, "one of"),
        ({"argv": ["a"], "apply": "yes"}, "must be boolean"),
        ({"argv": ["a"], "wall_seconds": 0}, "at least 1"),
        ({"argv": ["a"], "wall_seconds": 10**12}, "at most 1800"),
        ({"argv": ["a"], "wall_seconds": True}, "must be integer"),
        ({"argv": ["a"], "sudo": True}, "not an accepted argument"),
        ({"argv": ["a\x00b"]}, "NUL"),
        ({"argv": ["a"], "cwd": "/"}, "relative to the sandbox"),
        ({"argv": ["a"], "cwd": "../../.."}, "'..' segment"),
        ({"argv": ["a"], "cwd": "src/"}, "end with '/'"),
        ({"argv": ["a"], "cwd": " src"}, "whitespace"),
        ({"argv": ["a"], "env": {"LD PRELOAD": "x"}}, "variable names"),
        ({"argv": ["a"], "env": {"A": 1}}, "arguments.env.A must be string"),
        (["argv"], "must be object"),
    ],
)
def test_run_command_arguments_are_checked(arguments, needle):
    problem = _get("run_command").check_arguments(arguments)
    assert problem is not None and needle in problem


def test_run_command_accepts_a_working_directory_and_plain_environment():
    assert _get("run_command").check_arguments({"argv": ["pytest"], "cwd": "."}) is None
    assert (
        _get("run_command").check_arguments({"argv": ["pytest"], "cwd": "pkg", "env": {"CI": "1"}})
        is None
    )


# Spellings a filesystem, a shell or a normalizer could read as another file than the string the
# matcher sees: every one is refused, never rewritten.
NON_CANONICAL_PATHS = [
    " src/secret",
    "src/secret ",
    "\tsrc/a.py",
    "src/a.py\n",
    " src/a.py",
    "src/a.py　",
    "src\\a.py",
    "src\\..\\secret",
    "/etc/passwd",
    "/src/a.py",
    "./src/a.py",
    "src/./a.py",
    "src/../secret",
    "a/../../x",
    "../x",
    "..",
    ".",
    "src//a.py",
    "src/",
    "",
    "a\x00b",
    "a\x1bb",
    "a\x7fb",
    "a\x85b",
]
# Canonical spellings, matched as exact strings. Unicode look-alikes of "/" and "." are ordinary
# characters to the matcher and to POSIX, so they need no rule of their own.
CANONICAL_PATHS = [
    "src/a.py",
    "README.md",
    "src/ a.py",
    "a b/c.py",
    "src/.hidden",
    "src/a..py",
    "...",
    "src／secret",
    "src∕secret",
    "․․/x",
]


@pytest.mark.parametrize("path", NON_CANONICAL_PATHS)
def test_a_path_spelling_that_is_not_canonical_is_refused(path):
    assert actions.path_problem(path) is not None
    assert actions.path_problem(path, pattern=True) is not None


@pytest.mark.parametrize("path", [3, None, b"src/a.py"])
def test_a_path_must_be_a_string(path):
    assert actions.path_problem(path) == "a path must be a non-empty string"


@pytest.mark.parametrize("path", CANONICAL_PATHS)
def test_a_canonical_path_is_accepted_as_it_is(path):
    assert actions.path_problem(path) is None


_PATH_TAKING = [
    ("write_file", lambda p: {"path": p}),
    ("write_file", lambda p: {"path": "src/a.py", "new_files": [p]}),
    ("stage_files", lambda p: {"paths": ["src/a.py", p]}),
    ("run_command", lambda p: {"argv": ["pytest"], "cwd": p}),
]


@pytest.mark.parametrize("path", [p for p in NON_CANONICAL_PATHS if p not in ("", ".")])
@pytest.mark.parametrize(("name", "build"), _PATH_TAKING)
def test_every_argument_that_names_a_path_refuses_a_non_canonical_spelling(name, build, path):
    whole = _mandate(scope=ResourceScope(file_globs=("**",), allowed_commands=("*",)))
    verdict = evaluate(_get(name), build(path), whole, run_grants=contracts.GRANTABLE_TOOLS)
    assert (verdict.decision, verdict.reason_code) == (REFUSE, "invalid_arguments")


def test_cwd_may_name_the_sandbox_root():
    whole = _mandate(scope=ResourceScope(file_globs=("**",), allowed_commands=("*",)))
    arguments = {"argv": ["pytest"], "cwd": "."}
    verdict = evaluate(_get("run_command"), arguments, whole, run_grants=contracts.GRANTABLE_TOOLS)
    assert verdict.decision == AUTO


@pytest.mark.parametrize("path", NON_CANONICAL_PATHS)
def test_host_resolved_claims_naming_a_non_canonical_path_are_refused(path):
    whole = _mandate(scope=ResourceScope(file_globs=("**",)))
    verdict = evaluate(
        _get("apply_patch_sandbox"),
        {"proposal_step_id": "p1"},
        whole,
        run_grants=contracts.GRANTABLE_TOOLS,
        resolved_claims=ResourceClaims(writes=("src/a.py", path)),
    )
    assert (verdict.decision, verdict.reason_code) == (REFUSE, "invalid_claims")
    assert "exact" in verdict.reason


@pytest.mark.parametrize("path", NON_CANONICAL_PATHS)
def test_a_file_delta_with_a_non_canonical_path_is_never_in_scope(path):
    whole = _mandate(scope=ResourceScope(file_globs=("**",)))
    assert whole.write_verdict(["src/a.py", path]) == "out_of_scope"


@pytest.mark.parametrize("pattern", ["./tests/**", "/src/**", "src\\**", " src/**", "src/", ""])
def test_scope_patterns_must_be_canonical_or_a_protected_path_could_protect_nothing(pattern):
    with pytest.raises(MandateInvalid, match="scope pattern"):
        ResourceScope(protected_paths=(pattern,))
    with pytest.raises(MandateInvalid, match="scope pattern"):
        ResourceScope(file_globs=(pattern,))


def test_unicode_look_alikes_are_ordinary_characters_matched_exactly():
    scoped = _mandate(scope=ResourceScope(file_globs=("src/**",)))
    for look_alike in ("src／secret", "src∕secret"):
        # A root-level file whose name contains a look-alike: outside src/**, so it asks.
        verdict = evaluate(_get("write_file"), {"path": look_alike}, scoped, run_grants=[])
        assert verdict.reason_code == "out_of_scope"


@pytest.mark.parametrize(
    ("command", "allowed", "admitted"),
    [
        ("pytest -q", ("pytest",), True),
        ("npm test -- x", ("npm test",), True),
        ("npm install", ("npm test",), False),
        ("pytest; rm -rf /", ("pytest",), False),
        ("pytest && make", ("pytest",), False),
        ("pytest $(whoami)", ("pytest",), False),
        # Exactly the shell-quoted form of an argv: matched by its tokens (single quotes disable
        # every expansion); anything else with shell syntax still needs the wildcard.
        ("pytest -k 'a or b'", ("pytest",), True),
        ('pytest -k "a or b"', ("pytest",), False),
        ("pytest -k 'a' ; rm x", ("pytest",), False),
        ("rm -rf /", ("pytest",), False),
        ("", ("pytest",), False),
        ("make && make test", ("*",), True),
        ("pytest", ("'unbalanced",), False),
    ],
)
def test_command_claims_match_argv_prefixes_and_shell_needs_the_wildcard(
    command, allowed, admitted
):
    assert actions.command_allowed(command, allowed) is admitted


def test_path_claims_read_the_conventional_arguments():
    claims = actions.path_claims({"path": "a", "paths": ["b"], "new_files": ["c"]})
    assert claims == ResourceClaims(writes=("a", "b", "c"))
    assert claims.lacks({"commands"}) and not claims.lacks({"writes"})
    assert actions.path_claims({"other": 1}) == ResourceClaims()


@pytest.mark.parametrize(
    "arguments",
    [
        {"path": "src/a.py", "paths": ["src/b.py", 5]},
        {"paths": "src/b.py"},
        {"new_files": [None]},
        {"path": None},
        {"path": ["src/a.py"]},
    ],
)
def test_path_claims_never_drop_what_they_cannot_read(arguments):
    with pytest.raises(actions.ClaimError):
        actions.path_claims(arguments)
    # Evaluated with untyped positions (which the catalog would not register): still refused.
    loose = {
        "type": "object",
        "properties": {"path": {}, "paths": {}, "new_files": {}},
        "additionalProperties": False,
    }
    descriptor = _probe_descriptor(
        name="host_write",
        capability=actions.WRITE,
        level=L2,
        idempotency=Idempotency.MANUAL,
        claims=actions.path_claims,
        claim_kinds=frozenset({"writes"}),
        arguments_schema=loose,
    )
    with pytest.raises(IncompleteDescriptor, match="every depth"):
        ActionCatalog(contracts.GRANTABLE_TOOLS, [descriptor])
    whole = _mandate(scope=ResourceScope(file_globs=("**",)))
    verdict = evaluate(descriptor, arguments, whole, run_grants=[])
    assert (verdict.decision, verdict.reason_code) == (REFUSE, "invalid_arguments")


def test_a_descriptor_that_claims_from_its_arguments_must_close_its_schema():
    for source in ({"claims": actions.path_claims}, {"derive": _derive_without_writes}):
        with pytest.raises(IncompleteDescriptor, match="close its schema"):
            ActionCatalog(
                contracts.GRANTABLE_TOOLS,
                [_probe_descriptor(level=L2, idempotency=Idempotency.MANUAL, **source)],
            )
    # Host-resolved claims do not come from the arguments: no such requirement.
    ActionCatalog(contracts.GRANTABLE_TOOLS, [_probe_descriptor(host_claims=True)])


_PATH_ONLY = {"path": {"type": "string"}}


@pytest.mark.parametrize(
    ("properties", "open_position"),
    [
        ({**_PATH_ONLY, "opts": {"type": "object"}}, "arguments.opts"),
        ({**_PATH_ONLY, "meta": {}}, "arguments.meta"),
        ({**_PATH_ONLY, "paths": {"type": "array"}}, "arguments.paths[]"),
        (
            {**_PATH_ONLY, "paths": {"type": "array", "items": {"type": "object"}}},
            "arguments.paths[]",
        ),
        (
            {**_PATH_ONLY, "env": {"type": "object", "additionalProperties": {"type": "object"}}},
            "arguments.env.*",
        ),
        (
            {
                **_PATH_ONLY,
                "opts": {
                    "type": "object",
                    "properties": {"inner": {"type": "object"}},
                    "additionalProperties": False,
                },
            },
            "arguments.opts.inner",
        ),
    ],
)
def test_a_claims_descriptor_must_close_its_schema_at_every_depth(properties, open_position):
    schema = {"type": "object", "properties": properties, "additionalProperties": False}
    assert open_position in actions.open_schema_positions(schema)
    descriptor = _probe_descriptor(
        level=L2,
        idempotency=Idempotency.MANUAL,
        claims=actions.path_claims,
        claim_kinds=frozenset({"writes"}),
        arguments_schema=schema,
    )
    with pytest.raises(IncompleteDescriptor, match="every depth") as caught:
        ActionCatalog(contracts.GRANTABLE_TOOLS, [descriptor])
    assert open_position in str(caught.value)


def test_closed_nesting_and_a_map_of_strings_register_and_every_builtin_still_registers():
    schema = {
        "type": "object",
        "properties": {
            **_PATH_ONLY,
            "opts": {
                "type": "object",
                "properties": {"dest": {"type": "string"}},
                "additionalProperties": False,
            },
            "env": {"type": "object", "additionalProperties": {"type": "string"}},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": False,
    }
    assert actions.open_schema_positions(schema) == []
    ActionCatalog(
        contracts.GRANTABLE_TOOLS,
        [
            _probe_descriptor(
                level=L2,
                idempotency=Idempotency.MANUAL,
                claims=actions.path_claims,
                claim_kinds=frozenset({"writes"}),
                arguments_schema=schema,
            )
        ],
    )
    rebuilt = ActionCatalog(contracts.GRANTABLE_TOOLS, contracts.BUILTIN_ACTIONS.descriptors)
    assert rebuilt.names == contracts.BUILTIN_ACTIONS.names
    # A schema for a map's values is enforced, not only accepted.
    assert schema_error(schema, {"env": {"A": 1}}, "arguments") == "arguments.env.A must be string"
    assert schema_error(schema, {"env": {"A": "1"}}, "arguments") is None
    run_command = _get("run_command")
    assert run_command.check_arguments({"argv": ["pytest"], "env": {"A": 1}}) is not None


def test_action_digests_distinguish_unseen_from_empty_arguments():
    assert actions.action_digest("x", None) != actions.action_digest("x", {})
    assert actions.action_digest("x", {"a": 1}) == actions.action_digest("x", {"a": 1})


# --------------------------------------------------------------------------- the policy


def test_an_in_scope_write_at_the_automatic_level_is_admitted_with_both_digests():
    arguments = {"path": "src/app.py", "content": "x"}
    mandate = _mandate()
    verdict = evaluate(_get("write_file"), arguments, mandate, run_grants=[])
    assert (verdict.decision, verdict.reason_code) == (AUTO, "admitted")
    assert verdict.idempotency == Idempotency.IDEMPOTENCY_KEYED
    assert verdict.mandate_digest == mandate.digest()
    assert verdict.action_digest == actions.action_digest("write_file", arguments)
    assert "delegated authority" in verdict.reason


@pytest.mark.parametrize(
    ("name", "arguments", "code"),
    [
        ("write_file", {"path": "tests/test_app.py"}, "protected_path"),
        ("write_file", {"path": "src/checks.py"}, "protected_path"),
        ("write_file", {"path": "src/a.py", "new_files": ["tests/x.py"]}, "protected_path"),
        ("write_file", {"path": "docs/x.md"}, "out_of_scope"),
        ("write_file", None, "claims_unestablished"),
        ("stage_files", {"paths": ["tests/t.py"]}, "protected_path"),
        ("stage_files", None, "claims_unestablished"),
        ("apply_patch_sandbox", {}, "claims_unestablished"),
        ("run_check", {"command": "make"}, "command_not_in_scope"),
        ("run_check", None, "claims_unestablished"),
        ("run_command", {"argv": ["npm", "install"]}, "command_not_in_scope"),
        ("run_command", {"command": "pytest; rm -rf /"}, "command_not_in_scope"),
        ("run_command", {"argv": ["pytest"], "network": "fetch"}, "destination_not_in_scope"),
        ("run_command", None, "claims_unestablished"),
        ("web_search", {"query": "x"}, "consent_required"),
        ("mcp_call", {}, "hard_gate"),
        ("plugin_tool", {}, "hard_gate"),
    ],
)
def test_out_of_scope_unestablished_or_hard_gated_actions_ask(name, arguments, code):
    verdict = evaluate(_get(name), arguments, _mandate(), run_grants=contracts.GRANTABLE_TOOLS)
    assert (verdict.decision, verdict.reason_code) == (ASK, code)
    assert reason_text(code) == verdict.reason != code


def test_an_indirect_write_is_checked_against_the_claims_the_host_resolves():
    patch = _get("apply_patch_sandbox")
    grants = contracts.GRANTABLE_TOOLS
    inside = ResourceClaims(writes=("src/a.py",))
    protected = ResourceClaims(writes=("src/a.py", "tests/t.py"))
    empty = ResourceClaims()
    assert (
        evaluate(patch, {}, _mandate(), run_grants=grants, resolved_claims=inside).decision == AUTO
    )
    assert (
        evaluate(patch, {}, _mandate(), run_grants=grants, resolved_claims=protected).reason_code
        == "protected_path"
    )
    assert (
        evaluate(patch, {}, _mandate(), run_grants=grants, resolved_claims=empty).reason_code
        == "claims_unestablished"
    )
    assert (
        evaluate(patch, None, _mandate(), run_grants=grants, resolved_claims=inside).reason_code
        == "claims_unestablished"
    )
    assert (
        evaluate(patch, {"x": 1}, _mandate(), run_grants=grants, resolved_claims=inside).reason_code
        == "invalid_arguments"
    )


def test_the_action_digest_of_an_indirect_write_covers_the_resolved_claims():
    patch = _get("apply_patch_sandbox")
    grants = contracts.GRANTABLE_TOOLS
    arguments = {"proposal_step_id": "p1"}
    digests = {
        evaluate(
            patch, arguments, _mandate(), run_grants=grants, resolved_claims=claims
        ).action_digest
        for claims in (
            None,
            ResourceClaims(),
            ResourceClaims(writes=("src/a.py",)),
            ResourceClaims(writes=("tests/test_x.py",)),
        )
    }
    assert len(digests) == 4
    # Order does not matter; an ordinary action's digest is over its type and arguments only.
    assert actions.action_digest(
        "x", {}, host_claims=True, resolved=ResourceClaims(writes=("b", "a"))
    ) == actions.action_digest(
        "x", {}, host_claims=True, resolved=ResourceClaims(writes=("a", "b"))
    )
    write = evaluate(_get("write_file"), {"path": "src/a.py"}, _mandate(), run_grants=grants)
    assert write.action_digest == actions.action_digest("write_file", {"path": "src/a.py"})


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("write_file", {"file_path": "tests/t.py"}),
        ("write_file", {"path": "src/a.py", "target": "tests/t.py"}),
        ("stage_files", {}),
        ("run_check", {"cmd": "pytest"}),
        ("run_command", {"argv": ["pytest"], "command": "x"}),
        ("run_command", {"argv": ["pytest"], "cwd": "../../etc"}),
        ("run_command", {"argv": ["pytest"], "apply": "yes"}),
        ("run_command", {"argv": ["pytest"], "sudo": True}),
        ("apply_patch_sandbox", {"x": 1}),
    ],
)
def test_visible_invalid_arguments_are_refused_for_every_descriptor_before_any_ask(name, arguments):
    for auto_level, policy in itertools.product([None, L0, L2], POLICIES):
        mandate = _mandate(auto_level=auto_level).effective(policy)
        verdict = evaluate(
            _get(name),
            arguments,
            mandate,
            run_grants=contracts.GRANTABLE_TOOLS,
            resolved_claims=ResourceClaims(writes=("src/a.py",)),
        )
        assert (verdict.decision, verdict.reason_code) == (REFUSE, "invalid_arguments")


def test_invalid_arguments_are_refused_even_for_a_hard_gated_action():
    strict = {"type": "object", "additionalProperties": False}
    hard = _probe_descriptor(level=L4, capability=actions.EXTERNAL, arguments_schema=strict)
    assert evaluate(hard, {"x": 1}, _mandate(), run_grants=[]).reason_code == "invalid_arguments"
    assert evaluate(hard, {}, _mandate(), run_grants=[]).reason_code == "hard_gate"
    not_an_object = evaluate(_get("model_call"), ["x"], _mandate(), run_grants=[])  # type: ignore[arg-type]
    assert not_an_object.reason_code == "invalid_arguments"


def test_a_missing_grant_is_refused_and_approval_cannot_supply_it():
    descriptor = _get("run_command")
    run_only = evaluate(
        descriptor, {"argv": ["pytest"]}, _mandate(grants=frozenset()), run_grants=["code_write"]
    )
    mandate_only = evaluate(descriptor, {"argv": ["pytest"]}, _mandate(), run_grants=[])
    unseen = evaluate(descriptor, None, _mandate(), run_grants=[])
    assert run_only.decision == mandate_only.decision == unseen.decision == REFUSE
    assert run_only.reason_code == "grant_missing"


def test_invalid_arguments_of_an_action_that_claims_nothing_are_refused():
    verdict = evaluate(
        _probe_descriptor(arguments_schema={"type": "object", "additionalProperties": False}),
        {"x": 1},
        _mandate(),
        run_grants=[],
    )
    assert (verdict.decision, verdict.reason_code) == (REFUSE, "invalid_arguments")


def test_consent_counts_only_at_the_descriptor_s_fixed_l1():
    search = _get("web_search")
    consented = _mandate(consented=frozenset({"web_search"}))
    assert evaluate(search, {}, consented, run_grants=["web_search"]).decision == AUTO
    assert (
        evaluate(search, {}, consented.effective("manual"), run_grants=["web_search"]).reason_code
        == "above_level"
    )


def test_review_marks_and_the_strict_policy():
    model = _get("model_call")
    marked = _mandate(honor_review_marks=True)
    assert evaluate(model, {}, marked, run_grants=[], review_mark=True).reason_code == "review_mark"
    assert evaluate(model, {}, _mandate(), run_grants=[], review_mark=True).decision == AUTO
    strict = _mandate(auto_level=None)
    assert evaluate(model, {}, strict, run_grants=[]).reason_code == "every_action"
    manual = _mandate(auto_level=L0)
    write = evaluate(_get("write_file"), {"path": "src/a"}, manual, run_grants=[])
    assert write.reason_code == "above_level"


@pytest.mark.parametrize(
    ("mandate_level", "policy", "effective", "marks"),
    [
        (L2, "auto_complete", L2, False),
        (L2, "manual", L0, True),
        (L2, "review_checkpoints", L0, True),
        (L2, "every_action", None, True),
        (L2, None, L0, True),
        (L2, "unknown", L0, True),
        (L1, "auto_complete", L1, False),
        (None, "auto_complete", None, False),
    ],
)
def test_the_stored_policy_caps_the_mandate(mandate_level, policy, effective, marks):
    capped = _mandate(auto_level=mandate_level).effective(policy)
    assert capped.auto_level == effective
    assert capped.honor_review_marks is marks


@pytest.mark.parametrize("auto_level", [None, L0, L1, L2])
@pytest.mark.parametrize("level", list(EffectLevel))
def test_the_level_gate_never_admits_l3_or_above(auto_level, level):
    for per_use, consented, mark in itertools.product([False, True], repeat=3):
        code = level_gate(
            level,
            auto_level=auto_level,
            per_use_consent=per_use,
            consented=consented,
            review_mark=mark,
        )
        if level >= L3:
            assert code == "hard_gate"
        if code is None:
            assert auto_level is not None and level <= auto_level and not mark


def test_plan_policies_map_onto_automatic_levels():
    assert policies.policy_auto_level("manual") == (L0, True)
    assert policies.policy_auto_level("review_checkpoints") == (L0, True)
    assert policies.policy_auto_level("auto_complete") == (L2, False)
    assert policies.policy_auto_level("every_action") == (None, True)
    assert policies.policy_auto_level("anything-else") == (L0, True)


def test_an_unknown_classification_keeps_its_0_21_0_meaning():
    assert policies.requires_stop("auto_complete", "mystery", True) is False
    assert policies.requires_stop("manual", "mystery", True) is True
    assert policies.requires_stop("manual", "mystery", False) is False
    assert policies.requires_stop("every_action", "mystery", False) is True


def test_plan_classification_ignores_arguments_and_effect_levels():
    for arguments in (None, {"path": "tests/x"}, {"argv": ["rm", "-rf", "."], "apply": True}):
        step = SimpleNamespace(type="run_command", requires_approval=False, arguments=arguments)
        assert policies.classify_step(step) == (  # type: ignore[arg-type]
            policies.REVIEW_RECOMMENDED,
            "Unrecognized step type 'run_command' — review before it runs.",
        )
        note = SimpleNamespace(type="create_note", requires_approval=False, arguments=arguments)
        assert policies.classify_step(note)[0] == policies.REVIEW_RECOMMENDED  # type: ignore[arg-type]
    assert policies.required_grant("run_command") is None


# --------------------------------------------------------------------------- the oracle

# name -> (claimed writes, in scope, every path canonical)
_WRITES = {
    "none": ((), True, True),
    "in": (("src/a.py",), True, True),
    "out": (("docs/a.md",), False, True),
    "protected": (("src/checks.py",), False, True),
    "escape": (("../x",), False, False),
    "spaced": ((" src/a.py",), False, False),
}
_COMMANDS = {
    "none": ((), True),
    "ok": (("pytest -q",), True),
    "shell": (("pytest; rm -rf /",), False),
}
_DESTINATIONS = {"in": (("reg",), True), "out": (("elsewhere",), False)}
_POLICY_LEVEL = {
    "manual": 0,
    "review_checkpoints": 0,
    "auto_complete": 2,
    "every_action": None,
    None: 0,
}
_POLICY_MARKS = {
    "manual": True,
    "review_checkpoints": True,
    "auto_complete": False,
    "every_action": True,
    None: True,
}


def _oracle(
    level,
    auto_level,
    policy,
    grant_held,
    per_use,
    consented,
    mark,
    honor,
    visibility,
    in_scope,
    canonical,
):
    """The policy as specified, written independently of mandate.evaluate."""
    if not grant_held:
        return REFUSE
    if visibility == "invalid":
        return REFUSE  # visible arguments that do not match: refused before any ask
    if visibility == "visible" and not canonical:
        return REFUSE  # a file named in a form other than its exact canonical one
    if level >= 3:
        return ASK
    if visibility != "visible":
        return ASK  # the descriptor declares claims: unseen arguments cannot establish them
    if not in_scope:
        return ASK
    if per_use and not consented:
        return ASK
    policy_level = _POLICY_LEVEL[policy]
    effective = (
        None if auto_level is None or policy_level is None else min(auto_level, policy_level)
    )
    if effective is None or level > effective:
        return ASK
    if mark and (honor or _POLICY_MARKS[policy]):
        return ASK
    return AUTO


def test_the_policy_matches_an_independent_oracle_over_the_whole_space():
    schema = {
        "type": "object",
        "properties": {"k": {"type": "integer"}},
        "additionalProperties": False,
    }
    arguments = {"visible": {"k": 1}, "invisible": None, "invalid": {"k": "x"}}
    scope = ResourceScope(
        file_globs=("src/**",),
        protected_paths=("src/checks.py",),
        allowed_commands=("pytest",),
        destinations=("reg",),
    )
    mandates = {
        key: Mandate(
            brief_digest="b",
            actor="a",
            auto_level=key[0],
            grants=frozenset({"code_write"}) if key[2] else frozenset(),
            scope=scope,
            consented=frozenset({"probe"}) if key[3] else frozenset(),
            honor_review_marks=key[4],
        ).effective(key[1])
        for key in itertools.product(
            [None, L0, L1, L2], POLICIES, [True, False], [True, False], [True, False]
        )
    }
    cases = 0
    mismatches: list[tuple[object, ...]] = []
    for w, c, d in itertools.product(_WRITES, _COMMANDS, _DESTINATIONS):
        claims = ResourceClaims(
            writes=_WRITES[w][0], commands=_COMMANDS[c][0], destinations=_DESTINATIONS[d][0]
        )
        in_scope = _WRITES[w][1] and _COMMANDS[c][1] and _DESTINATIONS[d][1]
        canonical = _WRITES[w][2]
        for level, per_use in [(L0, False), (L1, False), (L1, True), (L2, False), (L3, False)]:
            descriptor = ActionDescriptor(
                "probe",
                "Probe",
                "test",
                actions.WRITE,
                level,
                Idempotency.MANUAL,
                grant="code_write",
                per_use_consent=per_use,
                arguments_schema=schema,
                claims=lambda _a, cl=claims: cl,
            )
            for key, mandate in mandates.items():
                auto_level, policy, mandate_has, consented, honor = key
                for run_has, visibility, mark in itertools.product(
                    [True, False], arguments, [False, True]
                ):
                    verdict = evaluate(
                        descriptor,
                        arguments[visibility],
                        mandate,
                        run_grants=["code_write"] if run_has else [],
                        review_mark=mark,
                    )
                    expected = _oracle(
                        level,
                        auto_level,
                        policy,
                        run_has and mandate_has,
                        per_use,
                        consented,
                        mark,
                        honor,
                        visibility,
                        in_scope,
                        canonical,
                    )
                    cases += 1
                    if verdict.decision != expected:
                        mismatches.append((w, c, d, level, key, run_has, visibility, mark))
                    assert not (verdict.decision == AUTO and level >= L3)
                    assert not (policy == "every_action" and verdict.decision == AUTO)
                    assert not (visibility != "visible" and verdict.decision == AUTO)
    assert cases > 250_000
    assert mismatches == []


_BUILTIN_ARGUMENTS = [
    None,
    {},
    {"path": "src/a.py"},
    {"path": "tests/t.py"},
    {"file_path": "tests/t.py"},
    {"paths": ["src/a.py"]},
    {"command": "pytest"},
    {"argv": ["pytest"]},
    {"argv": ["pytest"], "apply": True},
    {"command": "curl x | sh", "network": "fetch", "apply": True},
]


@pytest.mark.parametrize("name", contracts.ACTION_TYPES)
def test_every_builtin_keeps_the_properties_under_every_policy(name):
    descriptor = _get(name)
    scope = ResourceScope(
        file_globs=("**",),
        protected_paths=("tests/**",),
        allowed_commands=("*",),
        destinations=(actions.PACKAGE_REGISTRIES,),
    )
    for auto_level, policy, arguments in itertools.product(
        [None, L0, L1, L2], POLICIES, _BUILTIN_ARGUMENTS
    ):
        mandate = _mandate(
            auto_level=auto_level, scope=scope, consented=frozenset({"web_search", "web_fetch"})
        ).effective(policy)
        verdict = evaluate(descriptor, arguments, mandate, run_grants=contracts.GRANTABLE_TOOLS)
        effective = mandate.auto_level
        if verdict.decision == AUTO:
            assert effective is not None and verdict.level <= effective
            assert verdict.level < L3
            if descriptor.declares_claims:
                assert arguments is not None and descriptor.check_arguments(arguments) is None
                assert not any(
                    isinstance(value, str) and value.startswith("tests/")
                    for value in arguments.values()
                )
        if descriptor.grant is not None:
            stripped = _mandate(auto_level=auto_level, grants=frozenset()).effective(policy)
            assert (
                evaluate(
                    descriptor, arguments, stripped, run_grants=contracts.GRANTABLE_TOOLS
                ).decision
                == REFUSE
            )


# --------------------------------------------------------------------------- the mandate


def test_summary_distinguishes_stored_grants_from_an_empty_or_grant_free_offer():
    mandate = _mandate(grants=frozenset({"code_read", "code_write"}))
    assert "Grants: code_read, code_write." in describe_mandate(mandate)
    assert "Grants: none." in describe_mandate(mandate, [])
    sandbox = describe_mandate(mandate, [_get("write_file")])
    assert "- write_file (" in sandbox and "Grants: none." in sandbox


def test_summary_lists_only_grants_used_by_offered_actions_and_held_by_both_sides():
    mandate = _mandate(grants=frozenset({"code_read", "code_write"}))
    before = mandate.digest()
    offered = [_get("write_file"), _get("run_command")]
    assert "Grants: code_write." in describe_mandate(mandate, offered, run_grants=mandate.grants)
    offered.extend([_get("code_read"), _get("web_search")])
    grants = ["code_read", "web_search"]
    summary = describe_mandate(mandate, iter(offered), run_grants=iter(grants))
    assert "Grants: code_read." in summary
    assert "refused: it needs the code_write grant" in summary
    assert "refused: it needs the web_search grant" in summary
    assert describe_mandate(mandate, offered, run_grants=iter(mandate.grants)) == describe_mandate(
        mandate, offered
    )
    assert mandate.digest() == before


def test_the_digest_covers_authority_and_not_budgets():
    base = _mandate()
    assert base.digest() == _mandate(budgets=Budgets(max_actions=5)).digest()
    assert base.digest() != _mandate(auto_level=L1).digest()
    assert base.digest() != _mandate(scope=ResourceScope(protected_paths=("x",))).digest()
    assert base.digest() != base.effective("manual").digest()
    assert base.digest().startswith("sha256:")


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ({"brief_digest": ""}, "brief_digest"),
        ({"actor": None}, "actor"),
        ({"auto_level": L3}, "auto_level"),
        ({"auto_level": 2}, "auto_level"),
        ({"grants": "code_write"}, "collection of names"),
        ({"grants": frozenset({1})}, "only strings"),
        ({"consented": None}, "collection of names"),
        ({"scope": "src/**"}, "ResourceScope"),
        ({"scope": None}, "ResourceScope"),
        ({"budgets": {"max_actions": 1}}, "Budgets"),
        ({"honor_review_marks": "yes"}, "honor_review_marks"),
    ],
)
def test_an_in_process_mandate_is_validated_like_a_wire_one(change, needle):
    with pytest.raises(MandateInvalid) as caught:
        _mandate(**change)
    assert needle in str(caught.value)


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"max_actions": 0}, "max_actions"),
        ({"max_decisions": True}, "max_decisions"),
        ({"max_wall_seconds": 1.5}, "max_wall_seconds"),
        ({"max_cost": float("inf")}, "max_cost"),
        ({"max_cost": -1}, "max_cost"),
        ({"max_cost": True}, "max_cost"),
        ({"no_progress_limit": 0}, "no_progress_limit"),
    ],
)
def test_in_process_budgets_are_validated(kwargs, needle):
    with pytest.raises(MandateInvalid) as caught:
        Budgets(**kwargs)
    assert needle in str(caught.value)


@pytest.mark.parametrize(
    "scope",
    [{"sandbox": 7}, {"file_globs": "src/**"}, {"protected_paths": [1]}],
)
def test_an_in_process_scope_is_validated(scope):
    with pytest.raises(MandateInvalid):
        ResourceScope(**scope)


def test_collections_are_normalized():
    mandate = _mandate(grants=["code_write"], consented=("web_search",))
    assert mandate.grants == frozenset({"code_write"})
    assert ResourceScope(file_globs=["src/**"]).file_globs == ("src/**",)
    assert Budgets(max_cost=2).max_cost == 2.0


def test_the_wire_shape_round_trips():
    mandate = _mandate(
        consented=frozenset({"web_search"}),
        honor_review_marks=True,
        budgets=Budgets(max_actions=None, max_cost=1.5, no_progress_limit=3),
        scope=ResourceScope(sandbox="run-1", file_globs=("**",)),
    )
    parsed = Mandate.from_wire(mandate.to_wire())
    assert parsed == mandate
    defaulted = Mandate.from_wire({"brief_digest": "b", "actor": "a", "auto_level": None})
    assert defaulted.budgets == Budgets()
    assert defaulted.scope == ResourceScope()


# --------------------------------------------------------------------------- scope fails closed

_SCOPED_ACTIONS = [
    ("write_file", {"path": "src/a.py"}, "out_of_scope"),
    ("stage_files", {"paths": ["README.md"]}, "out_of_scope"),
    ("run_command", {"argv": ["pytest"]}, "command_not_in_scope"),
    ("run_command", {"argv": ["pytest"], "apply": True}, "command_not_in_scope"),
    ("run_check", {"command": "pytest"}, "command_not_in_scope"),
]


def test_an_empty_scope_is_empty_and_has_no_implicit_glob():
    empty = ResourceScope()
    assert empty.file_globs == () and empty.protected_paths == ()
    assert empty.allowed_commands == () and empty.destinations == ()


def test_an_in_process_mandate_requires_a_scope():
    with pytest.raises(TypeError):
        Mandate(  # type: ignore[call-arg]
            brief_digest="b", actor="a", auto_level=L2, grants=frozenset({"code_write"})
        )


@pytest.mark.parametrize(("name", "arguments", "code"), _SCOPED_ACTIONS)
def test_an_empty_in_process_scope_asks_for_every_write_and_command(name, arguments, code):
    mandate = _mandate(scope=ResourceScope())
    verdict = evaluate(_get(name), arguments, mandate, run_grants=contracts.GRANTABLE_TOOLS)
    assert (verdict.decision, verdict.reason_code) == (ASK, code)
    # Stating the whole working copy and the command explicitly admits the same action.
    explicit = _mandate(scope=ResourceScope(file_globs=("**",), allowed_commands=("pytest",)))
    assert (
        evaluate(_get(name), arguments, explicit, run_grants=contracts.GRANTABLE_TOOLS).decision
        == AUTO
    )


@pytest.mark.parametrize(
    "scope",
    [
        None,
        {},
        {"file_globs": [], "allowed_commands": [], "destinations": []},
        {"sandbox": "run-1", "protected_paths": ["tests/**"]},
    ],
)
@pytest.mark.parametrize(("name", "arguments", "code"), _SCOPED_ACTIONS)
def test_a_wire_mandate_that_omits_scope_asks_for_every_write_and_command(
    scope, name, arguments, code
):
    body: dict[str, object] = {
        "brief_digest": "b",
        "actor": "a",
        "auto_level": 2,
        "grants": sorted(contracts.GRANTABLE_TOOLS),
    }
    if scope is not None:
        body["scope"] = scope
    mandate = Mandate.from_wire(body)
    assert mandate.scope.file_globs == () and mandate.scope.allowed_commands == ()
    verdict = evaluate(_get(name), arguments, mandate, run_grants=contracts.GRANTABLE_TOOLS)
    assert (verdict.decision, verdict.reason_code) == (ASK, code)


@pytest.mark.parametrize(
    ("data", "needle"),
    [
        ([], "must be an object"),
        ({"brief_digest": "b", "actor": "a", "extra": 1}, "unknown fields"),
        ({"brief_digest": "b", "actor": "a", "auto_level": 3}, "auto_level"),
        ({"brief_digest": "b", "actor": "a", "auto_level": True}, "auto_level"),
        ({"brief_digest": "", "actor": "a"}, "brief_digest"),
        ({"brief_digest": "b", "actor": "a", "grants": "web_search"}, "grants"),
        ({"brief_digest": "b", "actor": "a", "scope": {"shell": True}}, "unknown fields"),
        ({"brief_digest": "b", "actor": "a", "scope": {"sandbox": 7}}, "sandbox"),
        ({"brief_digest": "b", "actor": "a", "budgets": {"max_actions": 0}}, "max_actions"),
        ({"brief_digest": "b", "actor": "a", "budgets": {"max_cost": float("inf")}}, "max_cost"),
        ({"brief_digest": "b", "actor": "a", "budgets": {"max_cost": True}}, "max_cost"),
        ({"brief_digest": "b", "actor": "a", "budgets": {"no_progress_limit": 0}}, "no_progress"),
        ({"brief_digest": "b", "actor": "a", "budgets": {"wall": 1}}, "unknown fields"),
        ({"brief_digest": "b", "actor": "a", "honor_review_marks": "yes"}, "honor_review_marks"),
    ],
)
def test_a_malformed_mandate_is_refused(data, needle):
    with pytest.raises(MandateInvalid) as caught:
        Mandate.from_wire(data)
    assert needle in str(caught.value)


def test_budget_limits_may_be_cleared_explicitly():
    parsed = Mandate.from_wire(
        {
            "brief_digest": "b",
            "actor": "a",
            "auto_level": 2,
            "budgets": {"max_actions": None, "max_wall_seconds": 10, "max_cost": 2},
        }
    )
    assert parsed.budgets.max_actions is None
    assert parsed.budgets.max_wall_seconds == 10
    assert parsed.budgets.max_cost == 2.0


def test_hosts_check_a_command_delta_with_the_same_write_rule():
    mandate = _mandate()
    assert mandate.write_verdict(["src/a.py", "README.md"]) is None
    assert mandate.write_verdict(["src/a.py", "tests/test_a.py"]) == "protected_path"
    assert mandate.write_verdict(["setup.cfg"]) == "out_of_scope"


# --------------------------------------------------------------------------- files and trees

# Natural protected patterns: a lone file elsewhere is untouched by them, a tree may reach them.
NATURAL_PROTECTED = ("**/.env*", "*.lock", "src/*.lock", "tests/**")


@pytest.mark.parametrize("protected", NATURAL_PROTECTED)
def test_a_file_write_outside_every_protected_pattern_is_admitted(protected):
    scoped = _mandate(scope=ResourceScope(file_globs=("src/**",), protected_paths=(protected,)))
    verdict = evaluate(_get("write_file"), {"path": "src/main.py"}, scoped, run_grants=[])
    assert (verdict.decision, verdict.reason_code) == (AUTO, "admitted")
    assert scoped.write_verdict(["src/main.py", "src/pkg/util.py"]) is None


@pytest.mark.parametrize(
    "path", [".env", "a/.env.local", "x.lock", "src/y.lock", "tests/a.py", "src/a/b.lock"]
)
def test_a_file_write_a_protected_pattern_covers_asks(path):
    whole = _mandate(scope=ResourceScope(file_globs=("**",), protected_paths=NATURAL_PROTECTED))
    verdict = evaluate(_get("write_file"), {"path": path}, whole, run_grants=[])
    assert (verdict.decision, verdict.reason_code) == (ASK, "protected_path")
    assert whole.write_verdict([path]) == "protected_path"


@pytest.mark.parametrize(
    ("path", "pattern", "file_rule", "tree_rule"),
    [
        ("tests", "tests/**", False, True),
        ("tests/unit", "tests/**", True, True),
        ("tests", "tests/unit/**", False, True),
        ("tests/unit", "tests/unit/**", False, True),
        ("tests/other", "tests/unit/**", False, False),
        ("tests2", "tests/**", False, False),
        ("src", "tests/**", False, False),
        ("tests", "**/secrets.*", False, True),
        ("src/main.py", "**/secrets.*", False, True),
        ("secrets.yml", "**/secrets.*", True, True),
        ("tests", "*.lock", False, True),
        ("x", "[abc]/y", False, True),
        ("src", "src/checks.py", False, True),
        ("src/checks.py", "src/checks.py", True, True),
        ("src/checks.py/x", "src/checks.py", True, True),
        ("src/a.py", "src/checks.py", False, False),
        ("src/checks.py.bak", "src/checks.py", False, False),
        ("src", "src/*.lock", False, True),
        ("src/a", "src/*.lock", False, True),
        ("docs/a", "src/*.lock", False, False),
        ("src/x", "src/**/x", True, True),
    ],
)
def test_the_file_rule_and_the_tree_rule(path, pattern, file_rule, tree_rule):
    assert actions.file_protected(path, [pattern]) is file_rule
    assert actions.tree_protected(path, [pattern]) is tree_rule
    whole = _mandate(scope=ResourceScope(file_globs=("**",), protected_paths=(pattern,)))
    # A file delta (write_verdict) follows the file rule; a staged tree follows the tree rule.
    assert whole.write_verdict([path]) == ("protected_path" if file_rule else None)
    staged = evaluate(
        _get("stage_files"), {"paths": [path]}, whole, run_grants=contracts.GRANTABLE_TOOLS
    )
    assert staged.reason_code == ("protected_path" if tree_rule else "admitted")


def test_staging_asks_where_a_directory_could_reach_something_protected():
    def staged(paths, scope):
        verdict = evaluate(
            _get("stage_files"), {"paths": paths}, _mandate(scope=scope), run_grants=["code_read"]
        )
        return verdict.decision, verdict.reason_code

    whole = ResourceScope(file_globs=("**",), protected_paths=("tests/**",))
    assert staged(["tests"], whole) == (ASK, "protected_path")
    locks = ResourceScope(file_globs=("src/**",), protected_paths=("src/*.lock",))
    assert staged(["src"], locks) == (ASK, "protected_path")
    # src/main.py may itself be a directory holding .env: a tree claim cannot rule it out.
    env = ResourceScope(file_globs=("src/**",), protected_paths=("**/.env*",))
    assert staged(["src/main.py"], env) == (ASK, "protected_path")
    # "." is not a canonical path at all: refused, not asked.
    assert staged(["."], whole) == (REFUSE, "invalid_arguments")
    # Provably disjoint from every protected pattern and wholly inside src/**: admitted.
    assert (
        staged(["src"], ResourceScope(file_globs=("src/**",), protected_paths=("tests/**",)))[0]
        == AUTO
    )


@pytest.mark.parametrize(
    ("path", "globs", "in_scope"),
    [
        ("src", ("src/**",), True),
        ("src/pkg", ("src/**",), True),
        ("src/pkg", ("src/*",), True),
        ("anything", ("**",), True),
        ("tests", ("tests/**",), True),
        ("docs", ("src/**",), False),
        ("src", ("src/*.py",), False),
        ("src/pkg", ("src/**/*.py",), False),
        ("src", ("src",), False),
        ("srcx", ("src/**",), False),
    ],
)
def test_a_tree_is_in_scope_only_where_everything_beneath_it_is(path, globs, in_scope):
    assert actions.tree_in_scope(path, globs) is in_scope
    scope = ResourceScope(file_globs=globs)
    verdict = evaluate(
        _get("stage_files"), {"paths": [path]}, _mandate(scope=scope), run_grants=["code_read"]
    )
    assert verdict.reason_code == ("admitted" if in_scope else "out_of_scope")


def test_neither_rule_widens_file_scope():
    scoped = _mandate(scope=ResourceScope(file_globs=("tests/**",)))
    assert scoped.write_verdict(["tests"]) == "out_of_scope"
    assert scoped.write_verdict(["tests/a.py"]) is None
    assert actions.file_protected("tests", []) is False
    assert actions.tree_protected("tests", []) is False
    # A protected "**/" may match no directory; a scope "**/" may not (scope is never widened).
    assert actions.file_protected("a.py", ["**/*.py"]) is True
    assert actions.path_matches("a.py", ["**/*.py"]) is False


def test_the_writes_kind_is_satisfied_by_files_or_trees():
    assert not ResourceClaims(trees=("src",)).lacks({"writes"})
    assert not ResourceClaims(writes=("src/a.py",)).lacks({"writes"})
    assert ResourceClaims().lacks({"writes"})
    assert actions.tree_claims({"paths": ["src", "docs"]}) == ResourceClaims(trees=("src", "docs"))
    assert actions.tree_claims({}) == ResourceClaims()
    with pytest.raises(actions.ClaimError):
        actions.tree_claims({"paths": ["src", 3]})


def test_host_resolved_trees_follow_the_tree_rule_and_are_part_of_the_digest():
    patch = _get("apply_patch_sandbox")
    whole = _mandate(scope=ResourceScope(file_globs=("**",), protected_paths=("tests/**",)))

    def resolve(claims):
        return evaluate(
            patch,
            {"proposal_step_id": "p1"},
            whole,
            run_grants=contracts.GRANTABLE_TOOLS,
            resolved_claims=claims,
        )

    assert resolve(ResourceClaims(writes=("tests",))).decision == AUTO  # a file named tests
    assert resolve(ResourceClaims(trees=("tests",))).reason_code == "protected_path"
    assert (
        resolve(ResourceClaims(writes=("src",))).action_digest
        != resolve(ResourceClaims(trees=("src",))).action_digest
    )


@pytest.mark.parametrize(
    ("path", "pattern"),
    [
        (".git/hooks/pre-commit", "**/.git"),
        (".git/config", "**/.git"),
        ("vendor/.git/config", "**/.git"),
        (".git/config", ".git"),
        ("src/secrets/key", "src/**/secrets"),
        ("tests/x.py", "[t]ests"),
        ("secrets/key", "secret?"),
        ("keys.d/id", "*.d"),
        ("a/b/x", "a/**/b"),
        ("a/c/b/x", "a/**/b"),
        ("a/b/x", "a/***/b"),
        ("src/checks.py/x", "src/checks.py"),
    ],
)
def test_a_file_below_a_protected_directory_is_protected(path, pattern):
    assert actions.file_protected(path, [pattern]) is True
    whole = _mandate(scope=ResourceScope(file_globs=("**",), protected_paths=(pattern,)))
    verdict = evaluate(_get("write_file"), {"path": path}, whole, run_grants=[])
    assert verdict.reason_code == "protected_path"
    assert whole.write_verdict([path]) == "protected_path"


@pytest.mark.parametrize(
    ("path", "pattern"),
    [
        ("src/main.py", "**/.git"),
        (".github/workflows/ci.yml", "**/.git"),
        ("src/secrets.py", "src/**/secrets"),
        ("tests2/x.py", "[t]ests"),
        ("keys.dx/id", "*.d"),
        ("a/x/y", "a/**/b"),
    ],
)
def test_a_file_beside_a_protected_directory_is_not_protected(path, pattern):
    assert actions.file_protected(path, [pattern]) is False


def test_optional_segments_and_the_fail_closed_ceiling():
    assert actions._protected_variants("a/***/b") == ("a/***/b", "a/b")
    many = "/".join(["**"] * 9 + ["x"])
    assert actions._protected_variants(many) == ("*",)
    assert actions.file_protected("anything.txt", [many]) is True
    # The tree rule is unchanged by the file rule's ancestor reading.
    assert actions.tree_protected("src", ["src/*.lock"]) is True
    assert actions.tree_protected("src/main.py", ["**/.env*"]) is True
    assert actions.tree_protected("docs", ["tests/**"]) is False
