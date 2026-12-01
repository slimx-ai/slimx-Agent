"""Action descriptors, mandates and the effect-level policy (auto / ask / refuse)."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

from slimx_agent import actions, contracts, policies
from slimx_agent.actions import (
    ActionCatalog,
    ActionDescriptor,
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
    evaluate,
    level_gate,
    reason_text,
)

L0, L1, L2, L3, L4, L5 = (EffectLevel(n) for n in range(6))
CATALOG = contracts.BUILTIN_ACTIONS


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


# --------------------------------------------------------------------------- descriptors


def test_the_catalog_reproduces_every_builtin_name_once_in_vocabulary_order():
    assert CATALOG.names == contracts.ALLOWED_STEP_TYPES
    assert len(set(CATALOG.names)) == len(CATALOG.names) == 42
    assert contracts.EXECUTION_STEP_TYPES == ("run_command",)
    assert CATALOG.get("nope") is None
    for descriptor in CATALOG.descriptors:
        assert descriptor.label.strip() and descriptor.family.strip()


def test_tiers_are_derived_from_levels_and_consent():
    by_tier = {name: CATALOG.get(name).tier() for name in CATALOG.names}  # type: ignore[union-attr]
    assert by_tier == dict(policies._TIER_BY_TYPE)
    assert policies.PREAPPROVABLE_STEP_TYPES == {"web_search", "web_fetch"}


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
        ({"per_use_consent": True, "level": L2, "reason": "r"}, "L1 reads only"),
        ({"arguments_schema": {"type": "array"}}, "JSON object"),
        ({"level": L2, "reason": ""}, "approval reason"),
        (
            {"derive": actions.run_command_profile, "claims": actions.path_claims},
            "not both",
        ),
    ],
)
def test_an_incomplete_descriptor_can_never_be_registered(change, needle):
    base = {
        "name": "probe",
        "label": "Probe",
        "family": "test",
        "capability": actions.READ,
        "level": L0,
        "idempotency": Idempotency.REPLAY_SAFE,
    }
    base.update(change)
    catalog = ActionCatalog(contracts.GRANTABLE_TOOLS)
    with pytest.raises(IncompleteDescriptor) as caught:
        catalog.register(ActionDescriptor(**base))  # type: ignore[arg-type]
    assert needle in str(caught.value)
    assert catalog.names == ()


def test_a_host_extends_the_catalog_without_duplicates():
    extra = ActionDescriptor(
        "read_sandbox_file", "Read file", "sandbox", actions.READ, L0, Idempotency.REPLAY_SAFE
    )
    extended = CATALOG.extended([extra])
    assert extended.names[-1] == "read_sandbox_file"
    assert CATALOG.get("read_sandbox_file") is None
    with pytest.raises(ValueError, match="already registered"):
        extended.register(extra)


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
        (None, actions.EGRESS, L2, Idempotency.MANUAL, (actions.PACKAGE_REGISTRIES,)),
    ],
)
def test_run_command_derives_its_effect_class_from_its_parameters(
    arguments, effect, level, idempotency, destinations
):
    profile = CATALOG.get("run_command").profile(arguments)  # type: ignore[union-attr]
    assert (profile.effect_class, profile.level, profile.idempotency) == (
        effect,
        level,
        idempotency,
    )
    assert profile.claims.destinations == destinations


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
        ({"argv": ["a"], "wall_seconds": True}, "must be integer"),
        ({"argv": ["a"], "sudo": True}, "not an accepted argument"),
        (["argv"], "must be object"),
    ],
)
def test_run_command_arguments_are_checked(arguments, needle):
    problem = CATALOG.get("run_command").check_arguments(arguments)  # type: ignore[union-attr]
    assert problem is not None and needle in problem


def test_the_schema_subset_reports_its_own_mistakes():
    assert "unknown type" in (schema_error({"type": "widget"}, 1, "x") or "")
    assert schema_error({"type": "object", "required": ["a"]}, {}, "x") == "x.a is required"
    assert schema_error({"type": "number"}, 1.5, "x") is None
    assert schema_error({"type": "number"}, False, "x") == "x must be number"
    assert (
        schema_error({"type": "object", "properties": {"a": {"type": "string"}}}, {"b": 1}, "x")
        is None
    )


@pytest.mark.parametrize(
    ("path", "normal"),
    [
        ("src/a.py", "src/a.py"),
        ("./src//a.py", "src/a.py"),
        ("/etc/passwd", None),
        ("../x", None),
        ("a/../../x", None),
        ("", None),
        ("a\x00b", None),
        ("src\\a.py", "src/a.py"),
    ],
)
def test_paths_are_normalized_inside_the_sandbox(path, normal):
    assert actions.normalized_path(path) == normal


def test_command_matching_is_by_argv_prefix_and_a_shell_line_needs_the_wildcard():
    allowed = ("pytest", "npm test")
    assert actions.command_allowed({"argv": ["pytest", "-q"]}, allowed)
    assert actions.command_allowed({"argv": ["npm", "test", "--", "x"]}, allowed)
    assert not actions.command_allowed({"argv": ["npm", "install"]}, allowed)
    assert not actions.command_allowed({"argv": []}, allowed)
    assert not actions.command_allowed({"command": "pytest; rm -rf /"}, allowed)
    assert actions.command_allowed({"command": "make && make test"}, ("*",))
    assert actions.command_line({"argv": ["echo", "a b"]}) == ("echo 'a b'", False)
    assert actions.command_line({"command": "ls"}) == ("ls", True)


def test_path_claims_read_the_conventional_arguments():
    claims = actions.path_claims({"path": "a", "paths": ["b", 3], "new_files": ["c"]})
    assert claims == ResourceClaims(writes=("a", "b", "c"))


# --------------------------------------------------------------------------- the policy


def test_an_in_scope_write_at_the_automatic_level_is_admitted():
    verdict = evaluate(
        CATALOG.get("write_file"),  # type: ignore[arg-type]
        {"path": "src/app.py", "content": "x"},
        _mandate(),
        run_grants=[],
    )
    assert (verdict.decision, verdict.reason_code) == (AUTO, "admitted")
    assert verdict.idempotency == Idempotency.IDEMPOTENCY_KEYED
    assert "delegated authority" in verdict.reason


@pytest.mark.parametrize(
    ("name", "arguments", "code"),
    [
        ("write_file", {"path": "tests/test_app.py"}, "protected_path"),
        ("write_file", {"path": "src/checks.py"}, "protected_path"),
        ("write_file", {"path": "docs/x.md"}, "out_of_scope"),
        ("write_file", {"path": "../escape"}, "out_of_scope"),
        ("run_command", {"argv": ["npm", "install"]}, "command_not_in_scope"),
        ("run_command", {"command": "pytest"}, "command_not_in_scope"),
        ("run_command", {"argv": ["pytest"], "network": "fetch"}, "destination_not_in_scope"),
        ("web_search", {"query": "x"}, "consent_required"),
        ("mcp_call", {}, "hard_gate"),
        ("plugin_tool", {}, "hard_gate"),
    ],
)
def test_out_of_scope_or_hard_gated_actions_ask(name, arguments, code):
    verdict = evaluate(
        CATALOG.get(name), arguments, _mandate(), run_grants=contracts.GRANTABLE_TOOLS
    )  # type: ignore[arg-type]
    assert (verdict.decision, verdict.reason_code) == (ASK, code)
    assert reason_text(code) == verdict.reason != code


def test_a_missing_grant_is_refused_and_approval_cannot_supply_it():
    descriptor = CATALOG.get("run_command")
    run_only = evaluate(
        descriptor, {"argv": ["pytest"]}, _mandate(grants=frozenset()), run_grants=["code_write"]
    )  # type: ignore[arg-type]
    mandate_only = evaluate(descriptor, {"argv": ["pytest"]}, _mandate(), run_grants=[])  # type: ignore[arg-type]
    assert run_only.decision == mandate_only.decision == REFUSE
    assert run_only.reason_code == "grant_missing"


def test_invalid_arguments_are_refused_at_their_strictest_level():
    verdict = evaluate(
        CATALOG.get("run_command"),
        {"argv": ["a"], "command": "a"},
        _mandate(),
        run_grants=["code_write"],
    )  # type: ignore[arg-type]
    assert (verdict.decision, verdict.reason_code, verdict.level) == (
        REFUSE,
        "invalid_arguments",
        L2,
    )


def test_consent_review_marks_and_the_strict_policy():
    search = CATALOG.get("web_search")
    consented = _mandate(consented=frozenset({"web_search"}))
    assert evaluate(search, {}, consented, run_grants=["web_search"]).decision == AUTO  # type: ignore[arg-type]
    model = CATALOG.get("model_call")
    marked = _mandate(honor_review_marks=True)
    assert evaluate(model, {}, marked, run_grants=[], review_mark=True).reason_code == "review_mark"  # type: ignore[arg-type]
    assert evaluate(model, {}, _mandate(), run_grants=[], review_mark=True).decision == AUTO  # type: ignore[arg-type]
    strict = _mandate(auto_level=None)
    assert evaluate(model, {}, strict, run_grants=[]).reason_code == "every_action"  # type: ignore[arg-type]
    manual = _mandate(auto_level=L0)
    assert (
        evaluate(CATALOG.get("write_file"), {"path": "src/a"}, manual, run_grants=[]).reason_code
        == "above_level"
    )  # type: ignore[arg-type]


# Every (level, in scope, grant held, consent) combination for a synthetic action, under an L2
# mandate: written out as a property over the whole finite space rather than sampled.
_SPACE = [
    case
    for case in itertools.product(list(EffectLevel), *([[True, False]] * 6))
    if not (case[5] and case[0] != L1)  # per-use consent is declared only on L1 reads
]


@pytest.mark.parametrize(
    (
        "level",
        "writes_in_scope",
        "command_in_scope",
        "destination_in_scope",
        "grant_held",
        "per_use",
        "consented",
    ),
    _SPACE,
)
def test_under_an_l2_mandate_a_run_stops_iff_out_of_scope_or_above_l2(
    level, writes_in_scope, command_in_scope, destination_in_scope, grant_held, per_use, consented
):
    claims = ResourceClaims(
        writes=("src/a.py" if writes_in_scope else "tests/a.py",),
        commands=("pytest",),
        destinations=("registry",),
    )
    descriptor = ActionDescriptor(
        "probe",
        "Probe",
        "test",
        actions.WRITE,
        level,
        Idempotency.MANUAL,
        grant="code_write",
        reason="Probe action — review it.",
        per_use_consent=per_use,
        claims=lambda _arguments: claims,
    )
    mandate = _mandate(
        scope=ResourceScope(
            file_globs=("src/**",),
            protected_paths=("tests/**",),
            allowed_commands=("pytest",) if command_in_scope else ("make",),
            destinations=("registry",) if destination_in_scope else (),
        ),
        consented=frozenset({"probe"}) if consented else frozenset(),
    )
    verdict = evaluate(
        descriptor,
        {"argv": ["pytest"]},
        mandate,
        run_grants=["code_write"] if grant_held else [],
    )
    out_of_scope = not (writes_in_scope and command_in_scope and destination_in_scope) or (
        per_use and not consented
    )
    if not grant_held:
        assert verdict.decision == REFUSE
    elif out_of_scope or level > L2:
        assert verdict.decision == ASK
    else:
        assert verdict.decision == AUTO
    if level >= L3:
        assert verdict.decision != AUTO  # an automatic decision never clears a hard gate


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


def test_an_automatic_level_above_l2_is_capped():
    assert (
        level_gate(L3, auto_level=L2, per_use_consent=False, consented=False, review_mark=False)
        == "hard_gate"
    )
    capped = level_gate(
        L2, auto_level=EffectLevel(4), per_use_consent=False, consented=False, review_mark=False
    )  # type: ignore[arg-type]
    assert capped is None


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


def test_a_step_with_visible_offline_arguments_is_reviewed_not_hard_gated():
    step = SimpleNamespace(
        type="run_command", requires_approval=False, arguments={"argv": ["pytest"]}
    )
    assert policies.classify_step(step)[0] == policies.REVIEW_RECOMMENDED  # type: ignore[arg-type]
    fetch = SimpleNamespace(
        type="run_command",
        requires_approval=False,
        arguments={"argv": ["npm", "ci"], "network": "fetch"},
    )
    assert policies.classify_step(fetch)[0] == policies.HARD_GATED  # type: ignore[arg-type]
    invalid = SimpleNamespace(type="run_command", requires_approval=False, arguments={"bogus": 1})
    assert policies.classify_step(invalid)[0] == policies.HARD_GATED  # type: ignore[arg-type]


# --------------------------------------------------------------------------- the mandate


def test_the_digest_covers_authority_and_not_budgets():
    base = _mandate()
    assert base.digest() == _mandate(budgets=Budgets(max_actions=5)).digest()
    assert base.digest() != _mandate(auto_level=L1).digest()
    assert base.digest() != _mandate(scope=ResourceScope(protected_paths=("x",))).digest()
    assert base.digest().startswith("sha256:")


def test_the_wire_shape_round_trips():
    mandate = _mandate(
        consented=frozenset({"web_search"}),
        honor_review_marks=True,
        budgets=Budgets(max_actions=None, max_cost=1.5, no_progress_limit=3),
        scope=ResourceScope(sandbox="run-1", file_globs=("**",)),
    )
    parsed = Mandate.from_wire(mandate.to_wire())
    assert parsed == mandate
    assert (
        Mandate.from_wire({"brief_digest": "b", "actor": "a", "auto_level": None}).budgets
        == Budgets()
    )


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
