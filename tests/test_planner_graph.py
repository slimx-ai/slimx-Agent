"""The Progressive document: what is refused, how it is ordered, edited and explained."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from slimx_agent.planner import PlanContext, PlanRequest, render
from slimx_agent.planner.graph import (
    PlanRefusal,
    apply_edit,
    component_order,
    derive_steps,
    normalize_plan,
    rerun_stage,
    review_hints,
    stages,
)


def _doc() -> dict[str, Any]:
    return {
        "schema": "progressive_plan.v1",
        "revision": 1,
        "goal": "Build a counter that survives reload.",
        "components": [
            {
                "id": "controls",
                "name": "Controls",
                "responsibility": "Buttons.",
                "files": ["controls.js"],
                "depends_on": ["state"],
            },
            {
                "id": "state",
                "name": "State",
                "responsibility": "Holds the count.",
                "files": ["state.js"],
                "depends_on": ["storage"],
            },
            {
                "id": "storage",
                "name": "Storage",
                "responsibility": "Saves the count.",
                "files": ["storage.js"],
                "depends_on": [],
            },
            {
                "id": "styles",
                "name": "Styles",
                "responsibility": "Looks.",
                "files": ["style.css"],
                "depends_on": [],
            },
        ],
        "interfaces": [
            {
                "id": "state.reset",
                "owner": "state",
                "consumers": ["controls"],
                "version": 1,
                "kind": "function",
                "contract": "reset(): sets the count to 0 and saves it.",
            },
            {
                "id": "storage.save",
                "owner": "storage",
                "consumers": ["state"],
                "version": 1,
                "kind": "function",
                "contract": "save(n): persists n.",
            },
        ],
        "shared": [
            {"id": "s1", "text": "Save before display.", "applies_to": ["state", "storage"]}
        ],
        "invariants": [{"id": "i1", "text": "Never negative.", "applies_to": ["state"]}],
        "examples": [
            {
                "id": "e1",
                "text": "Reset then reload shows 0.",
                "covers": ["controls", "state", "storage"],
                "slice": True,
            },
            {"id": "e2", "text": "Styles load.", "covers": ["styles"]},
        ],
    }


def _plan() -> dict[str, Any]:
    plan = normalize_plan(_doc())
    assert isinstance(plan, dict)
    return plan


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda d: d.update(schema="other"), "invalid_schema"),
        (lambda d: d["components"][0].update(id="Bad Id"), "invalid_id:components"),
        (lambda d: d["components"][1].update(id="controls"), "duplicate_id:components"),
        (lambda d: d["interfaces"][0].update(owner="ghost"), "unknown_reference:interfaces.owner"),
        (
            lambda d: d["interfaces"][0].update(consumers=["ghost"]),
            "unknown_reference:interfaces.consumers",
        ),
        (
            lambda d: d["components"][0].update(depends_on=["ghost"]),
            "unknown_reference:components.depends_on",
        ),
        (lambda d: d["examples"][0].update(covers=["ghost"]), "unknown_reference:examples.covers"),
        (lambda d: d["components"][1].update(files=["controls.js"]), "file_owned_twice"),
        (lambda d: d["components"][0].update(files=["../x.js"]), "invalid_path"),
        (lambda d: d["components"][0].update(files=["/abs.js"]), "invalid_path"),
        (lambda d: d["interfaces"][0].update(version=0), "invalid_integer:interfaces.version"),
        (lambda d: d.update(examples=[]), "no_examples"),
        (lambda d: d.update(components=[]), "no_components"),
        (lambda d: d.update(shared="x"), "invalid_list:shared"),
        (lambda d: d["components"][0].update(files="x"), "invalid_list:files"),
        (lambda d: d["components"][0].update(files=["a\x01.js"]), "invalid_path"),
        (lambda d: d["components"][0].update(files=["a/../b.js"]), "invalid_path"),
        (lambda d: d["components"][0].update(name=3), "invalid_text:components.name"),
        (lambda d: d["components"][0].update(name=" "), "empty_text:components.name"),
        (lambda d: d["examples"][0].update(covers="x"), "invalid_reference:examples.covers"),
        (
            lambda d: d["examples"][0].update(covers=["state", "state"]),
            "duplicate_reference:examples.covers",
        ),
        (lambda d: d["examples"][0].update(covers=[]), "empty_reference:examples.covers"),
        (lambda d: d["examples"][0].update(slice="yes"), "invalid_flag:examples.slice"),
    ],
)
def test_invalid_documents_are_refused_with_bounded_reason(mutate, reason):
    doc = _doc()
    mutate(doc)
    result = normalize_plan(doc)
    assert result == PlanRefusal(reason)
    assert len(result.reason) <= 120


def test_first_example_becomes_slice_when_none_is_marked():
    doc = _doc()
    doc["examples"][0]["slice"] = False
    plan = normalize_plan(doc)
    assert isinstance(plan, dict)
    assert [e["slice"] for e in plan["examples"]] == [True, False]


def test_progressive_order_puts_providers_first_and_contract_is_one_pass():
    plan = _plan()
    result = stages(plan, "progressive")
    assert [s["id"] for s in result["stages"]] == [
        "slice",
        "deepen:storage",
        "deepen:state",
        "deepen:controls",
        "deepen:styles",
    ]
    assert result["stages"][0]["components"] == ["storage", "state", "controls", "styles"]
    assert result["cyclic"] == []
    assert all(s["status"] == "pending" for s in result["stages"])
    contract = stages(plan, "contract")
    assert [(s["id"], s["kind"]) for s in contract["stages"]] == [("complete", "complete")]


def test_cycle_is_broken_by_declared_order_and_reported():
    doc = _doc()
    doc["components"][2]["depends_on"] = ["controls"]  # storage -> controls -> state -> storage
    plan = normalize_plan(doc)
    assert isinstance(plan, dict)
    result = stages(plan, "progressive")
    assert result["cyclic"] == ["controls", "state", "storage"]
    # All three members are one ready group, ahead of the later independent styles.
    assert result["stages"][0]["components"] == ["controls", "state", "storage", "styles"]


@pytest.mark.parametrize(("mode", "count"), [("contract", 5), ("progressive", 13)])
def test_consumer_outside_cycle_waits_for_both_providers(mode, count):
    plan = _plan()
    plan["components"][2]["depends_on"] = ["state"]
    expected = ["state", "storage", "controls", "styles"]
    schedule = stages(plan, mode)
    assert schedule["cyclic"] == ["state", "storage"]
    assert schedule["stages"][0]["components"] == expected
    assert len(derive_steps(plan, mode).steps) == count
    assert rerun_stage(plan, ["controls", "storage"])["components"] == ["storage", "controls"]


def test_selective_rerun_keeps_transitive_order_and_empty_means_check_only():
    plan = _plan()
    steps = derive_steps(plan, "progressive", ["controls", "storage"]).steps
    assert [(s.params or {}).get("path") for s in steps] == ["storage.js", "controls.js", None]
    checks = derive_steps(plan, "progressive", []).steps
    assert [s.type for s in checks] == ["package_artifact"]


def test_collapsed_edges_and_priority_across_independent_cycles_and_a_diamond():
    deps = {
        "end": ["join", "last"],
        "join": ["left", "right", "a", "b"],
        "left": ["a"],
        "right": ["b"],
        "a": ["b"],
        "x": ["y"],
        "b": ["a"],
        "y": ["x"],
        "last": ["last"],
        "other": [],
    }
    plan = {"components": [{"id": k, "depends_on": v} for k, v in deps.items()]}
    expected = ["a", "b", "left", "right", "join", "x", "y", "last", "end", "other"]
    for _ in range(2):
        order, cyclic = component_order(plan)
        assert cyclic == ["a", "x", "b", "y", "last"]
        assert order == expected
        for consumer, providers in deps.items():
            for provider in providers:
                if consumer not in cyclic:
                    assert order.index(provider) < order.index(consumer)


def test_dependency_chain_longer_than_python_recursion_limit():
    ids = [f"n{i}" for i in range(3000)]
    plan = {
        "components": [{"id": cid, "depends_on": ids[i + 1 : i + 2]} for i, cid in enumerate(ids)]
    }
    assert component_order(plan) == (ids[::-1], [])


def test_edit_bumps_revision_and_exactly_the_right_interface_version():
    plan = _plan()
    edited = apply_edit(
        plan,
        {
            "op": "set",
            "target": "interfaces",
            "id": "storage.save",
            "value": {"contract": "save(n): persists n before resolving."},
        },
    )
    assert isinstance(edited, dict)
    assert edited["revision"] == 2
    versions = {i["id"]: i["version"] for i in edited["interfaces"]}
    assert versions == {"state.reset": 1, "storage.save": 2}
    # kind is display only: no bump; whitespace alone: no bump
    same = apply_edit(
        edited,
        {"op": "set", "target": "interfaces", "id": "storage.save", "value": {"kind": "event"}},
    )
    assert isinstance(same, dict) and same["interfaces"][1]["version"] == 2
    consumers = apply_edit(
        same,
        {
            "op": "set",
            "target": "interfaces",
            "id": "state.reset",
            "value": {"consumers": ["controls", "styles"]},
        },
    )
    assert isinstance(consumers, dict)
    assert {i["id"]: i["version"] for i in consumers["interfaces"]} == {
        "state.reset": 2,
        "storage.save": 2,
    }
    component = apply_edit(
        consumers,
        {
            "op": "set",
            "target": "components",
            "id": "styles",
            "value": {"responsibility": "Looks nice."},
        },
    )
    assert isinstance(component, dict)
    assert component["revision"] == 5
    assert [i["version"] for i in component["interfaces"]] == [2, 2]
    assert plan["interfaces"][1]["version"] == 1  # the input is never mutated


def test_edit_refusals_are_bounded_and_never_repair():
    plan = _plan()
    assert apply_edit(
        plan, {"op": "set", "target": "interfaces", "id": "storage.save", "value": {"version": 9}}
    ) == PlanRefusal("field_not_editable")
    assert apply_edit(
        plan, {"op": "remove", "target": "components", "id": "storage"}
    ) == PlanRefusal("unknown_reference:components.depends_on")
    assert apply_edit(plan, {"op": "remove", "target": "examples", "id": "nope"}) == PlanRefusal(
        "unknown_id:examples"
    )


def test_normalize_does_not_mutate_input():
    doc = _doc()
    before = copy.deepcopy(doc)
    normalize_plan(doc)
    assert doc == before


@pytest.mark.parametrize(
    "twin",
    ["state.js ", " state.js", "state.js\u00a0", "state\u2003.js", "my file\u00a0.js"],
)
def test_a_path_with_edge_or_non_ascii_whitespace_is_refused(twin):
    doc = _doc()
    doc["components"][0]["files"] = [twin]
    assert normalize_plan(doc) == PlanRefusal("invalid_path")


def test_a_path_with_a_plain_inner_space_is_accepted():
    doc = _doc()
    doc["components"][0]["files"] = ["my controls.js"]
    plan = normalize_plan(doc)
    assert isinstance(plan, dict) and plan["components"][0]["files"] == ["my controls.js"]


def test_graph_prompt_includes_the_current_feedback_without_changing_the_goal():
    correction = "Keep the chart in chart.js and name its data source."
    request = PlanRequest(
        goal="Make a chart.",
        shape="graph",
        max_proposed_steps=None,
        context=PlanContext(brief="Include a table.", feedback=correction),
    )
    prompt = render(request)
    assert prompt.text.count(correction) == 1
    assert "Include a table." in prompt.text
    assert prompt.text.endswith("Goal: Make a chart.")


def test_the_development_planning_prompt_asks_contracts_for_exact_shared_names():
    prompt = render(PlanRequest(goal="GOAL-TEXT", shape="graph", max_proposed_steps=None)).text
    # The existing lines stay intact; the goal stays last.
    assert prompt.startswith("Plan this software goal as a small graph BEFORE any code is written.")
    assert "Set goal to the goal below unchanged.\n" in prompt
    assert prompt.endswith("Goal: GOAL-TEXT")
    names = prompt[prompt.index("Set goal to") : prompt.index("Goal: GOAL-TEXT")]
    for wanted in (
        "every interface contract",
        "exact shared names",
        "element ids",
        "storage key",
        "message or data shapes",
        "each in backticks",
        "visible label",
        "exactly",
        "one shared rule",
    ):
        assert wanted in names, wanted


def test_review_hints_name_unnamed_contracts_then_uncovered_components_in_plan_order():
    doc = _doc()
    doc["components"].insert(
        1,
        {"id": "help", "name": "Help", "responsibility": "Shows help.", "files": ["help.js"]},
    )
    doc["components"].append(
        {"id": "audit", "name": "Audit", "responsibility": "Logs.", "files": ["audit.js"]}
    )
    doc["interfaces"].insert(
        0,
        {"id": "page.count", "owner": "controls", "contract": "Element `#count` shows the count."},
    )
    doc["interfaces"] += [
        {"id": "x.lone", "owner": "state", "contract": "a lone ` tick names nothing"},
        {"id": "x.blank", "owner": "state", "contract": "an empty `` and a blank `  ` pair"},
    ]
    plan = normalize_plan(doc)
    assert isinstance(plan, dict)
    hints = review_hints(plan)
    assert hints == [
        {"code": "interface_without_names", "target": "state.reset"},
        {"code": "interface_without_names", "target": "storage.save"},
        {"code": "interface_without_names", "target": "x.lone"},
        {"code": "interface_without_names", "target": "x.blank"},
        {"code": "component_without_example", "target": "help"},
        {"code": "component_without_example", "target": "audit"},
    ]
    assert review_hints(copy.deepcopy(plan)) == hints  # deterministic, pure
    assert normalize_plan(doc) == plan  # advice only: the plan is never refused or changed
    named = apply_edit(
        plan,
        {
            "op": "set",
            "target": "interfaces",
            "id": "storage.save",
            "value": {"contract": "`save(n)` persists n under key `count`."},
        },
    )
    assert isinstance(named, dict)
    assert {"code": "interface_without_names", "target": "storage.save"} not in review_hints(named)


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        ("x", "invalid_edit"),
        ({"op": "swap", "target": "components", "id": "state"}, "invalid_edit"),
        ({"op": "set", "target": "goal", "id": "state"}, "invalid_edit"),
        ({"op": "set", "target": "components", "id": 3}, "invalid_edit"),
        ({"op": "set", "target": "components", "id": "state", "value": "x"}, "invalid_edit"),
        ({"op": "remove", "target": "components", "id": "ghost"}, "unknown_id:components"),
        ({"op": "add", "target": "components", "id": "state"}, "duplicate_id:components"),
    ],
)
def test_an_edit_that_cannot_apply_is_refused_by_name(edit, reason):
    assert apply_edit(_plan(), edit) == PlanRefusal(reason)


def test_items_are_added_and_removed():
    contract = {"owner": "styles", "consumers": [], "contract": "`.big` enlarges the count"}
    added = apply_edit(
        _plan(), {"op": "add", "target": "interfaces", "id": "styles.big", "value": contract}
    )
    assert isinstance(added, dict)
    assert added["interfaces"][-1]["version"] == 1 and added["revision"] == 2
    removed = apply_edit(added, {"op": "remove", "target": "interfaces", "id": "styles.big"})
    assert isinstance(removed, dict)
    assert removed["interfaces"] == _plan()["interfaces"] and removed["revision"] == 3


def test_a_file_in_a_build_graph_cannot_supply_an_annotation_batch():
    from slimx_agent.planner import AgentPlanStep, graph
    from slimx_agent.planner.references import step_output_problems

    producer = graph.derive_steps(_plan(), "progressive").steps[0]
    apply = AgentPlanStep(
        type="apply_annotations", title="Apply", input_refs={"step_outputs": ["1"]}
    )
    assert "annotation model_call" in step_output_problems([producer, apply])[0]


def test_check_only_requires_an_explicit_rerun_existing_files_and_an_offered_check():
    from slimx_agent.planner.graph import admit
    from slimx_agent.planner.schema import PlanValidationError

    plan = _plan()
    check = derive_steps(plan, "progressive", [])
    offered = ("package_artifact",)
    with pytest.raises(PlanValidationError):
        admit(check, offered=offered, existing_paths=["state.js"])
    for existing in ([], ["other.js"]):
        with pytest.raises(PlanValidationError):
            admit(
                check,
                offered=offered,
                existing_paths=existing,
                required_paths=["state.js"],
                check_only=True,
            )
    with pytest.raises(PlanValidationError):
        admit(check, offered=("write_file",), existing_paths=["state.js"], check_only=True)
    with pytest.raises(PlanValidationError):
        admit(
            derive_steps(plan, "progressive", ["state"]),
            offered=(*offered, "write_file"),
            existing_paths=["state.js"],
            check_only=True,
        )
    accepted = admit(
        check,
        offered=offered,
        existing_paths=["state.js"],
        required_paths=["state.js"],
        check_only=True,
    )
    assert accepted == check
