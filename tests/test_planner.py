"""``slimx_agent.planner``: one request is rendered, sent by a host, and read back as a plan."""

import copy
import dataclasses
import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from slimx_agent import planner
from slimx_agent.planner import (
    AgentPlan,
    BuildChecks,
    BuildFacts,
    PlanContext,
    PlanContractError,
    PlanRequest,
    PlanValidationError,
    RequirementLimits,
    RetryablePlanValidationError,
    StepOption,
    UnavailableStep,
    graph,
)
from slimx_agent.planner.build import only_document_paths
from slimx_agent.planner.files import build_step_problem, file_interfaces, required_input_paths
from slimx_agent.planner.references import (
    CARRIED_STEP_OUTPUTS_REF,
    bind_step_outputs,
    copied_input_refs,
    rebind_step_outputs,
)
from slimx_agent.tools import StepExecutionError

LIMITS = RequirementLimits(6, 3, 160, 3, 120)
TOOLS = ("model_call", "create_synthesis", "write_file", "package_artifact", "document_read")


def request(shape: Any = "steps", tools: tuple[str, ...] = TOOLS, **facts: Any) -> PlanRequest:
    facts.setdefault("max_proposed_steps", None)
    options = tuple(StepOption(name, f"about {name}.") for name in tools)
    return PlanRequest(goal="Make a tide clock", shape=shape, offered=options, **facts)


def call(title: str = "Think", **fields: Any) -> dict[str, Any]:
    return {"title": title, "type": "model_call", "instruction": "Think it through", **fields}


def write(path: str | None = None, **params: Any) -> dict[str, Any]:
    named = {"path": path} if path else {}
    return {
        "title": f"Write {path}",
        "type": "write_file",
        "instruction": f"Implement {path}",
        "params": {**named, **params},
    }


def plan(*steps: dict[str, Any]) -> AgentPlan:
    return planner.validate_plan({"steps": list(steps)})


def files(value: AgentPlan) -> list[str]:
    return [(step.params or {})["path"] for step in value.steps if step.type == "write_file"]


# --- the contract --------------------------------------------------------------------------


@pytest.mark.parametrize("contract", [0, 2, "1", True, None])
def test_another_contract_version_is_refused(contract):
    with pytest.raises(PlanContractError, match="unsupported planner contract"):
        request(contract=contract)


@pytest.mark.parametrize("limit", [0, -1, True, "12", 2.0])
def test_a_limit_is_none_or_a_positive_whole_number(limit):
    with pytest.raises(PlanContractError, match="max_proposed_steps"):
        request(max_proposed_steps=limit)
    with pytest.raises(PlanContractError, match="max_proposed_steps"):
        planner.validate_plan({"steps": [call()]}, max_proposed_steps=limit)


def test_the_limit_has_no_default_and_unknown_names_are_refused():
    with pytest.raises(TypeError, match="max_proposed_steps"):
        PlanRequest(goal="g", shape="steps")  # type: ignore[call-arg]
    with pytest.raises(PlanContractError, match="unknown plan shape"):
        request("novel")
    with pytest.raises(PlanContractError, match="unknown step type"):
        request(tools=("rm_rf",))


# --- the limit counts a model's own steps and nothing else ---------------------------------


@pytest.mark.parametrize("count", [1, 12, 13, 30, 31, 400])
def test_without_a_limit_a_plan_of_any_length_is_read(count):
    assert len(planner.read(request(), {"steps": [call()] * count}).steps) == count


def test_an_explicit_limit_refuses_one_more_with_usable_feedback():
    limited = request(max_proposed_steps=5)
    assert len(planner.read(limited, {"steps": [call()] * 5}).steps) == 5
    with pytest.raises(PlanValidationError, match=r"too many steps \(6 > 5\)"):
        planner.read(limited, {"steps": [call()] * 6})


def test_steps_added_by_the_repair_are_not_counted_against_the_model():
    limited = request("build", max_proposed_steps=1)
    proposed = planner.read(limited, {"steps": [write("app.js")]})
    repaired, problems = planner.repair_build(proposed)
    assert not problems
    assert files(repaired) == ["app.js", "index.html"]
    assert repaired.steps[-1].type == "package_artifact"
    assert len(planner.validate_plan(repaired.model_dump()).steps) == 3


# --- one request, one prompt and one schema ------------------------------------------------


def test_the_prompt_names_exactly_the_offered_types():
    text = planner.render(request(tools=("model_call", "web_search"))).text
    assert "- model_call: about model_call." in text
    assert "- web_search: about web_search." in text
    assert "input_refs.step_outputs may name only earlier text producers (model_call)" in text
    assert "sees an earlier step's output only" not in text
    assert "pass generated text to a later step (model_call)" in text
    assert '1-based positions, e.g. {"step_outputs": ["1"]}' in text
    assert "compare_models" not in text
    assert "Use web evidence when the host supplies it in context" in text
    assert "Never reference web_search in step_outputs" in text
    assert "document_read" not in text
    assert text.endswith("Goal: Make a tide clock")


@pytest.mark.parametrize("tools", [("web_search",), ("web_search", "create_synthesis")])
def test_no_reference_example_without_both_a_producer_and_a_consumer(tools):
    text = planner.render(request(tools=tools)).text
    assert "Omit input_refs.step_outputs" in text
    assert '{"step_outputs": ["1"]}' not in text
    assert "model_call" not in text and "compare_models" not in text


def test_only_earlier_text_producers_supply_step_outputs():
    tools = ("model_call", "compare_models", "create_synthesis", "web_search")
    asked = request(tools=tools)
    text = planner.render(asked).text
    assert "earlier text producers (model_call, compare_models, create_synthesis)" in text
    assert "For create_synthesis, omit input_refs.step_outputs." in text
    assert "Earlier outputs may be compacted or omitted to fit." in text
    assert "already see every earlier output" not in text
    reader = call(input_refs={"step_outputs": ["1"]})
    for kind in tools[:-1]:
        plan = planner.read(asked, {"steps": [{**call(), "type": kind}, reader]})
        assert plan.steps[1].input_refs == reader["input_refs"]
    with pytest.raises(RetryablePlanValidationError, match="has no output text"):
        planner.read(asked, {"steps": [{**call(), "type": "web_search"}, reader]})


@pytest.mark.parametrize("shape", ["build", "change"])
def test_sandbox_dependencies_use_paths_instead_of_filename_references(shape):
    asked = request(shape, native_schema=True, build=BuildFacts(must_write_files=True))
    text = planner.render(asked).text
    assert "exact path in params.required_input_paths" in text
    assert "Never put filename lists in input_refs" in text
    assert "Omit input_refs on write_file steps" in text
    tools = ("create_synthesis", "write_file")
    native = planner.render(request(shape, tools, native_schema=True)).text
    assert '{"step_outputs": ["1"]}' not in native
    assert "model_call" not in native
    flexible = planner.render(request(shape, tools)).text
    assert "pass generated text to a later step (write_file)" in flexible
    page = write("src/index.html")
    paths = ["src/index.html"]
    with pytest.raises(PlanValidationError, match="input_refs"):
        planner.read(asked, {"steps": [page, {**write("app.js"), "input_refs": paths}]})
    good = planner.read(asked, {"steps": [page, write("app.js", required_input_paths=paths)]})
    assert required_input_paths(good.steps[1]) == paths
    assert good.steps[1].input_refs is None


def test_every_context_part_reaches_the_prompt_and_an_absent_one_adds_nothing():
    parts = {
        "starting_material": "MATERIAL",
        "conversation": "THREAD",
        "review": "REVIEW",
        "tasks": "TASKS",
        "pinned_documents": "PINNED",
        "attached_documents": "DOCS",
        "evidence": "EVIDENCE",
        "skills": "SKILLS",
        "model_team": "TEAM",
        "artifact": "ARTIFACT",
        "repository": "REPOSITORY",
        "constraints": planner.constraints_section(["Use no cookies"]),
        "feedback": "FEEDBACK",
    }
    lines = {"criteria": ("CRITERION",), "unread_documents": ("UNREAD",)}
    full = PlanContext(**parts, **lines, prior_results=True)
    for shape in ("steps", "build"):
        text = planner.render(request(shape, context=full)).text
        for marker in (*parts.values(), "CRITERION", "UNREAD", "Use no cookies"):
            assert marker in text, (shape, marker)
        bare = planner.render(request(shape)).text
        assert len(bare) < len(text)
        for name, value in parts.items():
            assert value not in bare
            one = planner.render(request(shape, context=PlanContext(**{name: value}))).text
            assert value in one and one != bare, (shape, name)


@pytest.mark.parametrize("native", [False, True])
def test_a_host_may_ask_for_requirements_without_a_bound(native: bool):
    asked = planner.render(
        request("build", native_schema=native, requirements=RequirementLimits(min_chars=3))
    )
    assert "`requirements`: the things a person must be able to do" in asked.text
    assert "name the things a user might expect" in asked.text
    assert "None" not in asked.text and "up to" not in asked.text
    if not native:
        assert asked.schema is planner.reply_schema(request("build", requirements=LIMITS))
        return
    bounded = planner.reply_schema(request("build", native_schema=True, requirements=LIMITS))
    assert isinstance(asked.schema, dict) and isinstance(bounded, dict)
    fields = asked.schema["properties"]
    assert fields["requirements"] == {
        "type": "array",
        "minItems": 1,
        "items": {"type": "string", "minLength": 3},
    }
    assert fields["kept_after_reload"] == {
        "type": "array",
        "items": {"type": "integer", "minimum": 1},
    }
    assert fields["not_included"] == {"type": "array", "items": {"type": "string"}}
    # The bounds are the only difference from a request that sets them.
    assert asked.schema["required"] == bounded["required"]
    for name in ("requirements", "kept_after_reload", "not_included"):
        bounded["properties"][name] = fields[name]
    assert asked.schema == bounded


@pytest.mark.parametrize("name", ["max_items", "max_chars", "max_left_out", "left_out_max_chars"])
def test_each_requirement_bound_is_a_choice_of_its_own(name: str):
    limits = RequirementLimits(**{name: 7})
    asked = planner.render(request("build", native_schema=True, requirements=limits))
    # The number of items bounds both lists and the numbers that refer to the first.
    assert json.dumps(asked.schema).count(": 7") == (3 if name == "max_items" else 1)
    assert ("the 1 to 7 things" in asked.text) == (name == "max_items")
    assert ("up to 7 things" in asked.text) == (name == "max_left_out")


def test_a_build_prompt_follows_the_facts_it_is_given():
    def text(**facts: Any) -> str:
        return planner.render(request("build", build=BuildFacts(**facts))).text

    assert "start with root index.html" in text()
    assert "Put all CSS and JavaScript inline" in text(single_page=True)
    assert "at most 4096 output tokens" in text(file_output_tokens=4096)
    assert "STACK" in text(stack_guidance="STACK")
    assert "tides.csv" in text(required_paths=("tides.csv",))
    native = request("build", native_schema=True, build=BuildFacts(must_write_files=True))
    assert "Put only write_file specifications in steps" in planner.render(native).text
    asked = planner.render(request("build", requirements=LIMITS)).text
    assert "the 1 to 6 things a person must" in asked
    # Without a step that writes files there is nothing to build with: an ordinary plan is asked.
    assert "smallest complete plan" in planner.render(request("build", ("model_call",))).text


def test_a_change_prompt_carries_the_saved_application():
    context = PlanContext(
        artifact="MANIFEST", conversation="THREAD", attached_documents="DOCS", feedback="WHY"
    )
    for native, restart, scripts in [
        (True, False, False),
        (False, True, False),
        (False,) * 2 + (True,),
    ]:
        facts = BuildFacts(
            required_paths=("a.html",),
            must_write_files=True,
            restart=restart,
            entry_scripts=scripts,
            single_page=restart,
            file_output_tokens=2048,
        )
        text = planner.render(
            request("change", context=context, native_schema=native, build=facts)
        ).text
        for marker in ("MANIFEST", "THREAD", "DOCS", "WHY", "Make a tide clock"):
            assert marker in text


def test_unready_tools_and_a_checkpoint_are_explained():
    blocked = (UnavailableStep("run_check", "runner_offline", "Start the runner."),)
    text = planner.render(request(unavailable=blocked)).text
    assert "run_check [runner_offline]" in text
    assert "Start the runner." not in text  # an operator's remedy is not the model's to perform
    ask = request(tools=("model_call", "research_iterate"), checkpoint=True)
    assert (
        planner.render(ask).text != planner.render(dataclasses.replace(ask, checkpoint=False)).text
    )


def test_the_reply_schema_follows_the_request():
    from slimx_agent.planner import schema

    def shape(*args: Any, **facts: Any) -> Any:
        return planner.reply_schema(request(*args, **facts))

    assert shape() is schema.SlimXAgentPlan
    assert shape("build") is schema.SlimXAgentPlan
    assert shape("build", requirements=LIMITS) is schema.SlimXBuildPlan
    assert shape("change") is schema.SlimXApplicationPlan
    assert shape("build", native_schema=True, ask_intended_result=True) is (
        schema.SlimXInterpretedPlan
    )
    assert shape(native_schema=True) is schema.SlimXAgentPlan  # only file plans are enforced
    assert shape("graph") == graph.PLAN_SCHEMA and shape("graph") is not graph.PLAN_SCHEMA


def test_an_enforced_schema_bounds_steps_only_when_asked():
    free = planner.reply_schema(request("build", native_schema=True))
    assert isinstance(free, dict)
    assert "maxItems" not in json.dumps(free)
    files_only = BuildFacts(must_write_files=True)
    bound = planner.reply_schema(
        request("build", native_schema=True, max_proposed_steps=7, build=files_only)
    )
    assert isinstance(bound, dict)
    for name in ("steps", "before_files", "after_files"):
        assert bound["properties"][name]["maxItems"] == 7
    assert "write_file" not in json.dumps(bound["properties"]["before_files"])
    asked = planner.reply_schema(request("build", native_schema=True, requirements=LIMITS))
    assert isinstance(asked, dict)
    # A grammar writes required properties first, in this order.
    assert asked["required"] == ["requirements", "kept_after_reload", "not_included", "steps"]
    for decided, options in ((None, ["update", "documentation"]), ("update", ["update"])):
        change = planner.reply_schema(
            request("change", native_schema=True, build=BuildFacts(deliverable=decided))
        )
        assert isinstance(change, dict)
        assert change["properties"]["deliverable"] == {"enum": options}
        assert change["required"][:2] == ["deliverable", "change_check"]


def test_a_schema_handed_out_is_the_callers_own():
    first = planner.reply_schema(request("build", native_schema=True))
    assert isinstance(first, dict)
    pristine = copy.deepcopy(first)
    first["properties"].clear()
    assert planner.reply_schema(request("build", native_schema=True)) == pristine


# --- reading a reply -----------------------------------------------------------------------


def test_a_reply_may_use_only_what_was_offered_and_is_ready():
    blocked = (UnavailableStep("document_read", "index_missing", "Rebuild it."),)
    asked = request(unavailable=blocked)
    web = {"title": "Look", "type": "web_search", "instruction": "tides"}
    with pytest.raises(PlanValidationError, match="unadvertised type 'web_search'"):
        planner.read(asked, {"steps": [web]})
    document = {"title": "Read", "type": "document_read", "instruction": "the almanac"}
    with pytest.raises(PlanValidationError, match="reason_code=index_missing"):
        planner.read(asked, {"steps": [document]})
    withheld = request(tools=("model_call",), unavailable=blocked)
    with pytest.raises(PlanValidationError, match=r"index_missing; remediation=Rebuild it\."):
        planner.read(withheld, {"steps": [document]})


def test_references_are_filtered_by_the_hosts_own_keys():
    steps = {"steps": [call(input_refs={"notes": ["n1"], "gossip": ["g"], "empty": []})]}
    kept = planner.read(request(), steps)
    assert kept.steps[0].input_refs == {"notes": ["n1"], "gossip": ["g"], "empty": []}
    read = planner.read(request(reference_keys=frozenset({"notes"})), steps)
    assert read.steps[0].input_refs == {"notes": ["n1"]}
    assert len(read.assumptions) == 1 and "'gossip'" in read.assumptions[0]


def test_step_references_follow_their_producer():
    raw = {
        "steps": [
            {"title": "x", "type": "nonsense"},
            call("First"),
            call("Second", input_refs={"step_outputs": ["2"]}),
            {**call("Sum"), "type": "create_synthesis", "input_refs": {"step_outputs": [2]}},
        ]
    }
    read = planner.read(request(), raw)
    assert read.steps[1].input_refs == {"step_outputs": ["1"]}  # renumbered after the drop
    assert read.steps[2].input_refs is None  # synthesis context is assembled automatically
    for refs in (["1"], ["2"], ["x"], ["0"]):
        with pytest.raises(RetryablePlanValidationError):
            planner.read(request(), {"steps": [call(input_refs={"step_outputs": refs})]})
    gone = {"steps": [{"type": "nonsense"}, call(input_refs={"step_outputs": ["1"]})]}
    with pytest.raises(RetryablePlanValidationError, match="removed: not an allowed step type"):
        planner.read(request(), gone)


def test_reading_and_repairing_never_change_what_the_caller_passed():
    raw = {"steps": [write("app.js", provides=" id:go ", content="x", file_operation="edit")]}
    before = copy.deepcopy(raw)
    proposed = planner.read(request("build"), raw)
    held = proposed.model_dump()
    planner.repair_build(proposed, existing_paths=["app.js"])
    assert raw == before
    assert proposed.model_dump() == held


def test_a_stored_plan_is_read_without_todays_offer_or_limit():
    stored = {"steps": [call() for _ in range(45)] + [{"title": "Look", "type": "web_search"}]}
    assert len(planner.validate_plan(stored).steps) == 46
    with pytest.raises(PlanValidationError, match="Unsupported step type"):
        planner.validate_plan({"steps": [{"title": "t", "type": "rm_rf"}]})
    with pytest.raises(PlanValidationError, match="'?path"):
        planner.validate_plan({"steps": [write("a.js", required_input_paths=["../secret"])]})


# --- positions, step ids and copies --------------------------------------------------------


class Row:
    """A stored step, as a host keeps it."""

    def __init__(self, name: str, refs: Any = None) -> None:
        self.id = uuid.uuid5(uuid.NAMESPACE_URL, name)
        self.input_refs_json = refs


def test_references_are_bound_to_ids_and_back():
    rows = [Row("a"), Row("b", {"step_outputs": ["1", "1"], "notes": ["n"]}), Row("c", {})]
    bind_step_outputs(rows)
    producer, reader = rows[0].id, rows[1]
    assert reader.input_refs_json == {"step_outputs": [str(producer)], "notes": ["n"]}
    copied = copied_input_refs(reader, {producer: 4}, carry=False)
    assert copied == {"step_outputs": ["4"], "notes": ["n"]}
    # The producer is not copied: a continuation carries its output, a template cannot.
    carried = copied_input_refs(reader, {}, carry=True)
    assert carried == {CARRIED_STEP_OUTPUTS_REF: [str(producer)], "notes": ["n"]}
    assert copied_input_refs(reader, {}, carry=False) == {"notes": ["n"]}
    assert copied_input_refs(Row("d", {"step_outputs": ["?"]}), {}, carry=False) is None
    assert copied_input_refs(Row("e", {"notes": ["n"]}), {}, carry=False) == {"notes": ["n"]}
    with pytest.raises(ValueError, match="not an earlier step"):
        bind_step_outputs([Row("f", {"step_outputs": ["1"]})])


def test_references_survive_steps_being_added_and_moved():
    first, second = plan(call("First"), call("Second", input_refs={"step_outputs": ["1"]})).steps
    extra = plan(call("Extra")).steps[0]
    problems = rebind_step_outputs([first, second], [extra, first, second])
    assert not problems
    assert second.input_refs == {"step_outputs": ["2"]}
    assert (
        "which the plan repair removed" in rebind_step_outputs([extra, first, second], [second])[0]
    )


# --- build repair --------------------------------------------------------------------------


def test_requested_files_are_added_however_long_the_plan_is():
    many = [write(f"part{i}.js") for i in range(60)]
    repaired, problems = planner.repair_build(
        plan(*many), required_paths=["index.html", "tides.csv"]
    )
    assert not problems
    assert files(repaired)[-2:] == ["index.html", "tides.csv"]
    assert len(repaired.steps) == 63


@pytest.mark.parametrize(
    ("steps", "facts", "said"),
    [
        ([call()], {}, "must create the deliverable"),
        ([write("notes.md")], {}, "writes only documents"),
        ([write("Tides.csv")], {"required_paths": ["tides.csv"]}, "differs only in case"),
        ([write("a.js", required_input_paths=["b.js"])], {}, "not created by an earlier step"),
        ([write("a.js", uses=["id:go"])], {}, "Declare id:go in an earlier file"),
        (
            [write("a.js", provides=["id:go"]), write("b.js", uses=["id:go"])],
            {},
            "Declare the other file a.js",
        ),
        (
            [write("a.js", provides=["id:go"]), write("b.js", provides=["id:go"])],
            {},
            "Only one file may provide id:go",
        ),
        ([write("a.js", provides=["no good"])], {}, "needs a name such as"),
        ([write()], {}, "path"),
    ],
)
def test_what_a_repair_cannot_settle_is_fed_back(steps, facts, said):
    _, problems = planner.repair_build(plan(*steps), **facts)
    assert any(said in problem for problem in problems), problems


def test_a_second_spelling_of_one_file_is_asked_again():
    twice = plan(write("a.html"), write("./a.html"))
    with pytest.raises(RetryablePlanValidationError, match="scheduled more than once"):
        planner.repair_build(twice, initial_file_specs=True)


def test_the_host_answers_what_text_and_names_mean():
    checks = BuildChecks(
        placeholder=lambda path, text: "a stub" if "..." in text else None,
        destination=lambda title, instruction: "found.html" if "page" in instruction else None,
    )
    unnamed = {**write(), "instruction": "the page"}
    repaired, problems = planner.repair_build(
        plan(unnamed, write("b.js", content="..."), write("c.js", content="let a = 1")),
        checks=checks,
    )
    assert not problems
    assert files(repaired) == ["found.html", "b.js", "c.js"]
    second, third = repaired.steps[1].params, repaired.steps[2].params
    assert second is not None and third is not None
    assert "content" not in second
    assert second["_planner_content_discarded"]["reason"] == "a stub"
    assert third["content"] == "let a = 1"


def test_archives_are_dropped_and_packaging_moves_last():
    package = {"title": "Zip", "type": "package_artifact", "instruction": "zip"}
    repaired, problems = planner.repair_build(
        plan(write("index.html"), write("build.zip"), package, write("app.js"))
    )
    assert not problems
    assert files(repaired) == ["index.html", "app.js"]
    assert [step.type for step in repaired.steps].count("package_artifact") == 1
    assert repaired.steps[-1].type == "package_artifact"


def test_an_update_is_generated_from_the_current_file():
    repaired, problems = planner.repair_build(
        plan(
            write("app.js", file_operation="edit", content="old", provides=["id:a"], uses=["id:a"])
        ),
        existing_paths=["app.js", "index.html"],
        implementation_revision=True,
    )
    assert not problems
    params = repaired.steps[0].params
    assert params is not None
    assert params["file_operation"] == "update"
    assert params["_planner_file_operation"] == "edit"
    assert params["required_input_paths"] == ["app.js"]
    assert "content" not in params and "provides" not in params


def test_documents_take_the_requested_spelling():
    repaired, problems = planner.repair_build(
        plan(write("docs/Guide.md", file_operation="create")),
        required_paths=["docs/GUIDE.md"],
        allow_document_only=True,
    )
    assert not problems and files(repaired) == ["docs/GUIDE.md"]
    assert only_document_paths(["a.md", "b.txt"]) and not only_document_paths([])


def test_files_staged_at_execution_are_not_guessed():
    stage = {"title": "Stage", "type": "stage_files", "instruction": "stage"}
    repaired, problems = planner.repair_build(
        plan(stage, write("index.html", required_input_paths=["lib.js"]))
    )
    assert not problems
    params = repaired.steps[1].params
    assert params is not None and "file_operation" not in params


@pytest.mark.parametrize("value", ["a.js", [1], [""], ["/etc/passwd"], ["a\\b"], ["a.js", "a.js"]])
def test_working_inputs_are_relative_named_files(value):
    step = plan(call()).steps[0]
    step.params = {"required_input_paths": value}
    if value == ["a.js", "a.js"]:
        assert required_input_paths(step) == ["a.js"]
    else:
        with pytest.raises(StepExecutionError):
            required_input_paths(step)


def test_shared_names_are_checked():
    assert file_interfaces({"provides": ["id:a"], "uses": []}) == (["id:a"], [])
    for bad in ({"provides": "id:a"}, {"uses": ["id:a", "id:a"]}, {"uses": ["plain"]}):
        with pytest.raises(StepExecutionError):
            file_interfaces(bad)


def choices(node: Any) -> list[Any]:
    """Every ``enum`` and ``anyOf`` in a schema."""
    if isinstance(node, list):
        return [found for item in node for found in choices(item)]
    if not isinstance(node, dict):
        return []
    here = [node[name] for name in ("enum", "anyOf") if name in node]
    return here + [found for value in node.values() for found in choices(value)]


@pytest.mark.parametrize("shape", ["build", "change"])
@pytest.mark.parametrize("must_write", [True, False])
def test_an_enforced_schema_never_offers_a_choice_nothing_can_match(shape, must_write):
    facts = {"native_schema": True, "build": BuildFacts(must_write_files=must_write)}
    prompt = planner.render(request(shape, ("write_file",), **facts))
    only_files = prompt.schema
    assert "before_files" not in prompt.text and "after_files" not in prompt.text
    assert isinstance(only_files, dict) and all(choices(only_files))
    assert only_files["properties"]["steps"]["items"]["properties"]["type"] == {
        "enum": ["write_file"]
    }
    assert not {"before_files", "after_files"} & only_files["properties"].keys()

    prompt = planner.render(request(shape, ("write_file", "model_call"), **facts))
    mixed = prompt.schema
    assert ("before_files" in prompt.text) is must_write
    assert isinstance(mixed, dict) and ["model_call"] in choices(mixed)
    assert ("before_files" in mixed["properties"]) is must_write


# --- a research checkpoint -----------------------------------------------------------------


def test_research_checkpoint_preserves_proposals_and_remains_subject_to_validation():
    original = AgentPlan.model_validate({"assumptions": ["Local"], "steps": [call("Read")]})
    repaired = planner.with_research_checkpoint(original)
    assert len(original.steps) == 1
    assert repaired.assumptions == original.assumptions
    assert repaired.steps[:-1] == original.steps
    checkpoint = repaired.steps[-1]
    assert checkpoint.type == "research_iterate"
    assert "research ledger" in checkpoint.instruction
    assert not checkpoint.requires_approval
    with pytest.raises(planner.PlanValidationError, match="research_iterate"):
        planner.validate_plan(repaired.model_dump(), offered=["model_call"])
    checkpoint.instruction = "Keep this review."
    assert planner.with_research_checkpoint(repaired) == repaired
    repaired.steps[0].title = "Changed"
    assert original.steps[0].title == "Read"


def test_an_extension_keeps_the_good_steps_within_the_callers_allowance():
    review = {"title": "Again", "type": "research_iterate", "instruction": "review"}
    raw = [
        review,
        review,
        call(input_refs={"step_outputs": ["1"]}),
        call(params="x"),
        "noise",
        {"title": "Search", "type": "web_search", "instruction": "x"},
        call("A"),
        call("B"),
        call("C"),
    ]
    kept = planner.extend(raw, allowed_types=("model_call", "research_iterate"), max_steps=3)
    assert [step.title for step in kept] == ["A", "B", "Again"]
    assert planner.extend("noise", allowed_types=("model_call",), max_steps=3) == []


@pytest.mark.parametrize(("allowance", "kept"), [(-1, []), (0, []), (1, ["A"]), (2, ["A", "B"])])
def test_an_extension_never_exceeds_its_allowance_even_when_nothing_is_left(allowance, kept):
    steps = planner.extend([call("A"), call("B")], allowed_types=TOOLS, max_steps=allowance)
    assert [step.title for step in steps] == kept


def test_the_documented_example_runs_for_a_good_and_a_refused_reply():
    """``docs/planner.md`` is what a new host copies, so it runs as printed."""
    page = Path(__file__).parents[1] / "docs" / "planner.md"
    example = page.read_text(encoding="utf-8").split("```python\n")[1].split("```")[0]
    page_step = {
        "title": "Page",
        "type": "write_file",
        "instruction": "Write the page",
        "params": {"path": "index.html"},
    }

    good: dict[str, Any] = {"host_model_call": lambda text, schema: {"steps": [page_step]}}
    exec(example, good)  # noqa: S102 (this repository's own document)
    assert [step.type for step in good["plan"].steps] == ["write_file", "package_artifact"]
    assert good["feedback"] == ""

    refused: dict[str, Any] = {"host_model_call": lambda text, schema: {"steps": []}}
    exec(example, refused)  # noqa: S102
    assert "plan" not in refused
    assert refused["feedback"] and refused["feedback"] in planner.render(refused["request"]).text


# --- the Progressive document --------------------------------------------------------------

DOCUMENT: dict[str, Any] = {
    "schema": "progressive_plan.v1",
    "goal": "Make a tide clock",
    "components": [
        {"id": "page", "name": "Page", "responsibility": "shows it", "files": ["index.html"]},
        {
            "id": "math",
            "name": "Math",
            "responsibility": "computes it",
            "files": ["tide.js"],
            "depends_on": ["page"],
        },
    ],
    "interfaces": [
        {
            "id": "clock",
            "owner": "page",
            "consumers": ["math"],
            "kind": "dom",
            "contract": "`#clock` holds the time",
        }
    ],
    "rules": [],
    "invariants": [],
    "examples": [{"id": "e1", "text": "It shows high tide", "covers": ["page"], "slice": True}],
}


def document(**changes: Any) -> dict[str, Any]:
    result = graph.normalize_plan({**copy.deepcopy(DOCUMENT), **changes})
    assert isinstance(result, dict), result
    return result


def test_the_document_prompt_and_schema_are_the_graphs_own():
    asked = request(
        "graph",
        context=PlanContext(brief="BRIEF", conversation="THREAD", attached_documents="DOCS"),
    )
    prompt = planner.render(asked)
    for marker in ("progressive_plan.v1", "BRIEF", "THREAD", "DOCS", "Goal: Make a tide clock"):
        assert marker in prompt.text
    assert prompt.schema == graph.PLAN_SCHEMA


def test_one_step_for_each_reviewed_file_at_any_size():
    large = document(
        components=[
            {
                "id": f"c{i}",
                "name": f"C{i}",
                "responsibility": "r",
                "files": [f"c{i}/a.js", f"c{i}/b.css"],
            }
            for i in range(80)
        ],
        interfaces=[],
        examples=[{"id": "e1", "text": "It runs", "covers": ["c0"], "slice": True}],
    )
    steps = graph.derive_steps(large, "contract")
    assert len(files(steps)) == 160
    admitted = graph.admit(steps, offered=TOOLS)
    assert files(admitted) == files(steps)  # no page is added to a reviewed list
    assert {(s.params or {}).get("file_operation") for s in admitted.steps[:160]} == {"create"}


def test_a_file_nobody_owns_and_a_withheld_tool_refuse_the_document():
    steps = graph.derive_steps(document(), "progressive")
    with pytest.raises(PlanValidationError, match="build_plan_repair"):
        graph.admit(steps, offered=TOOLS, required_paths=["almanac.csv"])
    with pytest.raises(PlanValidationError, match="unadvertised type"):
        graph.admit(steps, offered=("model_call",))
    blocked = (UnavailableStep("write_file", "sandbox_offline"),)
    with pytest.raises(PlanValidationError, match="sandbox_offline"):
        graph.admit(steps, offered=TOOLS, unavailable=blocked)


def test_a_rerun_rewrites_only_the_stale_components():
    steps = graph.derive_steps(document(), "progressive", ["math"])
    assert files(steps) == ["tide.js"]
    marker = (steps.steps[0].params or {})[graph.STAGE_KEY]
    assert marker["component"] == "math" and marker["against"] == {"clock": 1}


def test_the_hosts_path_rule_applies_to_documents_and_edits():
    def short(path: str) -> bool:
        return len(path) <= 10

    refused = graph.normalize_plan(copy.deepcopy(DOCUMENT), lambda path: path != "tide.js")
    assert isinstance(refused, graph.PlanRefusal)
    held = graph.normalize_plan(copy.deepcopy(DOCUMENT), short)
    assert isinstance(held, dict)
    edited = graph.apply_edit(
        held,
        {"op": "set", "target": "components", "id": "math", "value": {"files": ["tides/deep.js"]}},
        short,
    )
    assert isinstance(edited, graph.PlanRefusal)


# --- salvage of a weak model's reply -------------------------------------------------------


@pytest.mark.parametrize("data", [None, [], "a plan", 5])
def test_a_reply_that_is_not_an_object_is_refused(data):
    assert planner.repair_plan_data(data) is data
    with pytest.raises(PlanValidationError, match="not a JSON object"):
        planner.read(request(), data)


def test_an_echoed_schema_becomes_clean_feedback():
    echoed = {"assumptions": {"type": "array"}, "steps": {"type": "array"}}
    assert planner.repair_plan_data(echoed) == {"assumptions": [], "steps": []}
    with pytest.raises(PlanValidationError, match="at least one step"):
        planner.read(request(), echoed)


def test_text_under_another_name_is_adopted():
    raw = [
        {"name": "Look", "type": "model_call", "description": "at the tables"},
        {"type": "model_call", "prompt": "Compare the tables"},
        {"type": "document_read"},
        {"title": "Page", "type": "write_file", "params": {"path": "a.html", "instruction": "Do"}},
    ]
    steps = planner.read(request(), {"steps": raw, "assumptions": ["ok", 3]}).steps
    assert [step.title for step in steps] == ["Look", "Compare the tables", "Step 3", "Page"]
    assert steps[0].instruction == "at the tables"
    assert steps[3].instruction == "Do" and steps[3].params == {"path": "a.html"}
    with pytest.raises(PlanValidationError, match="non-empty 'instruction'"):
        planner.read(request(), {"steps": [{"title": "x", "type": "model_call"}]})


def test_a_native_file_plan_is_put_in_execution_order():
    raw = {"before_files": [call()], "steps": [write("a.html")], "after_files": [call("After")]}
    ordered = planner.ordered_build_proposal(raw)
    assert [step["title"] for step in ordered["steps"]] == ["Think", "Write a.html", "After"]
    assert planner.ordered_build_proposal({"steps": []}) == {"steps": []}
    for bad in ({"before_files": "x", "steps": []}, {"before_files": [], "steps": []}):
        with pytest.raises(PlanValidationError):
            planner.ordered_build_proposal(bad)


@pytest.mark.parametrize(
    ("step", "available", "said"),
    [
        ({**call("Implement app.js"), "instruction": "Write the code"}, set(), "advisory text"),
        (write("site/"), set(), "names a directory"),
        (write("a.js", file_operation="write"), set(), "must say whether a.js is a new file"),
        (write("a.js", file_operation="update"), {"b.js"}, "Unknown application update target"),
    ],
)
def test_a_step_that_cannot_do_what_it_says_is_named(step, available, said):
    problem = build_step_problem(plan(step).steps[0], available)
    assert problem is not None and said in problem


def test_the_checkpoint_prompt_changes_on_the_last_round():
    facts: dict[str, Any] = {
        "ledger_text": "LEDGER",
        "gathered_text": "",
        "max_next_steps": 4,
        "max_iterations": 2,
    }
    first = planner.build_research_check_prompt(
        "GOAL", allowed_types=["model_call"], iteration=1, **facts
    )
    assert "ANOTHER review" in first and "LEDGER" in first and "(no step output yet)" in first
    for types, closer in ((["compose_report"], "compose_report"), ([], "create_synthesis")):
        last = planner.build_research_check_prompt(
            "GOAL", allowed_types=types, iteration=2, **facts
        )
        assert "LAST allowed iteration" in last and closer in last


def test_reference_retry_explains_the_limits_of_automatic_context():
    search = {**call(), "type": "web_search", "input_refs": {"step_outputs": ["1"]}}
    with pytest.raises(RetryablePlanValidationError) as error:
        planner.read(request(tools=("model_call", "web_search")), {"steps": [call(), search]})
    assert "does not receive earlier outputs" in str(error.value)
    assert "may be compacted or omitted" in str(error.value)
    assert "already see every earlier output" not in str(error.value)


def test_reference_problems_name_the_step_and_the_reason():
    page = write("a.html")
    cases = [
        (
            [call(), {**page, "type": "document_read", "input_refs": {"step_outputs": ["1"]}}],
            "does not receive earlier outputs",
        ),
        ([page, call(input_refs={"step_outputs": ["1"]})], "has no output text"),
        ([call(input_refs={"step_outputs": ["1"]})], "none: it is the first step"),
    ]
    for steps, said in cases:
        with pytest.raises(RetryablePlanValidationError, match=said):
            plan(*steps)


def test_a_failed_planning_call_carries_its_reason():
    failed = planner.PlanGenerationError("no answer", failure={"reason_code": "timeout"})
    assert failed.failure == {"reason_code": "timeout"}
    assert planner.PlanGenerationError("no answer").failure == {}


def test_only_steps_that_read_files_take_them_and_control_files_never_count():
    for step in (
        {**call(), "type": "create_synthesis", "params": {"required_input_paths": ["a.js"]}},
        write("a.js", required_input_paths=["proposed.patch"]),
    ):
        with pytest.raises(PlanValidationError):
            plan(step)


def test_annotation_application_binds_only_earlier_annotation_calls():
    proposal = call(params={"annotation_window": "page-a"})
    apply = {
        "title": "Apply",
        "type": "apply_annotations",
        "input_refs": {"step_outputs": ["1"]},
    }
    assert plan(proposal, apply).steps[1].input_refs == apply["input_refs"]
    for bad in [
        call(),
        call(params={"annotation_window": " "}),
        {**proposal, "type": "compare_models"},
        {**proposal, "type": "create_synthesis"},
    ]:
        with pytest.raises(RetryablePlanValidationError, match="annotation model_call"):
            plan(bad, apply)
    for refs in [
        {},
        {"step_outputs": []},
        {"step_outputs": ["1"], "carried_step_outputs": ["foreign"]},
        {"step_outputs": ["1"], "document_ids": ["untrusted"]},
    ]:
        with pytest.raises(RetryablePlanValidationError, match="apply_annotations"):
            plan(proposal, {**apply, "input_refs": refs})
    with pytest.raises(RetryablePlanValidationError, match="apply_annotations"):
        plan(proposal, {**apply, "params": {"labels": ["injected"]}})
    assert not planner.extend(
        [{"title": "Apply", "type": "apply_annotations"}],
        allowed_types=["apply_annotations"],
        max_steps=1,
    )


def test_annotation_prompt_and_copy_do_not_grant_another_attempts_write():
    tools = ("model_call", "apply_annotations")
    assert "annotation_window" in planner.render(request(tools=tools)).text
    assert "annotation_window" not in planner.render(request()).text
    producer = uuid.uuid4()
    from types import SimpleNamespace

    apply = SimpleNamespace(
        type="apply_annotations", input_refs_json={"step_outputs": [str(producer)]}
    )
    assert copied_input_refs(apply, {producer: 1}, carry=True) == {"step_outputs": ["1"]}
    with pytest.raises(ValueError, match="apply_annotations"):
        copied_input_refs(apply, {}, carry=True)
    apply.input_refs_json["carried_step_outputs"] = [str(uuid.uuid4())]
    with pytest.raises(ValueError, match="apply_annotations"):
        copied_input_refs(apply, {producer: 1}, carry=False)


def test_review_tracks_implicit_obligations_through_drops_and_insertions():
    proposal = {
        "steps": [
            {"type": "check_price", "title": "do not copy this", "prompt": "confidential"},
            call("sensitive source"),
            write("math.js", content="secret bytes"),
            call("Explain", input_refs={"step_outputs": ["2"]}),
        ]
    }
    expected = {"price": [1], "calculation": [2]}
    with pytest.raises(planner.MissingEvidence) as exc:
        planner.read_review(
            request("build"), proposal, requirement_producers=expected, delivery="browser"
        )
    assert exc.value.missing == ("price",)
    changes = exc.value.changes
    assert (
        changes[0].original,
        changes[0].final,
        changes[0].step_type,
        changes[0].requirements,
    ) == (1, None, "check_price", ("price",))
    assert changes[1].final == 1 and changes[1].requirements == ("calculation",)
    assert any(item.operation == "insert" and item.path == "index.html" for item in changes)
    assert not any(
        token in repr(changes) for token in ("sensitive", "secret", "confidential", "do not copy")
    )
    recovered = planner.read_review(
        request("build"),
        proposal,
        requirement_producers=expected,
        independently_verified=frozenset({"price"}),
        delivery="browser",
    )
    assert recovered.plan.steps[3].input_refs == {"step_outputs": ["1"]}
    assert recovered.plan.steps[0].title == "sensitive source"
    assert recovered.producers == {"price": (), "calculation": (1,)}
    proposal["steps"][-1]["input_refs"]["step_outputs"] = ["1"]
    with pytest.raises(RetryablePlanValidationError, match="removed"):
        planner.read_review(request("build"), proposal, delivery="browser")


def test_legacy_repair_names_the_dropped_position_without_repeating_the_prompt():
    value = planner.read(request(), {"steps": [{"type": "invented", "title": "private"}, call()]})
    assert "1" in value.assumptions[-1] and "private" not in repr(value.assumptions)


def test_review_distinguishes_library_page_and_graph_using_accepted_delivery():
    raw = {"steps": [write("math.js")]}
    for delivery, expected in [
        ("library", ["math.js"]),
        ("graph", ["math.js"]),
        ("browser", ["math.js", "index.html"]),
    ]:
        reviewed = planner.read_review(
            request("build", max_proposed_steps=1), raw, delivery=delivery
        )
        assert files(reviewed.plan) == expected
        assert reviewed.plan.steps[-1].type == "package_artifact"
    with pytest.raises(PlanValidationError, match="unadvertised"):
        planner.read_review(request("build", tools=("write_file",)), raw, delivery="browser")
    with pytest.raises(PlanValidationError, match="unadvertised"):
        planner.read_review(
            request(), {"steps": [{"type": "web_search", "title": "Search"}, call()]}
        )
    with pytest.raises(PlanValidationError, match="too many steps"):
        planner.read_review(request(max_proposed_steps=274), {"steps": [call()] * 275})
    assert len(planner.read_review(request(), {"steps": [call()] * 275}).plan.steps) == 275


def test_review_does_not_transfer_an_annotation_to_the_wrong_step():
    data = {
        "steps": [
            {"type": "made_up"},
            call(params={"annotation_window": "selected"}),
            {"type": "apply_annotations", "title": "Apply", "input_refs": {"step_outputs": ["2"]}},
        ]
    }
    scope = request(tools=("model_call", "apply_annotations"))
    reviewed = planner.read_review(scope, data)
    assert reviewed.changes[-1].references == (1,)
    assert reviewed.plan.steps[-1].input_refs == {"step_outputs": ["1"]}
    with pytest.raises(ValueError, match="positions"):
        planner.read_review(scope, data, requirement_producers={"source": [False]})
    with pytest.raises(PlanValidationError, match="too many steps"):
        planner.read_review(request(max_proposed_steps=2), data)


def test_build_removal_invalidates_an_implicit_evidence_producer():
    with pytest.raises(planner.MissingEvidence) as exc:
        planner.read_review(
            request("build"),
            {"steps": [write("build.zip"), write("main.js")]},
            requirement_producers={"report": [1]},
        )
    assert exc.value.changes[0].reason == "build_repair"
    with pytest.raises(RetryablePlanValidationError, match="deliverable"):
        planner.read_review(request("build"), {"steps": [call()]})
    with pytest.raises(ValueError, match="delivery"):
        planner.repair_build(plan(write("main.js")), delivery="typo")
    with pytest.raises(PlanValidationError, match="at least"):
        planner.read_review(request("build"), {"steps": []})
