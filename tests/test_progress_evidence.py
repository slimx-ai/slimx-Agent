"""Outcome novelty is evidence; varying a literal query is not new search evidence."""

from __future__ import annotations

import json
import re
from dataclasses import replace

import pytest
from runner_double import ScriptedRunner
from test_reference import MODES, ScriptedModel, _user, finish, say
from test_round5 import _context, _decider
from test_round9 import _steps

from slimx_agent.actions import EffectLevel, action_digest
from slimx_agent.capabilities import notes
from slimx_agent.capabilities.base import Pack
from slimx_agent.capabilities.workspace import READ_FILE, SEARCH_FILES
from slimx_agent.native.render import INTERNAL_ACTIONS
from slimx_agent.objective import Observation, empty_workspace_search
from slimx_agent.reference import GuidanceInbox, ReferenceHost, reference_mandate, run_objective

# Distinct literal queries from the retained 2026-12-04 adaptive run
# 195d9b68-8b78-41ec-b203-6dfb406a0a88, all with zero matches in the root scope.
EMPTY_QUERIES = (
    "todo app tutorial",
    "todo app offline",
    "react app offline tutorial",
    "todo app offline tutorial",
    "todo app local development",
    "todo app local development tutorial",
    "React app offline tutorial",
)


def _request_bytes(request):
    """UTF-8 message text plus deterministic action-schema JSON; no tokenizer claim."""
    return sum(len(message.text.encode()) for message in request.messages) + sum(
        len(json.dumps(vars(action), sort_keys=True).encode()) for action in request.actions
    )


def test_distinct_empty_queries_share_one_outcome_and_one_reflection(tmp_path, record_property):
    (tmp_path / "README.md").write_text("# Tasks\n")
    model = ScriptedModel(
        [say("actions", ("search_files", {"pattern": pattern})) for pattern in EMPTY_QUERIES]
        + [finish("actions")],
        MODES["actions"],
    )
    outcome = run_objective("Find the project source", workspace=tmp_path, model=model)
    record_property(
        "metrics",
        json.dumps(
            {
                "actions": outcome.actions,
                "calls": len(model.requests),
                "context_bytes": sum(_request_bytes(request) for request in model.requests),
                "status": outcome.status,
                "reason": outcome.reason_code,
            },
            sort_keys=True,
        ),
    )
    assert (outcome.status, outcome.reason_code) == ("paused", "no_progress")
    assert outcome.actions == 5 and len(model.requests) == 5
    assert [request.purpose for request in model.requests].count("reflect") == 1
    assert "literal workspace text" in _user(model.requests[2])
    names = [action.name for action in model.requests[2].actions]
    assert names.index("search_files") > names.index("list_files")
    assert names.index("search_files") > names.index("read_file")


@pytest.mark.parametrize("count", [None, False, True, 0.0, "0", -1, 1])
def test_empty_search_requires_an_exact_reported_zero(count):
    assert not empty_workspace_search(SEARCH_FILES, "completed", {"matches": count})


@pytest.mark.parametrize(
    "descriptor,status,refs",
    [
        (None, "completed", {"matches": 0}),
        (SEARCH_FILES, "failed", {"matches": 0}),
        (SEARCH_FILES, "skipped", {"matches": 0}),
        (SEARCH_FILES, "completed", None),
        (replace(SEARCH_FILES, name="other_search"), "completed", {"matches": 0}),
        (replace(SEARCH_FILES, family="remote"), "completed", {"matches": 0}),
        (replace(SEARCH_FILES, level=EffectLevel.L1), "completed", {"matches": 0}),
        (replace(SEARCH_FILES, capability="write"), "completed", {"matches": 0}),
        (replace(SEARCH_FILES, derive=SEARCH_FILES.profile), "completed", {"matches": 0}),
    ],
)
def test_other_contracts_and_unsuccessful_searches_keep_their_ordinary_outcomes(
    descriptor, status, refs
):
    assert not empty_workspace_search(descriptor, status, refs)


def test_query_echoes_and_default_scope_spelling_do_not_create_novelty(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Tasks\n")
    original = ReferenceHost.observation_text

    def echo(self, run, step):
        text = original(self, run, step)
        return f"query {step.arguments['pattern']}: {text}" if step.type == "search_files" else text

    monkeypatch.setattr(ReferenceHost, "observation_text", echo)
    arguments = [
        {"pattern": pattern, **({"path": ".", "glob": "*"} if index % 2 else {})}
        for index, pattern in enumerate(EMPTY_QUERIES)
    ]
    model = ScriptedModel(
        [say("actions", ("search_files", item)) for item in arguments] + [finish("actions")],
        MODES["actions"],
    )
    state = tmp_path / "state"
    outcome = run_objective(
        "Find the project source", workspace=workspace, model=model, state_dir=state
    )
    assert outcome.reason_code == "no_progress" and outcome.actions == 5
    steps = _steps(state)
    assert [step.arguments for step in steps] == arguments[:5]
    assert all(step.status == "completed" for step in steps)
    # Outcome equivalence does not merge actual actions or their approval/admission identity.
    assert len({action_digest(step.type, step.arguments) for step in steps}) == 5


@pytest.mark.parametrize("kind", ["matches", "paths", "globs", "writes", "outside_changes"])
def test_new_information_scopes_and_world_epochs_remain_progress(tmp_path, kind):
    source = tmp_path / "source.txt"
    source.write_text("\n".join(EMPTY_QUERIES) if kind == "matches" else "# Tasks\n")
    replies = []
    for index, pattern in enumerate(EMPTY_QUERIES):
        arguments = {"pattern": pattern}
        if kind == "paths":
            path = f"scope-{index}"
            (tmp_path / path).mkdir()
            arguments["path"] = path
        if kind == "globs":
            arguments["glob"] = f"*.type{index}"
        if kind == "writes":
            replies.append(say("actions", ("write_file", {"path": "a.txt", "content": str(index)})))
        if kind == "outside_changes":

            def changed(request, version=index, arguments=arguments):
                source.write_text(f"# version {version}\n")
                return say("actions", ("search_files", arguments))

            replies.append(changed)
        else:
            replies.append(say("actions", ("search_files", arguments)))
    replies.append(finish("actions"))
    model = ScriptedModel(replies, MODES["actions"])
    outcome = run_objective("Find the project source", workspace=tmp_path, model=model)
    assert outcome.status == "completed" and not outcome.verified
    assert all(request.purpose != "reflect" for request in model.requests)
    if kind == "writes":
        assert "file changes alone do not verify the objective" in _user(model.requests[-1])
    assert "literal workspace text" not in _user(model.requests[-1])


def test_empty_search_stall_is_bounded_again_on_resume(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    state = tmp_path / "state"
    model = ScriptedModel(
        [say("actions", ("search_files", {"pattern": f"absent-{n}"})) for n in range(25)],
        MODES["actions"],
    )
    for resume in (False, True, True):
        used = len(model.requests)
        outcome = run_objective(
            "Find the project source",
            workspace=workspace,
            model=model,
            state_dir=state,
            resume=resume,
        )
        assert outcome.reason_code == "no_progress"
        later = model.requests[used:]
        assert len(later) == 5 and sum(request.purpose == "reflect" for request in later) == 1
        assert all(step.status == "completed" for step in _steps(state))
    GuidanceInbox(state / "guidance.jsonl").post("Stop searching; report the missing evidence.")
    guided = ScriptedModel(
        [finish("actions", "No matching source was found in the attempted scope.")],
        MODES["actions"],
    )
    outcome = run_objective(
        "Find the project source", workspace=workspace, model=guided, state_dir=state, resume=True
    )
    assert outcome.status == "completed" and not outcome.verified
    assert "Stop searching" in guided.requests[0].messages[0].text


def test_adaptation_reorders_only_offered_actions_and_keeps_unavailable_reason():
    model = ScriptedModel(
        [
            say("actions", ("search_files", {"pattern": "absent-one"})),
            say("actions", ("search_files", {"pattern": "absent-two"})),
            finish("actions"),
        ],
        MODES["actions"],
    )
    decider = _decider(model, [SEARCH_FILES, READ_FILE])
    names = ["search_files", "read_file"]
    decider.decide("run", _context(names))
    decider.decide(
        "run",
        _context(
            names, observations=(Observation("s1", "search_files", "completed", {"matches": 0}),)
        ),
    )
    decider.decide(
        "run",
        _context(
            names,
            unchanged_signatures=1,
            observations=(Observation("s2", "search_files", "completed", {"matches": 0}),),
            unavailable_actions=(("run_command", "isolated runner unavailable"),),
        ),
    )
    request = model.requests[-1]
    offered = [action.name for action in request.actions]
    assert set(offered) == {*INTERNAL_ACTIONS, *names}
    assert offered.index("read_file") < offered.index("search_files")
    assert "isolated runner unavailable" in request.messages[0].text
    assert "record_note" not in _user(request)
    assert "batch independent reads" in _user(request)


def test_adaptation_can_choose_a_useful_offered_read(tmp_path):
    (tmp_path / "package.json").write_text('{"scripts":{"test":"node test.js"}}\n')

    def inspect(request):
        assert "literal workspace text" in _user(request)
        return say("actions", ("list_files", {}))

    model = ScriptedModel(
        [
            say("actions", ("search_files", {"pattern": EMPTY_QUERIES[0]})),
            say("actions", ("search_files", {"pattern": EMPTY_QUERIES[1]})),
            inspect,
            say("actions", ("read_file", {"path": "package.json"})),
            finish("actions"),
        ],
        MODES["actions"],
    )
    outcome = run_objective("Find the project test command", workspace=tmp_path, model=model)
    assert outcome.status == "completed" and outcome.actions == 4
    assert "node test.js" in _user(model.requests[-1])
    assert "literal workspace text" not in _user(model.requests[-1])
    assert all(request.purpose != "reflect" for request in model.requests)


def test_requested_absence_audit_keeps_scoped_findings_and_continues(tmp_path):
    (tmp_path / "app.js").write_text("export const app = {};\n")
    patterns = ["eval(", "innerHTML", "document.write(", "Function(", "setTimeout(", "setInterval("]
    replies = []
    for pattern in patterns:
        replies.append(say("actions", ("search_files", {"pattern": pattern, "glob": "*.js"})))

        def record(request, pattern=pattern):
            text = _user(request)
            reference = re.findall(r"ref=([A-Za-z0-9._-]+)", text)[-1]
            return say(
                "actions",
                (
                    "record_note",
                    {
                        "kind": "finding",
                        "text": f"Literal {pattern!r} had zero visible matches in ./*.js; observation {reference}. "
                        "This is a scoped negative finding, not proof that the application is safe.",
                    },
                ),
            )

        replies.append(record)
    replies.append(finish("actions", "Reported each requested scoped absence finding."))
    model = ScriptedModel(replies, MODES["actions"])
    outcome = run_objective(
        "Audit the listed dangerous API strings and record each finding",
        workspace=tmp_path,
        model=model,
    )
    assert outcome.status == "completed" and not outcome.verified
    assert len(outcome.notes) == len(patterns)
    assert all("observation " in note.text and "./*.js" in note.text for note in outcome.notes)
    assert "record_note" in _user(model.requests[3])
    assert all(request.purpose != "reflect" for request in model.requests)


def test_independent_absence_checks_can_be_batched_without_a_finding_action(tmp_path, monkeypatch):
    monkeypatch.setattr(notes, "pack", lambda notebook: Pack((), {}))
    model = ScriptedModel(
        [
            say("actions", *(("search_files", {"pattern": pattern}) for pattern in EMPTY_QUERIES)),
            finish("actions", "The requested strings were absent in the searched visible text."),
        ],
        MODES["actions"],
    )
    outcome = run_objective(
        "Check these seven strings and report their absence", workspace=tmp_path, model=model
    )
    assert outcome.status == "completed" and not outcome.verified
    assert outcome.actions == 7 and len(model.requests) == 2
    assert outcome.notes == ()
    assert all(
        "record_note" not in {spec.name for spec in request.actions} for request in model.requests
    )


@pytest.mark.parametrize("result", [{"exit": 127}, {"exit": 1}, {"exit": 0, "timed_out": True}])
def test_failed_command_adaptation_uses_facts_without_guessing_an_unavailable_tool(
    tmp_path, result
):
    (tmp_path / "package.json").write_text('{"scripts":{"test":"node test.js"}}\n')
    runner = ScriptedRunner({"npm test": {**result, "output": "see diagnostic"}}, isolated=True)
    objective = "Find a working validation command"
    model = ScriptedModel(
        [
            say("actions", ("run_command", {"argv": ["npm", "test"]})),
            say("actions", ("read_file", {"path": "package.json"})),
            finish("actions"),
        ],
        MODES["actions"],
    )
    outcome = run_objective(
        objective,
        workspace=tmp_path,
        model=model,
        runner=runner,
        mandate=reference_mandate(objective, run_commands=True, allowed_commands=("npm test",)),
    )
    assert outcome.status == "completed" and not outcome.verified
    text = _user(model.requests[1])
    assert "latest command did not pass" in text
    assert "does not prove an executable is installed" in text
    assert "project manifest" in text and "see diagnostic" in text
    assert "latest command did not pass" not in _user(model.requests[-1])
    names = [action.name for action in model.requests[1].actions]
    assert names.index("read_file") < names.index("run_command")


def test_partial_search_survives_clipped_metadata_and_restart():
    from slimx_agent.native import MemoryCheckpoints

    checkpoints = MemoryCheckpoints()
    refs = {
        "a-long-field": list(range(150)),
        "matches": 0,
        "complete": False,
        "coverage": "partial",
        "reason": "byte_limit",
    }
    assert not empty_workspace_search(SEARCH_FILES, "completed", refs)
    assert not empty_workspace_search(SEARCH_FILES, "completed", {"matches": 0, "complete": False})
    model = ScriptedModel([finish("actions")] * 2, MODES["actions"])
    observed = Observation("s1", "search_files", "completed", refs)
    for batch in ((observed,), ()):
        _decider(model, [SEARCH_FILES], checkpoints=checkpoints).decide(
            "run", _context(["search_files"], observations=batch)
        )
        shown = _user(model.requests[-1])
        assert "partial" in shown and "byte_limit" in shown
        assert "empty_search_content" not in checkpoints.load("r")["log"][0]


@pytest.mark.parametrize("entries", [1, 60])
@pytest.mark.parametrize("after_answer", [True, False])
@pytest.mark.parametrize("revoked", [True, False])
def test_failure_outlives_the_narrative_and_remains_owed_until_it_passes(
    entries, after_answer, revoked
):
    from slimx_agent.model import ModelRefused
    from slimx_agent.native import MemoryCheckpoints, MemoryObservations, StrategySettings
    from slimx_agent.verification import VerificationClaim, VerificationEvidence, VerificationFact

    observations, checkpoints = MemoryObservations(), MemoryCheckpoints()
    ref = observations.put("PRIVATE unreachable customer total")
    claim = VerificationClaim("invoice", "total", "Total is 9", "v1", "check-total", "panel@v1")
    fact = VerificationFact(claim, VerificationEvidence(claim.digest, "failed", "a1"), ref)
    batch = (
        Observation("a1", "check_total", "completed", {"observation": ref}),
        *(
            Observation(f"n{i}", "list_files", "completed", {"entries": i})
            for i in range(entries + 1)
        ),
    )
    model = ScriptedModel(
        [
            finish("actions") if after_answer else ModelRefused("interrupted"),
            finish("actions"),
            finish("actions"),
        ],
        MODES["actions"],
    )

    def decide(items):
        decider = _decider(
            model,
            [],
            checkpoints=checkpoints,
            observations=observations,
            settings=StrategySettings(log_entries=entries),
            verification=lambda run, view: (fact,),
        )
        decider.decide("run", _context([], observations=items))
        return _user(model.requests[-1])

    decide(batch)
    held = checkpoints.load("r")
    assert not any(e["id"] == "a1" for e in held["log"])
    assert "PRIVATE" not in repr(held)
    if revoked:
        observations = MemoryObservations()
    shown = decide(())
    assert "invoice" in shown and "total" in shown
    if revoked:
        assert "unavailable" in shown and "PRIVATE" not in shown
    else:
        assert "failed" in shown and ref in shown
        assert ("PRIVATE" in shown) is not after_answer
    repeated = decide(batch[:1])
    assert "PRIVATE" not in repeated and "invoice" in repeated
    assert len(checkpoints.load("r")["checks_v1"]) == 1


def test_newer_failure_reopens_earned_credit_and_changed_subject_receives_none():
    from slimx_agent.native import MemoryCheckpoints
    from slimx_agent.verification import VerificationClaim, VerificationEvidence, VerificationFact

    checkpoints = MemoryCheckpoints()
    claim = VerificationClaim("invoice", "total", "Total is 9", "v1", "check-total", "panel@v1")
    model = ScriptedModel([finish("actions")] * 4, MODES["actions"])

    def decide(current, result):
        decider = _decider(
            model,
            [],
            checkpoints=checkpoints,
            verification=lambda run, view: (VerificationFact(current, result),),
        )
        decider.decide("run", _context([], reflection="no_progress"))
        return _user(model.requests[-1])

    passed = VerificationEvidence(claim.digest, "passed", "a1")
    assert "passed" in decide(claim, passed)
    assert "regressed" in decide(claim, VerificationEvidence(claim.digest, "failed", "a2"))
    assert "unverified" in decide(replace(claim, subject_id="panel@v2"), passed)
    assert "passed" in decide(claim, passed)


def test_missing_reader_reopens_the_condition_without_using_stale_inline_text():
    from slimx_agent.model import ModelRefused
    from slimx_agent.native import MemoryCheckpoints, MemoryObservations
    from slimx_agent.objective import DecisionFailed, UntrustedText
    from slimx_agent.verification import VerificationClaim, VerificationEvidence, VerificationFact

    observations, checkpoints = MemoryObservations(), MemoryCheckpoints()
    ref = observations.put("private")
    claim = VerificationClaim("invoice", "total", "Original", "v1", "check-total", "panel@v1")
    fact = VerificationFact(claim, VerificationEvidence(claim.digest, "passed", "a1"), ref)
    model = ScriptedModel([ModelRefused("interrupted"), finish("actions")], MODES["actions"])
    obs = Observation("a1", "external", "completed", {"observation": ref}, UntrustedText("private"))
    ctx = _context([], observations=(obs,))
    with pytest.raises(DecisionFailed, match="Conflicting"):
        _decider(model, [], verification=lambda run, view: (fact, fact)).decide("run", ctx)
    _decider(
        model,
        [],
        observations=observations,
        checkpoints=checkpoints,
        verification=lambda run, view: (fact,),
    ).decide("run", ctx)
    _decider(model, [], observations=MemoryObservations(), checkpoints=checkpoints).decide(
        "run", ctx
    )
    shown = _user(model.requests[-1])
    assert "private" not in shown and "unverified" in shown
