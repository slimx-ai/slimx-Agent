"""Source arguments stay source, even when a model copies a compact diagnostic."""

from __future__ import annotations

import json

import pytest
from test_capabilities import _call, _workspace_pack
from test_reference import MODES, ScriptedModel, finish, say

from slimx_agent.actions import action_digest
from slimx_agent.capabilities.workspace import EDIT_FILE, WRITE_FILE, WorkspaceError
from slimx_agent.native.render import arguments_text
from slimx_agent.reference import run_objective
from slimx_agent.source_text import OMITTED_TEXT_PREFIX, source_text_problem, text_summary

# Retained 2026-12-04 adaptive run 195d9b68-8b78-41ec-b203-6dfb406a0a88:
# these ten model-proposed writes became literal file contents. Some were invented hashes,
# so rejection cannot depend on a registry of summaries previously shown to this model.
INCIDENT_WRITES = (
    (10, "todo-app/src/TodoList.js", "<48 chars sha256:e7e607cc0efe>", True),
    (12, "todo-app/jsconfig.json", "<145 chars sha256:f5b3d2a858d5>", True),
    (15, "todo-app/src/App.js", "<300 chars sha256:7e1a2b3c4d5e>", True),
    (16, "todo-app/src/TodoItem.js", "<31 chars sha256:e67d8f4d1a1a>", True),
    (28, "todo-app/src/Todo.js", "<107 chars sha256:e8e12ed79a71>", False),
    (32, "todo-app/src/index.js", "<43 chars sha256:e9e607cc0efe>", True),
    (35, "todo-app/src/Todo.js", "<107 chars sha256:e8e12ed79a71>", False),
    (36, "todo-app/src/App.js", "<26 chars sha256:f8e4a1b7c9d0>", False),
    (37, "todo-app/src/Todo.js", "<285 chars sha256:b3837403098b>", False),
    (39, "todo-app/src/Todo.js", "<31 chars sha256:1c8ba48e5478>", False),
)


@pytest.mark.parametrize("sequence,path,marker,new_file", INCIDENT_WRITES)
def test_incident_reference_only_write_never_mutates(tmp_path, sequence, path, marker, new_file):
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    if not new_file:
        target.write_bytes(b"existing source\n")
    pack, _ = _workspace_pack(tmp_path)
    arguments = {"path": path, "content": marker}
    assert WRITE_FILE.check_arguments(arguments), sequence
    # A portable caller may bypass a descriptor. The handler still owns the final defense.
    with pytest.raises(WorkspaceError, match="source text"):
        _call(pack, "write_file", **arguments)
    assert not target.exists() if new_file else target.read_bytes() == b"existing source\n"


def test_omitted_source_is_structurally_separate_from_arguments():
    rendered = arguments_text({"path": "a.py", "content": "private"}, limit=1000)
    assert rendered.startswith(OMITTED_TEXT_PREFIX)
    shown = json.loads(rendered.removeprefix(OMITTED_TEXT_PREFIX))
    assert shown["arguments"] == {"path": "a.py"}
    assert shown["omitted_text"]["content"]["chars"] == 7
    assert "private" not in json.dumps(shown)


@pytest.mark.parametrize("limit", [len(OMITTED_TEXT_PREFIX), 80, 160, 1000])
def test_clipped_diagnostic_cannot_become_source(tmp_path, limit):
    rendered = arguments_text(
        {
            "path": "src/components/TaskList.jsx",
            "old_text": "old body" * 100,
            "new_text": "new body" * 100,
        },
        limit=limit,
    )
    assert len(rendered) <= limit
    assert source_text_problem({"content": rendered})
    pack, _ = _workspace_pack(tmp_path)
    with pytest.raises(WorkspaceError, match="source text"):
        _call(pack, "write_file", path="a.js", content=rendered)
    assert not (tmp_path / "a.js").exists()
    _call(pack, "write_file", path="a.js", content=rendered, literal_text=True)
    assert (tmp_path / "a.js").read_bytes() == rendered.encode()


def test_diagnostic_renderer_requires_room_for_its_tag():
    with pytest.raises(ValueError, match="omitted-text tag"):
        arguments_text({"content": "x"}, limit=len(OMITTED_TEXT_PREFIX) - 1)


def test_direct_handlers_do_not_coerce_diagnostics_into_source(tmp_path):
    pack, _ = _workspace_pack(tmp_path)
    with pytest.raises(WorkspaceError):
        _call(pack, "write_file", path="a.py", content=text_summary("source"))
    assert not (tmp_path / "a.py").exists()


RESERVED = (
    INCIDENT_WRITES[0][2],
    "\n  <9876 characters sha256:ABCDEF012345> \n",
    "sha256:" + "a" * 64,
    json.dumps(text_summary("new source")),
    json.dumps({"content": text_summary("new source")}),
    arguments_text({"path": "a.py", "content": "new source"}, limit=1000),
    json.dumps({"omitted_text": {"new_text": text_summary("new source")}}),
    json.dumps({"observation": "retained-read"}),
    '{"content": "<1000 chars sha256:44f8354494a5>", "path": "src/a.js"}',
    '{"old_text": "<8 chars sha256:44f8354494a5>", "new_text": "<9 chars sha256:012345abcdef>"}',
)


@pytest.mark.parametrize("text", RESERVED)
def test_reserved_representations_require_explicit_literal_intent(tmp_path, text):
    pack, _ = _workspace_pack(tmp_path)
    arguments = {"path": "a.py", "content": text}
    assert source_text_problem(arguments)
    assert source_text_problem({**arguments, "literal_text": "true"})
    assert WRITE_FILE.check_arguments({**arguments, "literal_text": "true"})
    literal = {**arguments, "literal_text": True}
    assert WRITE_FILE.check_arguments(literal) is None
    assert action_digest("write_file", arguments) != action_digest("write_file", literal)
    _call(pack, "write_file", **literal)
    assert (tmp_path / "a.py").read_bytes() == text.encode()
    # Explicit intent is also necessary to match a real corrupt marker when repairing it.
    edit = {"path": "a.py", "old_text": text, "new_text": "fixed\n"}
    assert EDIT_FILE.check_arguments(edit)
    with pytest.raises(WorkspaceError, match="source text"):
        _call(pack, "edit_file", **edit)
    assert (tmp_path / "a.py").read_bytes() == text.encode()
    _call(pack, "edit_file", **edit, literal_text=True)
    assert (tmp_path / "a.py").read_bytes() == b"fixed\n"
    # The same guard applies to replacement text, even through a direct handler call.
    edit = {"path": "a.py", "old_text": "fixed\n", "new_text": text}
    assert EDIT_FILE.check_arguments(edit)
    with pytest.raises(WorkspaceError, match="source text"):
        _call(pack, "edit_file", **edit)
    _call(pack, "edit_file", **edit, literal_text=True)
    assert (tmp_path / "a.py").read_bytes() == text.encode()


@pytest.mark.parametrize(
    "source",
    [
        "",
        "x",
        "\n",
        "def unfinished(",
        "// TODO\n",
        "{}",
        "{",
        "[",
        "λ = '😀'\r\n",
        'const example = "<48 chars sha256:e7e607cc0efe>";\n',
        "# Diagnostics\nExample: <48 chars sha256:e7e607cc0efe>\n",
        '{"observation": "ordinary", "content": "application data"}',
        '{"chars": true, "sha256": "abcd"}',
        '{"chars": 4, "sha256": "not a digest"}',
        '{"old_text": "<8 chars sha256:44f8354494a5>", "new_text": "actual text"}',
        (
            '{"arguments": {"content": "actual text"}, '
            '"omitted_text": {"old_text": {"chars": 8, "sha256": "44f8354494a5"}}}'
        ),
    ],
)
def test_real_source_is_preserved_without_completeness_or_length_rules(tmp_path, source):
    pack, _ = _workspace_pack(tmp_path)
    arguments = {"path": "a.py", "content": source}
    assert WRITE_FILE.check_arguments(arguments) is None
    _call(pack, "write_file", **arguments)
    assert (tmp_path / "a.py").read_bytes() == source.encode()
    _call(pack, "write_file", path="a.py", content="before|after")
    edit = {"path": "a.py", "old_text": "|", "new_text": source}
    assert EDIT_FILE.check_arguments(edit) is None
    _call(pack, "edit_file", **edit)
    assert (tmp_path / "a.py").read_bytes() == ("before" + source + "after").encode()


@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("repair", [True, False])
def test_native_uses_existing_single_repair_without_dispatching_invalid_source(
    tmp_path, mode, repair
):
    original, corrected = "existing source\n", "const task = 'complete';\n"
    target = tmp_path / "a.js"
    target.write_text(original)
    bad = say(mode, ("write_file", {"path": "a.js", "content": INCIDENT_WRITES[0][2]}))
    replies = [
        bad,
        say(mode, ("write_file", {"path": "a.js", "content": corrected})) if repair else bad,
    ]
    if repair:
        replies.append(finish(mode))
    model = ScriptedModel(replies, MODES[mode])
    outcome = run_objective("Update a.js", workspace=tmp_path, model=model)
    assert [request.purpose for request in model.requests] == (
        ["decide", "repair", "decide"] if repair else ["decide", "repair"]
    )
    assert "source text" in model.requests[1].messages[-1].text
    assert outcome.actions == (1 if repair else 0)
    assert outcome.status == ("completed" if repair else "paused")
    assert target.read_bytes() == (corrected if repair else original).encode()


def test_source_repair_followed_by_malformed_output_does_not_downgrade(tmp_path):
    from slimx_agent.model import ModelReply

    model = ScriptedModel(
        [
            say("actions", ("write_file", {"path": "a.js", "content": INCIDENT_WRITES[0][2]})),
            ModelReply("I could not produce the source."),
        ],
        MODES["actions"],
    )
    outcome = run_objective("Create a.js", workspace=tmp_path, model=model)
    assert outcome.status == "paused" and outcome.actions == 0
    assert [request.purpose for request in model.requests] == ["decide", "repair"]
    assert not (tmp_path / "a.js").exists()
