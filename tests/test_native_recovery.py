"""A persisted write can outlive the proposal metadata in the strategy checkpoint."""

from __future__ import annotations

import hashlib

import pytest
from test_native import Sink, TextHost
from test_objective_engine import Run, Store
from test_reference import CHECK, MODES, ScriptedModel, _user, finish, say
from test_round5 import _context
from test_round9 import PASSED, _checked_state

from slimx_agent import contracts, engine
from slimx_agent.actions import ActionCatalog
from slimx_agent.capabilities.workspace import Workspace, pack
from slimx_agent.native import MemoryCheckpoints, MemoryObservations, NativeDecider
from slimx_agent.native.ports import WorkspaceView
from slimx_agent.objective import Observation
from slimx_agent.tools import ToolRegistry


def _interrupted_proposal(tmp_path, monkeypatch, action):
    workspace = Workspace(tmp_path)
    (tmp_path / "src").mkdir()
    old, unchanged = "old content\n", "unchanged file\n"
    (tmp_path / "src/a.py").write_text(old)
    (tmp_path / "src/b.py").write_text(unchanged)
    observations, checkpoints = MemoryObservations(), MemoryCheckpoints()
    files = {
        path: {
            "n": 1,
            "ref": observations.put(text),
            "digest": hashlib.sha256(text.encode()).hexdigest()[:16],
            "sha": "sha256:" + hashlib.sha256(text.encode()).hexdigest(),
        }
        for path, text in (("src/a.py", old), ("src/b.py", unchanged))
    }
    state = _checked_state(files=files, changed={})
    state["commands"]["inspect"] = {
        **state["commands"]["check"],
        "line": "inspect",
    }
    checkpoints.save("r", state)
    store = Store(Run())
    capability = pack(workspace, observations)
    catalog = ActionCatalog(contracts.GRANTABLE_TOOLS, capability.descriptors)

    def decider(model, **kwargs):
        return NativeDecider(
            objective="Update the file.",
            model=model,
            catalog=catalog,
            sink=Sink(store),
            observations=observations,
            checkpoints=checkpoints,
            check=CHECK,
            **kwargs,
        )

    arguments = {"path": "src/a.py"}
    arguments.update(
        {"content": "new content\n"}
        if action == "write_file"
        else {"old_text": "old content", "new_text": "new content"}
    )
    model = ScriptedModel([say("actions", (action, arguments))], MODES["actions"])

    def lost_checkpoint(*args):
        raise OSError("checkpoint was not written")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "save", lost_checkpoint)
        with pytest.raises(OSError, match="checkpoint was not written"):
            decider(model).decide(store.run, _context([action]))
    (step,) = store.steps
    assert step.status == "pending" and step.arguments == arguments
    assert not checkpoints.load("r").get("proposed")
    return store, capability, catalog, checkpoints, decider


@pytest.mark.parametrize("action", ["write_file", "edit_file"])
@pytest.mark.parametrize("view", ["absent", "available", "failed"])
def test_recovered_write_without_proposal_metadata_invalidates_evidence(
    tmp_path, monkeypatch, action, view
):
    store, capability, _catalog, checkpoints, make_decider = _interrupted_proposal(
        tmp_path, monkeypatch, action
    )
    (step,) = store.steps
    refs = capability.handlers[action](None, store.run, step, None)
    store.set_step_state(step.id, "completed", output_refs=refs)
    assert (tmp_path / "src/a.py").read_text() == "new content\n"
    previous = checkpoints.load("r")

    def probe():
        if view == "failed":
            raise OSError("workspace view unavailable")
        return WorkspaceView(
            "after",
            {"src/b.py": previous["files"]["src/b.py"]["sha"]},
        )

    model = ScriptedModel([finish("actions")], MODES["actions"])
    resumed = make_decider(model, workspace=probe if view != "absent" else None)
    # The observation contract stands by itself: first_of_drive defaults to false. The
    # stock engine also has a first-drive invalidation guard, exercised separately below.
    resumed.decide(
        store.run,
        _context([action], observations=(Observation(step.id, action, "completed", refs),)),
    )
    text = _user(model.requests[0])
    assert "old content" not in text
    assert PASSED not in text
    assert '- "inspect": exit 0 at #4, workspace changed since' in text
    state = checkpoints.load("r")
    assert state["content"] == previous["content"] + 1
    assert state["changed"] == {}  # no path is invented from the missing proposal
    assert set(state["files"]) == ({"src/b.py"} if view == "available" else set())


@pytest.mark.parametrize("action", ["write_file", "edit_file"])
@pytest.mark.parametrize("status", ["failed", "skipped"])
def test_an_uncompleted_write_without_proposal_metadata_keeps_prior_evidence(
    tmp_path, monkeypatch, action, status
):
    store, _capability, _catalog, checkpoints, make_decider = _interrupted_proposal(
        tmp_path, monkeypatch, action
    )
    (step,) = store.steps
    model = ScriptedModel([finish("actions")], MODES["actions"])
    make_decider(model).decide(
        store.run, _context([action], observations=(Observation(step.id, action, status),))
    )
    assert checkpoints.load("r")["content"] == 3
    assert set(checkpoints.load("r")["files"]) == {"src/a.py", "src/b.py"}
    assert "old content" in _user(model.requests[0])
    assert PASSED in _user(model.requests[0])


@pytest.mark.parametrize("action", ["write_file", "edit_file"])
def test_engine_recovery_executes_the_pending_write_and_shows_fresh_evidence(
    tmp_path, monkeypatch, action
):
    store, capability, catalog, _checkpoints, make_decider = _interrupted_proposal(
        tmp_path, monkeypatch, action
    )
    registry = ToolRegistry()
    capability.register(registry)
    model = ScriptedModel([finish("actions")], MODES["actions"])
    engine.execute_run(
        store,
        registry,
        store.run,
        profile=None,
        catalog=catalog,
        decider=make_decider(model),
        host=TextHost(store),
    )
    assert store.run.status == "completed"
    assert store.steps[0].status == "completed"
    assert (tmp_path / "src/a.py").read_text() == "new content\n"
    assert len(model.requests) == 1
    assert "old content" not in _user(model.requests[0])
    assert PASSED not in _user(model.requests[0])
