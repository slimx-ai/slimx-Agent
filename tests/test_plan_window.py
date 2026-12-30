"""Plan store integration, including adverse completion and interrupted journal replay."""

from __future__ import annotations

import pytest
from test_engine import _registry

from slimx_agent import contracts, engine
from slimx_agent.reference.store import InMemoryRunStore, JsonlRunStore


class Counting(InMemoryRunStore):
    rows = 0

    def get_steps(self, run_id):
        rows = super().get_steps(run_id)
        self.rows += len(rows)
        return rows


@pytest.mark.parametrize("count", [100, 1000])
def test_incremental_plan(count):
    store = Counting()
    run = store.create_run("r", drive_mode="plan")
    for n in range(count):
        store.add_step(run.id, "model_call", {"n": n})
    engine.execute_run(store, _registry(), run, profile=object())
    assert run.status == "completed"
    assert store.rows == 0
    assert len([e for e in store.events(run.id) if e["type"] == contracts.STEP_COMPLETED]) == count


def test_completion_is_conditional_on_the_empty_read():
    store = Counting()
    run = store.create_run("r", drive_mode="plan")
    original = store.read_plan
    appended = []

    def racing(current):
        window = original(current)
        if window.step is None and not appended:
            appended.append(store.add_step(run.id, "model_call", {}))
        return window

    store.read_plan = racing
    hooks = []
    engine.execute_run(
        store,
        _registry(),
        run,
        profile=object(),
        on_run_end=lambda r, status: hooks.append((status, appended[0].status)),
    )
    assert hooks == [("completed", "completed")]
    assert [e["type"] for e in store.events(run.id)].count(contracts.RUN_COMPLETED) == 1


def test_reopen_and_restart_do_not_skip_a_lower_sequence(tmp_path):
    path = tmp_path / "events.jsonl"
    store = JsonlRunStore(path)
    run = store.create_run("r", drive_mode="plan")
    steps = [store.add_step(run.id, "model_call", {}) for _ in range(4)]
    for step, status in zip(steps, ["completed", "skipped", "failed", "pending"], strict=True):
        store.set_step_state(step.id, status)
    assert store.read_plan(run).step.id == steps[2].id
    assert store.read_plan(run).executed == 2
    store.set_step_state(steps[0].id, "running")
    resumed = JsonlRunStore(path)
    view = resumed.read_plan(resumed.get_run("r"))
    assert view.executed == 1 and view.step.id == steps[0].id
    resumed.set_step_state(steps[0].id, "unexpected")
    with pytest.raises(engine.UnknownStepStatus):
        engine.execute_run(resumed, _registry(), resumed.get_run("r"), profile=object())


def test_stop_between_empty_and_commit_has_no_completion_event():
    store = Counting()
    run = store.create_run("r", drive_mode="plan")
    original = store.read_plan

    def cancel(current):
        window = original(current)
        store.set_run_status(current, "cancelled")
        return window

    store.read_plan = cancel
    engine.execute_run(store, _registry(), run, profile=object())
    assert run.status == "cancelled" and not store.events(run.id)


def test_incremental_wire_capability_and_untrusted_replies(monkeypatch):
    from slimx_agent.host_client import HostClient, HostError, HostProtocolError
    from slimx_agent.http_store import HttpRunStore, RunSnapshot

    client = HostClient(client=object())
    store = HttpRunStore(client)
    run = RunSnapshot.from_wire({"id": "r", "status": "running"})
    assert store.read_plan(run) is None
    run.raw["plan_window"] = "v1"
    row = {"id": "s", "agent_run_id": "r", "status": "pending", "type": "model_call"}
    view = {"step": row, "executed": 1, "revision": "r1"}

    def reply(data):
        monkeypatch.setattr(client, "_request", lambda *args, **kwargs: data)

    reply(view)
    assert store.read_plan(run).step.id == "s"
    for value in (
        None,
        {},
        view | {"executed": True},
        view | {"step": row | {"agent_run_id": "other"}},
        view | {"revision": ""},
        view | {"step": "lost"},
    ):
        reply(value)
        with pytest.raises(HostProtocolError):
            store.read_plan(run)
    reply({"completed": "false"})
    with pytest.raises(HostProtocolError):
        store.complete_plan(run, "r1")
    reply({"completed": False})
    assert not store.complete_plan(run, "r1")
    reply({"completed": True})
    assert store.complete_plan(run, "r1")

    def lost(*args, **kwargs):
        raise HostError(503, "uncertain")

    monkeypatch.setattr(client, "_request", lost)
    with pytest.raises(HostError):
        store.complete_plan(run, "r1")
    with pytest.raises(HostError):
        store.read_plan(run)
    run.raw["plan_window"] = True
    with pytest.raises(HostProtocolError):
        store.read_plan(run)
