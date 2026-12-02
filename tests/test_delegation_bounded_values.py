"""Adapter-owned values cannot make a plain-value copy or a log expand without a bound."""

from __future__ import annotations

import os

import pytest

from slimx_agent import delegation as d
from tests._fake_delegate import Finish
from tests.test_delegation_snapshots import start


class Unprintable:
    def __str__(self):
        raise AssertionError("must not run adapter formatting")

    __repr__ = __str__


def test_non_text_event_fields_are_not_formatted():
    event, problems = d._sanitized(d.ProgressEvent(Unprintable()))
    assert event.text == "[not text]"
    assert problems


def test_exception_arguments_are_not_formatted():
    assert d.exception_text(RuntimeError(Unprintable())) == "RuntimeError"


def test_shared_values_count_each_visit(monkeypatch):
    monkeypatch.setattr(d, "_JSON_VALUES", 100, raising=False)
    value = ["leaf"]
    for _ in range(10):
        value = [value, value]
    with pytest.raises(d.NotJson):
        d._json_copy(value)


def test_one_action_shares_a_copy_budget_across_claims(monkeypatch):
    monkeypatch.setattr(d, "_JSON_VALUES", 10, raising=False)
    action = d.DelegateAction(d.READ, "Read", reads=("a",) * 5, writes=("b",) * 5)
    with pytest.raises(d.NotJson):
        d._held_action(action)


def test_oversized_integer_is_refused_before_formatting():
    with pytest.raises(d.NotJson):
        d._json_copy({"value": 1 << 4097})


def test_a_parent_replaced_during_its_last_child_discards_all_descendants(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    child = workspace / "parent" / "last"
    child.mkdir(parents=True)
    (workspace / "parent" / "earlier.txt").write_text("earlier")
    (child / "last.txt").write_text("last")
    original = d._state
    moved = tmp_path / "moved"

    def replace_parent(entry, info, budget, directory):
        state = original(entry, info, budget, directory)
        if entry.name == "last.txt":
            os.rename(workspace / "parent", moved)
            (workspace / "parent").mkdir()
        return state

    monkeypatch.setattr(d, "_state", replace_parent)
    snapshot = d.inspect_workspace(workspace)
    assert snapshot.errors == ("parent",)
    assert set(snapshot.states) == {"parent"}


def test_malformed_result_cannot_keep_success_usage_or_resume_claims(tmp_path):
    run, agent = start(str(tmp_path), [Finish()])
    assert agent.session.done.wait(5)
    fields = (
        "status",
        "control",
        "observation",
        "summary",
        "resume_unavailable",
        "model",
        "agent",
        "usage",
        "error",
        "session",
        "resume_token",
    )
    for field in fields:
        object.__setattr__(agent.session.result, field, Unprintable())
    outcome = run.wait()
    result = outcome.result
    assert result.status == d.FAILED
    assert result.control == d.CONTROL_ENVIRONMENT_ONLY
    assert result.observation == d.OBSERVATION_FINAL_ONLY
    assert result.summary == result.resume_unavailable == result.model == "[not text]"
    assert result.agent == agent.name
    assert result.usage == d.UNKNOWN_USAGE
    assert result.session is None and result.resume_token is None
    assert result.error.message == "[not text]"
    assert len(result.refused) == len(fields)


def test_non_result_is_an_inspectable_contract_failure(tmp_path):
    run, agent = start(str(tmp_path), [Finish()])
    assert agent.session.done.wait(5)
    agent.session.result = Unprintable()
    outcome = run.wait()
    assert outcome.result.status == d.FAILED
    assert outcome.result.error.code == d.ERROR_INTERNAL
    assert outcome.result.refused[0].reason_code == d.REASON_ADAPTER_CONTRACT
