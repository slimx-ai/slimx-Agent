"""The delegation example script, driven with the scripted fake agent (no harness)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from slimx_agent.delegation import FILE_CHANGE, DelegateAction
from tests._fake_delegate import Act, Block, FakeExternalAgent, Finish, Sneak

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "delegate_claude_code", ROOT / "examples" / "delegate_claude_code.py"
)
assert spec is not None and spec.loader is not None
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


def _lines(captured: str) -> list[dict]:
    return [json.loads(line) for line in captured.splitlines() if line.strip()]


def test_the_example_prints_the_log_the_delta_and_the_result(tmp_path, capsys):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    write = DelegateAction(FILE_CHANGE, "Write", "w1", writes=("greet.py",))
    agent = FakeExternalAgent([Act(write, "def greet(n):\n    return n\n"), Finish("done")])
    status = example.main([str(workspace), "Write greet()."], agent=agent)
    lines = _lines(capsys.readouterr().out)
    assert status == 0
    assert lines[0]["type"] == "started"
    assert any(line.get("type") == "decision" and line["allowed"] for line in lines)
    assert lines[-2]["delta"]["changes"][0]["path"] == "greet.py"
    assert lines[-1]["result"]["status"] == "completed"
    assert agent.session.request.authority.count("You may not run commands") == 1


def test_the_example_exits_non_zero_on_a_violation(tmp_path, capsys):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    agent = FakeExternalAgent([Sneak(".env", "TOKEN=x\n"), Finish()])
    status = example.main([str(workspace), "Do it.", "--allow-commands"], agent=agent)
    result = _lines(capsys.readouterr().out)[-1]["result"]
    assert status == 2
    assert result["violations"][0]["path"] == ".env"
    assert "You may run commands." in agent.session.request.authority


def test_the_example_reports_failures_and_setup_refusals(tmp_path, capsys):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    blocked = FakeExternalAgent([Block(seconds=5)])
    assert example.main([str(workspace), "Wait.", "--max-seconds", "1"], agent=blocked) == 1
    assert example.main([str(tmp_path / "missing"), "x"], agent=FakeExternalAgent([])) == 3
    assert example.main(["relative/path", "x"], agent=FakeExternalAgent([])) == 3
    assert "not started" in capsys.readouterr().err
