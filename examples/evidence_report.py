"""Run with python -m examples.evidence_report. No model, command or network is used."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from slimx_agent import planner
from slimx_agent.capabilities.command import CommandRequest, CommandResult
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.model import ModelCapabilities, ModelReply, ModelRequest
from slimx_agent.reference import JsonlRunStore, run_objective

GOAL = "Report the current total from evidence.txt."
CHECK = ("verify-report",)


class Script:
    """A claim is cheap to make. The independent checker must catch a missing input."""

    capabilities = ModelCapabilities(json_mode=True)

    def __init__(self, value: str, *, independent: bool):
        actions = [
            {"name": "read_file", "arguments": {"path": "evidence.txt"}},
            {
                "name": "write_file",
                "arguments": {"path": "report.txt", "content": value},
                "requires": [1],
            },
        ]
        if independent:
            actions.append(
                {"name": "write_file", "arguments": {"path": "notes.txt", "content": "Started"}}
            )
        self.replies = iter([{"actions": actions}, {"finish": "The report is ready."}])

    def complete(self, request: ModelRequest, /) -> ModelReply:
        return ModelReply(json.dumps(next(self.replies)))


class Check:
    """The host recognizes exactly one check. It never interprets command text."""

    def __init__(self, expected: str):
        self.expected = expected

    def run(
        self,
        workspace: Workspace,
        request: CommandRequest,
        *,
        writes_allowed: Callable[[Sequence[str]], str | None],
    ) -> CommandResult:
        assert request.argv == CHECK
        passed = all(
            workspace.is_file(path)
            and workspace.read(path, len(self.expected))
            == (self.expected.encode(), len(self.expected))
            for path in ("evidence.txt", "report.txt")
        )
        output = "verified" if passed else "missing or stale evidence or report"
        return CommandResult(0 if passed else 1, False, output, len(output))


def demonstrate() -> None:
    request = planner.PlanRequest(
        goal=GOAL,
        shape="steps",
        max_proposed_steps=None,
        offered=(planner.StepOption("model_call", "Write the report."),),
    )
    try:
        planner.read_review(
            request,
            {
                "steps": [
                    {"type": "invented_lookup"},
                    {"type": "model_call", "title": "Report", "instruction": GOAL},
                ]
            },
            requirement_producers={"total": [1]},
        )
    except planner.MissingEvidence as missing:
        print("Repair withheld approval for", *missing.missing)
    else:
        raise AssertionError("an unsupported producer was silently lost")
    with TemporaryDirectory() as directory:
        root = Path(directory) / "workspace"
        root.mkdir()
        state = root.parent / "state"
        first = run_objective(
            GOAL,
            workspace=root,
            state_dir=state,
            model=Script("42", independent=True),
            runner=Check("42"),
            check=CHECK,
            check_inputs={"source": "v1"},
            max_model_calls=2,
        )
        assert first.resumable and not first.verified
        assert first.verification and first.verification.evidence.status == "failed"
        assert not (root / "report.txt").exists()
        assert (root / "notes.txt").read_text() == "Started"
        print("Held report. Saved notes. The total is still owed.")
        (root / "evidence.txt").write_text("43")
        second = run_objective(
            GOAL,
            workspace=root,
            state_dir=state,
            resume=True,
            model=Script("43", independent=False),
            runner=Check("43"),
            check=CHECK,
            check_inputs={"source": "v2"},
            max_model_calls=4,
        )
        assert second.verified and (root / "report.txt").read_text() == "43"
        steps = JsonlRunStore(state / "journal.jsonl").get_steps(second.run_id)
        print("Journal", [(row.type, row.status) for row in steps])
        print("Verified report", (root / "report.txt").read_text())


if __name__ == "__main__":
    demonstrate()
