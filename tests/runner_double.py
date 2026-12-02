"""A scripted command runner for the kernel, strategy and reference-host tests: no process runs.

:class:`ScriptedRunner` implements the :class:`~slimx_agent.capabilities.command.CommandRunner`
port. ``results`` maps a command line (as the mandate judged it: ``shlex.join(argv)``) to what
the command "did": an exit code, its output, and the files it changed (``path: text``) or
deleted (``path: None``), kept in the workspace only with ``apply: true`` and only when the
mandate's ``writes_allowed`` allows every one of them, like a real runner; ``direct`` lists
changes made in the workspace directly, and ``listed: False`` reports that the changes could
not all be listed. A value may also be a callable ``(workspace, request) -> spec``. An
unscripted command exits 0 with no output.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from slimx_agent.capabilities.command import CommandRequest, CommandResult
from slimx_agent.capabilities.workspace import Workspace

type Spec = Mapping[str, Any]


class ScriptedRunner:
    """A runner double. ``isolated`` is what it attests (default: nothing)."""

    def __init__(
        self,
        results: Mapping[str, Spec | Callable[[Workspace, CommandRequest], Spec]] | None = None,
        *,
        isolated: bool = False,
    ) -> None:
        self.results = dict(results or {})
        self.isolated = isolated
        self.interrupted = False
        self.requests: list[CommandRequest] = []

    def run(
        self,
        workspace: Workspace,
        request: CommandRequest,
        *,
        writes_allowed: Callable[[Sequence[str]], str | None],
    ) -> CommandResult:
        self.requests.append(request)
        spec = self.results.get(request.shown, {})
        if callable(spec):
            spec = spec(workspace, request)
        files: Mapping[str, str | None] = spec.get("files", {})
        changed = tuple(sorted(path for path, text in files.items() if text is not None))
        deleted = tuple(sorted(path for path, text in files.items() if text is None))
        applied, why = False, ""
        if request.apply and files:
            refusals = [(path, writes_allowed([path])) for path in (*changed, *deleted)]
            why = next((f"{path}: {reason}" for path, reason in refusals if reason), "")
            if not why:
                for path in changed:
                    workspace.write(path, str(files[path]).encode("utf-8"))
                for path in deleted:
                    workspace.delete(path)
                applied = True
        output = str(spec.get("output", ""))
        return CommandResult(
            spec.get("exit", 0),
            bool(spec.get("timed_out", False)),
            output,
            len(output.encode("utf-8")),
            changed,
            deleted,
            applied,
            why,
            tuple(spec.get("direct", ())),
            changes_listed=bool(spec.get("listed", True)),
        )


def unittest_check(workspace: Workspace, request: CommandRequest) -> Spec:
    """What ``python -m unittest -q`` reports, without running it: a test file that calls
    ``self.fail`` fails, anything else passes."""
    failing = [
        path.name
        for path in Path(workspace.root).glob("test_*.py")
        if "self.fail" in path.read_text(encoding="utf-8")
    ]
    if failing:
        return {"exit": 1, "output": f"FAILED (failures={len(failing)})\n"}
    return {"exit": 0, "output": "OK\n"}


CHECK_LINE = "python -m unittest -q"


def make_runner(workspace_root: Path) -> ScriptedRunner:
    """A ``--runner`` entry point for CLI tests: a double that attests no isolation and runs
    nothing (the finish check passes unless a test file calls ``self.fail``)."""
    return ScriptedRunner({CHECK_LINE: unittest_check})


def make_isolated_runner(workspace_root: Path) -> ScriptedRunner:
    """Like :func:`make_runner`, but attesting isolation."""
    return ScriptedRunner({CHECK_LINE: unittest_check}, isolated=True)


SPEC = f"{Path(__file__).resolve()}:make_runner"
ISOLATED_SPEC = f"{Path(__file__).resolve()}:make_isolated_runner"
