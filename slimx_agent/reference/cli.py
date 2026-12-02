"""``slimx-agent``: work toward an objective in a directory, from the command line.

``slimx-agent run`` drives :func:`~slimx_agent.reference.run.run_objective` with a model reached
through the ``[slimx]`` adapter (``--provider``, ``--model``; the provider's own credential
variable). It prints the mandate it works under, then where the run stopped. Exit status: 0
completed, 3 stopped and resumable (paused, or waiting for a member), 2 a usage or setup error,
1 any other stop. ``slimx-agent guide`` posts guidance that a running or paused run takes at its
next action boundary.

Commands are off unless ``--unisolated-host-commands`` is given, and then they run on this
machine as this user with no isolation.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shlex
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from slimx_agent.capabilities.command import UnisolatedLocalRunner, make_process_undumpable
from slimx_agent.mandate import Budgets, Mandate, describe_mandate
from slimx_agent.model import ModelPort
from slimx_agent.reference.run import (
    COMMAND_GRANT,
    DEFAULT_PROTECTED,
    RunOutcome,
    load_config,
    reference_mandate,
    run_objective,
)
from slimx_agent.reference.state import GuidanceInbox

EXIT_COMPLETED = 0
EXIT_STOPPED = 1
EXIT_USAGE = 2
EXIT_RESUMABLE = 3

COMMANDS_HELP = (
    "let the run execute commands. They then run ON THIS MACHINE, AS THIS USER, WITH NO "
    "ISOLATION: a command can read, change or delete anything you can, and reach the network. "
    "Each command runs in a temporary copy of the workspace and only the changes the mandate "
    "allows are copied back, but that copy is not a sandbox, and the runner is not a security "
    "boundary (a command that starts its own session outlives the kill). Off by default."
)

type ModelFactory = Callable[[argparse.Namespace], ModelPort]


class UsageError(Exception):
    """A command line or setup the CLI refuses; the message says why."""


def default_state_dir(workspace: str | os.PathLike[str]) -> Path:
    """Where a workspace's run is kept unless ``--state-dir`` says otherwise."""
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    key = hashlib.sha256(str(Path(workspace).resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(base) / "slimx-agent" / "runs" / key


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slimx-agent", description="Work toward an objective in a directory."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="work toward an objective in a workspace directory")
    run.add_argument("--workspace", required=True, help="the directory the run works in")
    objective = run.add_mutually_exclusive_group()
    objective.add_argument("--objective", help="what to achieve, in your words")
    objective.add_argument("--objective-file", help="a file holding the objective")
    run.add_argument("--provider", help="the slimx provider (openai, anthropic, ollama, ...)")
    run.add_argument("--model", help="the provider's model name")
    run.add_argument("--state-dir", help="where the run is kept (default: under XDG_STATE_HOME)")
    run.add_argument("--resume", action="store_true", help="continue the run in the state dir")
    run.add_argument(
        "--scope",
        action="append",
        metavar="GLOB",
        help="files the run may change without asking (repeatable; default '**': every file)",
    )
    run.add_argument(
        "--protect",
        action="append",
        metavar="GLOB",
        help="paths whose changes are always asked, which stops the run (repeatable; "
        f"{', '.join(DEFAULT_PROTECTED)} is always protected)",
    )
    run.add_argument("--unisolated-host-commands", action="store_true", help=COMMANDS_HELP)
    run.add_argument(
        "--allow-command",
        action="append",
        metavar="PREFIX",
        help="a command prefix that runs without asking (repeatable; '*' allows any command "
        "line); needs --unisolated-host-commands",
    )
    run.add_argument(
        "--check",
        metavar="COMMAND",
        help="verify a finish by running this one command (no pipes or &&) on the workspace; "
        "needs --unisolated-host-commands",
    )
    run.add_argument("--max-actions", type=int, help="actions the run may execute (default 60)")
    run.add_argument("--max-decisions", type=int, help="decisions the run may take")
    run.add_argument(
        "--max-seconds", type=int, help="wall-clock seconds per execution (default 1800)"
    )
    run.add_argument(
        "--max-model-calls", type=int, help="model calls the run may make (over all resumes)"
    )
    run.add_argument(
        "--max-tokens",
        type=int,
        help="model tokens the run may use (the run stops if the model reports no usage)",
    )
    run.add_argument(
        "--context-tokens", type=int, default=8192, help="the model's context window in tokens"
    )
    run.add_argument(
        "--record-prompts",
        action="store_true",
        help="keep every model request and reply in the state directory (they hold file contents)",
    )
    run.add_argument("--json", action="store_true", help="print the outcome as JSON")
    guide = commands.add_parser("guide", help="send guidance to a running or paused run")
    guide.add_argument("--workspace", help="the run's workspace (finds the default state dir)")
    guide.add_argument("--state-dir", help="the run's state directory")
    guide.add_argument("text", help="the guidance, in your words")
    for name, text in (
        ("pending", "list the actions waiting for a member, and why"),
        ("approve", "approve a waiting action (bound to the exact action and mandate)"),
        ("deny", "decline a waiting action; the run sees your reason"),
        ("revise", "change the stored mandate (recorded); the next resume works under it"),
    ):
        member = commands.add_parser(name, help=text)
        member.add_argument("--workspace", help="the run's workspace (finds the default state dir)")
        member.add_argument("--state-dir", help="the run's state directory")
        member.add_argument("--json", action="store_true", help="print JSON")
        if name in ("approve", "deny"):
            member.add_argument("step", help="the step id `slimx-agent pending` shows")
        if name == "deny":
            member.add_argument("--reason", default="", help="why, for the run")
        if name == "revise":
            for flag, meta, about in (
                ("--protect", "GLOB", "add a protected path"),
                ("--unprotect", "GLOB", "remove a protected path"),
                ("--allow-command", "PREFIX", "add an allowed command prefix"),
                ("--disallow-command", "PREFIX", "remove an allowed command prefix"),
                ("--scope", "GLOB", "replace the files the run may change"),
            ):
                member.add_argument(flag, action="append", metavar=meta, help=about)
            for flag in (
                "--max-actions",
                "--max-decisions",
                "--max-seconds",
                "--max-tokens",
                "--max-model-calls",
            ):
                member.add_argument(flag, type=int)
    return parser


def _slimx_model(args: argparse.Namespace) -> ModelPort:
    from slimx_agent.adapters.slimx_model import SlimxModel, SlimxUnavailable

    if not args.provider or not args.model:
        raise UsageError("--provider and --model are required")
    try:
        # The model-call budget belongs to the run (counted across resumes by the host).
        return SlimxModel.from_provider(
            args.provider, args.model, context_tokens=args.context_tokens
        )
    except SlimxUnavailable as exc:
        raise UsageError(str(exc)) from None
    except Exception as exc:  # noqa: BLE001 - a provider that cannot be set up is a setup error
        raise UsageError(f"cannot use provider {args.provider!r}: {exc}") from None


def _budgets(args: argparse.Namespace, base: Budgets) -> Budgets:
    changes = {
        name: value
        for name, value in (
            ("max_actions", args.max_actions),
            ("max_decisions", args.max_decisions),
            ("max_wall_seconds", args.max_seconds),
            ("max_tokens", args.max_tokens),
        )
        if value is not None
    }
    return dataclasses.replace(base, **changes)


def _mandate(args: argparse.Namespace, objective: str, config: dict[str, Any] | None) -> Mandate:
    """The mandate from the flags; on resume, the stored one with the flags given now applied
    (a member's revision). Commands are granted only for this invocation's flag."""
    stored = config.get("mandate") if config else None
    check: list[str] | None = shlex.split(args.check) if args.check else None
    if check is None and config and config.get("check"):
        check = [str(part) for part in config["check"]]
    commands = bool(args.unisolated_host_commands)
    if stored is None:
        return reference_mandate(
            objective,
            scope=args.scope or ("**",),
            protected=(*DEFAULT_PROTECTED, *(args.protect or ())),
            run_commands=commands,
            allowed_commands=args.allow_command or (),
            check=check,
            budgets=_budgets(args, Budgets(max_decisions=40)),
        )
    base = Mandate.from_wire(stored)
    scope = base.scope
    allowed = list(args.allow_command or scope.allowed_commands)
    scope = dataclasses.replace(
        scope,
        file_globs=tuple(args.scope) if args.scope else scope.file_globs,
        protected_paths=tuple(dict.fromkeys([*scope.protected_paths, *(args.protect or ())])),
        allowed_commands=tuple(dict.fromkeys(allowed)),
    )
    grants = set(base.grants) - {COMMAND_GRANT} | ({COMMAND_GRANT} if commands else set())
    return dataclasses.replace(
        base, scope=scope, grants=frozenset(grants), budgets=_budgets(args, base.budgets)
    )


def _objective(args: argparse.Namespace, stored: dict[str, Any] | None) -> str:
    if args.objective_file:
        return Path(args.objective_file).read_text(encoding="utf-8").strip()
    if args.objective:
        return str(args.objective).strip()
    if stored is not None:
        return str(stored.get("objective", ""))
    raise UsageError("--objective or --objective-file is required")


def _report(outcome: RunOutcome, args: argparse.Namespace, out: TextIO) -> None:
    if args.json:
        out.write(json.dumps(outcome.to_json(), indent=2) + "\n")
        return
    lines = [f"Run {outcome.run_id}: {outcome.status}"]
    if outcome.status == "completed":
        lines.append(
            "Verified by the finish check."
            if outcome.verified
            else "Finished on the model's word: no finish check was configured."
        )
    if outcome.evidence:
        lines.append("What happened (from the run's records):")
        lines.extend(f"  - {line}" for line in outcome.evidence)
    if outcome.status == "completed" and outcome.summary:
        lines.append(f"The model's summary (its own words, not checked): {outcome.summary}")
    if outcome.reason_code:
        lines.append(f"Paused ({outcome.reason_code}): {outcome.reason}")
        if outcome.detail:
            lines.append(f"  {outcome.detail}")
    if outcome.asked:
        lines.append("Waiting for a member (widen the mandate and resume, or leave it):")
        lines.extend(
            f"  - {item.step_id} {item.type} {item.arguments}: {item.reason}"
            for item in outcome.asked
        )
    lines.append(f"Actions run: {outcome.actions}; decisions: {outcome.decisions}")
    if outcome.notes:
        lines.append("Notes:")
        lines.extend(f"  - [{note.kind}] {note.text}" for note in outcome.notes)
    if outcome.state_dir and outcome.resumable:
        lines.append(
            f"State: {outcome.state_dir} (continue with: slimx-agent run --workspace "
            f"{shlex.quote(args.workspace)} --state-dir {shlex.quote(outcome.state_dir)} "
            "--resume ...)"
        )
    # Summaries, questions, notes and arguments come from the model or from observations:
    # no control character (an escape sequence, a bell) reaches the terminal.
    out.write("\n".join(printable(line) for line in lines) + "\n")


_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f  ]")


def printable(text: str) -> str:
    """``text`` without control characters other than newline and tab."""
    return _CONTROL.sub("", text)


def _run(args: argparse.Namespace, model_factory: ModelFactory, out: TextIO, err: TextIO) -> int:
    commands = bool(args.unisolated_host_commands)
    if (args.allow_command or args.check) and not commands:
        raise UsageError(
            "--allow-command and --check run commands: they need --unisolated-host-commands"
        )
    if commands and not args.resume and not (args.allow_command or args.check):
        raise UsageError(
            "--unisolated-host-commands needs at least one --allow-command ('*' allows any "
            "command) or a --check"
        )
    state_dir = Path(args.state_dir) if args.state_dir else default_state_dir(args.workspace)
    stored: dict[str, Any] | None = None
    if args.resume:
        stored = load_config(state_dir)
        if stored.get("check") and not commands:
            raise UsageError(
                "this run verifies its finish with a command: resume it with "
                "--unisolated-host-commands"
            )
    objective = _objective(args, stored)
    mandate = _mandate(args, objective, stored)
    model = model_factory(args)
    runner = None
    if commands:
        # Before any command can run: a command must not read this process's environment
        # (the provider key) through /proc/$PPID/environ.
        make_process_undumpable()
        runner = UnisolatedLocalRunner(unisolated_host_commands=True)
    # The reference host meters usage and stops a run whose model does not report what a usage
    # budget needs, so both usage budgets hold here.
    err.write("Mandate:\n" + describe_mandate(mandate, enforced_budgets=("tokens", "cost")) + "\n")
    if commands:
        err.write("Commands run on this machine, as this user, with no isolation.\n")
    try:
        outcome = run_objective(
            objective,
            workspace=args.workspace,
            model=model,
            mandate=mandate,
            runner=runner,
            check=args.check,
            state_dir=state_dir,
            resume=args.resume,
            record_prompts=args.record_prompts,
            max_model_calls=args.max_model_calls,
            started_by="slimx-agent run --resume" if args.resume else "slimx-agent run",
        )
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    _report(outcome, args, out)
    if outcome.status == "completed":
        return EXIT_COMPLETED
    return EXIT_RESUMABLE if outcome.resumable else EXIT_STOPPED


def _state_dir_of(args: argparse.Namespace) -> Path:
    if args.state_dir:
        return Path(args.state_dir)
    if args.workspace:
        return default_state_dir(args.workspace)
    raise UsageError("--state-dir or --workspace is required")


def _member(args: argparse.Namespace, out: TextIO) -> int:
    """pending / approve / deny / revise: a member's decisions between drives."""
    from slimx_agent.reference import member

    state_dir = _state_dir_of(args)
    if args.command == "revise":
        changes = member.revise(
            state_dir,
            scope=args.scope,
            protect=args.protect or (),
            unprotect=args.unprotect or (),
            allow_commands=args.allow_command or (),
            disallow_commands=args.disallow_command or (),
            budgets={
                "max_actions": args.max_actions,
                "max_decisions": args.max_decisions,
                "max_wall_seconds": args.max_seconds,
                "max_tokens": args.max_tokens,
            },
            max_model_calls=args.max_model_calls,
        )
        lines = [f"revised: {change}" for change in changes] or ["nothing changed"]
        payload: Any = changes
    else:
        if args.command == "pending":
            items = member.pending(state_dir)
        elif args.command == "approve":
            items = [member.approve(state_dir, args.step)]
        else:
            items = [member.deny(state_dir, args.step, reason=args.reason)]
        verb = {"pending": "waiting", "approve": "approved", "deny": "declined"}[args.command]
        lines = [
            f"{verb}: {item.step_id} {item.type} {item.arguments} ({item.reason_code}: "
            f"{item.reason})"
            for item in items
        ] or ["nothing is waiting for a member"]
        payload = [vars(item) for item in items]
    if args.json:
        out.write(json.dumps(payload, indent=2) + "\n")
    else:
        out.write("\n".join(printable(line) for line in lines) + "\n")
    return EXIT_COMPLETED


def _guide(args: argparse.Namespace, out: TextIO) -> int:
    if args.state_dir:
        state_dir = Path(args.state_dir)
    elif args.workspace:
        state_dir = default_state_dir(args.workspace)
    else:
        raise UsageError("--state-dir or --workspace is required")
    load_config(state_dir)
    guidance_id = GuidanceInbox(state_dir / "guidance.jsonl").post(args.text)
    out.write(f"Guidance {guidance_id} posted; the run takes it at its next action boundary.\n")
    return EXIT_COMPLETED


def main(
    argv: Sequence[str] | None = None,
    *,
    model_factory: ModelFactory | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    out, err = stdout or sys.stdout, stderr or sys.stderr
    args = build_parser().parse_args(argv)
    try:
        if args.command == "guide":
            return _guide(args, out)
        if args.command in ("pending", "approve", "deny", "revise"):
            return _member(args, out)
        return _run(args, model_factory or _slimx_model, out, err)
    except (UsageError, ValueError, OSError) as exc:
        err.write(f"slimx-agent: {exc}\n")
        return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover - the console script calls main()
    raise SystemExit(main())
