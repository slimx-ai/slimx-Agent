"""``slimx-agent``: work toward an objective in a directory, from the command line.

``slimx-agent run`` drives :func:`~slimx_agent.reference.run.run_objective` with a model reached
through the ``[slimx]`` adapter (``--provider``, ``--model``; the provider's own credential
variable). It prints the mandate it works under, then where the run stopped. Exit status: 0
completed, 3 stopped and resumable (paused, or waiting for a member), 2 a usage or setup error,
1 any other stop. ``slimx-agent guide`` posts guidance that a running or paused run takes at its
next action boundary.

SlimX-Agent never runs a command. Commands are off unless ``--runner MODULE_OR_PATH:CALLABLE``
names the host's runner: a callable that takes the workspace root and returns a
:class:`~slimx_agent.capabilities.command.CommandRunner`, which runs them and states what it
attests (taken on its word: choosing a trustworthy runner is the host's responsibility). It must
come from outside the workspace, and it belongs to the run: a resume must name the same file or
module again (compared by identity with the one stored with the run, so that the code this
process runs comes from what the person typed), and ``slimx-agent revise --runner`` (recorded)
changes it. ``examples/local_runner.py`` in the source repository is such a runner for
disposable environments only: it runs commands on the machine, as the user, with no isolation.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shlex
import sys
import unicodedata
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from slimx_agent.capabilities.command import (
    CommandRunner,
    make_process_undumpable,
    runs_isolated,
)
from slimx_agent.mandate import Budgets, Mandate
from slimx_agent.model import ModelPort
from slimx_agent.objective import LeaseLost
from slimx_agent.reference.run import (
    COMMAND_GRANT,
    DEFAULT_PROTECTED,
    RunOutcome,
    inside,
    load_config,
    reference_mandate,
    run_objective,
    settled_config,
)
from slimx_agent.reference.state import GuidanceInbox

EXIT_COMPLETED = 0
EXIT_STOPPED = 1
EXIT_USAGE = 2
EXIT_RESUMABLE = 3

RUNNER_HELP = (
    "the host's command runner, MODULE:CALLABLE or PATH.py:CALLABLE: a callable that takes the "
    "workspace root and returns a CommandRunner, from outside the workspace (one there is "
    "refused). SlimX-Agent never runs a command itself: the runner does, and states whether it "
    "attests isolation, which is taken on its word. Without it no command runs. The run keeps "
    "it: a resume must name the same file or module again, and only `slimx-agent revise "
    "--runner` changes it. "
    "examples/local_runner.py:make_runner (source repository) runs commands ON THIS MACHINE, AS "
    "THIS USER, WITH NO ISOLATION and is not a security boundary: use it only in a disposable "
    "environment such as a throwaway container"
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
    run.add_argument("--runner", metavar="MODULE_OR_PATH:CALLABLE", help=RUNNER_HELP)
    run.add_argument(
        "--allow-command",
        action="append",
        metavar="PREFIX",
        help="a command prefix that runs without asking, with any arguments after it (repeatable; "
        "'=' before it allows that exact invocation only); needs --runner. '*' (any command) is "
        "refused unless the runner attests isolation",
    )
    run.add_argument(
        "--check",
        metavar="COMMAND",
        help="verify a finish by having the runner run this one command (no pipes or &&) on the "
        "workspace; needs --runner",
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
        ("resolve", "say whether an action whose outcome is unknown happened"),
        ("revise", "change the stored mandate (recorded); the next resume works under it"),
    ):
        member = commands.add_parser(name, help=text)
        member.add_argument("--workspace", help="the run's workspace (finds the default state dir)")
        member.add_argument("--state-dir", help="the run's state directory")
        member.add_argument("--json", action="store_true", help="print JSON")
        if name in ("approve", "deny", "resolve"):
            member.add_argument("step", help="the step id `slimx-agent pending` shows")
        if name == "approve":
            member.add_argument(
                "--allow-always",
                action="store_true",
                help="for a command: also allow exactly this command line from now on (a "
                "recorded mandate revision)",
            )
        if name == "deny":
            member.add_argument("--reason", default="", help="why, for the run")
        if name == "resolve":
            said = member.add_mutually_exclusive_group(required=True)
            said.add_argument("--happened", action="store_true", help="it took effect")
            said.add_argument("--did-not-happen", action="store_true", help="it did not")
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
            member.add_argument(
                "--runner",
                metavar="MODULE_OR_PATH:CALLABLE",
                help="replace the run's host runner (recorded); the next resume loads it and "
                "records what it attests anew",
            )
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


def _mandate(args: argparse.Namespace, objective: str) -> Mandate:
    """A new run's mandate, from the flags."""
    return reference_mandate(
        objective,
        scope=args.scope or ("**",),
        protected=(*DEFAULT_PROTECTED, *(args.protect or ())),
        run_commands=bool(args.runner),
        allowed_commands=args.allow_command or (),
        check=shlex.split(args.check) if args.check else None,
        budgets=_budgets(args, Budgets(max_decisions=40)),
    )


# The flags that set a run's mandate or budgets: given with --resume, each would change the
# stored mandate, which only `revise` does (one recorded way to change it).
MANDATE_FLAGS = (
    ("scope", "--scope"),
    ("protect", "--protect"),
    ("allow_command", "--allow-command"),
    ("max_actions", "--max-actions"),
    ("max_decisions", "--max-decisions"),
    ("max_seconds", "--max-seconds"),
    ("max_tokens", "--max-tokens"),
    ("max_model_calls", "--max-model-calls"),
)


def _refuse_mandate_flags(args: argparse.Namespace, stored: dict[str, Any]) -> None:
    """A resume continues the run under the mandate it has: a flag that would narrow or widen it
    is refused, naming `revise`, never applied silently."""
    given = [flag for name, flag in MANDATE_FLAGS if getattr(args, name) is not None]
    if given:
        raise UsageError(
            f"{', '.join(given)} would change the run's stored mandate; a resume never does. "
            "Change it with `slimx-agent revise` (recorded in the journal), then resume"
        )
    if args.check and list(shlex.split(args.check)) != list(stored.get("check") or []):
        raise UsageError("--check differs from this run's finish check, which is set at its start")
    grants = (stored.get("mandate") or {}).get("grants") or []
    if args.runner and COMMAND_GRANT not in grants:
        raise UsageError(
            "this run was started without commands, so its mandate grants none; "
            "--runner cannot add them to it (start a new run)"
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
            else "Unverified. The current condition has no matching passing check."
            if outcome.verification is not None
            else "Finished on the model's word. Unverified because no finish check was configured."
        )
    if outcome.evidence:
        lines.append("What happened (from the run's records):")
        lines.extend(f"  - {line}" for line in outcome.evidence)
    if outcome.status == "completed" and outcome.summary:
        # The model's own account can misstate details; the records above are what happened.
        lines.append(
            "The model's claim (its own summary, not checked against the records above): "
            + outcome.summary
        )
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


_ESCAPED_CATEGORIES = frozenset({"Cf", "Cs"})


def printable(text: str) -> str:
    """``text`` without control characters other than newline and tab, and with every invisible
    format character (bidirectional overrides and isolates, zero-width characters, direction
    marks) and every lone surrogate shown as an escape such as ``\\u202e``: the terminal shows
    what the text holds, never text that it reorders or hides."""
    text = _CONTROL.sub("", text)
    if text.isascii():
        return text
    return "".join(
        f"\\u{ord(char):04x}" if unicodedata.category(char) in _ESCAPED_CATEGORIES else char
        for char in text
    )


def _split_runner(spec: str) -> tuple[str, str, bool]:
    """``(target, callable, is_path)`` of a ``--runner`` value."""
    target, colon, name = spec.strip().rpartition(":")
    if not colon or not target or not name:
        raise UsageError("--runner takes MODULE_OR_PATH:CALLABLE")
    return target, name, target.endswith(".py") or os.sep in target or "/" in target


def runner_reference(spec: str) -> str:
    """The reference stored with a run for a ``--runner`` value: a file's resolved path (so a
    resume from anywhere names the same file), or the module name as given."""
    target, name, is_path = _split_runner(spec)
    return f"{Path(target).resolve()}:{name}" if is_path else f"{target}:{name}"


def _module_specs(name: str) -> list[Any]:
    """The specs of the module ``name`` and of every package above it, outermost first, found
    without importing (and so without running) any of them, as the import system would
    resolve them now."""
    specs: list[Any] = []
    search: list[str] | None = None
    parts = name.split(".")
    for index in range(len(parts)):
        fullname = ".".join(parts[: index + 1])
        loaded = sys.modules.get(fullname)
        spec = getattr(loaded, "__spec__", None) if loaded is not None else None
        if spec is None:
            for finder in sys.meta_path:
                find = getattr(finder, "find_spec", None)
                spec = find(fullname, search) if callable(find) else None
                if spec is not None:
                    break
        if spec is None:
            raise UsageError(f"--runner: no module {fullname}")
        specs.append(spec)
        search = list(spec.submodule_search_locations or ())
    return specs


def _spec_places(spec: Any) -> list[Path]:
    """Where one module spec loads from: its file and, for a package, its directories."""
    places = [Path(spec.origin)] if spec.origin and spec.has_location else []
    return places + [Path(location) for location in spec.submodule_search_locations or ()]


def _module_locations(name: str) -> list[Path]:
    """Where the module ``name`` and every package above it would be loaded from (see
    :func:`_module_specs`): the module's file and each package's directories."""
    return [place for spec in _module_specs(name) for place in _spec_places(spec)]


def _identity(path: Path) -> tuple[object, ...]:
    """One file or directory by identity (device and inode), never by spelling; a path that
    does not exist is known only by its resolved spelling."""
    try:
        found = os.stat(path)
    except OSError:
        return ("missing", str(path.resolve()))
    return (found.st_dev, found.st_ino)


def runner_origin(spec: str) -> tuple[str, tuple[object, ...]]:
    """What a ``--runner`` value names, by identity: the callable's name and the file (for a
    package, its directories) its code would be loaded from now. Two values name the same
    runner when these are equal, however they are spelled (a path, a link, a module name)."""
    target, name, is_path = _split_runner(spec)
    if is_path:
        return name, (_identity(Path(target).resolve()),)
    places = _spec_places(_module_specs(target)[-1])
    # A module with no location (built in) is known by its name.
    return name, tuple(_identity(place.resolve()) for place in places) or (("module", target),)


def _same_runner(given: str, stored: str) -> bool:
    """Whether ``given`` (typed by the person) names the same runner as ``stored`` (the run's
    reference), by identity. A stored module that cannot be found now matches nothing."""
    wanted = runner_origin(given)
    try:
        recorded = runner_origin(stored)
    except UsageError:
        return False
    return wanted == recorded


def load_runner(spec: str, workspace: str | os.PathLike[str]) -> CommandRunner:
    """The host's runner named by ``--runner``: ``MODULE:CALLABLE`` (imported by name) or
    ``PATH.py:CALLABLE`` (loaded from that file). The callable takes the workspace root and
    returns a :class:`~slimx_agent.capabilities.command.CommandRunner`. Loading it runs the
    host's code; the package itself runs no command.

    A runner the agent could have written is refused before any of it runs: a file inside the
    workspace, or a module (or a package above it) that the import system would load from
    inside the workspace, judged by the identity of each directory, never by spelling."""
    target, name, is_path = _split_runner(spec)
    root = Path(workspace).resolve()
    places = [Path(target).resolve()] if is_path else _module_locations(target)
    for place in places:
        if inside(place.resolve(), root):
            raise UsageError(
                f"--runner: {place} lies inside the workspace, where the agent can write; the "
                "host's runner must come from outside it"
            )
    try:
        if is_path:
            path = places[0]
            if not path.is_file():
                raise UsageError(f"--runner: no file {target}")
            key = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
            module_spec = importlib.util.spec_from_file_location(f"slimx_agent_runner_{key}", path)
            if module_spec is None or module_spec.loader is None:
                raise UsageError(f"--runner: cannot load {target}")
            module = importlib.util.module_from_spec(module_spec)
            sys.modules[module_spec.name] = module
            module_spec.loader.exec_module(module)
        else:
            module = importlib.import_module(target)
        factory = getattr(module, name, None)
        if not callable(factory):
            raise UsageError(f"--runner: {target} has no callable {name!r}")
        runner = factory(root)
    except UsageError:
        raise
    except Exception as exc:  # noqa: BLE001 - a runner that cannot be set up is a setup error
        raise UsageError(f"--runner: cannot set up {spec}: {exc}") from None
    if not callable(getattr(runner, "run", None)):
        raise UsageError(f"--runner: {spec} did not return a command runner (no run method)")
    return runner  # type: ignore[no-any-return]


def _run(args: argparse.Namespace, model_factory: ModelFactory, out: TextIO, err: TextIO) -> int:
    given = runner_reference(args.runner) if args.runner else None
    if (args.allow_command or args.check) and not given:
        raise UsageError(
            "--allow-command and --check need a runner: SlimX-Agent never runs a command "
            "itself; name the host's runner with --runner"
        )
    if given and not args.resume and not (args.allow_command or args.check):
        raise UsageError("--runner needs at least one --allow-command or a --check")
    state_dir = Path(args.state_dir) if args.state_dir else default_state_dir(args.workspace)
    stored: dict[str, Any] | None = None
    mandate: Mandate | None = None
    reference = given
    if args.resume:
        # The journal is the record: run.json is checked against it (and restored from it when
        # a process stopped before writing it) before anything reads it.
        stored, notice = settled_config(state_dir)
        if notice:
            err.write(f"slimx-agent: {notice}.\n")
        _refuse_mandate_flags(args, stored)
        stored_runner = stored.get("runner")
        if stored_runner is not None:
            # The runner is code this process runs: it comes from what the person names, never
            # from the stored reference alone (a file a command could have rewritten). The name
            # must resolve to the run's own runner; a revision is the way to change it.
            if given is None:
                raise UsageError(
                    f"the run's record names the host runner {stored_runner} (it comes from the "
                    "state directory, which a process running as you could have changed: check "
                    "it before you name it): name it with --runner to resume (a resume runs only "
                    "the runner you name); to use another, change it with `slimx-agent revise "
                    "--runner` (recorded), then resume"
                )
            if not _same_runner(given, str(stored_runner)):
                raise UsageError(
                    f"the stored reference and the one given differ: the run's record names the "
                    f"host runner {stored_runner} (it comes from the state directory: check it), "
                    f"and --runner names {given}, which is not the file or module that reference "
                    "resolves to now; name the one the run uses, or change it with `slimx-agent "
                    "revise --runner` (recorded), then resume"
                )
            reference = str(stored_runner)  # the run's own reference; what loads is `given`
        if stored.get("check") and not reference:
            raise UsageError("this run verifies its finish with a command: resume it with --runner")
        objective = _objective(args, stored)
    else:
        objective = _objective(args, stored)
        mandate = _mandate(args, objective)
    model = model_factory(args)
    runner = None
    if given:
        # Before a host runner can start anything: a command must not read this process's
        # environment (the provider key) through /proc/$PPID/environ.
        make_process_undumpable()
        runner = load_runner(given, args.workspace)

    def announce(summary: str) -> None:
        # The mandate as the run applies it, one line per action it can propose (the same text
        # the decider is given).
        err.write("Mandate:\n" + printable(summary) + "\n")
        if runner is not None:
            attests = (
                "it attests isolation"
                if runs_isolated(runner)
                else "it attests NO isolation: a command can reach whatever that runner can"
            )
            err.write(f"Commands run through the host runner {reference}; {attests}.\n")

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
            announce=announce,
            runner_ref=reference,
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
    notices: list[str] = []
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
            runner=runner_reference(args.runner) if args.runner else None,
            notices=notices,
        )
        lines = [f"revised: {change}" for change in changes] or ["nothing changed"]
        payload: Any = changes
    else:
        if args.command == "pending":
            items = member.pending(state_dir)
        elif args.command == "approve":
            items = [
                member.approve(
                    state_dir, args.step, allow_always=args.allow_always, notices=notices
                )
            ]
        elif args.command == "resolve":
            items = [member.resolve(state_dir, args.step, happened=args.happened)]
        else:
            items = [member.deny(state_dir, args.step, reason=args.reason)]
        verb = {
            "pending": "waiting",
            "approve": "approved",
            "deny": "declined",
            "resolve": "resolved",
        }[args.command]
        lines = []
        for item in items:
            lines.append(
                f"{verb}: {item.step_id} {item.type} {item.arguments} ({item.reason_code}: "
                f"{item.reason})"
            )
            if args.command == "pending" and item.reason_code == member.REASON_OUTCOME_UNKNOWN:
                lines.append(
                    f"  settle it: slimx-agent resolve {item.step_id} --happened | --did-not-happen"
                )
            elif (
                args.command == "pending"
                and item.type == "run_command"
                and item.reason_code == "command_not_in_scope"
            ):
                lines.append(
                    f"  approve {item.step_id} --allow-always also allows exactly this command "
                    "line from now on (a recorded mandate revision)"
                )
            elif args.command == "approve" and args.allow_always:
                lines.append("  this exact command line is now allowed (mandate revised)")
        lines = lines or ["nothing is waiting for a member"]
        payload = [vars(item) for item in items]
    if args.json:
        out.write(json.dumps(payload, indent=2) + "\n")
    else:
        lines = [f"note: {notice}" for notice in notices] + lines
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
        if args.command in ("pending", "approve", "deny", "resolve", "revise"):
            return _member(args, out)
        return _run(args, model_factory or _slimx_model, out, err)
    except (UsageError, ValueError, OSError) as exc:
        err.write(f"slimx-agent: {exc}\n")
        return EXIT_USAGE
    except (KeyboardInterrupt, LeaseLost):
        # A command in progress had its process group ended and its step settled; any other
        # action in progress is left unknown, for `pending` and `resolve`.
        err.write(
            "slimx-agent: interrupted. Continue with `slimx-agent run --resume`; "
            "`slimx-agent pending` lists anything whose outcome is unknown.\n"
        )
        return EXIT_RESUMABLE


if __name__ == "__main__":  # pragma: no cover - the console script calls main()
    raise SystemExit(main())
