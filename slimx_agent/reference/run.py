"""Run an objective without a host application.

:func:`run_objective` wires the kernel, the native strategy and the capability packs over one
workspace directory: the workspace and notes packs always, the command pack when a
:class:`~slimx_agent.capabilities.command.CommandRunner` is given. It drives the run to its next
stop and returns a :class:`RunOutcome`. With a state directory the run is durable (see
:mod:`slimx_agent.reference.state` for what is kept) and ``resume=True`` continues it from a
fresh process; without one everything stays in memory.

:func:`reference_mandate` is the default mandate: writes in scope run without asking (up to L2),
protected paths ask, commands run only when enabled and allowed, and the budgets bound the run.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Protocol

from slimx_agent import contracts, engine, policies
from slimx_agent.actions import EffectLevel, exact_command
from slimx_agent.capabilities import command as command_pack
from slimx_agent.capabilities import notes as notes_pack
from slimx_agent.capabilities import workspace as workspace_pack
from slimx_agent.capabilities.base import ObservationSink, Pack, catalog_of
from slimx_agent.capabilities.notes import MemoryNotebook, Note, Notebook
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.mandate import Budgets, Mandate, ResourceScope, describe_mandate, reason_text
from slimx_agent.model import ModelPort
from slimx_agent.native import MemoryCheckpoints, MemoryObservations, NativeDecider
from slimx_agent.native.decider import StrategySettings
from slimx_agent.native.ports import CheckpointStore, ObservationReader
from slimx_agent.native.render import arguments_text
from slimx_agent.objective import PAUSE_INTERRUPTED, LeaseLost
from slimx_agent.reference.host import (
    CheckEvaluation,
    ReferenceHost,
    StoreSink,
    finish_check_pack,
    workspace_fingerprint,
    workspace_view,
)
from slimx_agent.reference.reservations import StrictBudget
from slimx_agent.reference.state import (
    DEFAULT_CALL_SECONDS,
    DeadlineModel,
    FileCheckpoints,
    FileObservations,
    GuidanceInbox,
    JsonlNotebook,
    MeteredModel,
    RecordingModel,
    StateLock,
    UsageMeter,
    config_record,
    private_directory,
    record_revision,
    save_config,
    settle_config,
)
from slimx_agent.reference.store import InMemoryRunStore, JsonlRunStore, RunRecord
from slimx_agent.tools import ToolRegistry


def _any_case(name: str) -> str:
    """A glob for ``name`` in any letter case (``.git`` -> ``.[Gg][Ii][Tt]``): on a
    case-insensitive filesystem every spelling is the same file."""
    return "".join(f"[{c.upper()}{c.lower()}]" if c.isalpha() else c for c in name)


# Paths the default mandate protects, in any letter case: what runs on the person's next
# ordinary action (git hooks, editor and shell configuration, CI) or carries credentials. Writes
# there ask, which stops a standalone run. Tests are NOT protected by default.
DEFAULT_PROTECTED: Final = tuple(
    "**/" + _any_case(name)
    for name in (
        ".git",
        ".githooks",
        ".husky",
        ".envrc",
        ".env*",
        ".vscode",
        ".idea",
        ".github/workflows",
        ".gitlab-ci.yml",
    )
)
COMMAND_GRANT: Final = "code_write"


class _Observations(ObservationSink, ObservationReader, Protocol):
    """Where handlers store what they observed and the strategy reads it back."""


@dataclass(frozen=True)
class AskedAction:
    """An action parked for a member's decision."""

    step_id: str
    type: str
    reason_code: str
    reason: str
    arguments: str


@dataclass(frozen=True)
class RunOutcome:
    """Where a run stopped. ``status``: ``completed``, ``paused`` (``reason_code`` says why),
    ``awaiting_approval`` (``asked`` lists what waits for a member) or another engine status.
    ``verified``: a finish check passed on the final workspace. ``summary``: the decider's
    finish summary."""

    run_id: str
    status: str
    reason_code: str = ""
    reason: str = ""
    detail: str = ""
    summary: str = ""
    verified: bool = False
    asked: tuple[AskedAction, ...] = ()
    actions: int = 0
    decisions: int = 0
    notes: tuple[Note, ...] = ()
    # What happened, rendered from the run's records (not from the model's summary).
    evidence: tuple[str, ...] = ()
    state_dir: str | None = None
    verification: CheckEvaluation | None = None

    @property
    def resumable(self) -> bool:
        return self.status in ("paused", "awaiting_approval")

    def to_json(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "detail": self.detail,
            "summary": self.summary,
            "verified": self.verified,
            "verification": self.verification.to_json() if self.verification else None,
            "resumable": self.resumable,
            "asked": [vars(item) for item in self.asked],
            "actions": self.actions,
            "decisions": self.decisions,
            "notes": [vars(note) for note in self.notes],
            "evidence": list(self.evidence),
            "state_dir": self.state_dir,
        }


def reference_mandate(
    objective: str,
    *,
    scope: Sequence[str] = ("**",),
    protected: Sequence[str] = DEFAULT_PROTECTED,
    run_commands: bool = False,
    allowed_commands: Sequence[str] = (),
    check: Sequence[str] | None = None,
    budgets: Budgets | None = None,
    actor: str = "local-user",
) -> Mandate:
    """The mandate a standalone run works under. Commands need ``run_commands`` (which grants
    ``run_command``) and allowed prefixes. The finish check is offered to the agent as that
    exact command line (:func:`~slimx_agent.actions.exact_command`: nothing can be appended to
    it), so the agent can run what will verify its finish; the host still runs its own check at
    finish. ``protected`` defaults to :data:`DEFAULT_PROTECTED`."""
    if (allowed_commands or check) and not run_commands:
        raise ValueError("allowed commands and a finish check need run_commands=True")
    if check:
        argv = shlex.split(check) if isinstance(check, str) else list(check)
        allowed_commands = (*allowed_commands, exact_command(argv))
    return Mandate(
        brief_digest="sha256:" + hashlib.sha256(objective.strip().encode("utf-8")).hexdigest(),
        actor=actor,
        auto_level=EffectLevel.L2,
        grants=frozenset({COMMAND_GRANT} if run_commands else set()),
        scope=ResourceScope(
            file_globs=tuple(scope),
            protected_paths=tuple(dict.fromkeys(protected)),
            allowed_commands=tuple(dict.fromkeys(allowed_commands)),
        ),
        budgets=budgets or Budgets(),
    )


def _check_argv(check: Sequence[str] | str | None) -> tuple[str, ...] | None:
    if check is None:
        return None
    argv = tuple(shlex.split(check)) if isinstance(check, str) else tuple(check)
    if not argv:
        raise ValueError("the finish check is empty")
    return argv


@dataclass
class _State:
    store: InMemoryRunStore
    observations: _Observations
    checkpoints: CheckpointStore
    notebook: Notebook
    guidance: GuidanceInbox
    directory: Path | None
    lock: StateLock | None = None

    def close(self) -> None:
        if self.lock is not None:
            self.lock.release()
            self.lock = None


def inside(path: Path, root: Path) -> bool:
    """Whether ``path`` is ``root`` or lies below it, judged by the identity (device and inode)
    of every existing ancestor, never by spelling: on a case-insensitive filesystem, or through
    a link, one directory has many spellings."""
    return _within(path, root)


def _within(path: Path, root: Path) -> bool:
    """See :func:`inside`."""
    found = os.stat(root)
    identity = (found.st_dev, found.st_ino)
    for candidate in (path, *path.parents):
        try:
            seen = os.stat(candidate)
        except OSError:
            continue
        if (seen.st_dev, seen.st_ino) == identity:
            return True
    return False


def _open_state(state_dir: str | os.PathLike[str] | None, root: Path) -> _State:
    if state_dir is None:
        return _State(
            InMemoryRunStore(),
            MemoryObservations(),
            MemoryCheckpoints(),
            MemoryNotebook(),
            GuidanceInbox(),
            None,
        )
    directory = Path(state_dir).resolve()
    if _within(directory, root):
        raise ValueError("the state directory must be outside the workspace")
    private_directory(directory)
    lock = StateLock(directory)  # before anything is read: one writer at a time
    try:
        return _State(
            JsonlRunStore(directory / "journal.jsonl"),
            FileObservations(directory / "observations"),
            FileCheckpoints(directory),
            JsonlNotebook(directory / "notes.jsonl"),
            GuidanceInbox(directory / "guidance.jsonl"),
            directory,
            lock,
        )
    except BaseException:
        lock.release()
        raise


def settled_config(state_dir: str | os.PathLike[str]) -> tuple[dict[str, Any], str]:
    """The stored configuration of the run in ``state_dir``, checked against its journal under
    the state lock (and restored from the journal when ``run.json`` is not the configuration it
    last recorded), with a notice saying so ("" when there is nothing to say)."""
    directory = Path(state_dir).resolve()
    if not (directory / "journal.jsonl").is_file():
        raise ValueError(f"no run to resume in {state_dir}")
    lock = StateLock(directory)
    try:
        store = JsonlRunStore(directory / "journal.jsonl")
        runs = store.runs()
        if not runs:
            raise ValueError(f"no run to resume in {state_dir}")
        return settle_config(directory, store, runs[0].id)
    finally:
        lock.release()


def load_config(state_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """The stored configuration of the run in ``state_dir`` (objective, mandate, check)."""
    path = Path(state_dir) / "run.json"
    if not path.is_file():
        raise ValueError(f"no run to resume in {state_dir}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        return value
    raise ValueError(f"{path} is not a run configuration")


def run_objective(
    objective: str,
    *,
    workspace: str | os.PathLike[str],
    model: ModelPort,
    mandate: Mandate | None = None,
    runner: command_pack.CommandRunner | None = None,
    check: Sequence[str] | str | None = None,
    check_revision: str | None = None,
    check_inputs: Mapping[str, str] | None = None,
    state_dir: str | os.PathLike[str] | None = None,
    resume: bool = False,
    settings: StrategySettings | None = None,
    record_prompts: bool = False,
    guidance: GuidanceInbox | None = None,
    max_model_calls: int | None = None,
    strict_budget: StrictBudget | None = None,
    started_by: str = "run_objective",
    announce: Callable[[str], None] | None = None,
    call_seconds: float = DEFAULT_CALL_SECONDS,
    runner_ref: str | None = None,
) -> RunOutcome:
    """Drive ``objective`` on ``workspace`` with ``model`` to its next stop.

    ``runner_ref`` names the host runner as its loader knows it (the command line passes
    ``--runner``): it is stored with the run, and a resume refuses a different one. What the
    runner attests (``isolated``) is recorded when the run starts and at every resume; a runner
    that attested no isolation when the run started may not claim isolation later unless a
    member revised the run. The package takes a runner's attestation on its word: choosing a
    trustworthy runner is the host's responsibility.

    ``announce``, when given, receives the mandate summary before the first decision: the
    same text the decider is given, with one line per action the run can propose.

    Every model call has a hard total deadline: ``call_seconds``, or what remains of the
    execution's wall budget when that is less (:class:`~slimx_agent.reference.state.DeadlineModel`).
    Past it the run pauses, resumably, with a reason naming the timeout.

    Budgets count over the whole run, across resumes (actions, decisions, model calls,
    tokens), except wall time, which each execution starts afresh. ``max_model_calls`` is
    stored with the run; on resume, a given value replaces it and, like a changed mandate, is
    recorded as ``agent.mandate.revised``. ``started_by`` names who resumed the run, on
    ``agent.run.resumed``.

    Supply the same ``strict_budget`` at creation and resume to enforce a shared
    pre-send cap in addition to the mandate. Legacy token and cost checks alone
    are advisory and may be exceeded by the final call.

    ``mandate``: what the run may do (default :func:`reference_mandate`; on resume, the stored
    one, and a given mandate replaces it as a member's revision). ``runner`` enables
    ``run_command``; ``check`` (one command, run through the runner) verifies a finish.
    ``state_dir`` makes the run durable and resumable; ``resume`` continues the run stored there.
    ``record_prompts`` keeps every model request and reply in the state directory. A state
    directory is locked for the life of the call: a second process is refused."""
    objective = objective.strip()
    if not objective:
        raise ValueError("an objective is required")
    root = Workspace(workspace)
    if strict_budget is not None and _within(strict_budget.path, root.root):
        raise ValueError("the strict budget ledger must be outside the workspace")
    state = _open_state(state_dir, root.root)
    try:
        return _run(
            objective,
            root,
            state,
            model=model,
            mandate=mandate,
            runner=runner,
            check=check,
            check_revision=check_revision,
            check_inputs=check_inputs,
            resume=resume,
            settings=settings,
            record_prompts=record_prompts,
            guidance=guidance,
            max_model_calls=max_model_calls,
            strict_budget=strict_budget,
            started_by=started_by,
            announce=announce,
            call_seconds=call_seconds,
            runner_ref=runner_ref,
        )
    finally:
        state.close()


def _run(
    objective: str,
    root: Workspace,
    state: _State,
    *,
    model: ModelPort,
    mandate: Mandate | None,
    runner: command_pack.CommandRunner | None,
    check: Sequence[str] | str | None,
    check_revision: str | None,
    check_inputs: Mapping[str, str] | None,
    resume: bool,
    settings: StrategySettings | None,
    record_prompts: bool,
    guidance: GuidanceInbox | None,
    max_model_calls: int | None,
    strict_budget: StrictBudget | None,
    started_by: str,
    announce: Callable[[str], None] | None,
    call_seconds: float,
    runner_ref: str | None,
) -> RunOutcome:
    if state.directory is None and (resume or record_prompts):
        raise ValueError("resuming and recording prompts need a state directory")
    existing = state.store.runs()
    stored: dict[str, Any] = {}
    notices: list[str] = []
    if resume:
        assert state.directory is not None
        if not existing:
            raise ValueError(f"no run to resume in {state.directory}")
        # The journal is the record: run.json must be the configuration it last recorded. When
        # it is not and the journal holds that configuration, run.json is restored from it (and
        # the outcome says so); a mismatch the journal cannot explain is refused.
        stored, notice = settle_config(state.directory, state.store, existing[0].id)
        if notice:
            notices.append(notice)
        if stored.get("strict_budget_id") != (strict_budget.id if strict_budget else None):
            raise ValueError("resume requires the original strict budget")
        if stored.get("objective") != objective:
            raise ValueError("the objective differs from the run being resumed")
        if check is None and stored.get("check"):
            check = list(stored["check"])
        if (
            stored.get("check_inputs")
            and check_inputs is None
            or stored.get("check_revision")
            and check_revision is None
        ):
            raise ValueError("supply the current checker revision and external inputs on resume")
    elif existing:
        raise ValueError(
            f"a run already exists in {state.directory} (status {existing[0].status}); "
            "resume it or use another state directory"
        )
    if check_revision is not None and (
        not isinstance(check_revision, str) or not check_revision.strip()
    ):
        raise ValueError("expected a nonempty check revision")
    check_argv = _check_argv(check)
    if check_argv is not None and runner is None:
        raise ValueError("the finish check runs as a command: it needs a command runner")
    if resume:
        run = existing[0]
        mandate = mandate or Mandate.from_wire(stored.get("mandate"))
    else:
        mandate = mandate or reference_mandate(
            objective, run_commands=runner is not None, check=check_argv
        )
        run = state.store.create_run()
    if (
        runner is not None
        and not command_pack.runs_isolated(runner)
        and "*" in mandate.scope.allowed_commands
    ):
        raise ValueError(
            "'*' allows any command only in an attested isolated runner, and this runner is not "
            "isolated: allow the command prefixes you mean instead"
        )
    if max_model_calls is None and resume:
        stored_calls = stored.get("max_model_calls")
        max_model_calls = stored_calls if isinstance(stored_calls, int) else None
    # The host runner: what the run was started with (or a member revised) is the run's; what
    # the runner attests now is recorded at every start and resume. A runner that attested no
    # isolation may not claim isolation later on its own word.
    claimed = None if runner is None else command_pack.runs_isolated(runner)
    reference, isolated = runner_ref, claimed
    if resume:
        # A run with no runner recorded (an earlier version, or a host that named none) adopts
        # the one given, recorded as a change; one recorded is the run's own.
        if stored.get("runner") is not None:
            if runner_ref is not None and runner_ref != stored["runner"]:
                raise ValueError(
                    f"this run uses the runner {stored['runner']!r}, not {runner_ref!r}: "
                    "change it with `slimx-agent revise --runner` (recorded), then resume"
                )
            reference = stored["runner"]
        baseline = stored.get("runner_isolated")
        if claimed is True and baseline is False:
            raise ValueError(
                "the runner attested no isolation when this run started and now claims "
                "isolation: a member must revise the run (`slimx-agent revise --runner ...`, "
                "recorded) before it is trusted as isolated"
            )
        isolated = baseline if baseline is not None else claimed
    config: dict[str, Any] = {
        "run_id": run.id,
        "objective": objective,
        "mandate": mandate.to_wire(),
        "check": list(check_argv) if check_argv else None,
        "max_model_calls": max_model_calls,
        "runner": reference,
        "runner_isolated": isolated,
    }
    if strict_budget is not None:
        config["strict_budget_id"] = strict_budget.id
    if check_inputs is not None:
        config["check_inputs"] = dict(check_inputs)
    if check_revision is not None:
        config["check_revision"] = check_revision
    # The journal alone explains the run, and is its record: who created or resumed it, under
    # which mandate and runner (with what the runner attests now), what a member changed (a
    # raised budget included), and the whole stored configuration with its digest. A change is
    # recorded before the resume that uses it, and run.json is written last, as the journal's
    # copy: a process stopped at any point leaves a journal that explains (and restores) it.
    stamp = {
        "by": started_by,
        "mandate_digest": mandate.digest(),
        "runner": reference,
        "runner_attests_isolation": claimed,
        **config_record(config),
    }
    if resume:
        record_revision(
            state.store,
            run.id,
            stored,
            mandate.to_wire(),
            max_model_calls,
            by=started_by,
            revised=config,
        )
        state.store.append_event(run.id, contracts.RUN_RESUMED, payload=stamp)
    else:
        state.store.append_event(run.id, contracts.RUN_CREATED, payload=stamp)
    if state.directory is not None:
        save_config(state.directory, config)
    run = state.store.update_run(
        run, allowed_tools_json=sorted(mandate.grants), approval_policy="auto_complete"
    )
    effective = mandate

    def mandate_for(current: RunRecord) -> Mandate:
        return effective.effective(current.approval_policy)

    wall = mandate.budgets.max_wall_seconds
    started = time.monotonic()

    def remaining() -> float | None:
        """What is left of this execution's wall budget (None: no limit)."""
        return None if wall is None else wall - (time.monotonic() - started)

    # Every dispatched command runs. A run that repeats an identical earlier one (same request, same
    # mandate) on a workspace the host's own bounded fingerprint shows unchanged since says so,
    # and counts as no progress for the stall rule. Any action that may change the workspace (a
    # write, an edit, a command that reports a change) forgets every earlier run first.
    repeats = command_pack.CommandRepeats(lambda: workspace_fingerprint(root))
    packs: list[Pack] = [
        repeats.guard(workspace_pack.pack(root, state.observations)),
        repeats.guard(notes_pack.pack(state.notebook)),
    ]
    if runner is not None:
        packs.append(
            command_pack.pack(
                root, runner, mandate_for, state.observations, remaining=remaining, repeats=repeats
            )
        )
        if check_argv is not None:
            packs.append(
                finish_check_pack(
                    root,
                    runner,
                    check_argv,
                    state.observations,
                    claim_for=lambda: host.claim(),
                    remaining=remaining,
                    repeats=repeats,
                    mandate_for=mandate_for,
                )
            )
    registry: ToolRegistry[Any, RunRecord, Any, Any] = ToolRegistry()
    for item in packs:
        item.register(registry)
    catalog = catalog_of(contracts.GRANTABLE_TOOLS, *packs)
    usage_path = state.directory / "usage.json" if state.directory is not None else None
    meter = UsageMeter(usage_path)
    # Every call has a hard total deadline: the per-call limit, or what remains of this
    # execution's wall budget when that is less.
    port: ModelPort = DeadlineModel(
        model,
        per_call=call_seconds,
        remaining=remaining,
        on_abandoned=meter.abandon,
    )
    if record_prompts:
        assert state.directory is not None
        port = RecordingModel(port, state.directory / "prompts.jsonl")
    decided = _attempts(state.store, run.id)
    if usage_path is not None and not decided and not usage_path.exists():
        # A first attempt may stop before reservation. Persist proof of zero sends in advance.
        meter.save()
    port = MeteredModel(
        port,
        meter,
        max_tokens=mandate.budgets.max_tokens,
        max_cost=mandate.budgets.max_cost,
        max_calls=max_model_calls,
        strict_budget=strict_budget,
        owner=run.id,
        usage_lost=(
            f"the usage record is missing but the journal shows {decided} decisions already made"
            if strict_budget is None
            and usage_path is not None
            and decided
            and not usage_path.exists()
            else ""
        ),
    )
    decider = NativeDecider(
        objective=objective,
        model=port,
        catalog=catalog,
        sink=StoreSink(state.store),
        checkpoints=state.checkpoints,
        observations=state.observations,
        settings=settings,
        check=check_argv,
        workspace=lambda: workspace_view(root),
        verification=lambda run, view: host.progress(run, view) if check_argv else (),
    )
    host = ReferenceHost(
        state.store,
        mandate,
        state.observations,
        workspace=root,
        check=check_argv,
        objective=objective,
        runner_ref=reference,
        check_revision=check_revision,
        check_inputs=check_inputs,
        guidance=guidance or state.guidance,
        usage=meter,
        decision_budget_limit=port.budget_limit,
        interrupted=lambda: bool(getattr(runner, "interrupted", False)),
    )
    advisory = ""
    if strict_budget is None and (
        mandate.budgets.max_tokens is not None or mandate.budgets.max_cost is not None
    ):
        advisory = "Token and cost limits are advisory. A final call may cross a limit."
    if announce is not None:
        withheld = host.available_actions(run)
        announce(
            describe_mandate(
                mandate_for(run),
                [d for d in catalog.descriptors if not withheld.get(d.name)],
                run_grants=policies.granted_tools(run),
                enforced_budgets=("tokens", "cost"),
            )
            + (
                "\n" + strict_budget.summary()
                if strict_budget
                else ("\n" + advisory if advisory else "")
            )
        )
    try:
        final = engine.execute_run(
            state.store, registry, run, profile=None, decider=decider, host=host, catalog=catalog
        )
    except (KeyboardInterrupt, LeaseLost) as stopped:
        if isinstance(stopped, KeyboardInterrupt) or getattr(runner, "interrupted", False):
            _record_interrupt(state.store, run.id)
        raise
    outcome = _outcome(state, final, host)
    proof = host.evaluation(final) if check_argv is not None else None
    outcome = replace(
        outcome,
        verification=proof,
        verified=outcome.verified and proof is not None and proof.evidence.status == "passed",
    )
    evidence = (*notices, *_evidence(state, final, root, meter, proof))
    if strict_budget is not None:
        evidence += (strict_budget.summary(),)
    elif advisory:
        evidence += (advisory,)
    if outcome.resumable:
        evidence += (_budget_left(outcome, mandate.budgets, meter, max_model_calls),)
    return replace(outcome, evidence=evidence)


def _budget_left(
    outcome: RunOutcome, budgets: Budgets, meter: UsageMeter, max_calls: int | None
) -> str:
    """Every budget as used/limit (all count over the whole run, except wall time, which each
    execution starts afresh), so a person knows what a resume needs."""

    def of(used: object, limit: object) -> str:
        return f"{used}/{limit if limit is not None else 'no limit'}"

    abandoned = (
        f" ({meter.abandoned} abandoned at their deadline, usage unknown)"
        if meter.abandoned
        else ""
    )
    return (
        f"budget used: actions {of(outcome.actions, budgets.max_actions)}, decisions "
        f"{of(outcome.decisions, budgets.max_decisions)}, model calls "
        f"{of(meter.calls, max_calls)}{abandoned}, tokens "
        f"{of(meter.tokens if meter.tokens is not None else ('unknown' if meter.calls else 0), budgets.max_tokens)}; "
        f"cost {of(meter.cost if meter.cost is not None else ('unknown' if meter.calls else 0), budgets.max_cost)}; "
        f"wall time is {budgets.max_wall_seconds} s per execution"
    )


def _evidence(
    state: _State,
    run: RunRecord,
    root: Workspace,
    meter: UsageMeter,
    proof: CheckEvaluation | None,
) -> tuple[str, ...]:
    """What the run did, from its own records: files changed with their sizes now, the finish
    check and its result, actions refused or waiting, and the budget used."""
    steps = state.store.get_steps(run.id)
    changed: dict[str, str] = {}
    for step in steps:
        refs = step.output_refs or {}
        if step.status != "completed":
            continue
        path = refs.get("path")
        if step.type in ("write_file", "edit_file") and isinstance(path, str):
            changed[path] = "created" if refs.get("created") else "changed"
        if refs.get("applied") is True:
            for item in refs.get("changed") or []:
                changed[str(item)] = "changed by a command"
            for item in refs.get("deleted") or []:
                changed[str(item)] = "deleted by a command"
    lines = []
    for path, how in sorted(changed.items()):
        size = (root.root / path).stat().st_size if (root.root / path).is_file() else None
        lines.append(f"{path}: {how}" + (f" ({size} bytes now)" if size is not None else ""))
    if not changed:
        lines.append("no file was changed")
    if proof is not None:
        lines.append(proof.summary())
    refused = [step for step in steps if step.status == "skipped"]
    if refused:
        lines.append(f"{len(refused)} action(s) refused or superseded")
    tokens = f", {meter.tokens} tokens" if meter.tokens is not None else ""
    lines.append(
        f"{sum(s.status in ('completed', 'failed') for s in steps)} action(s) run, "
        f"{meter.calls} model call(s){tokens}"
    )
    return tuple(lines)


def _record_interrupt(store: InMemoryRunStore, run_id: str) -> None:
    """The person interrupted the drive (SIGINT): the run is paused, and the journal says so
    on the run itself (``agent.run.paused``, ``interrupted``), naming any action left in
    progress (its outcome is unknown: ``slimx-agent pending`` lists it)."""
    try:
        run = store.get_run(run_id)
        if run is None or run.status in engine.TERMINAL_RUN_STATUSES:
            return
        running = [step.id for step in store.get_steps(run_id) if step.status == "running"]
        store.set_run_status(run, "paused")
        store.append_event(
            run_id,
            contracts.RUN_PAUSED,
            payload={
                "reason": "Interrupted by the person (SIGINT); continue with --resume.",
                "reason_code": PAUSE_INTERRUPTED,
                **({"running_action_ids": running[:20]} if running else {}),
            },
        )
    except (KeyboardInterrupt, OSError):  # a second interrupt, or a disk that refuses: best effort
        return


def _attempts(store: InMemoryRunStore, run_id: str) -> int:
    return sum(
        engine.is_decision_attempt(event["type"], event.get("payload_json") or {})
        for event in store.events(run_id)
    )


def _outcome(state: _State, run: RunRecord, host: ReferenceHost) -> RunOutcome:
    events = state.store.events(run.id)
    pause: dict[str, Any] = {}
    asked_codes: dict[str, str] = {}
    for event in events:
        payload = event.get("payload_json") or {}
        if event["type"] == contracts.RUN_PAUSED:
            pause = payload
        elif event["type"] == contracts.MANDATE_ASKED and event.get("agent_step_id"):
            asked_codes[str(event["agent_step_id"])] = str(payload.get("reason_code", ""))
    steps = state.store.get_steps(run.id)
    asked = tuple(
        AskedAction(
            step.id,
            step.type,
            asked_codes.get(step.id, ""),
            reason_text(asked_codes.get(step.id, "")),
            arguments_text(step.arguments),
        )
        for step in steps
        if step.status == "awaiting_approval"
    )
    paused = run.status == "paused"
    return RunOutcome(
        run_id=run.id,
        status=run.status,
        reason_code=str(pause.get("reason_code", "")) if paused else "",
        reason=str(pause.get("reason", "")) if paused else "",
        detail=str(pause.get("detail", "")) if paused else "",
        summary=host.summary if run.status == "completed" else "",
        verified=host.verified and run.status == "completed",
        asked=asked,
        actions=sum(step.status in ("completed", "failed") for step in steps),
        decisions=_attempts(state.store, run.id),
        notes=tuple(state.notebook.notes()),
        state_dir=str(state.directory) if state.directory is not None else None,
    )
