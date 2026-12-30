"""What the reference host keeps in a run's state directory, besides the journal.

A state directory holds, for one run:

- ``journal.jsonl``: the run store (:class:`~slimx_agent.reference.store.JsonlRunStore`);
- ``run.json``: the run's configuration (objective, mandate, finish check, model-call budget,
  host runner and the isolation it attested), a copy of what the journal last recorded;
- ``checkpoint.json``: the native strategy's state (output format, working notes, a one-line
  log per action with its arguments, guidance texts);
- ``observations/``: the redacted, size-capped text each action observed (file excerpts,
  listings, command output), so a resumed run can read it again by reference;
- ``notes.jsonl``: notes recorded with ``record_note``;
- ``guidance.jsonl``: guidance posted to the run (``slimx-agent guide``) and which was applied;
- ``prompts.jsonl``: only when asked for (``record_prompts``): every model request and reply.

Without ``record_prompts`` nothing in the directory holds a model prompt, but it does hold what
the run wrote and read (step arguments, observations), so it is private: the directories the
reference host creates are 0700 and every file it writes is 0600, whatever the umask. A
``lock`` file carries the single-writer lock (:class:`StateLock`) for the life of a run.
Deleting the directory deletes the run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from slimx_agent import contracts
from slimx_agent.capabilities.notes import Note
from slimx_agent.mandate import Mandate
from slimx_agent.model import (
    ModelCapabilities,
    ModelPort,
    ModelRefused,
    ModelReply,
    ModelRequest,
)
from slimx_agent.objective import Guidance, Usage
from slimx_agent.reference.store import InMemoryRunStore

if TYPE_CHECKING:
    from slimx_agent.reference.reservations import StrictBudget

_REF = re.compile(r"^obs-[0-9]{1,9}$")
PRIVATE_FILE = 0o600
PRIVATE_DIRECTORY = 0o700


def private_directory(path: Path) -> Path:
    """``path`` as a directory; made 0700 when this call creates it (an existing directory the
    person chose keeps its own mode)."""
    if not path.is_dir():
        path.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIRECTORY)
        os.chmod(path, PRIVATE_DIRECTORY)
    return path


def write_atomically(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` (mode 0600) in one step: a reader sees the old or the new
    file."""
    private_directory(path.parent)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_line(path: Path, entry: Mapping[str, Any]) -> None:
    """Append one JSON line to ``path`` (created 0600) and flush it to disk."""
    private_directory(path.parent)
    line = json.dumps(entry, sort_keys=True, default=str) + "\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, PRIVATE_FILE)
    try:
        os.write(descriptor, line.encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class StateLock:
    """The single-writer lock of a state directory: an exclusive ``flock`` on its ``lock`` file,
    taken without waiting. A second process on the same directory is refused, plainly."""

    def __init__(self, directory: Path) -> None:
        import fcntl  # POSIX only, like the rest of the reference host

        self._fcntl = fcntl
        self.path = directory / "lock"
        self._descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT, PRIVATE_FILE)
        try:
            fcntl.flock(self._descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(self._descriptor)
            raise ValueError(
                f"the state directory {directory} is in use by another process (it holds the "
                "run's lock); wait for it to stop or use another state directory"
            ) from None

    def release(self) -> None:
        self._fcntl.flock(self._descriptor, self._fcntl.LOCK_UN)
        os.close(self._descriptor)


def read_lines(path: Path) -> list[dict[str, Any]]:
    """The JSON objects in a JSON-lines file; a line cut short by a crash is skipped."""
    if not path.exists():
        return []
    found: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            found.append(value)
    return found


def mandate_changes(
    old: Mapping[str, Any], new: Mapping[str, Any], old_calls: object, new_calls: object
) -> list[str]:
    """What changed between two wire mandates (and the run's model-call budget), in words."""
    changes: list[str] = []
    old_scope, new_scope = old.get("scope") or {}, new.get("scope") or {}
    for field_name in ("file_globs", "protected_paths", "allowed_commands", "destinations"):
        before, after = set(old_scope.get(field_name) or []), set(new_scope.get(field_name) or [])
        changes += [f"{field_name} + {item}" for item in sorted(after - before)]
        changes += [f"{field_name} - {item}" for item in sorted(before - after)]
    before, after = set(old.get("grants") or []), set(new.get("grants") or [])
    changes += [f"grants + {item}" for item in sorted(after - before)]
    changes += [f"grants - {item}" for item in sorted(before - after)]
    if old.get("auto_level") != new.get("auto_level"):
        changes.append(f"auto_level {old.get('auto_level')} -> {new.get('auto_level')}")
    old_budgets, new_budgets = old.get("budgets") or {}, new.get("budgets") or {}
    for name in sorted({*old_budgets, *new_budgets}):
        if old_budgets.get(name) != new_budgets.get(name):
            changes.append(f"{name} {old_budgets.get(name)} -> {new_budgets.get(name)}")
    if old_calls != new_calls:
        changes.append(f"max_model_calls {old_calls} -> {new_calls}")
    return changes


# The fields of ``run.json`` that govern a run: what the journal's state digest covers.
CONFIG_FIELDS = ("run_id", "objective", "mandate", "check", "max_model_calls")
# Fields added later (the host runner's reference and the isolation it attested when the run
# started or a member last revised it): covered whenever present, so a configuration written
# by an earlier version keeps its digest.
OPTIONAL_CONFIG_FIELDS = (
    "runner",
    "runner_isolated",
    "check_inputs",
    "check_revision",
    "strict_budget_id",
)
# The payload keys of the state digest and of the whole configuration on ``agent.run.created``,
# ``agent.run.resumed``, ``agent.mandate.revised`` and ``agent.budget.revised``: the journal is
# the record, ``run.json`` its copy.
STATE_DIGEST = "state_digest"
STATE_CONFIG = "config"


def config_digest(config: Mapping[str, Any]) -> str:
    """The digest of a run's stored configuration (``run.json``: objective, mandate with its
    budgets, finish check, model-call budget, host runner and its attested isolation). The
    journal records it, with the configuration itself, when the run is created, at every resume
    and at every revision a member makes."""
    covered = {name: config.get(name) for name in CONFIG_FIELDS}
    covered.update({name: config[name] for name in OPTIONAL_CONFIG_FIELDS if name in config})
    canonical = json.dumps(covered, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def config_record(config: Mapping[str, Any]) -> dict[str, Any]:
    """What an event carries about the configuration: its digest and the configuration."""
    stored = json.loads(json.dumps(dict(config), default=str))
    return {STATE_DIGEST: config_digest(stored), STATE_CONFIG: stored}


def save_config(directory: Path, config: Mapping[str, Any]) -> str:
    """Write ``run.json`` (atomically: a reader sees the old file or the new one); its digest.
    It is written after the journal records the configuration, so the journal is the record."""
    write_atomically(directory / "run.json", json.dumps(config, indent=2, sort_keys=True))
    return config_digest(config)


RESTORED: Final = (
    "the stored copy of the run's configuration (run.json) and the journal's last record of it "
    "differed, so the copy was rewritten from the journal (a process may have stopped before "
    "writing the copy, or either file may have been changed outside slimx-agent)"
)


def settle_config(
    directory: Path, store: InMemoryRunStore, run_id: str
) -> tuple[dict[str, Any], str]:
    """The run's stored configuration, checked against the journal, and a notice ("" when
    there is nothing to say).

    The journal is the record: when ``run.json`` is missing or is not the configuration last
    recorded there, and the journal holds that configuration, ``run.json`` is restored from it
    and the notice says so. A mismatch the journal cannot explain (it records the digest but
    not the configuration: an earlier version wrote it) is refused. This makes an edit of
    ``run.json`` alone evident and undone; it cannot stop a process that writes the journal
    too: one appended event carrying a configuration makes this restore it. A run whose
    journal records no digest yet (an earlier version) is accepted, without any runner its
    ``run.json`` names."""
    recorded: str | None = None
    recorded_config: Mapping[str, Any] | None = None
    for event in store.events(run_id):
        payload = event.get("payload_json") or {}
        value = payload.get(STATE_DIGEST)
        if isinstance(value, str):
            recorded = value
            saved = payload.get(STATE_CONFIG)
            recorded_config = saved if isinstance(saved, Mapping) else None
    path = directory / "run.json"
    config: dict[str, Any] | None = None
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            loaded = None
        config = loaded if isinstance(loaded, dict) else None
    if recorded is None:
        if config is None:
            raise ValueError(f"no run to resume in {directory}")
        # A version that recorded no digest wrote no runner either: one named there now was not
        # written by slimx-agent, so it is not adopted (the resume names its own).
        return {k: v for k, v in config.items() if k not in OPTIONAL_CONFIG_FIELDS}, ""
    if config is not None and config_digest(config) == recorded:
        return config, ""
    if recorded_config is not None and config_digest(recorded_config) == recorded:
        restored = dict(recorded_config)
        save_config(directory, restored)
        return restored, RESTORED
    raise ValueError(
        "the run's stored mandate (run.json) is not the one last recorded in the journal, and "
        "the journal cannot restore it (an earlier version recorded only its digest): it was "
        "changed outside slimx-agent, so the run will not continue under it. Restore it, and "
        "change a mandate only with `slimx-agent revise` (recorded)"
    )


def record_revision(
    store: InMemoryRunStore,
    run_id: str,
    config: Mapping[str, Any],
    new_wire: Mapping[str, Any],
    new_calls: object,
    *,
    by: str,
    actor: str = "local-user",
    revised: Mapping[str, Any] | None = None,
) -> list[str]:
    """Record what a member changed, and return it. A change to the mandate's authority (or to
    the host runner the run uses) is ``agent.mandate.revised`` (old and new mandate digests,
    what changed, who). Budgets are outside the digest (a raised budget does not void an
    approval), so a budget change is recorded apart as ``agent.budget.revised``, with each
    budget's old and new value. ``revised`` is the new stored configuration: each event carries
    it and its digest (:func:`config_record`), so the journal can restore ``run.json``."""
    stamped = {} if revised is None else config_record(revised)
    old_wire = config.get("mandate") or {}
    changes = mandate_changes(old_wire, new_wire, config.get("max_model_calls"), new_calls)
    if revised is not None and revised.get("runner") != config.get("runner"):
        changes.append(f"runner {config.get('runner')} -> {revised.get('runner')}")
    old_budgets = {
        **(old_wire.get("budgets") or {}),
        "max_model_calls": config.get("max_model_calls"),
    }
    new_budgets = {**(new_wire.get("budgets") or {}), "max_model_calls": new_calls}
    budget_names = sorted(
        name
        for name in {*old_budgets, *new_budgets}
        if old_budgets.get(name) != new_budgets.get(name)
    )
    budget_changes = [change for change in changes if change.split(" ", 1)[0] in budget_names]
    authority_changes = [change for change in changes if change not in budget_changes]
    if authority_changes:
        store.append_event(
            run_id,
            contracts.MANDATE_REVISED,
            payload={
                "old_digest": Mandate.from_wire(old_wire).digest(),
                "new_digest": Mandate.from_wire(new_wire).digest(),
                "changes": authority_changes[:50],
                "by": by,
                "actor": actor,
                **stamped,
            },
        )
    if budget_changes:
        store.append_event(
            run_id,
            contracts.BUDGET_REVISED,
            payload={
                "old": {name: old_budgets.get(name) for name in budget_names},
                "new": {name: new_budgets.get(name) for name in budget_names},
                "changes": budget_changes,
                "by": by,
                "actor": actor,
                **stamped,
            },
        )
    return changes


class FileObservations:
    """Observation text in a directory, one file per reference (``obs-N``)."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = private_directory(Path(directory))
        numbers = [
            int(path.stem.split("-", 1)[1])
            for path in self.directory.glob("obs-*.txt")
            if _REF.match(path.stem)
        ]
        self._next = max(numbers, default=0) + 1

    def _path(self, ref: str) -> Path:
        if not _REF.match(ref):
            raise KeyError(ref)
        path = self.directory / f"{ref}.txt"
        if not path.is_file():
            raise KeyError(ref)
        return path

    def put(self, text: str, /) -> str:
        ref = f"obs-{self._next}"
        self._next += 1
        write_atomically(self.directory / f"{ref}.txt", text)
        return ref

    def size(self, ref: str, /) -> int:
        return len(self._path(ref).read_text(encoding="utf-8"))

    def read(self, ref: str, offset: int, length: int, /) -> str:
        return self._path(ref).read_text(encoding="utf-8")[offset : offset + length]


class FileCheckpoints:
    """The strategy's checkpoint, one JSON file per run in a directory."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory)

    def _path(self, run_id: str) -> Path:
        name = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16]
        return self.directory / f"checkpoint-{name}.json"

    def load(self, run_id: str, /) -> Mapping[str, Any] | None:
        path = self._path(run_id)
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise TypeError("Invalid strategy checkpoint.")
        return value

    def save(self, run_id: str, state: Mapping[str, Any], /) -> None:
        write_atomically(self._path(run_id), json.dumps(state, sort_keys=True, default=str))


class JsonlNotebook:
    """A :class:`~slimx_agent.capabilities.notes.Notebook` in a JSON-lines file."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._notes = {
            str(entry["key"]): Note(str(entry["key"]), str(entry["kind"]), str(entry["text"]))
            for entry in read_lines(self.path)
            if {"key", "kind", "text"} <= set(entry)
        }

    def add(self, note: Note, /) -> None:
        if note.key in self._notes:
            return
        self._notes[note.key] = note
        append_line(self.path, {"key": note.key, "kind": note.kind, "text": note.text})

    def notes(self) -> Sequence[Note]:
        return tuple(self._notes.values())


class GuidanceInbox:
    """Guidance for a running objective: posted by a person (or another process), taken by the
    host at the next action boundary. Kept in memory, or in a JSON-lines file another process
    can append to."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._memory: list[dict[str, Any]] = []

    def _entries(self) -> list[dict[str, Any]]:
        return read_lines(self.path) if self.path is not None else list(self._memory)

    def _add(self, entry: dict[str, Any]) -> None:
        if self.path is not None:
            append_line(self.path, entry)
        else:
            self._memory.append(entry)

    def post(self, text: str) -> str:
        if not text.strip():
            raise ValueError("guidance needs text")
        guidance_id = f"g-{uuid.uuid4().hex[:10]}"
        self._add({"id": guidance_id, "text": text.strip()})
        return guidance_id

    def pending(self) -> list[Guidance]:
        entries = self._entries()
        applied = {str(i) for entry in entries for i in entry.get("applied", [])}
        return [
            Guidance(str(entry["id"]), str(entry["text"]))
            for entry in entries
            if "id" in entry and "text" in entry and str(entry["id"]) not in applied
        ]

    def applied(self, ids: Sequence[str]) -> None:
        self._add({"applied": list(ids)})


class RecordingModel:
    """A model port that also appends every request and reply to a JSON-lines file. Used only
    when a person asks for prompts to be recorded."""

    def __init__(self, model: ModelPort, path: str | os.PathLike[str]) -> None:
        self._model = model
        self.path = Path(path)

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._model.capabilities

    def complete(self, request: ModelRequest) -> ModelReply:
        sent = {
            "purpose": request.purpose,
            "messages": [{"role": m.role, "text": m.text} for m in request.messages],
            "actions": [spec.name for spec in request.actions],
            "json": request.reply_schema is not None,
        }
        try:
            reply = self._model.complete(request)
        except ModelRefused as refused:
            # Every attempt is recorded, including one whose wait was ended.
            append_line(self.path, {**sent, "reply": None, "refused": refused.reason})
            raise
        append_line(
            self.path,
            {
                **sent,
                "reply": {
                    "text": reply.text,
                    "calls": [
                        {"name": c.name, "arguments": c.arguments} for c in reply.action_calls
                    ],
                    "stop": reply.stop,
                    # None: the provider did not report it (never the same as zero).
                    "usage": {
                        "input_tokens": reply.usage.input_tokens,
                        "output_tokens": reply.usage.output_tokens,
                        "cost": reply.usage.cost,
                    },
                },
            },
        )
        return reply


class UsageMeter:
    """A run's cumulative model usage, kept in ``usage.json`` (or in memory) so a resumed run
    continues the count. ``tokens`` is ``None`` until a reply reports tokens; ``cost`` likewise."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path is not None else None
        saved: dict[str, Any] = {}
        if self.path is not None and self.path.exists():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            saved = loaded if isinstance(loaded, dict) else {}
        self.calls = int(saved.get("calls", 0))
        self.abandoned = int(saved.get("abandoned", 0))
        tokens, cost = saved.get("tokens"), saved.get("cost")
        self.tokens: int | None = int(tokens) if isinstance(tokens, int) else None
        self.cost: float | None = float(cost) if isinstance(cost, int | float) else None

        self.purposes: dict[str, int] = dict(saved.get("purposes", {}))
        self.budget_id: str = saved.get("strict_budget_id", "")
        self.owner: str = saved.get("strict_owner", "")
        # A reservation found on disk is a call of unknown usage. It stays charged.
        self.pending = ""

    def reserve(self, purpose: str) -> None:
        """Charge before port entry. A lost reply can never expose the previous totals."""
        self.calls += 1
        self.pending = purpose
        self.purposes[purpose] = self.purposes.get(purpose, 0) + 1
        self.save()

    def refused(self) -> None:
        """Only an explicit pre-entry refusal releases a reservation."""
        if self.pending:
            self.calls -= 1
            self.purposes[self.pending] -= 1
            self.pending = ""
            self.save()

    def add(self, reply: ModelReply) -> None:
        if not self.pending:
            self.calls += 1
        self.pending = ""
        usage = reply.usage
        if usage.input_tokens is None or usage.output_tokens is None:
            self.tokens = None
        elif self.calls == 1 or self.tokens is not None:
            self.tokens = (self.tokens or 0) + usage.input_tokens + usage.output_tokens
        if usage.cost is None:
            self.cost = None
        elif self.calls == 1 or self.cost is not None:
            self.cost = (self.cost or 0.0) + usage.cost
        self.save()

    def abandon(self) -> None:
        """A deadline ended the wait, not the call. Keep its reservation."""
        self.pending = ""
        self.tokens = self.cost = None
        self.abandoned += 1
        self.save()

    def save(self) -> None:
        if self.path is not None:
            saved = {
                "calls": self.calls,
                "abandoned": self.abandoned,
                "purposes": self.purposes,
                "tokens": None if self.pending else self.tokens,
                "cost": None if self.pending else self.cost,
            }
            if self.budget_id:
                saved.update(strict_budget_id=self.budget_id, strict_owner=self.owner)
            write_atomically(self.path, json.dumps(saved))


CHARS_PER_TOKEN = 4


def estimated_input_tokens(request: ModelRequest) -> int:
    """A rough count of the tokens a request sends: its text and action schemas at
    :data:`CHARS_PER_TOKEN` characters per token (an estimate; providers count differently)."""
    chars = sum(len(message.text) for message in request.messages) + sum(
        len(spec.name) + len(spec.description) + len(json.dumps(spec.input_schema))
        for spec in request.actions
    )
    return chars // CHARS_PER_TOKEN


DEFAULT_CALL_SECONDS = 300
PORT_BUSY = "model_port_busy"
# Ports with a call abandoned at its deadline and still in flight, by identity, with the event
# set when that call ends: in one process, every DeadlineModel over the same port sees them.
_IN_FLIGHT: dict[int, tuple[object, threading.Event]] = {}
_IN_FLIGHT_LOCK = threading.Lock()


class DeadlineModel:
    """A model port whose every call has a hard total deadline: the smaller of ``per_call``
    seconds and what ``remaining()`` says is left of the run's wall budget. The call runs on a
    daemon thread and the wait ends at the deadline even while the transport is still receiving
    bytes (a read timeout alone does not end a reply that trickles in); the run then stops with
    a reason naming the timeout, resumably.

    The abandoned request is NOT cancelled: a port cannot cancel what its transport will not.
    It may still complete at the provider (and be billed); its reply is discarded. It counts as
    a model call (``on_abandoned``), and its usage is unknown. While it is still in flight, no
    other call is made through the same port in this process (any ``DeadlineModel`` over it
    refuses with ``model_port_busy``, resumably), because a client is not known to be safe to
    share between threads: a new process is the clean way to continue."""

    def __init__(
        self,
        model: ModelPort,
        *,
        per_call: float = DEFAULT_CALL_SECONDS,
        remaining: Callable[[], float | None] = lambda: None,
        on_abandoned: Callable[[], None] = lambda: None,
    ) -> None:
        if per_call <= 0:
            raise ValueError("the per-call limit must be positive")
        self._model = model
        self._per_call = per_call
        self._remaining = remaining
        self._on_abandoned = on_abandoned

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._model.capabilities

    def complete(self, request: ModelRequest) -> ModelReply:
        limit, which, code = float(self._per_call), "the per-call limit", "model_call_seconds"
        left = self._remaining()
        if left is not None and left < limit:
            limit, which, code = left, "what remained of the run's wall budget", "wall_seconds"
        if limit <= 0:
            raise ModelRefused(
                "the run's wall budget is spent; no model call is made", limit="wall_seconds"
            )
        key = id(self._model)
        with _IN_FLIGHT_LOCK:
            held = _IN_FLIGHT.get(key)
            if held is not None and held[0] is self._model and not held[1].is_set():
                raise ModelRefused(
                    "an earlier model call abandoned at its deadline is still in flight on this "
                    "model port, and a second call would share the port with it; no call is "
                    "made. Continue the run in a new process (resume it)",
                    limit=PORT_BUSY,
                )
            _IN_FLIGHT.pop(key, None)
        outcome: dict[str, Any] = {}
        done = threading.Event()

        def call() -> None:
            try:
                outcome["reply"] = self._model.complete(request)
            except BaseException as exc:  # noqa: BLE001 - handed to the waiting thread
                outcome["error"] = exc
            finally:
                done.set()

        threading.Thread(target=call, name="slimx-agent-model-call", daemon=True).start()
        if not done.wait(limit):
            with _IN_FLIGHT_LOCK:
                _IN_FLIGHT[key] = (self._model, done)
            self._on_abandoned()
            raise ModelRefused(
                f"the model call did not finish within {limit:.1f} s ({which}); the wait was "
                "ended and the request abandoned (it may still complete, and be billed, at the "
                "provider)",
                limit=code,
            )
        if "error" in outcome:
            raise outcome["error"]
        reply: ModelReply = outcome["reply"]
        return reply


class MeteredModel:
    """A model port that adds every reply's usage to a :class:`UsageMeter`, and stops the run as
    a budget pause when a token or cost budget is set but the model does not report that
    usage (the budget could not hold; the reply is not used). A token budget needs BOTH input
    and output tokens: a model that reports only one of them stops the run the same way, since
    counting half the usage would let the budget be exceeded.

    Legacy caps on reported spend are advisory. A host supplying a ``strict_budget``
    instead reserves an explicit upper bound on the final request before each call.

    ``usage_lost`` names a usage record that should exist and does not (the journal shows the
    model was called): no budgeted call is made, since what was already spent is unknown."""

    def __init__(
        self,
        model: ModelPort,
        meter: UsageMeter,
        *,
        max_tokens: int | None = None,
        max_cost: float | None = None,
        max_calls: int | None = None,
        usage_lost: str = "",
        strict_budget: StrictBudget | None = None,
        owner: str = "",
    ) -> None:
        self._model = model
        self.meter = meter
        self._max_tokens = max_tokens
        self._max_cost = max_cost
        self._max_calls = max_calls
        self._usage_lost = usage_lost
        self._strict = strict_budget
        if meter.budget_id and (
            strict_budget is None
            or strict_budget.id != meter.budget_id
            or (owner and meter.owner != owner)
        ):
            raise ValueError("the strict budget or its owner changed")
        if strict_budget is not None:
            if not meter.budget_id and meter.calls:
                raise ValueError("cannot move advisory usage to a strict budget")
            meter.budget_id = strict_budget.id
            meter.owner = owner or meter.owner or uuid.uuid4().hex
            self._sync_budget()

    def _sync_budget(self) -> tuple[str, str] | None:
        # The durable root is authoritative. A failed usage.json write or a lost
        # acknowledgement can always be recovered from this child's receipts.
        assert self._strict is not None
        state = self._strict.snapshot(self.meter.owner)
        self.meter.purposes = state.purposes
        self.meter.calls = sum(state.purposes.values())
        self.meter.tokens = state.used.tokens
        self.meter.cost = state.used.cost
        self.meter.save()
        if state.pending:
            return state.pending_unit, f"reconcile strict attempt {state.pending[0]}"
        return None

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._model.capabilities

    def budget_limit(self) -> tuple[str, str] | None:
        """Check cumulative spend before strategy entry and again on every physical call."""
        if self._strict is not None and (hold := self._sync_budget()):
            return hold
        for name, limit, spent in (
            ("model_calls", self._max_calls, self.meter.calls),
            ("tokens", self._max_tokens, self.meter.tokens),
            ("cost", self._max_cost, self.meter.cost),
        ):
            if limit is None:
                continue
            if self._usage_lost or (self.meter.calls and spent is None):
                why = self._usage_lost or f"cumulative usage for {name} is unknown"
                return name, f"{why}. Restore the usage record or start a new run."
        if self._max_calls is not None and self.meter.calls >= self._max_calls:
            return (
                "model_calls",
                f"model-call budget reached ({self.meter.calls}/{self._max_calls} calls)",
            )
        if self._max_cost is not None and (self.meter.cost or 0.0) >= self._max_cost:
            return "cost", f"cost budget reached ({self.meter.cost or 0.0:g}/{self._max_cost:g})"
        return None

    def complete(self, request: ModelRequest) -> ModelReply:
        hold = self.budget_limit()
        if hold is not None:
            raise ModelRefused(hold[1], limit=hold[0])
        if self._strict is not None:
            try:
                return self._strict.send(
                    self._model,
                    request,
                    owner=self.meter.owner,
                    local=Usage(self._max_tokens, self._max_cost),
                    max_calls=self._max_calls,
                    abandoned=lambda: self.meter.abandoned,
                )
            finally:
                self._sync_budget()
        if self._max_tokens is not None:
            # Usage is known only after a call, so a call that starts under the budget can end
            # past it (it completes and is counted). A call whose input alone, estimated, would
            # cross what remains is not made.
            left = self._max_tokens - (self.meter.tokens or 0)
            estimate = estimated_input_tokens(request)
            if estimate > left:
                raise ModelRefused(
                    f"the next model call's input alone (about {estimate} tokens, estimated) "
                    f"would exceed what remains of the token budget ({left} of "
                    f"{self._max_tokens})",
                    limit="tokens",
                )
        self.meter.reserve(request.purpose)
        try:
            reply = self._model.complete(request)
        except ModelRefused:
            self.meter.refused()
            raise
        except BaseException:
            # The reservation already saved unknown totals. Mirror them for in-memory hosts.
            self.meter.tokens = self.meter.cost = None
            self.meter.pending = ""
            raise
        self.meter.add(reply)
        usage = reply.usage
        if self._max_tokens is not None and (
            usage.input_tokens is None or usage.output_tokens is None
        ):
            what = (
                "no token usage"
                if usage.input_tokens is None and usage.output_tokens is None
                else "only part of its token usage"
            )
            raise ModelRefused(
                f"the model reported {what}, so the token budget of {self._max_tokens} "
                "cannot be enforced; the run stops here",
                limit="tokens",
            )
        if self._max_cost is not None and usage.cost is None:
            raise ModelRefused(
                f"the model reported no cost, so the cost budget of {self._max_cost:g} cannot be "
                "enforced; the run stops here",
                limit="cost",
            )
        return reply
