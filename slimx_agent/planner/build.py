"""Deterministic repair of a plan that must deliver files."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Literal

from slimx_agent.planner.contract import BuildChecks
from slimx_agent.planner.files import build_step_problem, file_interfaces, required_input_paths
from slimx_agent.planner.references import rebind_step_outputs
from slimx_agent.planner.schema import AgentPlan, AgentPlanStep, RetryablePlanValidationError
from slimx_agent.tools import StepExecutionError

type Delivery = Literal["browser", "library", "graph"]

# Step types that create or change the deliverable's files. A build plan without one of these
# cannot produce software, whatever its titles say.
BUILD_WRITE_STEP_TYPES = frozenset({"write_file", "apply_patch_sandbox", "stage_files"})
BUILD_PACKAGE_STEP_TYPES = frozenset({"package_artifact", "package_patch"})
# Files that describe software rather than implement it.
_DOCUMENT_SUFFIXES = (".md", ".markdown", ".txt", ".rst")
# Binary archives. A write stores UTF-8 text, so it can never produce one.
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".7z", ".rar")
# A planner's word for a write's file_operation, read as the one operation it can mean. A provider
# that does not enforce the plan schema (JSON mode) passes any word through, and
# refusing a whole plan over "edit" helps nobody. A word that can mean either stays refused:
# "write" and "save" name both, and "add" is also said of adding to an existing file, where a
# create would keep inline planner text that an update discards.
_FILE_OPERATION_WORDS = {
    "create": "create",
    "new": "create",
    **dict.fromkeys(
        (
            "update",
            "edit",
            "modify",
            "change",
            "rewrite",
            "replace",
            "overwrite",
            "revise",
            "amend",
            "patch",
            "refine",
            "fix",
            "repair",
            "refactor",
            "improve",
            "extend",
            "append",
            "adjust",
            "alter",
        ),
        "update",
    ),
}


def discard_archive_writes(steps: list[AgentPlanStep]) -> list[AgentPlanStep]:
    """Drop ``write_file`` steps that target an archive such as ``build.zip``.

    The package step builds the real archive from the written files. A planned "archive" would be
    a small text file that ships inside the application and is handed to later edits as source.
    """
    return [
        step
        for step in steps
        if step.type != "write_file"
        or not str((step.params or {}).get("path") or "").strip().lower().endswith(ARCHIVE_SUFFIXES)
    ]


def salvage_write_file_paths(steps: list[AgentPlanStep], checks: BuildChecks) -> list[str]:
    """Recover a missing destination only when the step identifies one relative file."""
    problems: list[str] = []
    for index, step in enumerate(steps, start=1):
        if step.type != "write_file":
            continue
        params = dict(step.params or {})
        if str(params.get("path") or "").strip():
            continue
        path = checks.destination(step.title, step.instruction)
        if path is None:
            problems.append(
                f"Step {index} {step.title!r} needs an unambiguous write_file destination. "
                "Set params.path to the exact relative file to write."
            )
        else:
            step.params = {**params, "path": path}
    return problems


def discard_placeholder_contents(steps: list[AgentPlanStep], checks: BuildChecks) -> None:
    """Drop planner-written ``write_file`` content that is a placeholder, not the file.

    ``params.content`` is written verbatim and frozen at plan time, so a cross-step reference
    such as ``# [Complete, refined code from Step 3]`` can never be filled in: it would ship as
    the whole file. Without content the step generates the file at execution
    from the goal, its instruction and the files already written. What was dropped is recorded
    on the step (size and SHA-256, never the text) so the plan shows why the file is generated.
    """
    for step in steps:
        params = step.params or {}
        content = params.get("content")
        if step.type != "write_file" or not isinstance(content, str) or not content.strip():
            continue
        reason = checks.placeholder(str(params.get("path") or ""), content)
        if reason is None:
            continue
        encoded = content.encode("utf-8")
        step.params = {
            **{key: value for key, value in params.items() if key != "content"},
            "_planner_content_discarded": {
                "reason": reason,
                "size_bytes": len(encoded),
                "sha256": hashlib.sha256(encoded).hexdigest(),
            },
        }


def only_document_paths(paths: Sequence[str]) -> bool:
    return bool(paths) and all(path.lower().endswith(_DOCUMENT_SUFFIXES) for path in paths)


def _align_new_documents(
    steps: list[AgentPlanStep], required: Sequence[str], existing: Sequence[str]
) -> None:
    """A sole new document can take the user's spelling before proposal review."""
    occupied = {path.removeprefix("./").lower() for path in existing}
    writes: dict[str, list[AgentPlanStep]] = {}
    for step in steps:
        if step.type == "write_file":
            name = str((step.params or {}).get("path") or "").removeprefix("./")
            writes.setdefault(name.lower(), []).append(step)
    for path in required:
        key = path.lower()
        matches = writes.get(key, [])
        if key in occupied or len(matches) != 1 or not key.endswith(_DOCUMENT_SUFFIXES):
            continue
        step = matches[0]
        params = step.params or {}
        proposed = str(params.get("path")).removeprefix("./")
        if (
            params.get("file_operation") == "create"
            and proposed != path
            and proposed.rpartition("/")[0] == path.rpartition("/")[0]
        ):
            step.params = {**params, "path": path}


def repair_build(
    plan: AgentPlan,
    *,
    checks: BuildChecks | None = None,
    required_paths: Sequence[str] = (),
    allow_document_only: bool = False,
    implementation_revision: bool = False,
    existing_paths: Sequence[str] = (),
    saved_workflow: bool = False,
    initial_file_specs: bool = False,
    provided: Mapping[str, str] | None = None,
    add_page: bool = True,
    delivery: Delivery | None = None,
    _origins: list[int | None] | None = None,
) -> tuple[AgentPlan, list[str]]:
    """Deterministic build-plan repairs plus the problems that still need a new proposal.

    Repairs never widen authority: they only fill a file path from the step's own text, read a
    planner's word for a write's ``file_operation`` as the operation it can only mean
    (``_FILE_OPERATION_WORDS``; the word stays in ``_planner_file_operation``), drop a
    write of an archive the package step builds (``discard_archive_writes``), discard
    placeholder file content (``discard_placeholder_contents``), add a ``write_file`` for each file
    the goal names that neither the plan nor the sandbox has (``required_paths``)
    and an ``index.html`` for a stylesheet/script plan without a
    page, move a packaging step behind the last file change, and append the terminal packaging
    step when it is missing. Everything else is a *problem* returned for retry-with-feedback,
    because a plan made of tasks, comments, and prose can look like software development without
    writing software — including a plan that writes only documents, unless
    ``allow_document_only`` says the goal is exclusively documentary. ``checks`` are the host's
    own answers about text and file names; what the repair adds is never counted against a limit.

    ``existing_paths`` are files already in the run's sandbox (a revision's hydrated bundle): they
    count as planned, so a revision that edits only ``app.js`` never regenerates its page, and a
    documents-only revision of a working app stands. ``saved_workflow`` marks a reviewed saved
    workflow's plan: its file set is kept (no page or documents-only rule); placeholder content is
    still discarded, because it only makes that file generated at execution. ``provided`` names
    shared names an existing file offers the writes (a file the member keeps).
    ``add_page=False`` adds no page: a reviewed Progressive document owns its file list.
    """
    if delivery not in (None, "library", "browser", "graph"):
        raise ValueError("unrecognized delivery")
    checks = checks or BuildChecks()
    plan = plan.model_copy(deep=True)  # the caller's plan stays as it was
    steps = list(plan.steps)
    problems = salvage_write_file_paths(steps, checks)
    steps = discard_archive_writes(steps)
    for step in steps:
        params = step.params or {}
        word = params.get("file_operation")
        if step.type != "write_file" or not isinstance(word, str):
            continue
        operation = _FILE_OPERATION_WORDS.get(word.strip().lower())
        if operation is not None and operation != word:
            # Every check below reads the operation; the step keeps the planner's own word.
            step.params = {**params, "file_operation": operation, "_planner_file_operation": word}
    if allow_document_only and not saved_workflow:
        _align_new_documents(steps, required_paths, existing_paths)
    if initial_file_specs and not existing_paths:
        created: set[str] = set()
        for step in steps:
            params = step.params or {}
            path = params.get("path")
            if step.type != "write_file" or not isinstance(path, str):
                continue
            path = path.removeprefix("./")
            if path in created and params.get("file_operation") != "update":
                raise RetryablePlanValidationError(
                    f"The new file {path!r} is scheduled more than once. Combine its requirements "
                    "in one write, or declare a deliberate update with its required input."
                )
            created.add(path)
    discard_placeholder_contents(steps, checks)
    write_positions = [i for i, step in enumerate(steps) if step.type in BUILD_WRITE_STEP_TYPES]
    if not write_positions:
        problems.append(
            "A build run must create the deliverable: include one write_file step per file with "
            "params.path set (tasks, comments, notes, and model_call text alone produce no files)."
        )
        return plan, problems
    written = {
        str((step.params or {}).get("path") or "").strip().removeprefix("./")
        for step in steps
        if step.type == "write_file"
    }
    existing = {str(path).removeprefix("./") for path in existing_paths}
    planned = written | existing
    lower_paths = {path.lower() for path in planned}
    # Naming only a README cannot supply an app's source or replace its default entry page.
    named_source = bool(required_paths) and not only_document_paths(required_paths)
    if (
        (implementation_revision or (not named_source and not existing))
        and not allow_document_only
        and not saved_workflow
        and all(steps[i].type == "write_file" for i in write_positions)
        and all(path.lower().endswith(_DOCUMENT_SUFFIXES) for path in written)
    ):
        # Design notes are not the implementation, and text in a model_call never becomes a file.
        problems.append(
            "A build run must write the deliverable's source files: this plan writes only "
            f"documents ({', '.join(sorted(written))}); model_call text never becomes a file, so "
            "plan a write_file step for each source file (for a browser app: its page and any "
            "file the page loads)."
        )
        return plan, problems
    missing = [path for path in required_paths if path not in planned]
    # ZIP members are exact. A second spelling can collide on the recipient's filesystem.
    # Check every requested name, even if the exact spelling already exists alongside
    # a differently cased write (or the write is exact but the sandbox is not).
    other_paths = {path.lower() for path in planned.difference(required_paths)}
    conflicts = [path for path in required_paths if path.lower() in other_paths]
    if conflicts:
        problems.append(
            "A planned or existing path differs only in case. Use the exact requested "
            f"spelling instead of creating a second file: {', '.join(conflicts)}."
        )
        return plan, problems
    additions = [
        (
            path,
            (
                f"Write the complete {path} the user asked for by name, consistent with the "
                "other files of this build."
            ),
        )
        for path in missing
    ]
    if (
        add_page
        and not saved_workflow
        and not any(path.endswith((".html", ".htm")) for path in lower_paths)
        and (
            delivery == "browser"
            or (
                delivery is None
                and not named_source
                and any(path.endswith((".css", ".js", ".mjs")) for path in lower_paths)
                and not any(path.rsplit("/", 1)[-1] == "package.json" for path in lower_paths)
            )
        )
    ):
        # A build is a browser app unless the goal says otherwise (the build prompt's own rule),
        # and its stylesheets and scripts need a page to open. A package.json marks a Node build,
        # a goal that names its files keeps exactly those files, and a page already in the
        # sandbox counts.
        additions.append(
            (
                "index.html",
                (
                    "Write the complete index.html page that loads this build's stylesheets and "
                    "scripts (the entry point a browser opens)."
                ),
            )
        )
    if additions:
        # A file the user named is a deliverable, not a suggestion: a plan that folds it into
        # another file would verify as incomplete. Its step generates it at execution, seeing the
        # files already written; it inherits the plan's own approval flag for file writes.
        first_write = steps[write_positions[0]]
        added = [
            AgentPlanStep(
                title=f"Write {path}",
                type="write_file",
                instruction=instruction,
                expected_output=f"{path} in the run's sandbox",
                requires_approval=first_write.requires_approval,
                params={"path": path},
            )
            for path, instruction in additions
        ]
        insert_at = max(write_positions) + 1
        steps = [*steps[:insert_at], *added, *steps[insert_at:]]
        write_positions = [i for i, step in enumerate(steps) if step.type in BUILD_WRITE_STEP_TYPES]
    last_write = max(write_positions)
    package_positions = [i for i, step in enumerate(steps) if step.type in BUILD_PACKAGE_STEP_TYPES]
    early = [i for i in package_positions if i < last_write]
    if early:
        # Packaging before a later file change would ship stale bytes. Keep one packaging step and
        # place it after the final change; a later packaging step already there wins.
        remaining = [step for i, step in enumerate(steps) if i not in early]
        if not any(i > last_write for i in package_positions):
            remaining.append(steps[early[-1]])
        steps = remaining
        package_positions = [
            i for i, step in enumerate(steps) if step.type in BUILD_PACKAGE_STEP_TYPES
        ]
    if not package_positions:
        steps.append(
            AgentPlanStep(
                title="Package the build",
                type="package_artifact",
                instruction="Bundle every file in the sandbox into a downloadable zip.",
                expected_output="A downloadable source_zip artifact",
                requires_approval=False,
                params={"title": "build.zip"},
            )
        )
    available = set(existing)
    owners: dict[str, str] = dict(provided or {})
    staged_at_execution = False
    for item in steps:
        problem = build_step_problem(item, None if staged_at_execution else available)
        if problem:
            problems.append(problem)
        try:
            inputs = required_input_paths(item)
            missing_inputs = [path for path in inputs if path not in available]
        except StepExecutionError as exc:
            problems.append(str(exc))
            continue
        if missing_inputs and not staged_at_execution:
            problems.append(
                f"Step '{item.title}' requires working files not created by an earlier step or "
                f"present in the sandbox: {', '.join(missing_inputs)}. Create/stage the real files "
                "before inspecting them; a model answer or reference document is not a file."
            )
        if item.type == "write_file":
            params = dict(item.params or {})
            path = str(params.get("path") or "").removeprefix("./")
            try:
                provides, uses = file_interfaces(params)
            except StepExecutionError as exc:
                problems.append(f"Step '{item.title}': {exc}")
                provides, uses = [], []
            # Interfaces describe dependencies between writes. A lone update reading
            # only itself already has the saved file. Drop a redundant self-reference
            # before it can instruct the writer to invent a shared name.
            if (
                implementation_revision
                and not saved_workflow
                and len(write_positions) == 1
                and path in existing
                and params.get("file_operation", "update") == "update"
                and not set(inputs) - {path}
                and provides
                and set(provides) == set(uses)
            ):
                del params["provides"], params["uses"]
                provides, uses = [], []
            for name in uses:
                owner = owners.get(name)
                if owner is None:
                    problems.append(
                        f"Declare {name} in an earlier file's provides before {path} uses it."
                    )
                elif owner not in inputs or owner == path:
                    problems.append(
                        f"{path} uses {name}. Declare the other file {owner} in required_input_paths."
                    )
            for name in provides:
                owner = owners.setdefault(name, path)
                if owner != path:
                    problems.append(f"Only one file may provide {name}. Choose {owner} or {path}.")
            if path in available:
                params.setdefault("file_operation", "update")
            elif not staged_at_execution:
                # After stage_files/apply_patch_sandbox the file set is unknown until execution,
                # where the workspace itself decides; do not stamp a guessed "create".
                params.setdefault("file_operation", "create")
            if params.get("file_operation") == "update":
                params["required_input_paths"] = list(
                    dict.fromkeys([*(params.get("required_input_paths") or []), path])
                )
                content = params.get("content")
                if isinstance(content, str) and content.strip():
                    # Planner text is frozen before earlier steps run, so it cannot be derived from
                    # the file's current bytes: written verbatim it replaces the whole file, and
                    # chained updates overwrite each other. The step generates the complete file from its
                    # exact current revision instead; the record keeps size and hash, never text.
                    encoded = content.encode("utf-8")
                    del params["content"]
                    params["_planner_content_discarded"] = {
                        "reason": "an update is generated from the file's current bytes; "
                        "planner-written content cannot be derived from them",
                        "size_bytes": len(encoded),
                        "sha256": hashlib.sha256(encoded).hexdigest(),
                    }
            item.params = params
            available.add(path)
        elif item.type in {"stage_files", "apply_patch_sandbox"}:
            # These exact-action tools discover their file set later. Their required inputs
            # remain authoritative at execution; planning cannot invent a staging manifest.
            staged_at_execution = True
    if _origins is not None:
        # Keep the exact same producer identities as positional reference repair.
        original = {id(step): pos for step, pos in zip(plan.steps, _origins, strict=True)}
        _origins[:] = [original.get(id(step)) for step in steps]
    problems.extend(rebind_step_outputs(plan.steps, steps))
    plan.steps = steps
    return plan, problems
