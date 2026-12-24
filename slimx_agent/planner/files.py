"""Rules for one file step: its inputs, the names it shares and the work it may claim.

A host reads the same rules when it executes a step, so ``step`` may be a planned step
(``params``) or a stored one (``params_json``).
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

from slimx_agent.tools import StepExecutionError

INTERFACE_NAME = r"^(id|class|event|field|state|attr):[A-Za-z_][A-Za-z0-9_.-]{0,47}$"


def file_interfaces(params: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Validate names. The writer budgets the complete list with the other inputs. A declaration
    never grants access to a file."""

    def names(key: str) -> list[str]:
        values = params.get(key, [])
        if not isinstance(values, list):
            raise StepExecutionError(f"{key} must be a list of shared names.")
        for index, name in enumerate(values, 1):
            if not isinstance(name, str) or not re.fullmatch(INTERFACE_NAME, name):
                raise StepExecutionError(
                    f"{key} entry {index} needs a name such as id:add, class:task, "
                    "attr:data-priority, event:saved, field:memberId or state:tasks."
                )
        if len(set(values)) != len(values):
            raise StepExecutionError(f"{key} repeats a shared name.")
        return list(values)

    return names("provides"), names("uses")


WORKING_INPUT_STEP_TYPES = frozenset(
    {"model_call", "compare_models", "write_file", "propose_patch"}
)


# The control files of a staged patch (``propose_patch``). They are never a step's input.
INTERNAL_WORKING_PATHS = frozenset({".proposed.json", "proposed.patch"})


PROSE_BUILD_STEP_TYPES = frozenset(
    {"model_call", "compare_models", "create_synthesis", "compose_report"}
)


_IMPLEMENTATION_TITLE = re.compile(
    r"^\s*(?:implement|develop|refine|modify|update|rewrite|fix|repair|add|create|write)\b",
    re.IGNORECASE,
)


_SOURCE_ACTION = re.compile(
    r"\b(?:implement|refine|modify|update|rewrite|fix|repair|generate|write)\b[^\n.]{0,100}"
    r"\b[\w/-]+\.(?:html?|css|[cm]?js|py|tsx?|jsx|svg)\b",
    re.IGNORECASE,
)


_UPDATE_ACTION = re.compile(
    r"^\s*(?:refine|modify|update|rewrite|fix|repair|edit)\b", re.IGNORECASE
)


def build_step_problem(step: Any, available: set[str] | None) -> str | None:
    """Reject known semantic mismatches; never reinterpret provider prose as a mutation.

    The closed step type owns effects. Text checks reject contradictory implementation claims;
    they confer no authority and never choose a target or execute a generated response.
    ``available=None`` means the file set is only discovered at execution (after stage_files or
    apply_patch_sandbox); update targets are then checked against the real workspace instead.
    """
    params = getattr(step, "params_json", None) or getattr(step, "params", None) or {}
    if step.type in PROSE_BUILD_STEP_TYPES:
        title = step.title or ""
        instruction = step.instruction or ""
        if (
            params.get("path")
            or params.get("files")
            or _SOURCE_ACTION.search(instruction)
            or (
                _IMPLEMENTATION_TITLE.search(title)
                and not re.search(
                    r"\b(?:analysis|summary|synthesis|report|requirements|plan|notes|documentation)\b",
                    title,
                    re.IGNORECASE,
                )
            )
        ):
            return (
                f"Step '{title}' uses {step.type}, which produces advisory text only, not applied "
                "application code. Use write_file with params.path, or propose_patch followed by "
                "apply_patch_sandbox; put the implementation requirements on that mutation."
            )
    if step.type == "write_file":
        raw_path = str(params.get("path") or "").strip()
        if raw_path.endswith(("/", "\\")):
            example = raw_path.rstrip("/\\") + "/index.html"
            return (
                f"write_file params.path {raw_path!r} names a directory, not a file. Give each "
                f"write_file the full file path (for example {example!r}); directories are "
                "created implicitly."
            )
        path = raw_path.removeprefix("./")
        operation = params.get("file_operation")
        if operation not in (None, "create", "update"):
            # Plan repair has already read the words that can mean only one of the two
            # (``build._FILE_OPERATION_WORDS``). This text is both planner feedback and the
            # member's reason for a stopped plan: one complete sentence in plain words.
            return (
                f"Step '{step.title}' must say whether {path or 'its file'} is a new file or a "
                "change to an existing one (file_operation create or update)."
            )
        # Host repair rows persisted before file_operation existed ("Rewrite the COMPLETE file")
        # keep their create-if-missing contract; only planned rows get the verb inference.
        updating = operation == "update" or (
            operation is None
            and "_repair_round" not in params
            and _UPDATE_ACTION.search(step.instruction or "")
        )
        if updating and available is not None and path not in available:
            return (
                f"Unknown application update target: {path}. Existing paths: "
                f"{', '.join(sorted(available))}. Use the canonical path or explicitly plan "
                "file_operation=create for a new file; do not silently rename a refinement."
            )
    return None


_INPUT_FILE = re.compile(
    r"\b(?:inspect|examine|review|analyse|analyze|read|verify|edit|modify|update|fix)\s+"
    r"(?:(?:the|provided|existing|current|combined|actual|generated|resulting|file|contents?|of)\s+){0,5}"
    r"[`'\"]?((?:[\w.-]+/)*[\w.-]+\.(?:html?|css|[cm]?js|json|py|tsx?|jsx|md|txt|svg))"
    r"(?![\w./-])",
    re.IGNORECASE,
)


def required_input_paths(step: Any) -> list[str]:
    """One support/derivation policy for declared inputs and narrow legacy read/edit phrases.

    Nonempty ``params.required_input_paths`` are authoritative; an empty declaration adds no
    information and retains inference. Legacy reasoning instructions such as
    ``Examine 'index.html'`` must also fail closed, rather than treating a PDF as that file.
    This does not infer a previous artifact from prose or turn generated prose into a file.
    """
    params = getattr(step, "params_json", None) or getattr(step, "params", None) or {}
    value = params.get("required_input_paths", [])
    if not isinstance(value, list) or not all(isinstance(path, str) for path in value):
        raise StepExecutionError("required_input_paths must be a list of sandbox file paths")
    if value and step.type not in WORKING_INPUT_STEP_TYPES:
        raise StepExecutionError(f"{step.type} does not support required_input_paths")
    paths = list(value)
    instruction = step.instruction or ""
    if not value and step.type in {"model_call", "compare_models"}:
        paths.extend(_INPUT_FILE.findall(instruction))
    normalized: list[str] = []
    for raw in paths:
        path = PurePosixPath(raw)
        if (
            not raw
            or str(path) == "."
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in raw
            or "\0" in raw
        ):
            raise StepExecutionError("Required input must be a relative sandbox file path")
        name = str(path)
        if name in INTERNAL_WORKING_PATHS:
            raise StepExecutionError(f"Internal control file is not a working input: {name}")
        if name not in normalized:
            normalized.append(name)
    return normalized
