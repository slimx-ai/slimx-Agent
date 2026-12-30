"""The Progressive document (``progressive_plan.v1``): read it, edit it, turn it into steps.

A larger build can be planned as a small graph first: components that each own files, the
interfaces between them, shared rules and acceptance examples. A person reviews and edits that
document; the steps are derived from it without another model call. The document is proposed work
and never a claim that anything is built.
"""

from __future__ import annotations

import copy
import heapq
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from slimx_agent.planner.build import repair_build
from slimx_agent.planner.check import validate_plan
from slimx_agent.planner.contract import BuildChecks, PlanRequest, UnavailableStep
from slimx_agent.planner.prompt import attached_documents_section, conversation_thread_section
from slimx_agent.planner.schema import AgentPlan, AgentPlanStep, PlanValidationError

SCHEMA = "progressive_plan.v1"
MODES = ("progressive", "contract")
#: The ``params`` key that ties a derived step to its stage, component and interface versions.
STAGE_KEY = "development"
#: The one stage of a rerun that rewrites only stale components.
RERUN = "rerun"
#: A host's own rule for a writable relative path, applied beside the document's.
PathRule = Callable[[str], bool]

# No count or length limits: the document is the person's (or the planner's) work, and a large
# one is reviewed page by page and executed one scoped step at a time. Whether one step's rendered
# request fits its model is the host's decision when it sends that step, never made here.
# What is kept refuses documents a host could not execute or attribute safely:
# - identifiers: one lowercase character set with no ``:`` or ``/``, so a stage id
#   (``deepen:<id>``), a requirement mapping and an event field stay unambiguous;
# - paths: ``_path`` (relative, normalised, one spelling) plus the host's own ``PathRule``, so a
#   write never fails on a name the filesystem refuses after its model call was paid for;
# - revisions and versions: positive integers (no upper bound; a valid plan stays editable).
_ID = re.compile(r"[a-z0-9][a-z0-9._-]*")
_LISTS = ("components", "interfaces", "shared", "invariants", "examples")


@dataclass(frozen=True)
class PlanRefusal:
    """A bounded refusal code; never contains document text."""

    reason: str


class _Refuse(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        # A code built from a fixed field name; never document text, so nothing is clipped.
        self.reason = reason


def _text(value: Any, field: str, *, required: bool = True) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str):
        raise _Refuse(f"invalid_text:{field}")
    text = value.strip()
    if required and not text:
        raise _Refuse(f"empty_text:{field}")
    return text


def _int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise _Refuse(f"invalid_integer:{field}")
    return value


def _ids(items: list[dict[str, Any]], field: str) -> list[str]:
    ids: list[str] = []
    for item in items:
        raw = item.get("id")
        if not isinstance(raw, str) or not _ID.fullmatch(raw):
            raise _Refuse(f"invalid_id:{field}")
        if raw in ids:
            raise _Refuse(f"duplicate_id:{field}")
        ids.append(raw)
    return ids


def _refs(value: Any, known: set[str], field: str, *, required: bool = False) -> list[str]:
    if value is None:
        value = []
    if not isinstance(value, list) or any(not isinstance(ref, str) for ref in value):
        raise _Refuse(f"invalid_reference:{field}")
    if len(set(value)) != len(value):
        raise _Refuse(f"duplicate_reference:{field}")
    if any(ref not in known for ref in value):
        raise _Refuse(f"unknown_reference:{field}")
    if required and not value:
        raise _Refuse(f"empty_reference:{field}")
    return list(value)


def _path(value: Any, valid_path: PathRule | None) -> str:
    if not isinstance(value, str) or not value or not (valid_path is None or valid_path(value)):
        raise _Refuse("invalid_path")
    parts = value.split("/")
    if value.startswith("/") or "\\" in value or any(p in ("", ".", "..") for p in parts):
        raise _Refuse("invalid_path")
    if any(ord(ch) < 32 for ch in value):
        raise _Refuse("invalid_path")
    # One file, one spelling: the executor strips paths, so an edge or non-ASCII space would let
    # two components own the same file. Only a plain inner space is kept.
    if value != value.strip() or any(ch.isspace() and ch != " " for ch in value):
        raise _Refuse("invalid_path")
    return value


def _list(raw: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = raw.get(key, [])
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise _Refuse(f"invalid_list:{key}")
    return value


def _normalize(raw: Any, valid_path: PathRule | None) -> dict[str, Any]:
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise _Refuse("invalid_schema")
    revision = _int(raw.get("revision", 1), "revision")
    goal = _text(raw.get("goal"), "goal")
    raw_components = _list(raw, "components")
    raw_interfaces = _list(raw, "interfaces")
    raw_shared = _list(raw, "shared")
    raw_invariants = _list(raw, "invariants")
    raw_examples = _list(raw, "examples")
    if not raw_components:
        raise _Refuse("no_components")
    if not raw_examples:
        raise _Refuse("no_examples")
    component_ids = _ids(raw_components, "components")
    known = set(component_ids)
    file_owner: dict[str, str] = {}
    components = []
    for item, cid in zip(raw_components, component_ids, strict=True):
        files_raw = item.get("files", [])
        if not isinstance(files_raw, list):
            raise _Refuse("invalid_list:files")
        files = [_path(path, valid_path) for path in files_raw]
        for path in files:
            if path in file_owner:
                raise _Refuse("file_owned_twice")
            file_owner[path] = cid
        components.append(
            {
                "id": cid,
                "name": _text(item.get("name", cid), "components.name"),
                "responsibility": _text(item.get("responsibility"), "components.responsibility"),
                "files": files,
                "depends_on": _refs(item.get("depends_on"), known, "components.depends_on"),
            }
        )
    interfaces = []
    for item, iid in zip(raw_interfaces, _ids(raw_interfaces, "interfaces"), strict=True):
        owner = item.get("owner")
        if not isinstance(owner, str) or owner not in known:
            raise _Refuse("unknown_reference:interfaces.owner")
        interfaces.append(
            {
                "id": iid,
                "owner": owner,
                "consumers": _refs(item.get("consumers"), known, "interfaces.consumers"),
                "version": _int(item.get("version", 1), "interfaces.version"),
                "kind": _text(item.get("kind"), "interfaces.kind", required=False),
                "contract": _text(item.get("contract"), "interfaces.contract"),
            }
        )
    rule_ids = _ids(raw_shared + raw_invariants, "rules")
    rules = [
        {
            "id": rid,
            "text": _text(item.get("text"), "rules.text"),
            "applies_to": _refs(item.get("applies_to"), known, "rules.applies_to", required=True),
        }
        for item, rid in zip(raw_shared + raw_invariants, rule_ids, strict=True)
    ]
    examples = []
    for item, eid in zip(raw_examples, _ids(raw_examples, "examples"), strict=True):
        flag = item.get("slice", False)
        if not isinstance(flag, bool):
            raise _Refuse("invalid_flag:examples.slice")
        examples.append(
            {
                "id": eid,
                "text": _text(item.get("text"), "examples.text"),
                "covers": _refs(item.get("covers"), known, "examples.covers", required=True),
                "slice": flag,
            }
        )
    if not any(example["slice"] for example in examples):
        examples[0]["slice"] = True  # SHARED rule: the first example is then the slice example
    return {
        "schema": SCHEMA,
        "revision": revision,
        "goal": goal,
        "components": components,
        "interfaces": interfaces,
        "shared": rules[: len(raw_shared)],
        "invariants": rules[len(raw_shared) :],
        "examples": examples,
    }


def normalize_plan(raw: Any, valid_path: PathRule | None = None) -> dict[str, Any] | PlanRefusal:
    """Return the canonical document, or a bounded refusal. Never repairs a document."""
    try:
        return _normalize(raw, valid_path)
    except _Refuse as refused:
        return PlanRefusal(refused.reason)


_EDITABLE = {
    "components": ("name", "responsibility", "files", "depends_on"),
    "interfaces": ("owner", "consumers", "kind", "contract"),
    "shared": ("text", "applies_to"),
    "invariants": ("text", "applies_to"),
    "examples": ("text", "covers", "slice"),
}


def apply_edit(
    plan: dict[str, Any], edit: Any, valid_path: PathRule | None = None
) -> dict[str, Any] | PlanRefusal:
    """Apply one edit; returns a new normalized document with `revision + 1` or a refusal.

    Edit shape: `{"op": "set"|"add"|"remove", "target": <list name>, "id": str, "value": {...}}`.
    An interface's version bumps only when its contract text or consumers change.
    """
    if not isinstance(edit, dict):
        return PlanRefusal("invalid_edit")
    op, target, item_id = edit.get("op"), edit.get("target"), edit.get("id")
    value = edit.get("value") or {}
    if op not in ("set", "add", "remove") or target not in _EDITABLE:
        return PlanRefusal("invalid_edit")
    if not isinstance(item_id, str) or not isinstance(value, dict):
        return PlanRefusal("invalid_edit")
    if "version" in value or "id" in value:
        return PlanRefusal("field_not_editable")
    if any(key not in _EDITABLE[target] for key in value):
        return PlanRefusal("field_not_editable")
    doc = copy.deepcopy(plan)
    items: list[dict[str, Any]] = doc[target]
    index = next((i for i, item in enumerate(items) if item["id"] == item_id), None)
    if op == "add":
        if index is not None:
            return PlanRefusal(f"duplicate_id:{target}")
        new_item: dict[str, Any] = {"id": item_id, **value}
        if target == "interfaces":
            new_item["version"] = 1
        items.append(new_item)
    elif index is None:
        return PlanRefusal(f"unknown_id:{target}")
    elif op == "remove":
        items.pop(index)
    else:
        before = items[index]
        merged = {**before, **value}
        if target == "interfaces" and (
            merged["contract"] != before["contract"] or merged["consumers"] != before["consumers"]
        ):
            merged["version"] = before["version"] + 1
        items[index] = merged
    doc["revision"] = plan["revision"] + 1
    result = normalize_plan(doc, valid_path)
    if isinstance(result, dict) and target == "interfaces" and op == "set":
        # Normalization strips text; compare again so whitespace alone never bumps a version.
        old = next(i for i in plan["interfaces"] if i["id"] == item_id)
        new = next(i for i in result["interfaces"] if i["id"] == item_id)
        if new["contract"] == old["contract"] and new["consumers"] == old["consumers"]:
            new["version"] = old["version"]
    return result


def _groups(deps: dict[str, list[str]]) -> dict[str, str]:
    """Iterative Kosaraju passes. Deep plans need no interpreter recursion."""
    consumers: dict[str, list[str]] = {cid: [] for cid in deps}
    for cid, providers in deps.items():
        for provider in providers:
            consumers[provider].append(cid)
    seen: set[str] = set()
    finished: list[str] = []
    for root, providers in deps.items():
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(providers))]
        while stack:
            node, edges = stack[-1]
            child = next(edges, None)
            if child is None:
                finished.append(node)
                stack.pop()
            elif child not in seen:
                seen.add(child)
                stack.append((child, iter(deps[child])))

    group: dict[str, str] = {}
    for root in reversed(finished):
        if root in group:
            continue
        group[root] = root
        pending = [root]
        while pending:
            for node in consumers[pending.pop()]:
                if node not in group:
                    group[node] = root
                    pending.append(node)
    return group


def component_order(plan: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Schedule whole cycles before their consumers, breaking ties by declaration.

    Members of a cycle stay together in declaration order. The second list reports
    all and only cycle members (including self-loops) in document order.
    """
    deps = {c["id"]: c["depends_on"] for c in plan["components"]}
    group = _groups(deps)
    members: dict[str, list[str]] = {}
    for cid in deps:
        members.setdefault(group[cid], []).append(cid)
    cyclic = [c for c in deps if len(members[group[c]]) > 1 or c in deps[c]]

    # Multiple members may consume the same group's output. Count each edge once.
    consumers: dict[str, set[str]] = {g: set() for g in members}
    waiting = dict.fromkeys(members, 0)
    for cid, providers in deps.items():
        target = group[cid]
        for provider in providers:
            source = group[provider]
            if source != target and target not in consumers[source]:
                consumers[source].add(target)
                waiting[target] += 1
    priority = {g: i for i, g in enumerate(members)}
    ready = [(priority[g], g) for g in members if waiting[g] == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        _, current = heapq.heappop(ready)
        order.extend(members[current])
        for target in consumers[current]:
            waiting[target] -= 1
            if waiting[target] == 0:
                heapq.heappush(ready, (priority[target], target))
    return order, cyclic


def stages(plan: dict[str, Any], mode: str) -> dict[str, Any]:
    """The deterministic stage list for `mode` (no model call)."""
    if mode not in MODES:
        raise ValueError("unknown development mode")
    order, cyclic = component_order(plan)
    if mode == "contract":
        items = [{"id": "complete", "kind": "complete", "components": order}]
    else:
        items = [{"id": "slice", "kind": "slice", "components": order}]
        items += [{"id": f"deepen:{cid}", "kind": "deepen", "components": [cid]} for cid in order]
    for item in items:
        item["status"] = "pending"
    return {"mode": mode, "stages": items, "cyclic": cyclic}


def related_interfaces(plan: dict[str, Any], component_id: str) -> list[dict[str, Any]]:
    return [
        iface
        for iface in plan["interfaces"]
        if iface["owner"] == component_id or component_id in iface["consumers"]
    ]


def review_hints(plan: dict[str, Any]) -> list[dict[str, str]]:
    """Advice for the person reviewing a normalized document; pure, ordered and complete.

    ``interface_without_names``: the contract states no backticked name, so two scoped steps may
    pick different names. ``component_without_example``: no example covers the component. Hints
    never refuse, block or change anything; they are computed on read and never stored. At most
    one hint per interface and per component; a long list is paged by the reader, never cut here.
    """
    hints = [
        {"code": "interface_without_names", "target": iface["id"]}
        for iface in plan["interfaces"]
        if not _backticked_names(iface["contract"])
    ]
    covered = {cid for example in plan["examples"] for cid in example["covers"]}
    hints += [
        {"code": "component_without_example", "target": component["id"]}
        for component in plan["components"]
        if component["id"] not in covered
    ]
    return hints


def _backticked_names(text: str) -> list[str]:
    """Non-blank texts between backticks paired in order; an unclosed backtick names nothing."""
    return [part.strip() for part in text.split("`")[1:-1:2] if part.strip()]


_TEXT = {"type": "string"}
_IDS = {"type": "array", "items": _TEXT}
PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "schema": {"type": "string", "enum": [SCHEMA]},
        "goal": _TEXT,
        "components": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": _TEXT,
                    "name": _TEXT,
                    "responsibility": _TEXT,
                    "files": _IDS,
                    "depends_on": _IDS,
                },
                "required": ["id", "name", "responsibility", "files"],
            },
        },
        "interfaces": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": _TEXT,
                    "owner": _TEXT,
                    "consumers": _IDS,
                    "kind": _TEXT,
                    "contract": _TEXT,
                },
                "required": ["id", "owner", "consumers", "contract"],
            },
        },
        "shared": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": _TEXT, "text": _TEXT, "applies_to": _IDS},
                "required": ["id", "text"],
            },
        },
        "invariants": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": _TEXT, "text": _TEXT, "applies_to": _IDS},
                "required": ["id", "text"],
            },
        },
        "examples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": _TEXT,
                    "text": _TEXT,
                    "covers": _IDS,
                    "slice": {"type": "boolean"},
                },
                "required": ["id", "text", "covers"],
            },
        },
    },
    "required": ["schema", "goal", "components", "interfaces", "examples"],
}


def graph_prompt(request: PlanRequest) -> str:
    """Ask for a bounded document, never code or steps. ``context.brief`` is the task as the host
    resolved it, passed whole so that choosing this shape never drops a part of it."""
    context = request.context
    thread = conversation_thread_section(context.conversation) if context.conversation else ""
    documents = (
        attached_documents_section(context.attached_documents) if context.attached_documents else ""
    )
    task = f"{context.brief}\n" if context.brief else ""
    feedback = f"Planner feedback: {context.feedback}\n" if context.feedback else ""
    return (
        "Plan this software goal as a small graph BEFORE any code is written. Return only JSON "
        "with schema progressive_plan.v1: components (id, name, responsibility, the repo-relative "
        "files each one alone owns, depends_on), interfaces (id, owner, consumers, kind, "
        "contract: the exact behaviour other components rely on), shared rules, invariants and "
        "acceptance examples (text, covers, slice=true on the thinnest end-to-end example). "
        # No size limits: the graph is as large as the goal needs; each step is fitted later.
        "Ids match [a-z0-9][a-z0-9._-]*. Set goal to the goal below unchanged.\n"
        # Scoped writers see contracts, not neighbours' files: a name two files must agree on
        # has to be in a contract.
        "Contracts carry the names: every interface contract states the exact shared names its "
        "owner and consumers must agree on (element ids or other hooks, function, event and "
        "storage key names, message or data shapes), each in backticks. Repeat every visible "
        "label and output wording the goal states exactly where a component shows it. Put a "
        "decision several components share in one shared rule, not loosely in each.\n"
        f"{thread}"
        f"{documents}"
        f"{task}"
        f"{feedback}"
        f"Goal: {request.goal}"
    )


def rerun_stage(plan: dict[str, Any], only: Sequence[str]) -> dict[str, Any]:
    """Filter the full order so paths via unchanged components still constrain a rerun."""
    selected = set(only)
    order, _ = component_order(plan)
    ordered = [cid for cid in order if cid in selected]
    return {"id": RERUN, "kind": RERUN, "components": ordered, "status": "pending"}


def derive_steps(plan: dict[str, Any], mode: str, only: Sequence[str] | None = None) -> AgentPlan:
    """Ordinary plan steps for the document's stages, one per planned file; no model call.

    ``only`` (a stale-only rerun): one stage that rewrites just those components, then one check.
    An empty selection runs only the check. Only an omitted selection plans a full build.
    """
    components = {c["id"]: c for c in plan["components"]}
    steps: list[AgentPlanStep] = []
    derived = [rerun_stage(plan, only)] if only is not None else stages(plan, mode)["stages"]
    for stage in derived:
        for cid in stage["components"]:
            against = {i["id"]: i["version"] for i in related_interfaces(plan, cid)}
            for path in components[cid]["files"]:
                if stage["kind"] == "slice":
                    goal = "the thinnest working version, enough for the slice examples"
                elif stage["kind"] == "deepen":
                    goal = "the complete component, for every example that covers it"
                elif stage["kind"] == RERUN:
                    goal = "the complete component again, against its current contracts"
                else:
                    goal = "the complete file, satisfying every contract it owns or uses"
                steps.append(
                    AgentPlanStep(
                        title=f"{stage['id']}: write {path}",
                        type="write_file",
                        instruction=f"Write {goal} of component {cid} in {path}.",
                        expected_output=path,
                        params={
                            "path": path,
                            STAGE_KEY: {"stage": stage["id"], "component": cid, "against": against},
                        },
                    )
                )
        steps.append(
            AgentPlanStep(
                title=f"Check the assembled result after {stage['id']}",
                type="package_artifact",
                instruction="Verify the files and bundle every file in the sandbox into a zip.",
                expected_output="A verified, downloadable source_zip artifact",
                params={"title": "build.zip", STAGE_KEY: {"stage": stage["id"]}},
            )
        )
    # One step per planned file and one check per stage: the count follows the reviewed document.
    return AgentPlan(steps=steps)


def _paths(plan: AgentPlan) -> list[Any]:
    return [(step.params or {}).get("path") for step in plan.steps if step.type == "write_file"]


def admit(
    derived: AgentPlan,
    *,
    offered: Sequence[str],
    unavailable: Iterable[UnavailableStep] = (),
    required_paths: Sequence[str] = (),
    existing_paths: Sequence[str] = (),
    checks: BuildChecks | None = None,
    check_only: bool = False,
) -> AgentPlan:
    """``derived`` after the ordinary checks, with its own order and stage checks kept.

    A host that verified an existing bundle may explicitly request a check-only rerun.
    It still requires a single offered, available check and all requested files present.
    For generation the build repair runs for its guarantees only. A problem refuses the plan, and so does a file
    the member asked for that no component owns: the repair would add a write nobody reviewed.
    The document's file list stands otherwise, at any size, with or without a page. Each write
    takes the file operation the repair assigns.
    """
    blocked = tuple(unavailable)
    checked = validate_plan(derived.model_dump(), offered=offered, unavailable=blocked)
    if check_only:
        if (
            len(checked.steps) != 1
            or checked.steps[0].type != "package_artifact"
            or (checked.steps[0].params or {}).get(STAGE_KEY) != {"stage": RERUN}
            or not existing_paths
            or not set(required_paths).issubset(existing_paths)
        ):
            raise PlanValidationError("development check needs an existing, complete rerun source")
        return checked
    repaired, problems = repair_build(
        checked,
        checks=checks,
        required_paths=required_paths,
        existing_paths=existing_paths,
        add_page=False,
    )
    if problems or _paths(repaired) != _paths(checked):
        raise PlanValidationError("development plan refused: build_plan_repair")
    writes = [step for step in checked.steps if step.type == "write_file"]
    fixed = [step for step in repaired.steps if step.type == "write_file"]
    for step, repaired_step in zip(writes, fixed, strict=True):
        operation = (repaired_step.params or {}).get("file_operation")
        if operation is not None:
            step.params = {**(step.params or {}), "file_operation": operation}
    # Repairs never widen authority: the same offered types and readiness once more.
    return validate_plan(checked.model_dump(), offered=offered, unavailable=blocked)
