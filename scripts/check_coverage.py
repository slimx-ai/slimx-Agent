"""Enforce the coverage gate from a coverage.py JSON report (statement + branch).

The measured 0.19.0 baseline was 87% total with ``service.py`` at 73% and its check runner never
executed. Floors now sit just under the 0.20.0 measurement, and the modules that make
authorization, dispatch, and wire-trust decisions carry their own floors so a regression there
cannot hide inside a healthy total. No module is excluded from measurement: a module whose tests
need an optional extra (``EXTRA_FLOORS``) is measured in the job that installs that extra,
against its own floor, and left out of the total of the jobs that do not install it (its
statements and branches are subtracted from the report's totals, so it neither lowers nor
inflates them). A coverage percentage is not proof of safety: the load-bearing evidence is the
negative-path tests these floors keep executing.

Usage: ``python scripts/check_coverage.py coverage.json`` (the main jobs: total and module
floors), or ``python scripts/check_coverage.py coverage.json --extra claude`` (the job that
installs the ``claude-test`` extra and runs the Claude Code adapter's tests: that module's floor).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

TOTAL_FLOOR = 95.0
MODULE_FLOORS: dict[str, float] = {
    "slimx_agent/engine.py": 98.0,
    "slimx_agent/policies.py": 98.0,
    # 0.22.0: the modules that decide what an action may do and how objective runs stop.
    "slimx_agent/actions.py": 98.0,
    "slimx_agent/mandate.py": 98.0,
    "slimx_agent/objective.py": 98.0,
    "slimx_agent/http_objective.py": 98.0,
    # 0.22.0: the model port and the native strategy that turns model output into proposals.
    "slimx_agent/model.py": 98.0,
    "slimx_agent/native/decider.py": 98.0,
    "slimx_agent/native/parse.py": 98.0,
    "slimx_agent/native/render.py": 98.0,
    "slimx_agent/native/ports.py": 98.0,
    # 0.22.0: what a standalone run touches: the workspace confinement, the command runner, the
    # reference host and stores, and the model adapter.
    "slimx_agent/capabilities/base.py": 98.0,
    "slimx_agent/capabilities/workspace.py": 98.0,
    "slimx_agent/capabilities/command.py": 98.0,
    "slimx_agent/capabilities/notes.py": 98.0,
    "slimx_agent/reference/store.py": 98.0,
    "slimx_agent/reference/state.py": 98.0,
    "slimx_agent/reference/host.py": 98.0,
    "slimx_agent/reference/run.py": 98.0,
    "slimx_agent/reference/cli.py": 98.0,
    "slimx_agent/adapters/slimx_model.py": 98.0,
    "slimx_agent/http_tools.py": 100.0,
    "slimx_agent/http_store.py": 98.0,
    "slimx_agent/host_client.py": 95.0,
    "slimx_agent/service.py": 93.0,
    "slimx_agent/planning.py": 97.0,
    # 0.23.0: what a model is asked for, and what is accepted from its reply.
    "slimx_agent/planner/build.py": 94.0,
    "slimx_agent/planner/check.py": 98.0,
    "slimx_agent/planner/contract.py": 98.0,
    "slimx_agent/planner/files.py": 97.0,
    "slimx_agent/planner/graph.py": 97.0,
    "slimx_agent/planner/prompt.py": 95.0,
    "slimx_agent/planner/references.py": 97.0,
    "slimx_agent/planner/schema.py": 97.0,
    # Delegation to external agents: what a delegate may do, and what the host may claim.
    "slimx_agent/delegation.py": 98.0,
}
# Modules whose tests run only where an optional extra is installed, by extra.
EXTRA_FLOORS: dict[str, dict[str, float]] = {
    "claude": {"slimx_agent/adapters/claude_code.py": 96.0},
    "codex": {"slimx_agent/adapters/codex.py": 96.0},
}


def total_without(report: Mapping[str, Any], paths: Iterable[str]) -> float:
    """The report's statement and branch coverage with the modules at ``paths`` left out."""
    totals = report["totals"]
    files = report.get("files", {})
    left_out = [files[path]["summary"] for path in paths if path in files]
    if not left_out:
        return float(totals["percent_covered"])

    def measured(summary: Mapping[str, Any]) -> tuple[int, int]:
        covered = int(summary["covered_lines"]) + int(summary.get("covered_branches", 0))
        return covered, int(summary["num_statements"]) + int(summary.get("num_branches", 0))

    covered, count = measured(totals)
    for summary in left_out:
        less_covered, less_count = measured(summary)
        covered, count = covered - less_covered, count - less_count
    return 100.0 * covered / count if count else 100.0


def _module_failures(report: Mapping[str, Any], floors: Mapping[str, float]) -> list[str]:
    found: list[str] = []
    files = report.get("files", {})
    for path, floor in floors.items():
        entry = files.get(path)
        if entry is None:
            found.append(f"{path} is missing from the coverage report")
            continue
        covered = float(entry["summary"]["percent_covered"])
        if covered < floor:
            found.append(f"{path} coverage {covered:.2f}% is below its {floor:.2f}% floor")
    return found


def failures(
    report: dict[str, Any],
    *,
    total_floor: float = TOTAL_FLOOR,
    module_floors: dict[str, float] = MODULE_FLOORS,
    extra: str | None = None,
    extra_floors: dict[str, dict[str, float]] = EXTRA_FLOORS,
) -> list[str]:
    """Every floor the report misses, as human-readable lines. Without ``extra``: the total
    (leaving out every extra's modules) and the module floors. With ``extra``: that extra's
    module floors only."""
    if extra is not None:
        if extra not in extra_floors:
            return [f"no coverage floors are declared for the extra {extra!r}"]
        return _module_failures(report, extra_floors[extra])
    found: list[str] = []
    excluded = [path for floors in extra_floors.values() for path in floors]
    total = total_without(report, excluded)
    if total < total_floor:
        found.append(f"total coverage {total:.2f}% is below the {total_floor:.2f}% floor")
    return found + _module_failures(report, module_floors)


def main(argv: list[str]) -> int:
    arguments = argv[1:]
    extra: str | None = None
    if len(arguments) == 3 and arguments[1] == "--extra":
        extra = arguments[2]
    elif len(arguments) != 1:
        print("usage: check_coverage.py <coverage.json> [--extra <name>]", file=sys.stderr)
        return 2
    report = json.loads(Path(arguments[0]).read_text(encoding="utf-8"))
    found = failures(report, extra=extra)
    for failure in found:
        print(f"coverage gate: {failure}", file=sys.stderr)
    if found:
        return 1
    if extra is not None:
        names = ", ".join(EXTRA_FLOORS[extra])
        print(f"coverage gate passed for the {extra} extra: {names}")
    else:
        excluded = [path for floors in EXTRA_FLOORS.values() for path in floors]
        total = total_without(report, excluded)
        print(f"coverage gate passed: {total:.2f}% total (extras' modules left out)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
