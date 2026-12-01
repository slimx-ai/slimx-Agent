"""Plan mode is byte-compatible with 0.21.0.

``tests/golden/plan_mode_0_21_0.json`` holds the exact store calls, yielded events, run-end hook
calls and final states that the pinned 0.21.0 engine (commit 841e51df) produced for every
scenario in ``tests/_plan_scenarios.py`` (approval parking, a hard gate, pre-approval, prepared
action re-entry, an unknown outcome, step and wall budgets, failures, legacy policy, interrupted
steps, pause and cancel). This checkout's engine must reproduce each trace exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import _plan_scenarios
import pytest

GOLDEN = json.loads(
    (Path(__file__).parent / "golden" / "plan_mode_0_21_0.json").read_text(encoding="utf-8")
)
CURRENT = json.loads(json.dumps(_plan_scenarios.record_all(), sort_keys=True))


def test_every_recorded_scenario_is_replayed():
    assert sorted(CURRENT) == sorted(GOLDEN)
    assert len(GOLDEN) >= 23


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_plan_mode_store_calls_and_events_match_0_21_0(name):
    assert CURRENT[name]["calls"] == GOLDEN[name]["calls"]
    assert CURRENT[name]["drives"] == GOLDEN[name]["drives"]
