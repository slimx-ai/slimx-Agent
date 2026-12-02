"""The example host runner (``examples/local_runner.py``), loaded by path: it is not part of the
package and not in the wheel. Only tests that need a real process use it (the end-to-end runs
with a real finish check, the interrupt, the output cap); the package's own tests use
:mod:`runner_double`. With ``SLIMX_AGENT_SKIP_EXAMPLE_RUNNER=1`` every test that needs it is
skipped, which shows what the package's coverage is without them.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

PATH = Path(__file__).resolve().parents[1] / "examples" / "local_runner.py"
NAME = "slimx_agent_example_local_runner"


def module() -> ModuleType:
    """The example module (loaded once), or a skip when the example is excluded."""
    if os.environ.get("SLIMX_AGENT_SKIP_EXAMPLE_RUNNER"):
        pytest.skip("the example runner is excluded from this run")
    loaded = sys.modules.get(NAME)
    if loaded is None:
        spec = importlib.util.spec_from_file_location(NAME, PATH)
        assert spec is not None and spec.loader is not None
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[NAME] = loaded
        spec.loader.exec_module(loaded)
    return loaded


def runner(**options: Any) -> Any:
    """An example runner (it runs real processes, with no isolation)."""
    return module().UnisolatedLocalRunner(unisolated_host_commands=True, **options)


def spec() -> str:
    """The ``--runner`` value that names the example."""
    module()
    return f"{PATH}:make_runner"
