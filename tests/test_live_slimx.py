"""One live run through the [slimx] adapter: opt-in, and skipped unless explicitly switched on.

Run it where model credentials are authorized:

    SLIMX_AGENT_LIVE=1 SLIMX_AGENT_LIVE_PROVIDER=openai SLIMX_AGENT_LIVE_MODEL=<model> \
        python -m pytest -q tests/test_live_slimx.py

It needs the ``slimx`` library (``pip install -e '.[slimx]'``), and the provider's own credential
variable (for example ``OPENAI_API_KEY``), which ``slimx`` reads; this test never reads it. It
creates a synthetic workspace with a failing unit test and lets the model repair it, with the
unit tests as the finish check. SlimX-Agent runs no command: the test supplies the example host
runner (``examples/local_runner.py``), which runs commands on the machine, as the user, with no
isolation. Run it only inside a throwaway container. The same from the command line, in that
container::

    slimx-agent run --workspace ./demo --provider <provider> --model <model> \
        --objective "Make the unit tests pass without changing them." \
        --runner examples/local_runner.py:make_runner --check "python -m unittest -q"
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

LIVE = os.environ.get("SLIMX_AGENT_LIVE") == "1"
pytestmark = pytest.mark.skipif(not LIVE, reason="live model test: set SLIMX_AGENT_LIVE=1")


def test_a_live_model_repairs_a_failing_test(tmp_path: Path) -> None:
    pytest.importorskip("slimx")
    import example_runner

    from slimx_agent.adapters.slimx_model import SlimxModel
    from slimx_agent.reference import run_objective

    provider = os.environ.get("SLIMX_AGENT_LIVE_PROVIDER", "")
    name = os.environ.get("SLIMX_AGENT_LIVE_MODEL", "")
    if not provider or not name:
        pytest.skip("set SLIMX_AGENT_LIVE_PROVIDER and SLIMX_AGENT_LIVE_MODEL")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "greet.py").write_text('def greet(name):\n    return "Hello " + name\n')
    (workspace / "test_greet.py").write_text(
        "import unittest\n\nfrom greet import greet\n\n\n"
        "class GreetTest(unittest.TestCase):\n"
        "    def test_greet(self):\n"
        '        self.assertEqual(greet("Ada"), "Hello, Ada!")\n'
    )
    model = SlimxModel.from_provider(
        provider,
        name,
        context_tokens=int(os.environ.get("SLIMX_AGENT_LIVE_CONTEXT", "16000")),
        max_calls=40,
    )
    outcome = run_objective(
        "Make the unit tests in this directory pass by fixing greet.py. Do not change the tests.",
        workspace=workspace,
        model=model,
        runner=example_runner.runner(max_wall_seconds=120),
        check=["python", "-m", "unittest", "-q"],
        state_dir=tmp_path / "state",
    )
    print(outcome.to_json())
    assert outcome.status == "completed" and outcome.verified, outcome
    assert "Hello, " in (workspace / "greet.py").read_text()
