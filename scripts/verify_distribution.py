"""Build the sdist and wheel, then prove the installed artifact works outside the source tree.

1. Build both distributions with ``python -m build`` into a temporary directory.
2. Inspect them: metadata version equals the source ``__version__``; ``py.typed``, the license
   file, and every package module ship (subpackages included); nothing from ``tests/``,
   ``scripts/`` or ``examples/`` does (the example host runner, which runs processes, is never in
   the wheel); the core dependency is unconditional, the service dependencies sit behind the
   ``service`` extra, the model library behind the ``slimx`` extra and the Claude Agent SDK
   behind the ``claude`` extra, and the official Codex SDK behind ``codex``; the ``slimx-agent``
   console script is declared.
3. Core-only install: a fresh virtual environment with the wheel and no extras. From a temporary
   working directory and in isolated mode (``python -I``: no current directory on ``sys.path``,
   no ``PYTHONPATH``, no user site), import every core module, confirm each resolves inside that
   environment, confirm the extras are genuinely absent (the Claude Code adapter refuses to
   import, naming its extra) and the console script is installed, drive one in-memory plan run,
   and run one standalone objective with a scripted model.
4. Service install: another fresh environment with ``wheel[service]``; ``GET /health`` must
   report the installed metadata version.
5. Claude install, only with ``--extra claude`` (the Claude Code adapter's own CI job, instead of
   steps 3 and 4): a fresh environment with ``wheel[claude]``; the adapter imports and reports
   its capabilities. ``--extra codex`` does the same for the pinned official Codex SDK and
   bundled CLI. Neither harness is started.

Network access is used only to install dependencies from the package index; no provider,
database, or host service is contacted. ``uv`` is used when available, else ``venv`` + ``pip``.
Usage: ``python scripts/verify_distribution.py [--extra claude|codex] [--keep]``. Prints a JSON
evidence summary.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_version import source_version

CORE_MODULES = (
    "adapters.slimx_model",
    "capabilities.command",
    "capabilities.notes",
    "capabilities.workspace",
    "contracts",
    "delegation",
    "engine",
    "host_client",
    "http_store",
    "http_tools",
    "model",
    "native",
    "objective",
    "planner",
    "planner.graph",
    "planning",
    "policies",
    "reference",
    "reference.cli",
    "runtime",
    "store",
    "tools",
)

CORE_SMOKE = r"""
import importlib, importlib.metadata, importlib.util, json, pathlib, sys
import slimx_agent
package = pathlib.Path(slimx_agent.__file__).resolve().parent
prefix = pathlib.Path(sys.prefix).resolve()
assert prefix in package.parents, f"imported from {package}, not the test environment {prefix}"
for name in MODULES:
    module = importlib.import_module("slimx_agent." + name)
    assert package in pathlib.Path(module.__file__).resolve().parents, name
assert importlib.metadata.version("slimx-agent") == slimx_agent.__version__
assert (package / "py.typed").is_file()
for name in slimx_agent.__all__:
    getattr(slimx_agent, name)
for extra in ("fastapi", "httpx", "uvicorn", "slimx", "claude_agent_sdk", "openai_codex", "codex_cli_bin"):
    assert importlib.util.find_spec(extra) is None, f"{extra} is installed without the extra"
script = pathlib.Path(sys.prefix) / "bin" / "slimx-agent"
assert script.is_file(), "the slimx-agent console script is not installed"
try:
    import slimx_agent.service
except ImportError:
    pass
else:
    raise AssertionError("slimx_agent.service imported without the service extra")
try:
    import slimx_agent.adapters.claude_code
except ImportError as error:
    assert "slimx-agent[claude]" in str(error), str(error)
else:
    raise AssertionError("the Claude Code adapter imported without the claude extra")

try:
    import slimx_agent.adapters.codex
except ImportError as error:
    assert "slimx-agent[codex]" in str(error), str(error)
else:
    raise AssertionError("the Codex adapter imported without the codex extra")

from slimx_agent import engine
from slimx_agent.runtime import RunProfile
from slimx_agent.store import UNSET
from slimx_agent.tools import ToolRegistry

class Run:
    def __init__(self):
        self.id, self.status, self.approval_policy = "r1", "planned", "auto_complete"
        self.auto_approve, self.allowed_tools_json = False, None

class Step:
    def __init__(self):
        self.id, self.type, self.title = "s1", "model_call", "step"
        self.status, self.requires_approval = "pending", False

class Store:
    handler_context = None
    def __init__(self):
        self.run, self.step, self.events = Run(), Step(), []
    def get_run(self, run_id):
        return self.run
    def get_steps(self, run_id):
        return [self.step]
    def get_step(self, step_id):
        return self.step
    def set_run_status(self, run, status):
        self.run.status = status
        return self.run
    def set_step_state(self, step_id, status, *, error=UNSET, output_refs=UNSET):
        self.step.status = status
        return self.step
    def rollback(self):
        pass
    def append_event(self, run_id, type, *, step_id=None, payload=None, commit=True):
        self.events.append({"sequence": len(self.events) + 1, "type": type})
    def next_sequence(self, run_id):
        return len(self.events) + 1
    def drained_events(self, run_id, after):
        return [event for event in self.events if event["sequence"] > after]

registry = ToolRegistry()
registry.register("model_call", lambda context, run, step, profile: {"ref": step.id})
store = Store()
final = engine.execute_run(store, registry, store.run, profile=RunProfile("ollama", "qwen3:8b"))
assert final.status == "completed", final.status

# A standalone objective run from the installed package, with a scripted model.
import tempfile
from slimx_agent.model import ActionCall, ModelCapabilities, ModelReply
from slimx_agent.reference import run_objective

class Scripted:
    capabilities = ModelCapabilities(native_actions=True)
    def __init__(self):
        self.replies = [
            ModelReply("write", (ActionCall("write_file", {"path": "out.txt", "content": "ok"}),)),
            ModelReply("done", (ActionCall("finish", {"summary": "wrote out.txt"}),)),
        ]
    def complete(self, request):
        return self.replies.pop(0)

with tempfile.TemporaryDirectory() as root:
    outcome = run_objective("Write out.txt.", workspace=root, model=Scripted())
    assert outcome.status == "completed", outcome
    assert (pathlib.Path(root) / "out.txt").read_text() == "ok"
print(json.dumps({"version": slimx_agent.__version__, "package": str(package)}))
"""

SERVICE_SMOKE = r"""
import importlib.metadata, json, pathlib, sys
import slimx_agent
from fastapi.testclient import TestClient
from slimx_agent.service import create_app
assert pathlib.Path(sys.prefix).resolve() in pathlib.Path(slimx_agent.__file__).resolve().parents
body = TestClient(create_app()).get("/health").json()
assert body["version"] == importlib.metadata.version("slimx-agent"), body
assert (body["service"], body["mode"]) == ("slimx-agent", "standalone"), body
print(json.dumps(body))
"""

CLAUDE_SMOKE = r"""
import importlib.metadata, json, pathlib, sys
import slimx_agent
from slimx_agent.adapters.claude_code import ClaudeCodeAgent, SDK_VERSION, bundled_cli
assert pathlib.Path(sys.prefix).resolve() in pathlib.Path(slimx_agent.__file__).resolve().parents
capabilities = ClaudeCodeAgent().capabilities
assert capabilities.approvals == "per_action" and capabilities.action_events, capabilities
print(json.dumps({"claude_agent_sdk": SDK_VERSION, "bundled_cli": bundled_cli() is not None}))
"""


CODEX_SMOKE = r"""
import json
from slimx_agent.adapters.codex import CodexAgent, SDK_VERSION, SUPPORTED_VERSION
from codex_cli_bin import bundled_codex_path
agent = CodexAgent(codex_home="/operator/prepared/home", state_dir="/operator/private/state")
assert agent.capabilities.approvals == "escalations_only"
assert SDK_VERSION == SUPPORTED_VERSION and bundled_codex_path().is_file()
print(json.dumps({"openai_codex": SDK_VERSION, "bundled_cli": True}))
"""


def source_modules(root: Path = ROOT) -> set[str]:
    """Every module of the package, subpackages included, relative to ``slimx_agent/``."""
    package = root / "slimx_agent"
    return {path.relative_to(package).as_posix() for path in package.rglob("*.py")}


def wheel_problems(wheel: Path, version: str, modules: set[str]) -> list[str]:
    """Everything wrong with a built wheel, as human-readable lines."""
    found: list[str] = []
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        dist_info = f"slimx_agent-{version}.dist-info"
        if f"{dist_info}/METADATA" not in names:
            return [f"{wheel.name} has no {dist_info}/METADATA (version drift?)"]
        metadata = Parser().parsestr(archive.read(f"{dist_info}/METADATA").decode("utf-8"))
        entry_points = (
            archive.read(f"{dist_info}/entry_points.txt").decode("utf-8")
            if f"{dist_info}/entry_points.txt" in names
            else None
        )
    if metadata["Version"] != version:
        found.append(f"wheel metadata version {metadata['Version']} != source {version}")
    if metadata["License-Expression"] != "MIT":
        found.append("wheel metadata lacks License-Expression: MIT")
    if f"{dist_info}/licenses/LICENSE" not in names:
        found.append("wheel does not ship the LICENSE file")
    if "slimx_agent/py.typed" not in names:
        found.append("wheel does not ship the py.typed marker")
    shipped = {name.split("/", 1)[1] for name in names if name.startswith("slimx_agent/")}
    for module in sorted(modules - shipped):
        found.append(f"wheel is missing slimx_agent/{module}")
    for name in sorted(names):
        if name.startswith(("tests/", "scripts/", "examples/")) or "/tests/" in name:
            found.append(f"wheel ships a non-package path: {name}")
        if "local_runner" in name:
            # The example host runner runs processes: it is never part of the package.
            found.append(f"wheel ships the example runner: {name}")
    requirements = metadata.get_all("Requires-Dist") or []
    if not any(req.startswith("pydantic") and "extra ==" not in req for req in requirements):
        found.append("pydantic is not an unconditional requirement")
    for service_dependency in ("fastapi", "uvicorn", "httpx"):
        matching = [req for req in requirements if req.startswith(service_dependency)]
        # Other extras (dev) may repeat a service dependency; none may make it unconditional.
        if not any('extra == "service"' in req for req in matching):
            found.append(f"{service_dependency} is not declared by the service extra")
        if any("extra ==" not in req for req in matching):
            found.append(f"{service_dependency} is not confined to an extra (core would need it)")
    slimx = [req for req in requirements if req.split(";")[0].strip().startswith("slimx")]
    if not slimx or any('extra == "slimx"' not in req for req in slimx):
        found.append("slimx is not declared by, and confined to, the slimx extra")
    if "slimx_agent.reference.cli:main" not in (entry_points or ""):
        found.append("the wheel does not declare the slimx-agent console script")
    claude = [req for req in requirements if req.startswith("claude-agent-sdk")]
    if not any('extra == "claude"' in req for req in claude):
        found.append("claude-agent-sdk is not declared by the claude extra")
    if any("extra ==" not in req for req in claude):
        found.append("claude-agent-sdk is not confined to an extra (core would need it)")
    codex = [req for req in requirements if req.startswith("openai-codex")]
    if not any('extra == "codex"' in req for req in codex):
        found.append("openai-codex is not declared by the codex extra")
    if any("extra ==" not in req for req in codex):
        found.append("openai-codex is not confined to an extra (core would need it)")
    return found


def sdist_problems(sdist: Path, version: str) -> list[str]:
    found: list[str] = []
    prefix = f"slimx_agent-{version}/"
    with tarfile.open(sdist) as archive:
        names = set(archive.getnames())
    for required in ("PKG-INFO", "pyproject.toml", "LICENSE", "README.md", "slimx_agent/py.typed"):
        if prefix + required not in names:
            found.append(f"sdist is missing {required}")
    return found


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment(target: Path, requirement: str) -> Path:
    """A fresh virtual environment at ``target`` with ``requirement`` installed; its python."""
    uv = shutil.which("uv")
    python = target / "bin" / "python"
    if uv:
        subprocess.run([uv, "venv", "--quiet", "--python", sys.executable, str(target)], check=True)
        subprocess.run(
            [uv, "pip", "install", "--quiet", "--python", str(python), requirement], check=True
        )
    else:
        subprocess.run([sys.executable, "-m", "venv", str(target)], check=True)
        subprocess.run([str(python), "-m", "pip", "install", "--quiet", requirement], check=True)
    return python


def _smoke(python: Path, code: str, cwd: Path) -> str:
    result = subprocess.run(
        [str(python), "-I", "-c", code],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    return result.stdout.strip()


def main(argv: list[str]) -> int:
    keep = "--keep" in argv
    rest = [argument for argument in argv if argument != "--keep"]
    if rest not in ([], ["--extra", "claude"], ["--extra", "codex"]):
        print("usage: verify_distribution.py [--extra claude|codex] [--keep]", file=sys.stderr)
        return 2
    extra = rest[-1] if rest else None
    work = Path(tempfile.mkdtemp(prefix="slimx-agent-dist-"))
    try:
        version = source_version()
        dist = work / "dist"
        subprocess.run(
            [sys.executable, "-m", "build", "--sdist", "--wheel", "--outdir", str(dist), str(ROOT)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        (wheel,) = dist.glob("*.whl")
        (sdist,) = dist.glob("*.tar.gz")
        found = wheel_problems(wheel, version, source_modules()) + sdist_problems(sdist, version)
        if found:
            for problem in found:
                print(f"distribution problem: {problem}", file=sys.stderr)
            return 1
        outside = work / "outside-the-source-tree"
        outside.mkdir()
        evidence: dict[str, object] = {
            "version": version,
            "wheel": {"file": wheel.name, "sha256": _sha256(wheel)},
            "sdist": {"file": sdist.name, "sha256": _sha256(sdist)},
        }
        if extra is not None:
            python = _environment(work / f"{extra}-env", f"{wheel}[{extra}]")
            smoke = CLAUDE_SMOKE if extra == "claude" else CODEX_SMOKE
            evidence[f"{extra}_install"] = json.loads(_smoke(python, smoke, outside))
        else:
            core_python = _environment(work / "core-env", str(wheel))
            core = _smoke(core_python, f"MODULES = {CORE_MODULES!r}\n{CORE_SMOKE}", outside)
            service_python = _environment(work / "service-env", f"{wheel}[service]")
            service = _smoke(service_python, SERVICE_SMOKE, outside)
            evidence["core_only_install"] = json.loads(core)
            evidence["service_install_health"] = json.loads(service)
        print(json.dumps(evidence, indent=2))
        return 0
    finally:
        if keep:
            print(f"kept {work}", file=sys.stderr)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
