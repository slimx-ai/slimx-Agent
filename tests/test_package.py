"""The portable core stays dependency-light, coherent, and framework-free."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import re
import sys
import uuid
from pathlib import Path

import pytest

import slimx_agent
from slimx_agent import (
    ALLOWED_STEP_TYPES,
    EVENT_TYPES,
    GRANTABLE_TOOLS,
    AgentRunContext,
    StepExecutionError,
    StepNotApplicable,
    ToolRegistry,
)
from slimx_agent.planning import (
    PlanValidationError,
    build_planner_prompt,
    repair_plan_data,
    validate_plan,
)


def test_contracts_vocabulary_is_coherent():
    assert "model_call" in ALLOWED_STEP_TYPES
    assert "spawn_run" in ALLOWED_STEP_TYPES and "join_runs" in ALLOWED_STEP_TYPES
    assert "mcp_call" in ALLOWED_STEP_TYPES
    assert set(GRANTABLE_TOOLS) == {
        "web_search",
        "code_read",
        "code_write",
        "spawn_agents",
        "mcp_tools",
        "evidence_write",
        "netops_read",
        "netops_write",
        "plugin_tools",
        "data_read",
    }
    assert "netops_collect" in ALLOWED_STEP_TYPES
    assert {"netops_apply", "netops_auto_apply"} <= set(ALLOWED_STEP_TYPES)
    assert {
        "propose_patch",
        "apply_patch_sandbox",
        "run_check",
        "package_patch",
        "stage_files",
        "review_patch",
    } <= set(ALLOWED_STEP_TYPES)
    assert "research_iterate" in ALLOWED_STEP_TYPES
    assert {"data_catalog", "data_query", "analyze_data"} <= set(ALLOWED_STEP_TYPES)
    assert len(EVENT_TYPES) == len(set(EVENT_TYPES)) == 39


def test_code_build_steps_are_a_graduated_patch_loop():
    """Code Builder: propose is model-only (auto_safe, code_read); apply/run_check mutate/execute
    the sandbox (review_recommended, code_write); package bundles the diff (auto_safe, code_write)."""
    from slimx_agent import policies
    from slimx_agent.contracts import CODE_BUILD_STEP_TYPES

    assert CODE_BUILD_STEP_TYPES == (
        "propose_patch",
        "apply_patch_sandbox",
        "run_check",
        "package_patch",
        "stage_files",
        "review_patch",
    )

    def tier(step_type: str) -> str:
        step = type("Step", (), {"type": step_type, "requires_approval": False})()
        return policies.classify_step(step)[0]

    assert tier("propose_patch") == policies.AUTO_SAFE
    assert tier("apply_patch_sandbox") == policies.REVIEW_RECOMMENDED
    assert tier("run_check") == policies.REVIEW_RECOMMENDED
    assert tier("package_patch") == policies.AUTO_SAFE

    assert policies.required_grant("propose_patch") == "code_read"
    for step_type in ("apply_patch_sandbox", "run_check", "package_patch"):
        assert policies.required_grant(step_type) == "code_write"
    assert policies.CAPABILITY_BY_TYPE["propose_patch"] == policies.MODEL
    assert policies.CAPABILITY_BY_TYPE["apply_patch_sandbox"] == policies.WRITE
    # code_write is a real, labeled grant.
    assert "code_write" in policies.GRANT_LABELS


def test_netops_collect_is_grant_gated_review_recommended_read():
    """netops_collect: a READ-class step, opt-in via the ``netops_read`` grant, and
    review_recommended (NOT hard-gated) so a read-only investigation runs to completion under
    Auto-complete rather than stopping on every device read."""
    from slimx_agent import policies
    from slimx_agent.contracts import NETOPS_STEP_TYPES

    assert NETOPS_STEP_TYPES == ("netops_collect",)
    step = type("Step", (), {"type": "netops_collect", "requires_approval": False})()
    tier, _reason = policies.classify_step(step)
    assert tier == policies.REVIEW_RECOMMENDED
    assert policies.CAPABILITY_BY_TYPE["netops_collect"] == policies.READ
    assert policies.required_grant("netops_collect") == "netops_read"
    ungranted = type("Run", (), {"allowed_tools_json": []})()
    granted = type("Run", (), {"allowed_tools_json": ["netops_read"]})()
    assert policies.permission_block_reason(step, ungranted) is not None
    assert policies.permission_block_reason(step, granted) is None
    # Under Auto-complete a review_recommended step does not stop; under manual it does.
    assert policies.requires_stop("auto_complete", tier, False) is False
    assert policies.requires_stop("manual", tier, False) is True


def test_netops_write_steps_are_grant_gated_and_never_planner_advertised():
    """netops_apply (Mode 4) hard-gates every change; netops_auto_apply (Mode 5) is
    review_recommended. Both are WRITE-class, need the netops_write grant, and are NEVER advertised
    to the planner (a device change must not be model-invented)."""
    from slimx_agent import policies
    from slimx_agent.contracts import NETOPS_WRITE_STEP_TYPES
    from slimx_agent.planning import build_planner_prompt

    assert NETOPS_WRITE_STEP_TYPES == ("netops_apply", "netops_auto_apply")
    for step_type in NETOPS_WRITE_STEP_TYPES:
        assert step_type in ALLOWED_STEP_TYPES
        assert policies.CAPABILITY_BY_TYPE[step_type] == policies.WRITE
        assert policies.required_grant(step_type) == "netops_write"
        # Never advertised, even with the grant.
        assert step_type not in build_planner_prompt("g", allowed_tools=["netops_write"])

    apply_step = type("Step", (), {"type": "netops_apply", "requires_approval": False})()
    tier, _ = policies.classify_step(apply_step)
    assert tier == policies.HARD_GATED
    assert policies.requires_stop("auto_complete", tier, False) is True  # hard gate always stops

    auto_step = type("Step", (), {"type": "netops_auto_apply", "requires_approval": False})()
    tier2, _ = policies.classify_step(auto_step)
    assert tier2 == policies.REVIEW_RECOMMENDED
    assert policies.requires_stop("auto_complete", tier2, False) is False  # Mode 5 can auto-run


def test_evidence_step_types_are_ungated_auto_safe_reads():
    """The project-evidence tools are always-on local reads: allowed, auto-safe, READ-class,
    and grant-free — the rag_retrieve/knowledge_retrieve risk profile, never web_search's."""
    from slimx_agent import policies
    from slimx_agent.contracts import EVIDENCE_STEP_TYPES

    assert EVIDENCE_STEP_TYPES == (
        "project_inventory",
        "evidence_query",
        "document_read",
        "conversation_search",
    )
    for step_type in EVIDENCE_STEP_TYPES:
        assert step_type in ALLOWED_STEP_TYPES
        step = type("Step", (), {"type": step_type, "requires_approval": False})()
        tier, _reason = policies.classify_step(step)
        assert tier == policies.AUTO_SAFE
        assert policies.CAPABILITY_BY_TYPE[step_type] == policies.READ
        assert policies.required_grant(step_type) is None


def test_task_read_step_type_is_ungated_auto_safe():
    """0.17.0: work_items_read — the task-layer sibling of the project-evidence reads: local,
    bounded, read-only over the project's own tasks, so no grant and auto-safe."""
    from slimx_agent import policies
    from slimx_agent.contracts import TASK_READ_STEP_TYPES

    assert TASK_READ_STEP_TYPES == ("work_items_read",)
    for step_type in TASK_READ_STEP_TYPES:
        assert step_type in ALLOWED_STEP_TYPES
        step = type("Step", (), {"type": step_type, "requires_approval": False})()
        tier, _reason = policies.classify_step(step)
        assert tier == policies.AUTO_SAFE
        assert policies.CAPABILITY_BY_TYPE[step_type] == policies.READ
        assert policies.required_grant(step_type) is None


def test_evidence_write_step_types_are_grant_gated_review_recommended():
    """Project-evidence writes: allowed, review-recommended (not hard-gated), and gated behind the
    ``evidence_write`` grant so the agent never mutates evidence unless the user opted in."""
    from slimx_agent import policies
    from slimx_agent.contracts import EVIDENCE_WRITE_STEP_TYPES

    assert EVIDENCE_WRITE_STEP_TYPES == ("create_note", "add_tag", "apply_annotations")
    for step_type in EVIDENCE_WRITE_STEP_TYPES:
        assert step_type in ALLOWED_STEP_TYPES
        step = type("Step", (), {"type": step_type, "requires_approval": False})()
        tier, _reason = policies.classify_step(step)
        assert tier == policies.REVIEW_RECOMMENDED
        assert policies.required_grant(step_type) == "evidence_write"
        # Ungranted run → blocked with an honest reason; granted run → permitted.
        ungranted = type("Run", (), {"allowed_tools_json": []})()
        granted = type("Run", (), {"allowed_tools_json": ["evidence_write"]})()
        assert policies.permission_block_reason(step, ungranted) is not None
        assert policies.permission_block_reason(step, granted) is None


def _module_level_nodes(body: list[ast.stmt]) -> list[ast.stmt]:
    """Module-level statements, including those inside a top-level ``try`` (an optional import
    guarded by ``except ImportError`` is still a module-level import)."""
    nodes: list[ast.stmt] = []
    for node in body:
        nodes.append(node)
        if isinstance(node, ast.Try):
            nodes.extend(_module_level_nodes(node.body))
    return nodes


def _source(module_name: str) -> str:
    """A package module's source, read from its file without executing the module, so the guard
    also checks an adapter whose optional dependency is not installed."""
    spec = importlib.util.find_spec(f"slimx_agent.{module_name}")
    assert spec is not None and spec.origin is not None, module_name
    return Path(spec.origin).read_text(encoding="utf-8")


def _module_level_imports(module_name: str, *, full: bool = False) -> set[str]:
    """Top-level package names imported at module level (lazy imports inside functions are
    deliberately excluded: host_client imports httpx only when it builds a real client).
    ``full`` keeps the whole dotted module name."""
    names: set[str] = set()
    for node in _module_level_nodes(ast.parse(_source(module_name)).body):
        if isinstance(node, ast.Import):
            names |= {alias.name if full else alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module if full else node.module.split(".")[0])
    return names


CORE_MODULES = (
    "source_text",
    "verification",
    "dependencies",
    "context",
    "actions",
    "contracts",
    "mandate",
    "objective",
    "http_objective",
    "tools",
    "runtime",
    "store",
    "policies",
    "engine",
    "host_client",
    "http_store",
    "http_tools",
    "delegation",
)


@pytest.mark.parametrize(
    ("module_name", "third_party"),
    [
        ("actions", set()),
        ("source_text", set()),
        ("verification", set()),
        ("dependencies", set()),
        ("context", set()),
        ("contracts", set()),
        ("mandate", set()),
        ("model", set()),
        ("objective", set()),
        ("native", set()),
        ("native.decider", set()),
        ("native.parse", set()),
        ("native.ports", set()),
        ("native.render", set()),
        ("capabilities", set()),
        ("capabilities.base", set()),
        ("capabilities.command", set()),
        ("capabilities.notes", set()),
        ("capabilities.workspace", set()),
        ("reference", set()),
        ("reference.cli", set()),
        ("reference.host", set()),
        ("reference.run", set()),
        ("reference.reservations", set()),
        ("reference.state", set()),
        ("reference.store", set()),
        # The model adapter imports its library only when used, so the module itself needs
        # nothing; the Claude Code adapter needs its SDK at import (below).
        ("adapters", set()),
        ("adapters.slimx_model", set()),
        ("http_objective", set()),
        ("tools", set()),
        ("runtime", set()),
        ("store", set()),
        ("policies", set()),
        ("engine", set()),
        ("host_client", set()),
        ("http_store", set()),
        ("http_tools", set()),
        ("delegation", set()),
        ("planner", set()),
        ("planner.build", set()),
        ("planner.check", {"pydantic"}),
        ("planner.contract", set()),
        ("planner.files", set()),
        ("planner.graph", set()),
        ("planner.prompt", set()),
        ("planner.references", set()),
        ("planner.review", set()),
        ("planner.schema", {"pydantic"}),
        ("planning", set()),
        ("service", {"fastapi", "pydantic"}),
        ("adapters.claude_code", {"claude_agent_sdk"}),
        ("adapters.codex", {"openai_codex"}),
    ],
)
def test_module_level_imports_stay_within_their_dependency_tier(module_name, third_party):
    """Core modules import only the standard library and this package, so every host can use
    the vocabulary, policies, and engine without the ``service`` extra. The allowlist is exact:
    a new module-level dependency anywhere must be a deliberate, reviewed change here."""
    allowed = set(sys.stdlib_module_names) | {"slimx_agent", "__future__"} | third_party
    imported = _module_level_imports(module_name)
    assert imported <= allowed, (module_name, imported - allowed)
    assert third_party <= imported, (module_name, third_party - imported)


# Modules that start processes, terminals or browsers, and the functions of os that do: none may
# appear anywhere in the package (AGENTS.md: "This package executes no command"). The scan is a
# guard against reintroducing a runner by accident, not a proof: it sees direct imports of these
# modules (aliased or not, or imported by a literal name through importlib.import_module or
# __import__) and direct uses of these os functions (through os, an alias of it, or such an
# import); a name computed at run time (getattr, ctypes) passes it.
EXECUTING_MODULES = frozenset(
    {"subprocess", "pty", "pexpect", "multiprocessing", "concurrent", "webbrowser"}
)
EXECUTING_OS = re.compile(r"^(system|popen|exec\w*|spawn\w*|posix_spawn\w*|fork\w*|startfile)$")
_FOLLOWED = ("os", "asyncio", "importlib")


def _execution_in(path: Path) -> list[str]:
    """Every place in one source file that could start a process (see above)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # What local names stand for: a followed module (import os as o) or an importer.
    modules = {name: name for name in _FOLLOWED}
    importers = {"__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(
                {alias.asname: alias.name for alias in node.names if alias.asname}
                if any(alias.name in _FOLLOWED for alias in node.names)
                else {}
            )
        elif isinstance(node, ast.ImportFrom) and node.module == "importlib":
            importers.update(
                alias.asname or alias.name for alias in node.names if alias.name == "import_module"
            )

    def imported(call: ast.AST) -> str | None:
        """The module a call imports by a literal name, if it is such a call."""
        if not isinstance(call, ast.Call) or not call.args:
            return None
        first, func = call.args[0], call.func
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
            return None
        if isinstance(func, ast.Name) and func.id in importers:
            return first.value
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "import_module"
            and isinstance(func.value, ast.Name)
            and modules.get(func.value.id) == "importlib"
        ):
            return first.value
        return None

    found: list[str] = []
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
            if node.module == "os":
                names += [f"os.{alias.name}" for alias in node.names]
            if node.module == "asyncio":
                names += [f"asyncio.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Call) and (module := imported(node)):
            names = [module]
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            names = [f"{modules.get(node.value.id, node.value.id)}.{node.attr}"]
        elif isinstance(node, ast.Attribute) and (module := imported(node.value)):
            names = [f"{module}.{node.attr}"]
        for name in names:
            root, _, attribute = name.partition(".")
            if (
                root in EXECUTING_MODULES
                or root == "os"
                and EXECUTING_OS.match(attribute)
                or root == "asyncio"
                and attribute.startswith("create_subprocess")
            ):
                found.append(f"{path.name}:{node.lineno}: {name}")
    return found


def test_the_package_executes_no_command():
    package = Path(slimx_agent.__file__).resolve().parent
    sources = sorted(package.rglob("*.py"))
    assert len(sources) > 30
    found = [place for path in sources for place in _execution_in(path)]
    assert found == [], found


def test_the_execution_scan_sees_what_it_must(tmp_path):
    sample = Path(__file__).resolve().parents[1] / "examples" / "local_runner.py"
    assert any("subprocess" in place for place in _execution_in(sample))
    for number, source in enumerate(
        (
            "import pty\n",
            "from os import execv\n",
            "import os\nos.system('x')\n",
            "import os\nos.posix_spawn('x', [], {})\n",
            "import asyncio\nasyncio.create_subprocess_exec('x')\n",
            "from concurrent.futures import ProcessPoolExecutor\n",
            # Round 6: aliases, imports by a literal name, and a browser.
            "import os as o\no.system('x')\n",
            "from os import system as s\ns('x')\n",
            "import importlib\nimportlib.import_module('subprocess').run(['x'])\n",
            "import importlib as il\nil.import_module('pty')\n",
            "from importlib import import_module as im\nim('multiprocessing')\n",
            "__import__('subprocess').run(['x'])\n",
            "__import__('os').execv('x', ['x'])\n",
            "import webbrowser\nwebbrowser.open('file:///x')\n",
        )
    ):
        probe = tmp_path / f"probe_{number}.py"
        probe.write_text(source, encoding="utf-8")
        assert _execution_in(probe), source
    for number, source in enumerate(
        (
            "import os\nos.replace('a', 'b')\n",
            "import os as o\no.replace('a', 'b')\n",
            "import importlib\nimportlib.import_module(name)\n",
            "__import__('json').dumps({})\n",
        )
    ):
        clean = tmp_path / f"clean_{number}.py"
        clean.write_text(source, encoding="utf-8")
        assert _execution_in(clean) == [], source


@pytest.mark.parametrize("module_name", CORE_MODULES)
def test_no_core_module_imports_an_adapter(module_name):
    """Adapters need their own extras: the core never imports them, at any level."""
    for node in ast.walk(ast.parse(_source(module_name))):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("slimx_agent.adapters"), module_name
        elif isinstance(node, ast.Import):
            assert not any(a.name.startswith("slimx_agent.adapters") for a in node.names)


def test_the_import_guard_sees_imports_inside_a_top_level_try():
    assert "claude_agent_sdk" in _module_level_imports("adapters.claude_code", full=True)


def test_the_adapter_refuses_to_import_without_its_extra_naming_it(monkeypatch):
    """Whether or not the SDK is installed here: with it unavailable, the adapter's import fails
    naming the extra to install, and the core still imports."""
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", None)  # None means "not importable"
    monkeypatch.delitem(sys.modules, "slimx_agent.adapters.claude_code", raising=False)
    with pytest.raises(ImportError, match=r"pip install 'slimx-agent\[claude\]'"):
        importlib.import_module("slimx_agent.adapters.claude_code")
    importlib.import_module("slimx_agent.delegation")


def test_no_agent_frameworks_anywhere():
    for module_name in ("contracts", "tools", "runtime", "planning", "planner.prompt"):
        module = __import__(f"slimx_agent.{module_name}", fromlist=[module_name])
        source = inspect.getsource(module).lower()
        for forbidden in ("langchain", "langgraph", "crewai", "autogen", "openai_agents"):
            assert forbidden not in source, (module_name, forbidden)


def test_tool_registry_dispatch_and_duplicate_rejection():
    registry = ToolRegistry()
    registry.register("model_call", lambda *args: {"ok": True})
    assert registry.resolve("model_call") is not None
    assert registry.resolve("unknown") is None
    with pytest.raises(ValueError):
        registry.register("model_call", lambda *args: None)


def test_step_errors_are_distinct():
    assert not issubclass(StepNotApplicable, StepExecutionError)
    assert issubclass(StepExecutionError, Exception)


def test_agent_run_context_defaults_empty():
    context = AgentRunContext()
    assert context.reference_text == ""
    assert context.manifest == []
    assert context.is_empty and not AgentRunContext("reference").is_empty


def test_unset_is_a_named_singleton_distinct_from_none():
    from slimx_agent.store import UNSET, UnsetType

    assert UNSET is UnsetType.UNSET
    assert UNSET is not None and repr(UNSET) == "UNSET"


def test_registry_reports_its_registered_step_types_in_order():
    registry = ToolRegistry()
    registry.register("model_call", lambda *args: {})
    registry.register("rag_retrieve", lambda *args: {})
    assert registry.step_types == ("model_call", "rag_retrieve")


def test_planning_validate_and_repair_roundtrip():
    raw = {
        "steps": [
            {"title": "", "type": "model_call", "instruction": "Analyze"},
            {"title": "Bogus", "type": "rm_rf"},  # unknown type → dropped by repair
        ],
        "assumptions": ["a"],
    }
    plan = validate_plan(repair_plan_data(raw))
    assert len(plan.steps) == 1
    assert plan.steps[0].type == "model_call"
    assert plan.steps[0].title  # repaired from instruction

    with pytest.raises(PlanValidationError):
        validate_plan({"steps": []})
    with pytest.raises(PlanValidationError):
        validate_plan({"steps": [{"title": "t", "type": "model_call"}]})  # no instruction


def test_planner_prompt_gates_tools_by_grant():
    bare = build_planner_prompt("Do the thing")
    assert "web_search" not in bare  # ungranted tools are never advertised
    granted = build_planner_prompt("Do the thing", allowed_tools=["web_search", "spawn_agents"])
    assert "web_search" in granted
    assert "spawn_run" in granted
    # mcp_call is NEVER advertised (structured params required).
    assert "mcp_call" not in granted
    # Evidence tools are always-on (grant-free), so they are always advertised …
    assert "evidence_query" in bare and "project_inventory" in bare and "document_read" in bare
    # … the host's project grounding is injected only when provided …
    assert "Risk" not in bare
    hinted = build_planner_prompt("Do the thing", evidence_hint="tags: Risk (3 highlights).")
    assert "tags: Risk (3 highlights)." in hinted
    # … and evidence WRITES are gated behind the evidence_write grant.
    assert "create_note" not in bare and "add_tag" not in bare
    writable = build_planner_prompt("Do the thing", allowed_tools=["evidence_write"])
    assert "create_note" in writable and "add_tag" in writable


def test_runtime_protocol_shape():
    from slimx_agent.runtime import AgentRuntime, RunProfile

    profile = RunProfile("ollama", "llama3.2", None)
    assert profile.provider == "ollama"
    # Protocol usable for isinstance checks on duck-typed implementations.
    assert hasattr(AgentRuntime, "plan_run")


def test_version_is_one_identity_across_source_and_installed_metadata():
    """The runtime ``__version__`` is the single maintained source; installed distribution
    metadata is derived from it at build time and must agree (tests/test_release_identity.py
    covers the wheel, health endpoint, and changelog)."""
    from importlib.metadata import version

    assert version("slimx-agent") == slimx_agent.__version__


def test_run_id_types_are_uuid_friendly():
    # The runtime protocol talks UUIDs; make sure nothing in the core assumes strings.
    assert isinstance(uuid.uuid4(), uuid.UUID)


def test_new_write_step_types_are_evidence_write_gated_review_points():
    """0.7.0: link_work_item (task link) and promote_to_knowledge (KB promotion) are additive
    project writes behind the reused evidence_write grant; conversation_search stays a free read."""
    from slimx_agent import policies
    from slimx_agent.contracts import KNOWLEDGE_WRITE_STEP_TYPES, TASK_STEP_TYPES

    assert TASK_STEP_TYPES == ("create_work_item", "link_work_item")
    assert KNOWLEDGE_WRITE_STEP_TYPES == ("promote_to_knowledge",)
    for step_type in (*TASK_STEP_TYPES, *KNOWLEDGE_WRITE_STEP_TYPES):
        assert step_type in ALLOWED_STEP_TYPES
        assert policies.required_grant(step_type) == "evidence_write"
        step = type("Step", (), {"type": step_type, "requires_approval": False})()
        tier, _reason = policies.classify_step(step)
        assert tier == policies.REVIEW_RECOMMENDED
    assert policies.required_grant("conversation_search") is None


def test_plugin_tool_is_hard_gated_behind_the_plugin_tools_grant():
    """0.8.0: ONE generic plugin_tool step executes many admin-installed plugin tools (the
    mcp_call design applied to local plugin code) — granted AND hard-gated, never auto-run."""
    from slimx_agent import policies
    from slimx_agent.contracts import GRANTABLE_TOOLS, PLUGIN_STEP_TYPES

    assert PLUGIN_STEP_TYPES == ("plugin_tool",)
    assert "plugin_tool" in ALLOWED_STEP_TYPES
    assert "plugin_tools" in GRANTABLE_TOOLS
    assert policies.required_grant("plugin_tool") == "plugin_tools"
    step = type("Step", (), {"type": "plugin_tool", "requires_approval": False})()
    tier, _reason = policies.classify_step(step)
    assert tier == policies.HARD_GATED  # every invocation stops for the user


def test_web_fetch_and_compose_report_vocabulary():
    """0.15: web_fetch = read-only external (web_search grant, hard-gated, pre-approvable);
    compose_report = auto-safe model-only deliverable work."""
    from slimx_agent import policies
    from slimx_agent.contracts import ALLOWED_STEP_TYPES

    assert "web_fetch" in ALLOWED_STEP_TYPES and "compose_report" in ALLOWED_STEP_TYPES

    def tier(step_type: str) -> str:
        step = type("Step", (), {"type": step_type, "requires_approval": False})()
        return policies.classify_step(step)[0]

    assert tier("web_fetch") == policies.HARD_GATED
    assert tier("compose_report") == policies.AUTO_SAFE
    assert "web_fetch" in policies.PREAPPROVABLE_STEP_TYPES
    assert policies.required_grant("web_fetch") == "web_search"
    assert policies.required_grant("compose_report") is None


def test_codex_import_requires_its_optional_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai_codex", None)
    monkeypatch.delitem(sys.modules, "slimx_agent.adapters.codex", raising=False)
    with pytest.raises(ImportError, match=r"slimx-agent\[codex\]"):
        importlib.import_module("slimx_agent.adapters.codex")
    importlib.import_module("slimx_agent.delegation")
