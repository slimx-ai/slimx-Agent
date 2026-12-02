"""Release identity: one version everywhere, and meaningful negative evidence for each gate.

The distribution build/install proof itself runs as a CI step (``scripts/verify_distribution.py``)
because it needs fresh virtual environments; its inspection logic is tested here against
deliberately broken synthetic artifacts.
"""

from __future__ import annotations

import importlib.util
import io
import json
import zipfile
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

import slimx_agent

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_version = _script("check_version")
check_coverage = _script("check_coverage")
verify_distribution = _script("verify_distribution")


def test_every_version_representation_agrees_in_this_checkout():
    from slimx_agent.service import create_app

    health = TestClient(create_app()).get("/health").json()["version"]
    assert check_version.problems(installed=version("slimx-agent"), health=health) == []
    assert health == slimx_agent.__version__ == check_version.source_version()


def test_the_typing_marker_ships_with_the_package():
    assert (Path(slimx_agent.__file__).parent / "py.typed").is_file()


def _synthetic_repo(tmp_path: Path, *, version_literal: str = "1.2.3") -> Path:
    (tmp_path / "slimx_agent").mkdir()
    (tmp_path / "slimx_agent" / "__init__.py").write_text(f'__version__ = "{version_literal}"\n')
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "slimx-agent"\ndynamic = ["version"]\n'
        '[tool.setuptools.dynamic]\nversion = { attr = "slimx_agent.__version__" }\n'
    )
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## 1.2.3 — candidate\n\n## 1.2.2\n")
    return tmp_path


def test_the_version_checker_accepts_a_coherent_repository(tmp_path):
    repo = _synthetic_repo(tmp_path)
    assert check_version.problems(repo, installed="1.2.3", health="1.2.3") == []


@pytest.mark.parametrize(
    ("mutate", "installed", "health", "needle"),
    [
        (
            lambda repo: (repo / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n'),
            None,
            None,
            "static",
        ),
        (lambda repo: (repo / "CHANGELOG.md").write_text("## 1.2.2\n"), None, None, "CHANGELOG"),
        (
            lambda repo: (repo / "CHANGELOG.md").write_text("no headings\n"),
            None,
            None,
            "no '## <version>'",
        ),
        (lambda repo: None, "1.2.2", None, "installed distribution metadata"),
        (lambda repo: None, None, "0.19.0", "/health"),
        (
            lambda repo: (repo / "pyproject.toml").write_text(
                '[project]\ndynamic = ["version"]\n[tool.setuptools.dynamic]\n'
                'version = { attr = "slimx_agent.version.VERSION" }\n'
            ),
            None,
            None,
            "attr",
        ),
    ],
)
def test_the_version_checker_names_each_disagreement(tmp_path, mutate, installed, health, needle):
    repo = _synthetic_repo(tmp_path)
    mutate(repo)
    found = check_version.problems(repo, installed=installed, health=health)
    assert found and any(needle in problem for problem in found), found


def test_the_version_checker_refuses_a_non_literal_or_malformed_version(tmp_path):
    repo = _synthetic_repo(tmp_path, version_literal="v1")
    (repo / "CHANGELOG.md").write_text("## v1\n")
    assert any("plain release version" in problem for problem in check_version.problems(repo))
    (repo / "slimx_agent" / "__init__.py").write_text("__version__ = compute()\n")
    with pytest.raises(ValueError, match="literal __version__"):
        check_version.source_version(repo)


def _report(total: float, **modules: float) -> dict:
    return {
        "totals": {"percent_covered": total},
        "files": {
            path: {"summary": {"percent_covered": modules.get(Path(path).stem, 100.0)}}
            for path in check_coverage.MODULE_FLOORS
        },
    }


def test_the_coverage_gate_passes_a_report_at_its_floors():
    assert check_coverage.failures(_report(100.0)) == []


def test_the_coverage_gate_names_each_missed_floor():
    found = check_coverage.failures(_report(80.0, engine=50.0, http_tools=99.0))
    assert any("total coverage" in line for line in found)
    assert any("engine.py" in line for line in found)
    assert any("http_tools.py" in line for line in found)
    report = _report(100.0)
    del report["files"]["slimx_agent/service.py"]
    assert check_coverage.failures(report) == [
        "slimx_agent/service.py is missing from the coverage report"
    ]


ADAPTER = "slimx_agent/adapters/claude_code.py"


def _counted(covered: int, statements: int, covered_branches: int, branches: int) -> dict:
    return {
        "percent_covered": 100.0 * (covered + covered_branches) / (statements + branches),
        "covered_lines": covered,
        "num_statements": statements,
        "covered_branches": covered_branches,
        "num_branches": branches,
    }


def test_an_extras_module_is_left_out_of_the_main_total_and_checked_in_its_own_job():
    """Where the SDK is not installed the adapter is measured but its tests do not run: the main
    gate subtracts it from the total, and only ``--extra claude`` checks its floor."""
    assert check_coverage.EXTRA_FLOORS == {
        "claude": {ADAPTER: 96.0},
        "codex": {"slimx_agent/adapters/codex.py": 96.0},
    }
    assert ADAPTER not in check_coverage.MODULE_FLOORS
    report = _report(0.0)
    report["totals"] = _counted(900, 1000, 90, 100)  # 90.00% with the adapter counted
    report["files"][ADAPTER] = {"summary": _counted(0, 50, 0, 10)}
    assert check_coverage.total_without(report, []) == pytest.approx(90.0)
    assert check_coverage.total_without(report, [ADAPTER]) == pytest.approx(100 * 990 / 1040)
    assert check_coverage.failures(report) == []  # 95.19% without the untested adapter
    assert check_coverage.failures(report, extra="claude") == [
        f"{ADAPTER} coverage 0.00% is below its 96.00% floor"
    ]
    report["files"][ADAPTER]["summary"]["percent_covered"] = 97.0
    assert check_coverage.failures(report, extra="claude") == []
    del report["files"][ADAPTER]
    assert check_coverage.failures(report, extra="claude") == [
        f"{ADAPTER} is missing from the coverage report"
    ]
    assert check_coverage.failures(report, extra="unknown") == [
        "no coverage floors are declared for the extra 'unknown'"
    ]
    only = {"totals": _counted(5, 5, 0, 0), "files": {ADAPTER: {"summary": _counted(5, 5, 0, 0)}}}
    assert check_coverage.total_without(only, [ADAPTER]) == 100.0


def test_the_coverage_gate_command_line(tmp_path, capsys):
    report = _report(100.0)
    report["totals"] = _counted(990, 1000, 0, 0)
    report["files"][ADAPTER] = {"summary": _counted(49, 50, 0, 0)}  # 98%
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps(report))
    assert check_coverage.main(["check_coverage.py", str(path)]) == 0
    assert "99.05% total" in capsys.readouterr().out
    assert check_coverage.main(["check_coverage.py", str(path), "--extra", "claude"]) == 0
    assert "for the claude extra" in capsys.readouterr().out
    assert check_coverage.main(["check_coverage.py"]) == 2
    report["files"][ADAPTER] = {"summary": _counted(25, 50, 0, 0)}  # 50%
    path.write_text(json.dumps(report))
    assert check_coverage.main(["check_coverage.py", str(path), "--extra", "claude"]) == 1


def test_the_distribution_check_refuses_unknown_extras(capsys):
    assert verify_distribution.main(["--extra", "unknown"]) == 2
    assert verify_distribution.main(["--bogus"]) == 2
    assert "usage" in capsys.readouterr().err


def _wheel(
    tmp_path: Path,
    *,
    version: str = "1.2.3",
    drop: tuple[str, ...] = (),
    add: dict[str, str] | None = None,
) -> Path:
    dist_info = "slimx_agent-1.2.3.dist-info"
    files = {
        "slimx_agent/__init__.py": "",
        "slimx_agent/engine.py": "",
        "slimx_agent/py.typed": "",
        f"{dist_info}/licenses/LICENSE": "MIT",
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.4\nName: slimx-agent\nVersion: {version}\n"
            "License-Expression: MIT\nRequires-Dist: pydantic>=2.7\n"
            'Requires-Dist: fastapi>=0.111; extra == "service"\n'
            'Requires-Dist: uvicorn>=0.30; extra == "service"\n'
            'Requires-Dist: httpx>=0.27; extra == "service"\n'
            'Requires-Dist: slimx>=1.7.2; extra == "slimx"\n'
            'Requires-Dist: claude-agent-sdk<0.3,>=0.2.189; extra == "claude"\n'
            'Requires-Dist: claude-agent-sdk==0.2.189; extra == "claude-test"\n'
            'Requires-Dist: openai-codex==0.173.0; extra == "codex"\n'
        ),
        f"{dist_info}/entry_points.txt": (
            "[console_scripts]\nslimx-agent = slimx_agent.reference.cli:main\n"
        ),
        **(add or {}),
    }
    path = tmp_path / "slimx_agent-1.2.3-py3-none-any.whl"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            if name not in drop:
                archive.writestr(name, content)
    path.write_bytes(buffer.getvalue())
    return path


MODULES = {"__init__.py", "engine.py"}


def test_the_wheel_inspection_accepts_a_complete_wheel(tmp_path):
    assert verify_distribution.wheel_problems(_wheel(tmp_path), "1.2.3", MODULES) == []


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"drop": ("slimx_agent/py.typed",)}, "py.typed"),
        ({"drop": ("slimx_agent-1.2.3.dist-info/licenses/LICENSE",)}, "LICENSE"),
        ({"drop": ("slimx_agent/engine.py",)}, "missing slimx_agent/engine.py"),
        ({"version": "1.2.2"}, "metadata version"),
        ({"add": {"tests/test_x.py": ""}}, "non-package path"),
        ({"add": {"examples/local_runner.py": ""}}, "the example runner"),
        ({"add": {"slimx_agent/local_runner.py": ""}}, "the example runner"),
        ({"drop": ("slimx_agent-1.2.3.dist-info/entry_points.txt",)}, "console script"),
    ],
)
def test_the_wheel_inspection_names_each_defect(tmp_path, kwargs, needle):
    found = verify_distribution.wheel_problems(_wheel(tmp_path, **kwargs), "1.2.3", MODULES)
    assert any(needle in problem for problem in found), found


def test_the_wheel_inspection_refuses_service_dependencies_outside_the_extra(tmp_path):
    dist_info = "slimx_agent-1.2.3.dist-info"
    wheel = _wheel(
        tmp_path,
        add={
            f"{dist_info}/METADATA": (
                "Metadata-Version: 2.4\nName: slimx-agent\nVersion: 1.2.3\n"
                "License-Expression: MIT\nRequires-Dist: pydantic>=2.7\n"
                "Requires-Dist: fastapi>=0.111\n"
            )
        },
    )
    found = verify_distribution.wheel_problems(wheel, "1.2.3", MODULES)
    assert any("fastapi is not confined" in problem for problem in found)
    # The same metadata never declares the model adapter's library or the Claude Agent SDK.
    assert any("slimx is not declared by" in problem for problem in found)
    assert any("not declared by the claude extra" in problem for problem in found)


def test_the_wheel_inspection_refuses_the_model_library_outside_its_extra(tmp_path):
    dist_info = "slimx_agent-1.2.3.dist-info"
    metadata = (
        "Metadata-Version: 2.4\nName: slimx-agent\nVersion: 1.2.3\n"
        "License-Expression: MIT\nRequires-Dist: pydantic>=2.7\n"
        'Requires-Dist: fastapi>=0.111; extra == "service"\n'
        'Requires-Dist: uvicorn>=0.30; extra == "service"\n'
        'Requires-Dist: httpx>=0.27; extra == "service"\n'
        'Requires-Dist: claude-agent-sdk>=0.2.189; extra == "claude"\n'
        'Requires-Dist: openai-codex==0.173.0; extra == "codex"\n'
        "Requires-Dist: slimx>=1.7.2\n"
    )
    wheel = _wheel(tmp_path, add={f"{dist_info}/METADATA": metadata})
    found = verify_distribution.wheel_problems(wheel, "1.2.3", MODULES)
    assert found == ["slimx is not declared by, and confined to, the slimx extra"]


def test_the_wheel_inspection_refuses_the_claude_sdk_outside_its_extra(tmp_path):
    dist_info = "slimx_agent-1.2.3.dist-info"
    wheel = _wheel(
        tmp_path,
        add={
            f"{dist_info}/METADATA": (
                "Metadata-Version: 2.4\nName: slimx-agent\nVersion: 1.2.3\n"
                "License-Expression: MIT\nRequires-Dist: pydantic>=2.7\n"
                'Requires-Dist: fastapi>=0.111; extra == "service"\n'
                'Requires-Dist: uvicorn>=0.30; extra == "service"\n'
                'Requires-Dist: httpx>=0.27; extra == "service"\n'
                'Requires-Dist: slimx>=1.7.2; extra == "slimx"\n'
                'Requires-Dist: claude-agent-sdk>=0.2.189; extra == "claude"\n'
                'Requires-Dist: openai-codex==0.173.0; extra == "codex"\n'
                "Requires-Dist: claude-agent-sdk>=0.2.189\n"
            )
        },
    )
    found = verify_distribution.wheel_problems(wheel, "1.2.3", MODULES)
    assert found == ["claude-agent-sdk is not confined to an extra (core would need it)"]


def test_source_modules_include_subpackages():
    modules = verify_distribution.source_modules()
    assert {"delegation.py", "adapters/__init__.py", "adapters/claude_code.py"} <= modules


@pytest.mark.parametrize(
    "replacement, message",
    [
        ("", "openai-codex is not declared by the codex extra"),
        (
            'Requires-Dist: openai-codex==0.173.0; extra == "codex"\nRequires-Dist: openai-codex==0.173.0\n',
            "openai-codex is not confined to an extra (core would need it)",
        ),
    ],
)
def test_codex_distribution_dependency_stays_optional(tmp_path, replacement, message):
    wheel = _wheel(tmp_path)
    metadata_path = "slimx_agent-1.2.3.dist-info/METADATA"
    with zipfile.ZipFile(wheel) as archive:
        metadata = archive.read(metadata_path).decode()
    metadata = metadata.replace(
        'Requires-Dist: openai-codex==0.173.0; extra == "codex"\n', replacement
    )
    wheel = _wheel(tmp_path, add={metadata_path: metadata})
    assert verify_distribution.wheel_problems(wheel, "1.2.3", {"engine.py"}) == [message]
