"""The example host runner's own tests (``examples/local_runner.py``, loaded by path; it is not
part of the package). These run real processes: the environment it builds, the temporary copy,
the process-group kill, the streamed output cap, keeping changes, and Ctrl-C."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from example_runner import PATH as EXAMPLE
from example_runner import module, runner

import slimx_agent
from slimx_agent.capabilities import command
from slimx_agent.capabilities.command import CommandRefused, CommandRequest, describe
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.mandate import Budgets, Mandate, ResourceScope


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("def app():\n    return 1\n", encoding="utf-8")
    (root / "README.md").write_text("# demo\nhello world\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    return root


def _allow_all(paths: Any) -> None:
    return None


def _request(*argv: str, **fields: Any) -> CommandRequest:
    return CommandRequest(argv=argv, shown=" ".join(argv), **fields)


def _python(code: str, **fields: Any) -> CommandRequest:
    return _request(sys.executable, "-c", code, **fields)


def test_the_example_says_what_it_is_and_attests_nothing():
    text = EXAMPLE.read_text(encoding="utf-8")
    assert "with no isolation" in text and "disposable environments only" in text
    assert runner().isolated is False
    assert module().make_runner(Path(".")).isolated is False


def test_the_unisolated_runner_refuses_to_exist_without_the_explicit_flag():
    for value in (False, None, "yes"):
        with pytest.raises(ValueError, match="no isolation"):
            module().UnisolatedLocalRunner(unisolated_host_commands=value)
    with pytest.raises(ValueError, match="positive"):
        runner(max_wall_seconds=0)


def test_commands_get_a_minimal_environment_never_the_parents(ws, monkeypatch):
    monkeypatch.setenv("SLIMX_TEST_PARENT_ONLY", "leaked")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-parent-credential-value")
    result = runner(path="/usr/bin:/bin").run(
        Workspace(ws),
        _python(
            "import os, json; print(json.dumps(dict(os.environ)))",
            env={"GREETING": "hi"},
        ),
        writes_allowed=_allow_all,
    )
    assert result.exit_code == 0
    seen = json.loads(result.output)
    assert "SLIMX_TEST_PARENT_ONLY" not in seen and "OPENAI_API_KEY" not in seen
    assert seen["PATH"] == "/usr/bin:/bin" and seen["GREETING"] == "hi"
    assert seen["HOME"] != os.environ.get("HOME") and seen["HOME"].endswith("/home")
    assert set(seen) <= {
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONNOUSERSITE",
        "NO_COLOR",
        "GREETING",
    }


@pytest.mark.parametrize(
    "name",
    [
        "LD_PRELOAD",
        "DYLD_INSERT_LIBRARIES",
        "PATH",
        "PYTHONPATH",
        "OPENAI_API_KEY",
        "GITHUB_TOKEN",
        "my_secret",
        "BASH_ENV",
        "GIT_CONFIG_COUNT",
        "AWS_SESSION_TOKEN",
    ],
)
def test_credential_and_loader_variables_are_refused_before_anything_runs(ws, name):
    assert module().forbidden_variable(name)
    with pytest.raises(CommandRefused, match=name):
        runner().run(Workspace(ws), _python("print(1)", env={name: "x"}), writes_allowed=_allow_all)


def test_ordinary_variables_are_allowed():
    forbidden = module().forbidden_variable
    assert not forbidden("GREETING") and not forbidden("CI")


def test_the_working_directory_is_inside_the_workspace_copy(ws, tmp_path):
    local = runner()
    result = local.run(
        Workspace(ws),
        _python("import os; print(os.getcwd())", cwd="src"),
        writes_allowed=_allow_all,
    )
    assert result.output.strip().endswith("/workspace/src")
    assert not result.output.strip().startswith(str(ws))
    with pytest.raises(CommandRefused, match="not a directory"):
        local.run(Workspace(ws), _python("1", cwd="missing"), writes_allowed=_allow_all)
    (ws / "out").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(CommandRefused, match="not a directory"):
        local.run(Workspace(ws), _python("1", cwd="out"), writes_allowed=_allow_all)


def test_a_command_that_overruns_its_wall_time_is_killed_with_its_children(ws):
    started = time.monotonic()
    result = runner(max_wall_seconds=1).run(
        Workspace(ws),
        _request("/bin/sh", "-c", "sleep 30 & sleep 30", wall_seconds=30),
        writes_allowed=_allow_all,
    )
    assert result.timed_out and result.exit_code is None
    assert time.monotonic() - started < 15


def test_output_is_capped_head_and_tail(ws):
    result = runner(output_bytes=2048).run(
        Workspace(ws),
        _python("print('A' * 5000 + 'MIDDLE' + 'Z' * 5000)"),
        writes_allowed=_allow_all,
    )
    assert result.output_bytes > 10_000 and "bytes of output omitted" in result.output
    assert "MIDDLE" not in result.output and result.output.startswith("A")
    assert result.output.rstrip().endswith("Z")


def test_output_is_capped_while_it_streams(ws):
    flood = runner(output_bytes=4096, max_output_bytes=200_000)
    started = time.monotonic()
    result = flood.run(
        Workspace(ws),
        CommandRequest(
            argv=(sys.executable, "-c", "import sys\nwhile True: sys.stdout.write('x' * 65536)"),
            shown="python -c flood",
            wall_seconds=60,
        ),
        writes_allowed=_allow_all,
    )
    assert result.output_overflow and result.exit_code is None
    assert time.monotonic() - started < 30
    assert 200_000 <= result.output_bytes < 2_000_000 and len(result.output) < 8_000


def test_a_command_that_exits_leaving_a_silent_child_returns_promptly(ws):
    started = time.monotonic()
    result = runner().run(
        Workspace(ws),
        CommandRequest(argv=("/bin/sh", "-c", "sleep 30 & echo started"), shown="sh"),
        writes_allowed=_allow_all,
    )
    assert result.exit_code == 0 and result.output.strip() == "started"
    assert time.monotonic() - started < 15 and not result.output_overflow


def test_changes_are_discarded_without_apply_and_kept_with_it_when_allowed(ws):
    local = runner()
    write = "open('src/new.py', 'w').write('x = 1\\n'); import os; os.remove('README.md')"
    discarded = local.run(Workspace(ws), _python(write), writes_allowed=_allow_all)
    assert discarded.changed == ("src/new.py",) and discarded.deleted == ("README.md",)
    assert not discarded.applied and not (ws / "src/new.py").exists()
    assert (ws / "README.md").exists()
    kept = local.run(Workspace(ws), _python(write, apply=True), writes_allowed=_allow_all)
    assert kept.applied and (ws / "src/new.py").read_text() == "x = 1\n"
    assert not (ws / "README.md").exists()


def test_changes_the_mandate_does_not_allow_are_not_kept(ws):
    mandate = Mandate(
        brief_digest="sha256:b",
        actor="member",
        auto_level=None,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",), protected_paths=("**/.git",)),
        budgets=Budgets(),
    )
    result = runner().run(
        Workspace(ws),
        _python(
            "open('.git/config', 'a').write('evil'); open('ok.txt', 'w').write('x')", apply=True
        ),
        writes_allowed=mandate.write_verdict,
    )
    assert not result.applied and ".git/config" in result.not_applied
    assert "protected_path" in result.not_applied
    assert (ws / ".git/config").read_text() == "[core]\n" and not (ws / "ok.txt").exists()


def test_a_command_s_kept_change_never_rewrites_a_hard_linked_file_in_place(ws, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    os.link(outside, ws / "linked.txt")
    result = runner().run(
        Workspace(ws),
        _python("open('linked.txt', 'w').write('inside')", apply=True),
        writes_allowed=_allow_all,
    )
    assert result.applied and (ws / "linked.txt").read_text() == "inside"
    assert outside.read_text(encoding="utf-8") == "outside"


def test_links_special_files_and_timeouts_are_never_kept(ws):
    local = runner(max_wall_seconds=1)
    linked = local.run(
        Workspace(ws),
        _python("import os; os.symlink('/etc/passwd', 'pw')", apply=True),
        writes_allowed=_allow_all,
    )
    assert not linked.applied and "links or special files" in linked.not_applied
    assert not (ws / "pw").exists()
    slow = local.run(
        Workspace(ws),
        _python("open('late.txt', 'w').write('x'); import time; time.sleep(30)", apply=True),
        writes_allowed=_allow_all,
    )
    assert slow.timed_out and "timed out" in slow.not_applied and not (ws / "late.txt").exists()


def test_a_failure_while_keeping_changes_is_reported_not_hidden(ws, monkeypatch):
    calls = {"n": 0}
    real = Workspace.write

    def flaky(self: Workspace, relative: str, data: bytes, **options: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real(self, relative, data, **options)

    monkeypatch.setattr(Workspace, "write", flaky)
    result = runner().run(
        Workspace(ws),
        _python("open('a.txt', 'w').write('a'); open('b.txt', 'w').write('b')", apply=True),
        writes_allowed=_allow_all,
    )
    assert not result.applied
    assert "stopped after 1 of 2 files: disk full" in result.not_applied
    # One file was kept before keeping stopped: the report cannot list what the workspace
    # holds now, and says so.
    assert not result.changes_listed


def test_writes_that_bypass_the_copy_are_reported(ws):
    result = runner().run(
        Workspace(ws),
        _python(f"open({str(ws / 'direct.txt')!r}, 'w').write('x')"),
        writes_allowed=_allow_all,
    )
    assert result.direct_changes == ("direct.txt",)
    assert result.changes_listed  # the report is complete: one direct change
    assert "outside its copy: direct.txt" in describe(_python("x"), result)


def test_a_command_that_kept_nothing_reports_a_complete_empty_change_list(ws):
    result = runner().run(Workspace(ws), _python("print('hi')"), writes_allowed=_allow_all)
    assert result.changes_listed and not result.applied
    assert (result.changed, result.deleted, result.direct_changes) == ((), (), ())


def test_changes_its_bounded_snapshot_cannot_cover_are_reported_as_not_listed(ws):
    many = "for n in range(40):\n    open(f'f{n}.txt', 'w').write('x')\n"
    local = runner(max_files=10)
    result = local.run(Workspace(ws), _python(many, apply=True), writes_allowed=_allow_all)
    assert not result.changes_listed and not result.applied
    assert "could not all be listed" in result.not_applied
    assert not (ws / "f0.txt").exists()  # nothing was kept


def test_every_entry_counts_against_the_snapshot_bound_not_only_regular_files(ws):
    # The fixture holds three files and two directories. Twelve empty directories more take a
    # bound of ten entries past its limit although the regular files alone would fit.
    for n in range(12):
        (ws / f"empty{n}").mkdir()
    with pytest.raises(CommandRefused, match="too large"):
        runner(max_files=10).run(Workspace(ws), _python("1"), writes_allowed=_allow_all)


@pytest.mark.parametrize(
    "made",
    [
        "import os\nfor n in range(40):\n    os.symlink('README.md', f'link{n}')\n",
        "import os\nfor n in range(40):\n    os.mkdir(f'dir{n}')\n",
    ],
    ids=["links", "directories"],
)
def test_entries_that_are_not_files_past_the_bound_leave_the_report_incomplete(ws, made):
    # Forty links or forty empty directories made in the copy: more entries than the snapshot
    # after the command may hold (twice the bound), so nothing is listed and nothing is kept.
    result = runner(max_files=10).run(
        Workspace(ws), _python(made, apply=True), writes_allowed=_allow_all
    )
    assert not result.changes_listed and not result.applied
    assert (result.changed, result.deleted) == ((), ())
    assert not (ws / "link0").exists() and not (ws / "dir0").exists()


def test_special_files_are_never_copied_or_kept(ws):
    made = runner().run(
        Workspace(ws),
        _python("import os; os.mkfifo('pipe')", apply=True),
        writes_allowed=_allow_all,
    )
    assert not made.applied and "special files (pipe)" in made.not_applied
    os.mkfifo(ws / "pipe")
    with pytest.raises(CommandRefused, match="could not be copied"):
        runner().run(Workspace(ws), _python("1"), writes_allowed=_allow_all)


def test_a_command_that_cannot_start_or_a_workspace_too_large_is_refused(ws):
    with pytest.raises(CommandRefused, match="cannot start"):
        runner().run(Workspace(ws), _request("/nonexistent/tool"), writes_allowed=_allow_all)
    with pytest.raises(CommandRefused, match="too large"):
        runner(max_files=1).run(Workspace(ws), _python("1"), writes_allowed=_allow_all)


def test_sigint_ends_the_command_s_process_group_and_settles_the_step(tmp_path, monkeypatch):
    # The runner runs in a worker thread; the person's Ctrl-C reaches the waiting main thread,
    # and the pack asks the runner to stop (its interrupt()).
    example = module()
    pid_file = tmp_path / "pid"
    real_wait = command._wait
    waits: list[float] = []

    def interrupted_wait(done: Any, seconds: float) -> bool:
        waits.append(seconds)
        if len(waits) == 1:
            for _ in range(500):  # until the command has started
                if pid_file.exists() and pid_file.read_text():
                    break
                time.sleep(0.01)
            raise KeyboardInterrupt
        return bool(real_wait(done, seconds))

    monkeypatch.setattr(command, "_wait", interrupted_wait)
    root = tmp_path / "w"
    root.mkdir()
    local = runner()
    script = (
        f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    )
    request = CommandRequest(argv=("python", "-c", script), shown="python -c ...")
    with pytest.raises(example.CommandInterrupted, match="process group was ended"):
        command.run_bounded(local, Workspace(root), request, lambda paths: None)
    assert local.interrupted and waits[1] == command.INTERRUPT_GRACE_SECONDS
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


# --------------------------------------------------------------------------- the host process

PEEK = r"""
import importlib.util, json, os, sys
from pathlib import Path
from slimx_agent.capabilities.command import CommandRequest, make_process_undumpable
from slimx_agent.capabilities.workspace import Workspace

spec = importlib.util.spec_from_file_location("local_runner", sys.argv[3])
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)
protected = sys.argv[2] == "protected"
if protected:
    assert make_process_undumpable()
root = Path(sys.argv[1])
(root / "peek.py").write_text(
    "import os\n"
    "try:\n"
    "    print(open(f'/proc/{os.getppid()}/environ', 'rb').read().decode('latin-1'))\n"
    "except OSError as exc:\n"
    "    print('refused', exc.errno)\n"
)
result = example.UnisolatedLocalRunner(unisolated_host_commands=True).run(
    Workspace(root),
    CommandRequest(argv=(sys.executable, "peek.py"), shown="python peek.py"),
    writes_allowed=lambda paths: None,
)
print(json.dumps({"output": result.output}))
"""


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or os.geteuid() == 0,
    reason="needs Linux /proc and a non-root user",
)
def test_a_command_cannot_read_the_host_process_environment_once_undumpable(tmp_path):
    module()  # skipped with the example excluded
    script = tmp_path / "peek_host.py"
    script.write_text(PEEK)
    package = Path(slimx_agent.__file__).resolve().parents[1]
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(package),
        # What a provider key in the host process's environment looks like.
        "SLIMX_TEST_PROVIDER_KEY": "sk-test-provider-key-do-not-leak",
    }

    def output(mode: str) -> str:
        root = tmp_path / mode
        root.mkdir()
        done = subprocess.run(
            [sys.executable, str(script), str(root), mode, str(EXAMPLE)],
            env={**env, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return str(json.loads(done.stdout.strip().splitlines()[-1])["output"])

    # Without the protection the risk is real: the host's environment is readable.
    assert "sk-test-provider-key-do-not-leak" in output("plain")
    protected = output("protected")
    assert "sk-test-provider-key-do-not-leak" not in protected and "refused" in protected
