"""Final inspection bounds and synchronous callback dependencies, reproduced offline."""

import os
import threading

import pytest

from slimx_agent import delegation as d
from tests._fake_delegate import Call, FakeExternalAgent, Finish
from tests.test_delegation_quiescence import start


def test_callback_cannot_wait_on_adapter_still_inside_invoke(tmp_path):
    entered, release, callback_done = (threading.Event() for _ in range(3))
    holder, refusals = {}, []
    agent = FakeExternalAgent([Call("write", {}), Finish()])

    def handler(arguments):
        entered.set()
        assert release.wait(5)
        agent.session.emit(d.ProgressEvent("host work"))
        return "done"

    def on_event(record):
        if isinstance(record.event, d.ProgressEvent):
            try:
                holder["run"].wait()
            except d.DelegationError as exc:
                refusals.append(str(exc))
            callback_done.set()

    run, _workspace = start(tmp_path, agent, handler, on_event=on_event)
    holder["run"] = run
    assert entered.wait(5)
    release.set()
    completed = callback_done.wait(1)
    if not completed:  # Fail-before execution still releases the fake's dependent waiter.
        agent.session._finish(d.FAILED, summary="test cleanup after callback deadlock")
    agent.session.thread.join(5)
    assert not agent.session.thread.is_alive()
    assert completed and refusals == ["an event callback cannot wait before delegation settlement"]
    assert run.wait().result.status == d.COMPLETED


def test_byte_limit_counts_growth_after_listing(tmp_path, monkeypatch):
    path = tmp_path / "file"
    path.write_bytes(b"a")
    original = d._file_digest

    def grow(*args):
        assert args[1].st_size == 1
        path.write_bytes(b"a" * 4096)
        return original(*args)

    monkeypatch.setattr(d, "_file_digest", grow)
    snapshot = d.inspect_workspace(tmp_path, d.SnapshotLimits(max_bytes=1))
    assert not snapshot.complete
    assert "more than 1 bytes" in snapshot.incomplete


def test_entry_limit_bounds_enumeration_before_sorting(tmp_path, monkeypatch):
    for number in range(20):
        (tmp_path / f"file-{number:02}").write_text("x")
    original = os.scandir
    seen = []

    class CountListing:
        def __init__(self, path):
            self.listing = original(path)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.listing.close()

        def __iter__(self):
            for entry in self.listing:
                seen.append(entry.name)
                yield entry

    monkeypatch.setattr(d.os, "scandir", CountListing)
    snapshot = d.inspect_workspace(tmp_path, d.SnapshotLimits(max_entries=1))
    assert not snapshot.complete
    assert len(seen) == 2  # one allowed entry and one sentinel


@pytest.mark.parametrize("replacement", ["link", "directory", "ancestor_link"])
def test_root_replaced_after_precheck_is_rejected_before_hashing(
    tmp_path, monkeypatch, replacement
):
    agent = FakeExternalAgent([Finish()])
    run, workspace = start(tmp_path, agent, lambda _: "unused")
    assert agent.session.done.wait(5)
    other = tmp_path / "other"
    other.mkdir()
    (other / "outside").write_text("outside sentinel")
    identity, digest = d.directory_identity, d._file_digest
    hashed = []

    def swap(path):
        found = identity(path)
        if found == run._root_identity:
            workspace.rename(tmp_path / "moved")
            if replacement == "link":
                workspace.symlink_to(other, target_is_directory=True)
            elif replacement == "directory":
                other.rename(workspace)
            else:
                # The workspace name is unchanged through a newly linked parent.
                parent = workspace.parent
                moved_parent = parent.with_name(parent.name + "-moved")
                parent.rename(moved_parent)
                parent.symlink_to(moved_parent, target_is_directory=True)
                (parent / "other").rename(workspace)
        return found

    def record(*args):
        hashed.append(args[0])
        return digest(*args)

    monkeypatch.setattr(d, "directory_identity", swap)
    monkeypatch.setattr(d, "_file_digest", record)
    outcome = run.wait()
    assert outcome.result.status == d.FAILED
    assert outcome.result.violations[0].reason_code == d.REASON_WORKSPACE_REPLACED
    assert not hashed
