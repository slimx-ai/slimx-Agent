"""Hardening of the delegation contract after the security review (core, no harness).

The commit that adds each fix counts how many of these tests failed before it; new names are
reached through the module so a missing one fails only its own tests.
"""

from __future__ import annotations

import os

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    FILE_CHANGE,
    READ,
    WEB,
    ActionDecision,
    DelegateAction,
    DelegatePolicy,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope


def make_mandate(**scope: tuple[str, ...]) -> Mandate:
    fields: dict[str, tuple[str, ...]] = {
        "file_globs": ("**",),
        "protected_paths": ("**/.git", "**/.env*"),
        "allowed_commands": ("pytest",),
        "destinations": ("docs.python.org", "127.0.0.1"),
    }
    fields.update(scope)
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(**fields),
        budgets=Budgets(),
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("x = 1\n")
    return str(root.resolve())


# --------------------------------------------------------------------------- 1. URLs


HOSTILE_URLS = [
    "https://evil.example\\@docs.python.org/?q=secret",  # WHATWG: backslash ends the host
    "https://evil.example@docs.python.org/",  # userinfo
    "https://docs.python.org@evil.example/",
    "https://user:pw@docs.python.org/",
    "https://docs.python.org\\evil",
    "ht\ttps://docs.python.org/",  # WHATWG drops tabs and newlines anywhere
    "https://docs.py\nthon.org/",
    "https://docs.python.org\t/",
    " https://docs.python.org/",
    "https://docs.python.org /x",
    "HTTPS://docs.python.org/",  # mixed or upper case scheme
    "Https://docs.python.org/",
    "https://docs.python.org./",  # trailing dot
    "https://.docs.python.org/",
    "https://docs..python.org/",
    "https://-docs.python.org/",
    "https://docs%2epython.org/",  # percent-encoding in the host
    "https://xn--pytn-xqa.org/",  # punycode
    "https://dócs.python.org/",  # non-ASCII
    "http://2130706433/",  # decimal IPv4
    "http://0x7f.0.0.1/",  # hex IPv4
    "http://0177.0.0.1/",  # octal IPv4
    "http://127.1/",  # short IPv4
    "http://127.0.0.01/",
    "http://256.0.0.1/",
    "http://[::1]/",  # IPv6 literal
    "//docs.python.org/",  # scheme-relative
    "docs.python.org/",
    "file:///etc/passwd",
    "data:text/plain,hi",
    "ftp://docs.python.org/",
    "https://docs.python.org:99999/",
    "https://docs.python.org:/",
    "https:///docs.python.org/",
    "https:docs.python.org",
    "",
    "https://",
]


@pytest.mark.parametrize("url", HOSTILE_URLS)
def test_a_url_the_two_parsers_could_read_differently_has_no_destination(url):
    assert delegation.url_destination(url) is None


@pytest.mark.parametrize(
    ("url", "destination"),
    [
        ("https://docs.python.org/3/library/os.html?q=a#b", "docs.python.org"),
        ("http://docs.python.org", "docs.python.org"),
        ("https://Docs.Python.ORG/", "docs.python.org"),
        ("https://docs.python.org:443/", "docs.python.org"),
        ("http://docs.python.org:80/", "docs.python.org"),
        ("https://docs.python.org:8443/x", "docs.python.org:8443"),
        ("http://127.0.0.1:8000/x", "127.0.0.1:8000"),
        ("http://127.0.0.1/", "127.0.0.1"),
        ("https://a-b.example/%2e%2e/x", "a-b.example"),
    ],
)
def test_a_plain_url_names_its_host(url, destination):
    assert delegation.url_destination(url) == destination


# --------------------------------------------------------------------------- 3. relative paths


@pytest.mark.parametrize("path", ["id_rsa", "src/app.py", ".env", "../x"])
def test_a_relative_path_is_refused_whatever_the_harness_cwd(workspace, path):
    policy = DelegatePolicy(make_mandate(), workspace)
    for action in (
        DelegateAction(READ, "Read", "r", reads=(path,)),
        DelegateAction(FILE_CHANGE, "Write", "w", writes=(path,)),
    ):
        decision = policy.decide(action)
        assert not decision.allowed
        assert decision.reason_code == delegation.REASON_RELATIVE_PATH


@pytest.mark.parametrize(
    "suffix", ["/src/./a.py", "/src//a.py", "/src/a.py ", "/src\\a.py", "/src/", "/a/../b.py"]
)
def test_absolute_paths_still_need_their_canonical_form(workspace, suffix):
    decision = DelegatePolicy(make_mandate(), workspace).decide(
        DelegateAction(FILE_CHANGE, "Write", "w", writes=(workspace + suffix,))
    )
    assert decision.reason_code == delegation.REASON_NOT_CANONICAL


def test_a_web_action_uses_the_destination_the_adapter_derived(workspace):
    policy = DelegatePolicy(make_mandate(), workspace)
    ok = DelegateAction(WEB, "WebFetch", "f", destinations=("docs.python.org",))
    assert policy.decide(ok).allowed


# --------------------------------------------------------------------------- 9. decisions


@pytest.mark.parametrize("allowed", [1, "yes", None, [True]])
def test_a_decision_must_say_allowed_with_a_real_boolean(allowed):
    with pytest.raises(TypeError):
        ActionDecision(allowed)


@pytest.mark.parametrize(
    "build",
    [
        lambda: ActionDecision(False, reason=1),
        lambda: ActionDecision(False, reason_code=None),
        lambda: ActionDecision(True, updated_input=[("path", "/x")]),
    ],
)
def test_a_decision_is_typed_throughout(build):
    with pytest.raises(TypeError):
        build()


def test_an_asker_that_answers_with_a_truthy_non_boolean_is_refused(workspace):
    def asker(action, reason):  # builds a decision past its own validation
        decision = object.__new__(ActionDecision)
        object.__setattr__(decision, "allowed", 1)
        object.__setattr__(decision, "reason", "")
        object.__setattr__(decision, "reason_code", "")
        object.__setattr__(decision, "updated_input", None)
        return decision

    policy = DelegatePolicy(make_mandate(file_globs=("src/**",)), workspace, asker=asker)
    decision = policy.decide(
        DelegateAction(FILE_CHANGE, "Write", "w", writes=(f"{workspace}/docs/x.md",))
    )
    assert decision.allowed is False and decision.reason_code == delegation.REASON_HOST_ERROR
    assert not os.path.exists(f"{workspace}/docs")
