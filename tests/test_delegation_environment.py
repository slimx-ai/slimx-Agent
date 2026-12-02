"""The environment a delegate's harness receives, after the security review (item 8): exact names
only; variables that change how programs load or start, where traffic goes, or which certificates
are trusted are refused unless the host names them deliberately; and a variable or an agent that
sends traffic elsewhere names a destination the mandate must authorize. The commit that adds these
fixes counts how many failed before it; new names are reached through the module."""

from __future__ import annotations

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMPLETED,
    AgentCapabilities,
    DelegationError,
    DelegationRequest,
    delegation_environment,
    run_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope
from tests._fake_delegate import FakeExternalAgent, Finish

UNSAFE = [
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "GCONV_PATH",
    "GLIBC_TUNABLES",
    "NODE_OPTIONS",
    "NODE_PATH",
    "NODE_EXTRA_CA_CERTS",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PERL5OPT",
    "RUBYOPT",
    "JAVA_TOOL_OPTIONS",
    "_JAVA_OPTIONS",
    "JDK_JAVA_OPTIONS",
    "BASH_ENV",
    "ENV",
    "SHELLOPTS",
    "PS4",
    "PROMPT_COMMAND",
    "IFS",
    "GIT_SSH_COMMAND",
    "GIT_CONFIG_GLOBAL",
    "NPM_CONFIG_REGISTRY",
    "npm_config_registry",
    "PIP_INDEX_URL",
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "ANTHROPIC_BASE_URL",
    "OPENAI_BASE_URL",
    "SERVICE_URL",
    "DOCKER_HOST",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "CLAUDE_CODE_USE_BEDROCK",
    "ANTHROPIC_MODEL",
]


def make_mandate(destinations=()) -> Mandate:
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",), destinations=tuple(destinations)),
        budgets=Budgets(),
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("a\n")
    return str(root.resolve())


def request_for(workspace):
    return DelegationRequest("Do the thing.", workspace)


@pytest.mark.parametrize("name", UNSAFE)
def test_an_unsafe_variable_is_refused_unless_named_deliberately(name):
    environ = {"PATH": "/usr/bin", name: "x"}
    with pytest.raises(DelegationError, match=name):
        delegation_environment(("PATH", name), environ)
    assert delegation.unsafe_variable(name) is not None
    passed = delegation_environment(("PATH", name), environ, unsafe=(name,))
    assert passed == {"PATH": "/usr/bin", name: "x"}


@pytest.mark.parametrize("name", ["PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TERM", "CI"])
def test_ordinary_variables_pass(name):
    assert delegation.unsafe_variable(name) is None
    assert delegation_environment((name,), {name: "v"}) == {name: "v"}


def test_names_are_exact_and_an_allowlist_is_not_one_string():
    with pytest.raises(DelegationError, match="names"):
        delegation_environment("PATH", {"PATH": "/usr/bin"})
    for bad in ("LD_*", "PATH ", "*", "A-B"):
        with pytest.raises(DelegationError):
            delegation_environment((bad,), {})
    # A credential is refused even when named as unsafe: the adapter owns its credential.
    with pytest.raises(DelegationError, match="credential"):
        delegation_environment(("ANTHROPIC_API_KEY",), {}, unsafe=("ANTHROPIC_API_KEY",))
    with pytest.raises(DelegationError):
        delegation_environment(("PATH",), {}, unsafe=("BAD NAME",))
    with pytest.raises(DelegationError, match="names"):
        delegation_environment(("PATH",), {}, unsafe="LD_PRELOAD")


@pytest.mark.parametrize(
    ("name", "value", "destination"),
    [
        ("HTTPS_PROXY", "http://proxy.internal:3128", "proxy.internal:3128"),
        ("http_proxy", "http://proxy.internal:3128/", "proxy.internal:3128"),
        ("ANTHROPIC_BASE_URL", "https://gateway.example/anthropic", "gateway.example"),
    ],
)
def test_a_proxy_or_base_url_is_a_destination_the_mandate_must_authorize(
    workspace, name, value, destination
):
    environ = {"PATH": "/usr/bin", name: value}
    kwargs = {"env_allowlist": ("PATH", name), "environ": environ, "unsafe_env": (name,)}
    agent = FakeExternalAgent([Finish()])
    with pytest.raises(DelegationError, match="does not authorize"):
        run_delegation(agent, request_for(workspace), make_mandate(), **kwargs)
    assert not agent.sessions  # refused before anything started
    outcome = run_delegation(
        agent, request_for(workspace), make_mandate(destinations=(destination,)), **kwargs
    )
    assert outcome.result.status == COMPLETED
    assert agent.sessions[0].environment[name] == value


def test_an_unreadable_proxy_or_base_url_is_refused(workspace):
    environ = {"HTTPS_PROXY": "http://user:pw@proxy.internal:3128"}
    agent = FakeExternalAgent([Finish()])
    with pytest.raises(DelegationError, match="HTTPS_PROXY"):
        run_delegation(
            agent,
            request_for(workspace),
            make_mandate(destinations=("proxy.internal:3128",)),
            env_allowlist=("HTTPS_PROXY",),
            environ=environ,
            unsafe_env=("HTTPS_PROXY",),
        )
    # NO_PROXY lists hosts that bypass a proxy; named deliberately, it is passed as it is.
    passed = delegation_environment(("NO_PROXY",), {"NO_PROXY": "localhost"}, unsafe=("NO_PROXY",))
    assert passed == {"NO_PROXY": "localhost"}


def test_an_agents_model_endpoint_is_a_destination_the_mandate_must_authorize(workspace):
    capabilities = AgentCapabilities(model_endpoints=("https://gateway.example/v1",))
    agent = FakeExternalAgent([Finish()], capabilities=capabilities)
    with pytest.raises(DelegationError, match=r"gateway\.example"):
        run_delegation(agent, request_for(workspace), make_mandate())
    assert not agent.sessions
    outcome = run_delegation(
        agent, request_for(workspace), make_mandate(destinations=("gateway.example",))
    )
    assert outcome.result.status == COMPLETED
    unreadable = AgentCapabilities(model_endpoints=("https://gateway.example\\@evil/",))
    with pytest.raises(DelegationError, match="model"):
        run_delegation(
            FakeExternalAgent([Finish()], capabilities=unreadable),
            request_for(workspace),
            make_mandate(destinations=("gateway.example", "evil")),
        )
    with pytest.raises(TypeError):
        AgentCapabilities(model_endpoints="https://gateway.example/")  # type: ignore[arg-type]
