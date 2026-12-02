"""Adapters, each behind its own extra. No core module imports this package.

- :mod:`slimx_agent.adapters.slimx_model` (``pip install slimx-agent[slimx]``): a
  :class:`~slimx_agent.model.ModelPort` over the ``slimx`` library's providers. Importing it never
  needs its library; using it does.
- :mod:`slimx_agent.adapters.claude_code` (``pip install 'slimx-agent[claude]'``): Claude Code as
  an external agent harness (:class:`~slimx_agent.delegation.ExternalAgent`), over the Claude
  Agent SDK. Importing it needs the SDK, and fails naming the extra without it. It keeps its
  provider's authentication and session state to itself.
"""
