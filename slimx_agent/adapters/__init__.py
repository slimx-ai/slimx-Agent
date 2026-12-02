"""Adapters that bind the kernel's ports to model libraries, each behind its own extra.

- :mod:`slimx_agent.adapters.slimx_model` (``pip install slimx-agent[slimx]``): a
  :class:`~slimx_agent.model.ModelPort` over the ``slimx`` library's providers.

Importing an adapter module never needs its library; using it does.
"""
