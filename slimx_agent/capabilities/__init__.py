"""Capability packs: sets of action descriptors with the handlers that carry them out.

A pack is how a host adds a domain without touching the kernel: it builds its catalog from packs
plus its own descriptors and registers the packs' handlers. Each pack lives in its own module so
importing this package costs nothing:

- :mod:`slimx_agent.capabilities.workspace`: list, read, search, write and edit files inside one
  workspace directory, every path confined to it.
- :mod:`slimx_agent.capabilities.command`: ``run_command`` through a :class:`CommandRunner` port,
  and :class:`UnisolatedLocalRunner`, which runs commands on this machine without isolation and
  only when told so explicitly.
- :mod:`slimx_agent.capabilities.notes`: ``record_note``, findings kept inside the run.

Packs use the standard library and the kernel only.
"""
