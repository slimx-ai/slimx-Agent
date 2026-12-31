"""The reference host: run an objective on a directory without a host application.

- :func:`run_objective` and :class:`RunOutcome` (:mod:`~slimx_agent.reference.run`);
- :func:`reference_mandate`, the default mandate of a standalone run;
- :class:`ReferenceHost` and :class:`StoreSink` (:mod:`~slimx_agent.reference.host`);
- :class:`InMemoryRunStore` and :class:`JsonlRunStore` (:mod:`~slimx_agent.reference.store`);
- the ``slimx-agent`` command line (:mod:`~slimx_agent.reference.cli`).

Standard library and this package only; a model comes from any
:class:`~slimx_agent.model.ModelPort` (the ``[slimx]`` extra supplies one).
"""

from __future__ import annotations

from slimx_agent.reference.host import ReferenceHost, StoreSink
from slimx_agent.reference.reservations import BudgetSnapshot, StrictBudget
from slimx_agent.reference.run import AskedAction, RunOutcome, reference_mandate, run_objective
from slimx_agent.reference.state import GuidanceInbox
from slimx_agent.reference.store import InMemoryRunStore, JsonlRunStore, RunRecord, StepRecord

__all__ = [
    "AskedAction",
    "BudgetSnapshot",
    "GuidanceInbox",
    "InMemoryRunStore",
    "JsonlRunStore",
    "ReferenceHost",
    "RunOutcome",
    "RunRecord",
    "StepRecord",
    "StoreSink",
    "StrictBudget",
    "reference_mandate",
    "run_objective",
]
