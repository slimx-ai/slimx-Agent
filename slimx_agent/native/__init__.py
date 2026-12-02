"""The native strategy: SlimX-Agent's own model-driven decider, reusable by every host.

:class:`NativeDecider` implements :class:`~slimx_agent.objective.Decider` over a
:class:`~slimx_agent.model.ModelPort`. A host supplies the model binding, a
:class:`~slimx_agent.objective.ProposalSink` that persists proposals as steps, a
:class:`CheckpointStore` and, optionally, an :class:`ObservationReader` and a probe returning a
:class:`WorkspaceView`.

Dependency rule: the standard library and this package only.
"""

from __future__ import annotations

from slimx_agent.native.decider import NativeDecider, StrategySettings
from slimx_agent.native.parse import MODE_ACTIONS, MODE_FENCED, MODE_JSON, MODES
from slimx_agent.native.ports import (
    OBSERVATION_REF,
    CheckpointStore,
    MemoryCheckpoints,
    MemoryObservations,
    ObservationReader,
    WorkspaceView,
)
from slimx_agent.native.render import (
    ASK_MEMBER,
    DESCRIBE_ACTION,
    FINISH_ACTION,
    INTERNAL_ACTIONS,
    READ_OBSERVATION,
    UPDATE_NOTES,
)

__all__ = [
    "ASK_MEMBER",
    "DESCRIBE_ACTION",
    "FINISH_ACTION",
    "INTERNAL_ACTIONS",
    "MODES",
    "MODE_ACTIONS",
    "MODE_FENCED",
    "MODE_JSON",
    "OBSERVATION_REF",
    "READ_OBSERVATION",
    "UPDATE_NOTES",
    "CheckpointStore",
    "MemoryCheckpoints",
    "MemoryObservations",
    "NativeDecider",
    "ObservationReader",
    "StrategySettings",
    "WorkspaceView",
]
