"""V4 pipeline state — the blackboard."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from agents.models import (
    BitMapping,
    Cluster,
    KnowledgeEntryV4,
    TextAnalysis,
)
from isatools.models import AgentLogEntry, IterationSummary, RawInstruction


# ── Reducers ──


def merge_dicts(current: dict, new: dict) -> dict:
    """Merge new dict into current. Used as Annotated reducer for LangGraph."""
    return {**current, **new}


def append_logs(current: list, new: list) -> list:
    """Append new log entries to current list."""
    return current + new


# ── Error Handling Types (kept from v3) ──


@dataclass
class AgentErrorReport:
    """Report created by an agent when it cannot self-resolve an error."""

    agent: str
    iteration: int
    error_type: str
    error_message: str
    context: dict
    self_resolution_attempts: list[dict]
    impact: str
    suggested_actions: list[str]


@dataclass
class ErrorLogEntry:
    """Full error lifecycle record — from detection through resolution."""

    timestamp: str
    iteration: int
    agent: str
    error_type: str
    error_message: str
    context: dict

    # Resolution chain
    self_resolution_attempts: list[dict] = field(default_factory=list)
    escalated_to_supervisor: bool = False
    supervisor_analysis: str | None = None
    supervisor_action: str | None = None
    escalated_to_human: bool = False
    human_decision: str | None = None

    # Outcome
    resolution: str = ""
    resolution_successful: bool = False
    time_to_resolve_seconds: float = 0.0


# ── Pending Changes (TUI / HITL — kept for Phase 5 TUI compatibility) ──


@dataclass
class PendingChange:
    """A proposed change awaiting human approval during HITL pause."""

    change_type: str
    description: str
    details: dict
    source: str  # "supervisor" | "human"
    reasoning: str


# ── Pipeline State ──


class PipelineState(TypedDict, total=False):
    """LangGraph shared state — the blackboard.

    Uses total=False so nodes can return partial updates.
    Dict fields use Annotated[..., merge_dicts] so agents merge rather than replace.
    """

    # Input (bootstrap, immutable)
    instructions: list[RawInstruction]
    endianness: str

    # Level 0: Clusters (keyed by cluster ID)
    clusters: Annotated[dict[str, Cluster], merge_dicts]

    # Level 1: Text Analyses (keyed by analysis ID)
    text_analyses: Annotated[dict[str, TextAnalysis], merge_dicts]

    # Level 2: Bit Mappings (keyed by mapping ID)
    bit_mappings: Annotated[dict[str, BitMapping], merge_dicts]

    # Level 3: Architecture Knowledge (keyed by entry ID)
    knowledge: Annotated[dict[str, KnowledgeEntryV4], merge_dicts]

    # Control
    iteration: int
    current_cluster: str | None  # cluster ID being processed
    iteration_start_time: float | None  # wall-clock start of current iteration

    # Supervisor
    supervisor_decision: str  # "continue" | "correct" | "escalate" | "terminate"
    correction_target: str | None  # agent to re-run
    correction_feedback: str | None  # feedback for targeted agent

    # Metrics
    coverage: float

    # Logging
    agent_logs: Annotated[list[AgentLogEntry], append_logs]
    iteration_summaries: list[IterationSummary]

    # Error handling
    error_log: Annotated[list[ErrorLogEntry], append_logs]

    # Error resolution directives (TUI → supervisor)
    error_resolution: str | None
    retry_target: str | None
    active_error: AgentErrorReport | None

    # User-controlled cluster priority overrides (TUI)
    priority_clusters: set[str]
