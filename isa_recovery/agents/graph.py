"""V4 LangGraph pipeline — blackboard pattern with cluster queue."""

from __future__ import annotations

from typing import Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agents.base import make_log_entry
from agents.bit_interpreter import bit_interpreter_node
from agents.bootstrap import bootstrap_node, next_cluster
from agents.config import PipelineConfig
from agents.knowledge_manager import knowledge_manager_node
from agents.state import PipelineState
from agents.supervisor import supervisor_node
from agents.text_interpreter import text_interpreter_node


# Live priority source — read by select_cluster_node at each invocation.
# Set via set_priority_source() from the TUI bridge so the graph sees
# priority changes during a running stream (graph.update_state only
# affects checkpoints, not in-flight state).
_priority_source: Callable[[], set[str]] | None = None


def set_priority_source(source: Callable[[], set[str]] | None) -> None:
    """Register a callback that returns the current priority cluster set."""
    global _priority_source
    _priority_source = source


def select_cluster_node(state: PipelineState) -> dict:
    """Pick the next pending cluster from the queue."""
    clusters = state.get("clusters", {})
    if _priority_source is not None:
        priority = _priority_source()
    else:
        priority = state.get("priority_clusters", set())
    cluster_id = next_cluster(clusters, priority)
    result: dict = {"current_cluster": cluster_id}
    if cluster_id:
        c = clusters[cluster_id]
        log = make_log_entry(
            agent="select_cluster",
            iteration=state.get("iteration", 0),
            tools_called=[],
            reasoning="",
            knowledge_changes=[],
            output_summary=f"→ {cluster_id} ({c.member_count} members, {c.size}B)",
        )
        result["agent_logs"] = [log]
    return result


def route_after_select(state: PipelineState) -> str:
    """Route after cluster selection: process or end if queue empty."""
    if state.get("current_cluster") is not None:
        return "has_cluster"
    return "queue_empty"


def route_supervisor(state: PipelineState) -> str:
    """Route based on supervisor decision."""
    decision = state.get("supervisor_decision", "escalate")
    if decision == "continue":
        return "continue"
    if decision == "correct":
        target = state.get("correction_target")
        if target in ("text_interpreter", "bit_interpreter", "knowledge_manager"):
            return target
        return "escalate"
    if decision in ("escalate", "terminate"):
        return decision
    return "escalate"


def escalate_gate_node(state: PipelineState) -> dict:
    """No-op gate for supervisor escalation.

    The graph pauses here (interrupt_before) so the human can interact
    via ConversationScreen.  On resume the pipeline continues to
    select_cluster for the next cluster.
    """
    return {}


def build_graph(
    config: PipelineConfig,
    checkpointer=None,
    headless: bool = False,
    resume_data: dict | None = None,
) -> StateGraph:
    """Build and compile the v4 pipeline.

    Flow:
        bootstrap → select_cluster → text_interpreter → bit_interpreter
          → knowledge_manager → supervisor → [routing]

    Routing:
        continue → select_cluster
        correct → targeted agent
        escalate → END
        terminate → END
    """
    if checkpointer is None:
        checkpointer = MemorySaver()

    graph = StateGraph(PipelineState)

    cfg = config
    _resume = resume_data

    # Nodes
    graph.add_node("bootstrap", lambda _state: bootstrap_node(cfg, resume_data=_resume))
    graph.add_node("select_cluster", select_cluster_node)
    graph.add_node("text_interpreter", lambda state: text_interpreter_node(state, cfg))
    graph.add_node("bit_interpreter", lambda state: bit_interpreter_node(state, cfg))
    graph.add_node("knowledge_manager", lambda state: knowledge_manager_node(state, cfg))
    graph.add_node("supervisor", lambda state: supervisor_node(state, cfg))
    graph.add_node("escalate_gate", escalate_gate_node)

    # Entry
    graph.set_entry_point("bootstrap")

    # Edges
    graph.add_edge("bootstrap", "select_cluster")

    graph.add_conditional_edges(
        "select_cluster",
        route_after_select,
        {
            "has_cluster": "text_interpreter",
            "queue_empty": END,
        },
    )

    graph.add_edge("text_interpreter", "bit_interpreter")
    graph.add_edge("bit_interpreter", "knowledge_manager")
    graph.add_edge("knowledge_manager", "supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "continue": "select_cluster",
            "text_interpreter": "text_interpreter",
            "bit_interpreter": "bit_interpreter",
            "knowledge_manager": "knowledge_manager",
            "escalate": "escalate_gate",
            "terminate": END,
        },
    )

    # After human resolves escalation, continue to next cluster
    graph.add_edge("escalate_gate", "select_cluster")

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=[] if headless else ["escalate_gate"],
    )
