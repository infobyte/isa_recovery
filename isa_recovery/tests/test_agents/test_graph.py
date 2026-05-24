"""Tests for v4 graph — pipeline structure and routing."""

import os

import pytest

from agents.config import PipelineConfig, ProjectConfig
from agents.graph import (
    build_graph,
    escalate_gate_node,
    route_after_select,
    route_supervisor,
    select_cluster_node,
)
from agents.models import Cluster, ClusterStatus

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "fixtures")


def _make_config():
    return PipelineConfig(
        project=ProjectConfig(
            name="test",
            assembly_path=os.path.join(FIXTURES, "sample_objdump.txt"),
        ),
    )


class TestRouteSupervisor:
    def test_continue(self):
        assert route_supervisor({"supervisor_decision": "continue"}) == "continue"

    def test_terminate(self):
        assert route_supervisor({"supervisor_decision": "terminate"}) == "terminate"

    def test_escalate(self):
        assert route_supervisor({"supervisor_decision": "escalate"}) == "escalate"

    def test_correct_text_interpreter(self):
        state = {
            "supervisor_decision": "correct",
            "correction_target": "text_interpreter",
        }
        assert route_supervisor(state) == "text_interpreter"

    def test_correct_bit_interpreter(self):
        state = {
            "supervisor_decision": "correct",
            "correction_target": "bit_interpreter",
        }
        assert route_supervisor(state) == "bit_interpreter"

    def test_correct_knowledge_manager(self):
        state = {
            "supervisor_decision": "correct",
            "correction_target": "knowledge_manager",
        }
        assert route_supervisor(state) == "knowledge_manager"

    def test_correct_invalid_target_escalates(self):
        state = {
            "supervisor_decision": "correct",
            "correction_target": "invalid_agent",
        }
        assert route_supervisor(state) == "escalate"

    def test_default_is_escalate(self):
        assert route_supervisor({}) == "escalate"

    def test_invalid_decision_escalates(self):
        assert route_supervisor({"supervisor_decision": "pause"}) == "escalate"


class TestRouteAfterSelect:
    def test_has_cluster(self):
        assert route_after_select({"current_cluster": "c_2b_000"}) == "has_cluster"

    def test_queue_empty(self):
        assert route_after_select({"current_cluster": None}) == "queue_empty"

    def test_missing_field(self):
        assert route_after_select({}) == "queue_empty"


class TestSelectClusterNode:
    def test_picks_cluster(self):
        clusters = {
            "c_2b_000": Cluster(
                id="c_2b_000", size=2, type_pattern=("WORD",),
                bit_mask="01xx", member_count=5, members=[],
            ),
        }
        result = select_cluster_node({"clusters": clusters})
        assert result["current_cluster"] == "c_2b_000"

    def test_returns_none_when_empty(self):
        result = select_cluster_node({"clusters": {}})
        assert result["current_cluster"] is None

    def test_skips_done(self):
        clusters = {
            "c_2b_000": Cluster(
                id="c_2b_000", size=2, type_pattern=("WORD",),
                bit_mask="01xx", member_count=5, members=[],
                status=ClusterStatus.DONE,
            ),
        }
        result = select_cluster_node({"clusters": clusters})
        assert result["current_cluster"] is None


class TestBuildGraph:
    def test_compiles(self):
        compiled = build_graph(_make_config())
        assert compiled is not None

    def test_has_all_nodes(self):
        compiled = build_graph(_make_config())
        node_names = set(compiled.get_graph().nodes.keys())
        expected = {
            "bootstrap", "select_cluster",
            "text_interpreter", "bit_interpreter",
            "knowledge_manager", "supervisor",
            "escalate_gate",
        }
        assert expected.issubset(node_names)

    def test_entry_point_is_bootstrap(self):
        compiled = build_graph(_make_config())
        graph = compiled.get_graph()
        start_edges = [e for e in graph.edges if e[0] == "__start__"]
        assert any(e[1] == "bootstrap" for e in start_edges)

    def test_chain_edges(self):
        compiled = build_graph(_make_config())
        graph = compiled.get_graph()
        edges = set((e[0], e[1]) for e in graph.edges)
        assert ("bootstrap", "select_cluster") in edges
        assert ("text_interpreter", "bit_interpreter") in edges
        assert ("bit_interpreter", "knowledge_manager") in edges
        assert ("knowledge_manager", "supervisor") in edges

    def test_conditional_edges_from_select_cluster(self):
        compiled = build_graph(_make_config())
        graph = compiled.get_graph()
        edges = set((e[0], e[1]) for e in graph.edges)
        assert ("select_cluster", "text_interpreter") in edges
        assert ("select_cluster", "__end__") in edges

    def test_supervisor_routing_edges(self):
        compiled = build_graph(_make_config())
        graph = compiled.get_graph()
        edges = set((e[0], e[1]) for e in graph.edges)
        # continue → select_cluster
        assert ("supervisor", "select_cluster") in edges
        # correction edges
        assert ("supervisor", "text_interpreter") in edges
        assert ("supervisor", "bit_interpreter") in edges
        assert ("supervisor", "knowledge_manager") in edges
        # terminate → END
        assert ("supervisor", "__end__") in edges
        # escalate → escalate_gate → select_cluster
        assert ("supervisor", "escalate_gate") in edges
        assert ("escalate_gate", "select_cluster") in edges

    def test_escalate_gate_is_noop(self):
        assert escalate_gate_node({}) == {}
        assert escalate_gate_node({"supervisor_decision": "escalate"}) == {}

    def test_custom_checkpointer(self):
        from langgraph.checkpoint.memory import MemorySaver
        compiled = build_graph(_make_config(), checkpointer=MemorySaver())
        assert compiled is not None
