"""V4 end-to-end integration tests — full pipeline with mocked LLM calls."""

from __future__ import annotations

import pytest

from agents.graph import build_graph


class TestSingleClusterFlow:
    """Pipeline processes one cluster through the full chain, then terminates."""

    def test_runs_to_completion(self, pipeline_config, mock_invoke_all):
        graph = build_graph(pipeline_config, headless=True)
        result = graph.invoke({}, {"configurable": {"thread_id": "test-flow"}})
        # Supervisor continues after first cluster, terminates on next select
        # (since all clusters get processed as "done" after continue, but the
        # second supervisor call returns terminate)
        assert result["supervisor_decision"] in ("terminate", "continue")

    def test_all_agents_called(self, pipeline_config, mock_invoke_all):
        graph = build_graph(pipeline_config, headless=True)
        graph.invoke({}, {"configurable": {"thread_id": "test-counts"}})
        # bit_interpreter no longer calls the LLM (fully deterministic
        # after the imm_recovery integration), so it doesn't appear in
        # the mock counters. text_interpreter and knowledge_manager
        # still drive their work through the LLM.
        for agent in ("text_interpreter", "knowledge_manager"):
            assert mock_invoke_all.get(agent, 0) >= 1, f"{agent} not called"
        # Supervisor node runs but may auto-continue without LLM call
        # (when all structural checks pass, no LLM is invoked)

    def test_clusters_created(self, pipeline_config, mock_invoke_all):
        graph = build_graph(pipeline_config, headless=True)
        result = graph.invoke({}, {"configurable": {"thread_id": "test-clusters"}})
        assert len(result["clusters"]) > 0

    def test_text_analyses_created(self, pipeline_config, mock_invoke_all):
        graph = build_graph(pipeline_config, headless=True)
        result = graph.invoke({}, {"configurable": {"thread_id": "test-ta"}})
        assert len(result.get("text_analyses", {})) >= 1

    def test_bit_mappings_created(self, pipeline_config, mock_invoke_all):
        graph = build_graph(pipeline_config, headless=True)
        result = graph.invoke({}, {"configurable": {"thread_id": "test-bm"}})
        assert len(result.get("bit_mappings", {})) >= 1

    def test_iteration_incremented(self, pipeline_config, mock_invoke_all):
        graph = build_graph(pipeline_config, headless=True)
        result = graph.invoke({}, {"configurable": {"thread_id": "test-iter"}})
        assert result["iteration"] >= 1


class TestCorrectionLoop:
    """Supervisor corrects an agent, then the corrected agent re-runs."""

    def test_correction_runs_targeted_agent(self, pipeline_config, mock_invoke_correct):
        graph = build_graph(pipeline_config, headless=True)
        result = graph.invoke({}, {"configurable": {"thread_id": "test-correct"}})
        # The correction loop is now exercised through text_interpreter
        # since bit_interpreter is fully deterministic (no LLM hook to
        # respond to correction feedback). The canned response targets
        # text_interpreter so the mock counter increments on retry.
        assert mock_invoke_correct.get("text_interpreter", 0) >= 1
        # Eventually terminates
        assert result["supervisor_decision"] == "terminate"


class TestEscalation:
    """Supervisor escalates — pipeline ends."""

    def test_escalate_ends_pipeline(
        self, pipeline_config, mock_invoke_escalate, monkeypatch,
    ):
        # With BI fully deterministic, the test cluster resolves cleanly
        # and produces no problems for the supervisor to act on. Inject
        # an unresolved placeholder to surface a "Unmapped placeholders"
        # problem to the supervisor, so its LLM (mocked to escalate) fires.
        import agents.bit_interpreter as bi
        original = bi._resolve_fields_deterministic

        def degraded(cluster, text_analysis, _skip_split_scan=False):
            result = original(cluster, text_analysis, _skip_split_scan=_skip_split_scan)
            # Pretend one placeholder is permanently unresolvable so the
            # supervisor receives an explicit problem signal.
            result = dict(result)
            result["unresolved"] = list(result.get("unresolved", [])) + ["__forced_unresolved__"]
            result["all_resolved"] = False
            return result

        monkeypatch.setattr(bi, "_resolve_fields_deterministic", degraded)

        graph = build_graph(pipeline_config, headless=True)
        result = graph.invoke({}, {"configurable": {"thread_id": "test-escalate"}})
        assert result["supervisor_decision"] == "escalate"


class TestQueueExhaustion:
    """Pipeline terminates when cluster queue is empty."""

    def test_empty_queue_terminates(self, pipeline_config, monkeypatch):
        """If all clusters are already done at bootstrap, pipeline ends at select_cluster."""
        from agents.models import ClusterStatus

        # Make bootstrap return clusters that are already done
        original_bootstrap = None
        import agents.bootstrap as bootstrap_mod
        original_bootstrap = bootstrap_mod.bootstrap_node

        def patched_bootstrap(config, resume_data=None):
            state = original_bootstrap(config, resume_data)
            # Mark all clusters as done
            for cluster in state["clusters"].values():
                cluster.status = ClusterStatus.DONE
            return state

        monkeypatch.setattr("agents.graph.bootstrap_node", patched_bootstrap)

        graph = build_graph(pipeline_config, headless=True)
        result = graph.invoke({}, {"configurable": {"thread_id": "test-empty-q"}})
        # Should reach END via queue_empty path (no agents called)
        assert result.get("current_cluster") is None
