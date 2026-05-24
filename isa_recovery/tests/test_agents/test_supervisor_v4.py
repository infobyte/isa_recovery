"""Tests for v4 supervisor agent node."""

import pytest

from agents.models import (
    BitMapping,
    ClusterStatus,
    FieldMapping,
    InstructionEntry,
    KnowledgeCategory,
    TextAnalysis,
    TraitEntry,
)
from agents.supervisor import (
    supervisor_node,
    _check_cluster,
    _build_problem_context,
    MAX_CORRECTIONS_PER_CLUSTER,
    MATCH_RATE_THRESHOLD,
)
from isatools.models import IterationSummary
from tests.conftest import _make_sample_cluster


@pytest.fixture
def clean_state():
    """State where all checks pass — auto-continue, no LLM."""
    cluster = _make_sample_cluster()
    cluster.status = ClusterStatus.PENDING
    ta = TextAnalysis(
        id="ta_c_2b_000",
        cluster_id="c_2b_000",
        iteration=1,
        pattern="{REG1} = {REG2}",
        placeholders={"REG1": 0, "REG2": 2},
        description="register move",
    )
    bm = BitMapping(
        id="bm_c_2b_000",
        cluster_id="c_2b_000",
        iteration=1,
        fields=[FieldMapping("REG1", 0, 2, 3, 1.0), FieldMapping("REG2", 4, 6, 3, 0.95)],
    )
    instr = InstructionEntry(
        id="instruction:c_2b_000",
        category=KnowledgeCategory.INSTRUCTION,
        status="hypothesis",
        confidence=0.9,
        text_pattern="{REG1} = {REG2}",
        opcode_mask="xxxx0xxx",
        opcode_value="00000000",
        size=2,
        fields=[FieldMapping("REG1", 0, 2, 3, 1.0), FieldMapping("REG2", 4, 6, 3, 0.95)],
        mnemonic="mov",
        instr_category="move",
    )
    return {
        "clusters": {cluster.id: cluster},
        "current_cluster": cluster.id,
        "iteration": 1,
        "text_analyses": {"ta_c_2b_000": ta},
        "bit_mappings": {"bm_c_2b_000": bm},
        "knowledge": {
            "trait:instruction_sizes": TraitEntry(
                id="trait:instruction_sizes",
                category=KnowledgeCategory.TRAIT,
                status="confirmed",
                confidence=1.0,
                trait_type="instruction_sizes",
                value={"sizes": [2]},
            ),
            "instruction:c_2b_000": instr,
        },
        "coverage": 0.0,
        "agent_logs": [],
        "iteration_summaries": [],
    }


@pytest.fixture
def problem_state(clean_state):
    """State with unmapped placeholders — triggers LLM."""
    bm = clean_state["bit_mappings"]["bm_c_2b_000"]
    # Only one field mapped, but pattern has two placeholders
    bm.fields = [FieldMapping("REG1", 0, 2, 3, 1.0)]
    bm.unmapped_placeholders = ["REG2"]
    return clean_state


# ── Structural Checks ──


class TestCheckCluster:
    def test_clean_cluster_no_problems(self, clean_state):
        problems, warnings = _check_cluster(clean_state)
        assert problems == []

    def test_unmapped_placeholder_is_problem(self, problem_state):
        problems, warnings = _check_cluster(problem_state)
        assert any("Unmapped" in p for p in problems)

    def test_low_match_rate_is_problem(self, clean_state):
        bm = clean_state["bit_mappings"]["bm_c_2b_000"]
        bm.fields[0].match_rate = 0.5
        problems, warnings = _check_cluster(clean_state)
        assert any("Low match rate" in p for p in problems)

    def test_missing_instruction_entry_is_problem(self, clean_state):
        del clean_state["knowledge"]["instruction:c_2b_000"]
        problems, warnings = _check_cluster(clean_state)
        assert any("No instruction entry" in p for p in problems)

    def test_missing_mnemonic_is_warning(self, clean_state):
        instr = clean_state["knowledge"]["instruction:c_2b_000"]
        instr.mnemonic = None
        problems, warnings = _check_cluster(clean_state)
        assert problems == []
        assert any("Mnemonic" in w for w in warnings)

    def test_split_cluster_no_problems(self, clean_state):
        cluster = clean_state["clusters"]["c_2b_000"]
        cluster.status = ClusterStatus.SPLIT
        problems, warnings = _check_cluster(clean_state)
        assert problems == []

    def test_branch_info_verify_fail_evidence_is_problem(self, clean_state):
        """When KM verified the branch_info formula, found it wrong, ran the
        deterministic search but found NO replacement that meets threshold,
        it downgrades the entry to hypothesis and appends
        `branch_info_verify_fail:` evidence. The supervisor must surface
        that as a problem (not auto-continue) — otherwise a known-broken
        branch formula silently lands in the SLEIGH spec."""
        instr = clean_state["knowledge"]["instruction:c_2b_000"]
        # Simulate post-KM state: status downgraded + verify-fail evidence.
        instr.status = "hypothesis"
        instr.confidence = 0.5
        instr.branch_info = {
            "field": "IMM1", "relative_to": "absolute",
            "scale": 2, "signed": False,
        }
        instr.evidence = list(instr.evidence) + [
            "branch_info_verify_fail: addr=0x100 label=0x10 predicted=0x16",
            "branch_info_verify_fail: addr=0x200 label=0x2  predicted=0xe",
        ]
        problems, warnings = _check_cluster(clean_state)
        assert any("branch_info verification failed" in p for p in problems), (
            f"expected branch_info verification problem; got problems={problems}"
        )

    def test_no_problem_when_branch_info_corrected(self, clean_state):
        """If KM's deterministic search auto-corrected the branch_info
        formula, the entry stays `status='confirmed'` and no verify-fail
        evidence is appended. The supervisor must NOT flag this case as
        a problem."""
        instr = clean_state["knowledge"]["instruction:c_2b_000"]
        # Post-correction state: confirmed + branch_info present + no
        # verify_fail evidence.
        instr.status = "confirmed"
        instr.confidence = 1.0
        instr.branch_info = {
            "field": "IMM1", "relative_to": "inst_start",
            "scale": 2, "signed": True,
        }
        # No branch_info_verify_fail lines in evidence.
        problems, warnings = _check_cluster(clean_state)
        assert not any("branch_info" in p for p in problems), (
            f"unexpected branch_info problem on corrected entry; got {problems}"
        )


# ── Auto-Continue (No LLM) ──


class TestAutoContinue:
    def test_clean_cluster_auto_continues(self, clean_state, pipeline_config):
        result = supervisor_node(clean_state, pipeline_config)
        assert result["supervisor_decision"] == "continue"
        assert result["iteration"] == 2

    def test_auto_continue_no_llm_call(self, clean_state, pipeline_config, monkeypatch):
        """Verify LLM is NOT called for clean clusters."""
        called = []
        def mock_invoke(*args, **kwargs):
            called.append(True)
            return ('{"decision": "continue", "reasoning": "ok"}', [])
        monkeypatch.setattr("agents.supervisor.invoke_with_retries", mock_invoke)

        result = supervisor_node(clean_state, pipeline_config)
        assert result["supervisor_decision"] == "continue"
        assert len(called) == 0  # LLM was never called

    def test_split_cluster_auto_continues(self, clean_state, pipeline_config):
        cluster = clean_state["clusters"]["c_2b_000"]
        cluster.status = ClusterStatus.SPLIT
        result = supervisor_node(clean_state, pipeline_config)
        assert result["supervisor_decision"] == "continue"
        assert result["iteration"] == 2


# ── LLM Invocation (Problems) ──


class TestSupervisorWithProblems:
    def test_correct_sets_target(self, problem_state, pipeline_config, monkeypatch):
        def mock_invoke(*args, **kwargs):
            return (
                '{"decision": "correct", "reasoning": "missed field", '
                '"correction_target": "bit_interpreter", '
                '"correction_feedback": "map REG2"}',
                [],
            )
        monkeypatch.setattr("agents.supervisor.invoke_with_retries", mock_invoke)

        result = supervisor_node(problem_state, pipeline_config)
        assert result["supervisor_decision"] == "correct"
        assert result["correction_target"] == "bit_interpreter"

    def test_correct_does_not_increment(self, problem_state, pipeline_config, monkeypatch):
        def mock_invoke(*args, **kwargs):
            return (
                '{"decision": "correct", "reasoning": "fix", '
                '"correction_target": "text_interpreter", '
                '"correction_feedback": "recheck"}',
                [],
            )
        monkeypatch.setattr("agents.supervisor.invoke_with_retries", mock_invoke)

        result = supervisor_node(problem_state, pipeline_config)
        assert result["iteration"] == 1

    def test_invalid_target_continues(self, problem_state, pipeline_config, monkeypatch):
        def mock_invoke(*args, **kwargs):
            return (
                '{"decision": "correct", "reasoning": "fix", '
                '"correction_target": "invalid_agent", '
                '"correction_feedback": "x"}',
                [],
            )
        monkeypatch.setattr("agents.supervisor.invoke_with_retries", mock_invoke)

        result = supervisor_node(problem_state, pipeline_config)
        assert result["supervisor_decision"] == "continue"

    def test_escalate(self, problem_state, pipeline_config, monkeypatch):
        def mock_invoke(*args, **kwargs):
            return ('{"decision": "escalate", "reasoning": "cannot resolve"}', [])
        monkeypatch.setattr("agents.supervisor.invoke_with_retries", mock_invoke)

        result = supervisor_node(problem_state, pipeline_config)
        assert result["supervisor_decision"] == "escalate"
        assert result["iteration"] == 1

    def test_parse_failure_continues(self, problem_state, pipeline_config, monkeypatch):
        def mock_invoke(*args, **kwargs):
            return ("This is not JSON", [])
        monkeypatch.setattr("agents.supervisor.invoke_with_retries", mock_invoke)

        result = supervisor_node(problem_state, pipeline_config)
        assert result["supervisor_decision"] == "continue"


# ── Circuit Breaker ──


class TestCorrectionCircuitBreaker:
    def _make_correction_summaries(self, n, cluster_id="c_2b_000"):
        return [
            IterationSummary(
                iteration=1, coverage_before=0.0, coverage_after=0.0,
                coverage_delta=0.0, instructions_learned=[],
                knowledge_entries_created=0, knowledge_entries_confirmed=0,
                knowledge_entries_revised=0, knowledge_entries_deprecated=0,
                conflicts_resolved=0, target_description=cluster_id,
                supervisor_decision="correct", supervisor_reasoning="fix it",
                duration_seconds=0.0, agent_logs=[],
            )
            for _ in range(n)
        ]

    def test_allows_under_limit(self, problem_state, pipeline_config, monkeypatch):
        problem_state["iteration_summaries"] = self._make_correction_summaries(
            MAX_CORRECTIONS_PER_CLUSTER - 1
        )

        def mock_invoke(*args, **kwargs):
            return (
                '{"decision": "correct", "reasoning": "fix", '
                '"correction_target": "knowledge_manager", '
                '"correction_feedback": "add fields"}',
                [],
            )
        monkeypatch.setattr("agents.supervisor.invoke_with_retries", mock_invoke)

        result = supervisor_node(problem_state, pipeline_config)
        assert result["supervisor_decision"] == "correct"

    def test_forces_continue_at_limit(self, problem_state, pipeline_config, monkeypatch):
        problem_state["iteration_summaries"] = self._make_correction_summaries(
            MAX_CORRECTIONS_PER_CLUSTER
        )

        def mock_invoke(*args, **kwargs):
            return (
                '{"decision": "correct", "reasoning": "fix", '
                '"correction_target": "knowledge_manager", '
                '"correction_feedback": "add fields"}',
                [],
            )
        monkeypatch.setattr("agents.supervisor.invoke_with_retries", mock_invoke)

        result = supervisor_node(problem_state, pipeline_config)
        assert result["supervisor_decision"] == "continue"
        assert result["correction_target"] is None


# ── Iteration Summary ──


class TestIterationSummary:
    def test_appends_summary(self, clean_state, pipeline_config):
        result = supervisor_node(clean_state, pipeline_config)
        assert len(result["iteration_summaries"]) == 1
        summary = result["iteration_summaries"][0]
        assert summary.iteration == 1
        assert summary.supervisor_decision == "continue"


# ── Problem Context ──


class TestBuildProblemContext:
    def test_includes_problems(self, problem_state):
        problems = ["Unmapped placeholders: ['REG2']"]
        ctx = _build_problem_context(problem_state, problems, [])
        assert "Unmapped" in ctx
        assert "Problems Detected" in ctx

    def test_includes_cluster_info(self, problem_state):
        ctx = _build_problem_context(problem_state, ["test problem"], [])
        assert "c_2b_000" in ctx
