"""Shared fixtures for v4 pipeline tests."""

from __future__ import annotations

import os

import pytest

from agents.config import PipelineConfig, ProjectConfig
from agents.models import (
    Cluster,
    ClusterMember,
    ClusterStatus,
    FieldMapping,
    KnowledgeCategory,
    KnowledgeEntryV4,
    TextAnalysis,
    BitMapping,
    TraitEntry,
)
from agents.state import PipelineState
from isatools.bit_analysis import identify_fixed_bits
from isatools.models import IterationSummary

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


# ── Mock LLM Dispatcher ──


def _make_mock_invoke(responses: dict[str, list[str]]):
    """Create a mock invoke_with_retries that returns canned JSON by agent name."""
    call_counts: dict[str, int] = {}

    def _mock(system_prompt, context_message, tools, config, agent, iteration, **kw):
        idx = call_counts.get(agent, 0)
        call_counts[agent] = idx + 1
        resp_list = responses.get(agent, ["{}"])
        text = resp_list[idx] if idx < len(resp_list) else resp_list[-1]
        return (text, [])

    return _mock, call_counts


AGENT_MODULES = [
    "agents.text_interpreter",
    # agents.bit_interpreter no longer calls the LLM directly — it runs
    # fully deterministically (Phases 1+2 + imm_recovery). Monkeypatching
    # invoke_with_retries on it would fail since the symbol isn't imported.
    "agents.knowledge_manager",
    "agents.supervisor",
]


# ── Helper: build sample cluster ──


def _make_sample_cluster(
    cluster_id: str = "c_2b_000",
    n_members: int = 5,
) -> Cluster:
    """Build a sample cluster for testing.

    Format: 16-bit  [00110][REG1:3][REG2:3][00000]
    Both REG1 and REG2 vary so the correlator can map them.
    """
    members = []
    for i in range(n_members):
        reg2 = (i + 1) % n_members
        hi = 0x30 | i          # 0b00110_xxx → REG1 in low 3 bits
        lo = (reg2 << 5)       # REG2 in top 3 bits of second byte
        members.append(ClusterMember(
            address=0x1000 + i * 2,
            raw_bytes=bytes([hi, lo]),
            text=f"r{i} = r{reg2}",
            bits=f"{hi:08b}{lo:08b}",
            tokens=[f"r{i}", "=", f"r{reg2}"],
        ))
    return Cluster(
        id=cluster_id,
        size=2,
        type_pattern=("WORD", "=", "WORD"),
        bit_mask=identify_fixed_bits([f"{(0x30 | i):08b}{(((i + 1) % n_members) << 5):08b}" for i in range(n_members)]),
        member_count=n_members,
        members=members,
    )


# ── Fixtures ──


@pytest.fixture
def pipeline_config():
    return PipelineConfig(
        project=ProjectConfig(
            name="test",
            assembly_path=os.path.join(FIXTURES, "sample_objdump.txt"),
        ),
    )


@pytest.fixture
def sample_cluster():
    return _make_sample_cluster()


@pytest.fixture
def canned_responses():
    """Default v4 canned responses: agents return valid JSON per their contracts."""
    return {
        "text_interpreter": [
            '{"pattern": "{REG1} = {REG2}", "placeholders": {"REG1": 0, "REG2": 2}, '
            '"description": "register move", "notes": []}'
        ],
        "bit_interpreter": [
            '{"fields": [{"name": "REG1", "pos_start": 0, "pos_end": 2, "width": 3, '
            '"match_rate": 1.0, "value_mapping": {"r0": 0, "r1": 1}}, '
            '{"name": "REG2", "pos_start": 3, "pos_end": 5, "width": 3, '
            '"match_rate": 1.0, "value_mapping": {"r0": 0, "r1": 1}}], '
            '"unmapped_placeholders": [], "unmapped_bit_ranges": [], "notes": []}'
        ],
        "knowledge_manager": [
            '{"entries_added": ["register:r0", "instruction:c_2b_000"], '
            '"entries_updated": [], "conflicts_found": [], "notes": []}'
        ],
        "supervisor": [
            '{"decision": "continue", "reasoning": "Work looks good", '
            '"correction_target": null, "correction_feedback": null}',
            '{"decision": "terminate", "reasoning": "All clusters done", '
            '"correction_target": null, "correction_feedback": null}',
        ],
    }


@pytest.fixture
def canned_responses_correct():
    """Canned responses where supervisor corrects an agent.

    Bit_interpreter is fully deterministic post-imm_recovery and has no
    LLM hook to respond to corrections, so the correction target is
    text_interpreter here. The retry produces a refined pattern that
    leads the supervisor to terminate.
    """
    return {
        "text_interpreter": [
            '{"pattern": "{REG1} = ?", "placeholders": {"REG1": 0}, '
            '"description": "initial guess", "notes": []}',
            '{"pattern": "{REG1} = {REG2}", "placeholders": {"REG1": 0, "REG2": 2}, '
            '"description": "register move (refined)", "notes": []}',
        ],
        "knowledge_manager": [
            '{"entries_added": [], "entries_updated": [], "conflicts_found": [], "notes": []}',
            '{"entries_added": ["instruction:c_2b_000"], "entries_updated": [], '
            '"conflicts_found": [], "notes": []}',
        ],
        "supervisor": [
            '{"decision": "correct", "reasoning": "Text interpreter missed an operand", '
            '"correction_target": "text_interpreter", '
            '"correction_feedback": "Re-examine the operand pattern"}',
            '{"decision": "terminate", "reasoning": "Done after correction"}',
        ],
    }


@pytest.fixture
def canned_responses_escalate():
    """Canned responses where supervisor escalates immediately."""
    return {
        "text_interpreter": [
            '{"pattern": "{REG1} = {REG2}", "placeholders": {"REG1": 0, "REG2": 2}, '
            '"description": "register move", "notes": []}'
        ],
        "bit_interpreter": [
            '{"fields": [], "unmapped_placeholders": ["REG1"], '
            '"unmapped_bit_ranges": [], "notes": []}'
        ],
        "knowledge_manager": [
            '{"entries_added": [], "entries_updated": [], "conflicts_found": [], "notes": []}'
        ],
        "supervisor": [
            '{"decision": "escalate", "reasoning": "Cannot resolve encoding"}',
        ],
    }


@pytest.fixture
def mock_invoke_all(monkeypatch, canned_responses):
    """Monkeypatch invoke_with_retries on all v4 agent modules."""
    mock_fn, call_counts = _make_mock_invoke(canned_responses)
    for mod in AGENT_MODULES:
        monkeypatch.setattr(f"{mod}.invoke_with_retries", mock_fn)
    return call_counts


@pytest.fixture
def mock_invoke_correct(monkeypatch, canned_responses_correct):
    """Monkeypatch with correction loop responses."""
    mock_fn, call_counts = _make_mock_invoke(canned_responses_correct)
    for mod in AGENT_MODULES:
        monkeypatch.setattr(f"{mod}.invoke_with_retries", mock_fn)
    return call_counts


@pytest.fixture
def mock_invoke_escalate(monkeypatch, canned_responses_escalate):
    """Monkeypatch with immediate escalation."""
    mock_fn, call_counts = _make_mock_invoke(canned_responses_escalate)
    for mod in AGENT_MODULES:
        monkeypatch.setattr(f"{mod}.invoke_with_retries", mock_fn)
    return call_counts


@pytest.fixture
def sample_state():
    """Minimal v4 PipelineState for TUI tests."""
    cluster = _make_sample_cluster()
    ta = TextAnalysis(
        id=f"ta_{cluster.id}",
        cluster_id=cluster.id,
        iteration=1,
        pattern="{REG1} = {REG2}",
        placeholders={"REG1": 0, "REG2": 2},
        description="register move",
    )
    bm = BitMapping(
        id=f"bm_{cluster.id}",
        cluster_id=cluster.id,
        iteration=1,
        fields=[
            FieldMapping("REG1", 0, 2, 3, 1.0, {"r0": 0, "r1": 1}),
            FieldMapping("REG2", 3, 5, 3, 1.0, {"r0": 0, "r1": 1}),
        ],
    )
    return PipelineState(
        instructions=[],
        endianness="little",
        clusters={cluster.id: cluster},
        text_analyses={ta.id: ta},
        bit_mappings={bm.id: bm},
        knowledge={
            "trait:instruction_sizes": TraitEntry(
                id="trait:instruction_sizes",
                category=KnowledgeCategory.TRAIT,
                status="confirmed",
                confidence=1.0,
                trait_type="instruction_sizes",
                value={"sizes": [2]},
            ),
        },
        iteration=1,
        current_cluster=None,
        supervisor_decision="escalate",
        correction_target=None,
        correction_feedback=None,
        coverage=0.0,
        agent_logs=[],
        iteration_summaries=[
            IterationSummary(
                iteration=1,
                coverage_before=0.0,
                coverage_after=0.0,
                coverage_delta=0.0,
                instructions_learned=[],
                knowledge_entries_created=1,
                knowledge_entries_confirmed=0,
                knowledge_entries_revised=0,
                knowledge_entries_deprecated=0,
                conflicts_resolved=0,
                target_description="c_2b_000",
                supervisor_decision="escalate",
                supervisor_reasoning="Human review needed",
                duration_seconds=0.0,
                agent_logs=[],
            ),
        ],
        error_log=[],
    )
