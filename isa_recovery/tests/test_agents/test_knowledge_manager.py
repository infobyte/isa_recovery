"""Tests for knowledge manager agent node."""

import json

import pytest

from agents.models import (
    AddressingModeEntry,
    BitMapping,
    ClusterStatus,
    FieldMapping,
    InstructionEntry,
    KnowledgeCategory,
    KnowledgeEntryV4,
    RegisterEntry,
    TextAnalysis,
    TraitEntry,
)
from agents.knowledge_manager import (
    knowledge_manager_node,
    _build_knowledge_entry,
    _normalize_field_dict,
    _auto_build_instruction_entry,
    _auto_register_registers,
    _auto_promote,
    _build_register_file,
    _detect_conflicts,
    _classify_value_mapped_fields,
    _split_instruction_entry,
    _build_context,
    _infer_branch_info_from_fields,
    _search_branch_info,
    _verify_branch_info,
)
from agents.models import RegisterFileEntry, FlagModelEntry
from agents.models import Cluster, ClusterMember
from tests.conftest import _make_sample_cluster


@pytest.fixture
def state_with_bit_mapping():
    cluster = _make_sample_cluster()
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
        fields=[
            FieldMapping("REG1", 0, 2, 3, 1.0, {"r0": 0, "r1": 1}),
            FieldMapping("REG2", 3, 5, 3, 1.0, {"r0": 0, "r1": 1}),
        ],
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
        },
        "agent_logs": [],
    }


def _mock_km(monkeypatch, actions_to_inject):
    """Helper: mock both make_knowledge_manager_tools and invoke_with_retries.

    actions_to_inject are written to the actions_out list that the node reads.
    """
    captured_actions_out = []

    def mock_make_tools(knowledge, actions_out=None, **kwargs):
        nonlocal captured_actions_out
        captured_actions_out = actions_out if actions_out is not None else []
        return []  # tools won't be called since invoke is mocked

    def mock_invoke(*args, **kwargs):
        for action in actions_to_inject:
            captured_actions_out.append(action)
        return ('{"done": true}', [])

    monkeypatch.setattr("agents.knowledge_manager.make_knowledge_manager_tools", mock_make_tools)
    monkeypatch.setattr("agents.knowledge_manager.invoke_with_retries", mock_invoke)


class TestBuildKnowledgeEntry:
    def test_register_entry(self):
        action = {
            "entry_id": "register:r0",
            "category": "register",
            "status": "hypothesis",
            "confidence": 0.8,
            "content": {"name": "r0", "encoding": 0},
        }
        entry = _build_knowledge_entry(action, "c_2b_000", 1)
        assert isinstance(entry, RegisterEntry)
        assert entry.name == "r0"
        assert entry.encoding == 0
        assert entry.evidence == ["c_2b_000"]

    def test_unknown_category(self):
        action = {
            "entry_id": "x:y",
            "category": "nonexistent",
            "status": "hypothesis",
            "confidence": 0.5,
            "content": {},
        }
        assert _build_knowledge_entry(action, "x", 0) is None


class TestKnowledgeManagerNode:
    def test_updates_cluster_status(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        _mock_km(monkeypatch, [])
        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)
        assert result["clusters"]["c_2b_000"].status == ClusterStatus.DONE

    def test_produces_log_entry(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        _mock_km(monkeypatch, [])
        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)
        assert len(result["agent_logs"]) == 1
        assert result["agent_logs"][0].agent == "knowledge_manager"

    def test_processes_add_tool_calls(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        _mock_km(monkeypatch, [{
            "action": "add",
            "entry_id": "register:r0",
            "category": "register",
            "status": "hypothesis",
            "confidence": 0.8,
            "content": {"name": "r0", "encoding": 0},
        }])

        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)
        assert "register:r0" in result["knowledge"]
        assert isinstance(result["knowledge"]["register:r0"], RegisterEntry)

    def test_processes_update_tool_calls(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        # Pre-populate knowledge with a register
        state_with_bit_mapping["knowledge"]["register:r0"] = RegisterEntry(
            id="register:r0",
            category=KnowledgeCategory.REGISTER,
            status="hypothesis",
            confidence=0.5,
            evidence=["c_2b_001"],
            name="r0",
            encoding=0,
        )

        _mock_km(monkeypatch, [{
            "action": "update",
            "entry_id": "register:r0",
            "updates": {"confidence": 0.9, "evidence": ["c_2b_000"]},
        }])

        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)
        updated = result["knowledge"]["register:r0"]
        assert updated.confidence == 0.9
        assert "c_2b_000" in updated.evidence
        assert "c_2b_001" in updated.evidence

    def test_update_instruction_fields(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        """update_entry should apply category-specific fields to InstructionEntry."""
        state_with_bit_mapping["knowledge"]["instruction:c_2b_000"] = InstructionEntry(
            id="instruction:c_2b_000",
            category=KnowledgeCategory.INSTRUCTION,
            status="confirmed",
            confidence=1.0,
            cluster_id="c_2b_000",
            # all other fields left at defaults (empty)
        )

        _mock_km(monkeypatch, [{
            "action": "update",
            "entry_id": "instruction:c_2b_000",
            "updates": {
                "opcode_mask": "1111000000000000",
                "opcode_value": "0000000000000000",
                "text_pattern": "add {REG1}, {REG2}",
                "size": 2,
                "sample_count": 10,
                "fields": [
                    {"name": "REG1", "pos_start": 3, "pos_end": 5, "width": 3, "match_rate": 1.0},
                    {"name": "REG2", "pos_start": 0, "pos_end": 2, "width": 3, "match_rate": 0.95},
                ],
            },
        }])

        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)
        entry = result["knowledge"]["instruction:c_2b_000"]
        assert isinstance(entry, InstructionEntry)
        assert entry.opcode_mask == "1111000000000000"
        assert entry.opcode_value == "0000000000000000"
        assert entry.text_pattern == "add {REG1}, {REG2}"
        assert entry.size == 2
        assert entry.sample_count == 10
        assert len(entry.fields) == 2
        assert entry.fields[0].name == "REG1"
        assert entry.fields[1].match_rate == 0.95

    def test_update_addressing_mode_fields(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        """update_entry should apply category-specific fields to AddressingModeEntry."""
        state_with_bit_mapping["knowledge"]["addressing_mode:imm4"] = AddressingModeEntry(
            id="addressing_mode:imm4",
            category=KnowledgeCategory.ADDRESSING_MODE,
            status="hypothesis",
            confidence=0.5,
        )

        _mock_km(monkeypatch, [{
            "action": "update",
            "entry_id": "addressing_mode:imm4",
            "updates": {
                "pattern": "4-bit immediate",
                "components": ["IMM1"],
                "seen_in_instructions": ["c_2b_001"],
                "confidence": 1.0,
                "status": "confirmed",
            },
        }])

        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)
        entry = result["knowledge"]["addressing_mode:imm4"]
        assert entry.pattern == "4-bit immediate"
        assert entry.components == ["IMM1"]
        assert entry.seen_in_instructions == ["c_2b_001"]
        assert entry.confidence == 1.0
        assert entry.status == "confirmed"


class TestNormalizeFieldDict:
    def test_bits_shorthand(self):
        """[15:12] → pos_start=12, pos_end=15, width=4."""
        result = _normalize_field_dict({"name": "REG1", "bits": "[15:12]", "match_rate": 1.0})
        assert result["pos_start"] == 12
        assert result["pos_end"] == 15
        assert result["width"] == 4
        assert result["match_rate"] == 1.0
        assert "bits" not in result

    def test_match_aliases(self):
        """match_confidence/confidence/correlation → match_rate."""
        for alias in ("match_confidence", "confidence", "correlation"):
            result = _normalize_field_dict({"name": "X", "pos_start": 0, "pos_end": 3, alias: 0.95})
            assert result["match_rate"] == 0.95, f"Failed for alias {alias}"

    def test_passthrough(self):
        """Correct dicts pass through unchanged (except width auto-compute)."""
        inp = {"name": "REG1", "pos_start": 3, "pos_end": 5, "match_rate": 1.0, "width": 3}
        result = _normalize_field_dict(inp)
        assert result["pos_start"] == 3
        assert result["pos_end"] == 5
        assert result["width"] == 3
        assert result["match_rate"] == 1.0

    def test_auto_width(self):
        """width auto-computed when missing."""
        result = _normalize_field_dict({"name": "X", "pos_start": 4, "pos_end": 7, "match_rate": 0.9})
        assert result["width"] == 4


class TestAutoBuildInstructionEntry:
    @pytest.fixture
    def cluster_and_analyses(self):
        cluster = _make_sample_cluster()
        ta = TextAnalysis(
            id="ta_c_2b_000", cluster_id="c_2b_000", iteration=1,
            pattern="{REG1} = {REG2}",
            placeholders={"REG1": 0, "REG2": 2},
            description="register move",
        )
        bm = BitMapping(
            id="bm_c_2b_000", cluster_id="c_2b_000", iteration=1,
            fields=[
                FieldMapping("REG1", 0, 2, 3, 1.0, {"r0": 0, "r1": 1}),
                FieldMapping("REG2", 3, 5, 3, 0.9, {"r0": 0, "r1": 1}),
            ],
        )
        return cluster, ta, bm

    def test_builds_fully_populated(self, cluster_and_analyses):
        cluster, ta, bm = cluster_and_analyses
        entry = _auto_build_instruction_entry(cluster, ta, bm, iteration=1)

        assert isinstance(entry, InstructionEntry)
        assert entry.id == "instruction:c_2b_000"
        assert entry.cluster_id == "c_2b_000"
        assert entry.size == 2
        assert entry.opcode_mask == "xxxxxxxxxxx00000"
        assert entry.opcode_value == "0000000000000000"
        assert entry.text_pattern == "{REG1} = {REG2}"
        assert entry.description == "register move"
        assert entry.sample_count == 5
        assert len(entry.fields) == 2
        assert entry.fields[0].name == "REG1"

    def test_confidence_from_match_rates(self, cluster_and_analyses):
        cluster, ta, bm = cluster_and_analyses
        entry = _auto_build_instruction_entry(cluster, ta, bm, iteration=1)
        # avg(1.0, 0.9) = 0.95
        assert entry.confidence == 0.95

    def test_confidence_penalized_by_unmapped(self, cluster_and_analyses):
        cluster, ta, bm = cluster_and_analyses
        bm.unmapped_placeholders = ["IMM1"]
        entry = _auto_build_instruction_entry(cluster, ta, bm, iteration=1)
        # avg(1.0, 0.9) - 0.1 = 0.85
        assert entry.confidence == 0.85

    def test_updates_existing(self, cluster_and_analyses):
        cluster, ta, bm = cluster_and_analyses
        existing = InstructionEntry(
            id="instruction:c_2b_000",
            category=KnowledgeCategory.INSTRUCTION,
            status="confirmed",
            confidence=0.5,
            evidence=["c_2b_000"],
            created_iteration=0,
            last_updated=0,
            cluster_id="c_2b_000",
        )
        entry = _auto_build_instruction_entry(cluster, ta, bm, iteration=2, existing=existing)

        assert entry is existing  # mutated in-place
        assert entry.status == "confirmed"  # preserved
        assert entry.text_pattern == "{REG1} = {REG2}"  # updated
        assert entry.size == 2
        assert len(entry.fields) == 2
        assert entry.confidence == 0.95  # max(0.5, 0.95)
        assert entry.last_updated == 2


class TestAutoPopulateInNode:
    def test_auto_builds_even_with_no_llm_actions(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        """Even with zero LLM tool calls, instruction entry is fully populated."""
        _mock_km(monkeypatch, [])
        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)

        assert "instruction:c_2b_000" in result["knowledge"]
        entry = result["knowledge"]["instruction:c_2b_000"]
        assert isinstance(entry, InstructionEntry)
        assert entry.size == 2
        assert entry.text_pattern == "{REG1} = {REG2}"
        assert entry.opcode_mask == "xxxxxxxxxxx00000"
        assert len(entry.fields) == 2


class TestCoverage:
    def test_computes_coverage(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        """Coverage computed from DONE clusters / total_instructions."""
        # Set total_instructions in trait
        state_with_bit_mapping["knowledge"]["trait:instruction_sizes"] = TraitEntry(
            id="trait:instruction_sizes",
            category=KnowledgeCategory.TRAIT,
            status="confirmed",
            confidence=1.0,
            trait_type="instruction_sizes",
            value={"sizes": [2], "total_instructions": 100},
        )
        _mock_km(monkeypatch, [])
        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)
        # Cluster has 5 members, total=100 → 5%
        assert result["coverage"] == pytest.approx(0.05)

    def test_coverage_fallback_no_trait(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        """Graceful fallback when trait entry missing total_instructions."""
        _mock_km(monkeypatch, [])
        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)
        assert result["coverage"] == 0.0


# ── Helpers for branch/mnemonic split tests ──


def _make_branch_cluster():
    """Cluster with 3 mnemonic variants: b, bne, be."""
    members = []
    # 16-bit instructions. Bits [7:6] encode the mnemonic.
    # b=0b00, bne=0b01, be=0b10
    mnemonics = [
        ("b", 0b00, 4),    # 4 samples
        ("bne", 0b01, 3),  # 3 samples
        ("be", 0b10, 2),   # 2 samples
    ]
    addr = 0x2000
    for mnemonic, enc, count in mnemonics:
        for i in range(count):
            # bits[7:6] = enc, rest varies
            val = (enc << 6) | (i & 0x3F)
            bits = format(val, "016b")
            members.append(ClusterMember(
                address=addr,
                raw_bytes=bytes([(val >> 8) & 0xFF, val & 0xFF]),
                text=f"{mnemonic} #-{i + 1}",
                bits=bits,
                tokens=[mnemonic, f"#-{i + 1}"],
            ))
            addr += 2

    return Cluster(
        id="c_2b_010",
        size=2,
        type_pattern=("WORD", "NUM"),
        bit_mask="00000000xx000000",  # bits 7:6 are 'x' (vary), rest fixed for simplicity
        member_count=len(members),
        members=members,
    )


def _make_branch_analyses(cluster):
    """TextAnalysis and BitMapping for the branch cluster."""
    ta = TextAnalysis(
        id=f"ta_{cluster.id}",
        cluster_id=cluster.id,
        iteration=1,
        pattern="{WORD1} {IMM1}",
        placeholders={"WORD1": 0, "IMM1": 1},
        description="branch instruction",
    )
    bm = BitMapping(
        id=f"bm_{cluster.id}",
        cluster_id=cluster.id,
        iteration=1,
        fields=[
            FieldMapping(
                "WORD1", 8, 9, 2, 1.0,
                value_mapping={"b": 0, "bne": 1, "be": 2},
            ),
            FieldMapping("IMM1", 10, 15, 6, 0.9),
        ],
    )
    return ta, bm


class TestClassifyValueMappedFields:
    def test_register_field_classified(self):
        """Field with value_mapping keys matching KB registers → register."""
        bm = BitMapping(
            id="bm_test", cluster_id="test", iteration=1,
            fields=[
                FieldMapping("REG1", 0, 2, 3, 1.0, {"r0": 0, "r1": 1}),
            ],
        )
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=1.0, name="r0", encoding=0,
            ),
        }
        reg_fields, ambig_fields = _classify_value_mapped_fields(bm, knowledge)
        assert len(reg_fields) == 1
        assert reg_fields[0].name == "REG1"
        assert len(ambig_fields) == 0

    def test_ambiguous_field_classified(self):
        """Field with value_mapping keys NOT in KB → ambiguous."""
        bm = BitMapping(
            id="bm_test", cluster_id="test", iteration=1,
            fields=[
                FieldMapping("WORD1", 6, 7, 2, 1.0, {"b": 0, "bne": 1, "be": 2}),
            ],
        )
        reg_fields, ambig_fields = _classify_value_mapped_fields(bm, {})
        assert len(reg_fields) == 0
        assert len(ambig_fields) == 1
        assert ambig_fields[0].name == "WORD1"

    def test_imm_field_ignored(self):
        """Field with value_mapping=None (IMM) → not in either list."""
        bm = BitMapping(
            id="bm_test", cluster_id="test", iteration=1,
            fields=[FieldMapping("IMM1", 0, 5, 6, 0.9)],
        )
        reg_fields, ambig_fields = _classify_value_mapped_fields(bm, {})
        assert len(reg_fields) == 0
        assert len(ambig_fields) == 0

    def test_mixed_fields(self):
        """Mix of register, ambiguous, and IMM fields."""
        bm = BitMapping(
            id="bm_test", cluster_id="test", iteration=1,
            fields=[
                FieldMapping("REG1", 0, 2, 3, 1.0, {"r0": 0, "r1": 1}),
                FieldMapping("WORD1", 6, 7, 2, 1.0, {"b": 0, "bne": 1}),
                FieldMapping("IMM1", 8, 11, 4, 0.9),
            ],
        )
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=1.0, name="r0", encoding=0,
            ),
        }
        reg_fields, ambig_fields = _classify_value_mapped_fields(bm, knowledge)
        assert len(reg_fields) == 1
        assert reg_fields[0].name == "REG1"
        assert len(ambig_fields) == 1
        assert ambig_fields[0].name == "WORD1"


class TestSplitInstructionEntry:
    @pytest.fixture
    def branch_data(self):
        cluster = _make_branch_cluster()
        ta, bm = _make_branch_analyses(cluster)
        auto_entry = _auto_build_instruction_entry(cluster, ta, bm, iteration=1)
        return auto_entry, cluster, ta, bm

    def test_produces_three_variants(self, branch_data):
        auto_entry, cluster, ta, bm = branch_data
        variants = _split_instruction_entry(auto_entry, cluster, ta, bm, "WORD1", 1)
        assert len(variants) == 3
        ids = {v.id for v in variants}
        assert ids == {
            "instruction:c_2b_010:b",
            "instruction:c_2b_010:bne",
            "instruction:c_2b_010:be",
        }

    def test_variant_opcode_mask_pinned(self, branch_data):
        auto_entry, cluster, ta, bm = branch_data
        variants = _split_instruction_entry(auto_entry, cluster, ta, bm, "WORD1", 1)
        by_id = {v.id: v for v in variants}

        # "b" has encoding=0 → bits[7:6]=00
        # String position for bit 7 = (16-1)-7 = 8, bit 6 = (16-1)-6 = 9
        v_b = by_id["instruction:c_2b_010:b"]
        assert v_b.opcode_mask[8] == "0"
        assert v_b.opcode_mask[9] == "0"

        # "bne" has encoding=1 → bits[7:6]=01
        v_bne = by_id["instruction:c_2b_010:bne"]
        assert v_bne.opcode_mask[8] == "0"
        assert v_bne.opcode_mask[9] == "1"

        # "be" has encoding=2 → bits[7:6]=10
        v_be = by_id["instruction:c_2b_010:be"]
        assert v_be.opcode_mask[8] == "1"
        assert v_be.opcode_mask[9] == "0"

    def test_variant_text_pattern_hardcoded(self, branch_data):
        auto_entry, cluster, ta, bm = branch_data
        variants = _split_instruction_entry(auto_entry, cluster, ta, bm, "WORD1", 1)
        by_id = {v.id: v for v in variants}

        assert by_id["instruction:c_2b_010:b"].text_pattern == "b {IMM1}"
        assert by_id["instruction:c_2b_010:bne"].text_pattern == "bne {IMM1}"
        assert by_id["instruction:c_2b_010:be"].text_pattern == "be {IMM1}"

    def test_variant_fields_exclude_split_field(self, branch_data):
        auto_entry, cluster, ta, bm = branch_data
        variants = _split_instruction_entry(auto_entry, cluster, ta, bm, "WORD1", 1)
        for v in variants:
            field_names = [f.name for f in v.fields]
            assert "WORD1" not in field_names
            assert "IMM1" in field_names

    def test_variant_sample_count_per_variant(self, branch_data):
        auto_entry, cluster, ta, bm = branch_data
        variants = _split_instruction_entry(auto_entry, cluster, ta, bm, "WORD1", 1)
        by_id = {v.id: v for v in variants}

        assert by_id["instruction:c_2b_010:b"].sample_count == 4
        assert by_id["instruction:c_2b_010:bne"].sample_count == 3
        assert by_id["instruction:c_2b_010:be"].sample_count == 2

    def test_unknown_field_returns_empty(self, branch_data):
        auto_entry, cluster, ta, bm = branch_data
        variants = _split_instruction_entry(auto_entry, cluster, ta, bm, "NONEXISTENT", 1)
        assert variants == []

    def test_bare_placeholder_substitution(self):
        """When pattern has bare placeholder (no braces), substitution still works."""
        cluster = _make_branch_cluster()
        ta, bm = _make_branch_analyses(cluster)
        # Override pattern to use bare placeholder (no braces) — like real TI output
        ta.pattern = "WORD1 # - NUM"
        auto_entry = _auto_build_instruction_entry(cluster, ta, bm, iteration=1)
        assert auto_entry.text_pattern == "WORD1 # - NUM"

        variants = _split_instruction_entry(auto_entry, cluster, ta, bm, "WORD1", 1)
        by_id = {v.id: v for v in variants}
        assert by_id["instruction:c_2b_010:b"].text_pattern == "b # - NUM"
        assert by_id["instruction:c_2b_010:bne"].text_pattern == "bne # - NUM"
        assert by_id["instruction:c_2b_010:be"].text_pattern == "be # - NUM"


class TestSplitToolVariantVisibility:
    def test_update_entry_finds_variants_after_split(self):
        """After split_instruction, update_entry can find variant entries in same LLM call."""
        from agents.tools import make_knowledge_manager_tools

        cluster = _make_branch_cluster()
        ta, bm = _make_branch_analyses(cluster)
        auto_entry = _auto_build_instruction_entry(cluster, ta, bm, iteration=1)

        knowledge: dict[str, KnowledgeEntryV4] = {auto_entry.id: auto_entry}
        actions_out: list[dict] = []
        split_context = {
            "auto_entry": auto_entry,
            "cluster": cluster,
            "text_analysis": ta,
            "bit_mapping": bm,
            "iteration": 1,
            "split_fn": _split_instruction_entry,
        }
        tools = make_knowledge_manager_tools(
            knowledge, actions_out, split_context=split_context,
        )
        tool_by_name = {t.name: t for t in tools}

        # Call split
        result = tool_by_name["split_instruction"].invoke({"field_name": "WORD1"})
        assert "instruction:c_2b_010:b" in result

        # Variants should now be visible in knowledge
        assert "instruction:c_2b_010:b" in knowledge
        assert "instruction:c_2b_010:bne" in knowledge
        assert "instruction:c_2b_010:be" in knowledge
        # Original should be removed
        assert auto_entry.id not in knowledge

        # update_entry should succeed on variants
        result = tool_by_name["update_entry"].invoke({
            "entry_id": "instruction:c_2b_010:b",
            "updates": {"description": "Unconditional branch"},
        })
        assert "error" not in result


class TestSplitNodeIntegration:
    def test_split_replaces_original(self, pipeline_config, monkeypatch):
        """When LLM calls split_instruction, original entry removed and variants added."""
        cluster = _make_branch_cluster()
        ta, bm = _make_branch_analyses(cluster)

        state = {
            "clusters": {cluster.id: cluster},
            "current_cluster": cluster.id,
            "iteration": 1,
            "text_analyses": {ta.id: ta},
            "bit_mappings": {bm.id: bm},
            "knowledge": {
                "trait:instruction_sizes": TraitEntry(
                    id="trait:instruction_sizes",
                    category=KnowledgeCategory.TRAIT,
                    status="confirmed", confidence=1.0,
                    trait_type="instruction_sizes",
                    value={"sizes": [2]},
                ),
            },
            "agent_logs": [],
        }

        # Mock: the LLM calls split_instruction("WORD1")
        captured_tools = []

        def mock_make_tools(knowledge, actions_out=None, *, split_context=None):
            nonlocal captured_tools
            from agents.tools import make_knowledge_manager_tools as real_make
            tools = real_make(knowledge, actions_out, split_context=split_context)
            captured_tools = tools
            return tools

        def mock_invoke(*args, **kwargs):
            # Find and call the split_instruction tool
            tools = kwargs.get("tools") or (args[2] if len(args) > 2 else captured_tools)
            for t in tools:
                if t.name == "split_instruction":
                    t.invoke({"field_name": "WORD1"})
                    break
            return ('{"done": true}', [])

        monkeypatch.setattr("agents.knowledge_manager.make_knowledge_manager_tools", mock_make_tools)
        monkeypatch.setattr("agents.knowledge_manager.invoke_with_retries", mock_invoke)

        result = knowledge_manager_node(state, pipeline_config)

        # Original combined entry should NOT be in output
        assert f"instruction:{cluster.id}" not in result["knowledge"]
        # All 3 variants should be present
        assert f"instruction:{cluster.id}:b" in result["knowledge"]
        assert f"instruction:{cluster.id}:bne" in result["knowledge"]
        assert f"instruction:{cluster.id}:be" in result["knowledge"]

    def test_no_ambiguous_fields_normal_behavior(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        """When all value-mapped fields are known registers, no split section, normal single entry."""
        # Pre-populate KB with register entries so fields are classified as register
        state_with_bit_mapping["knowledge"]["register:r0"] = RegisterEntry(
            id="register:r0", category=KnowledgeCategory.REGISTER,
            status="confirmed", confidence=1.0, name="r0", encoding=0,
        )
        state_with_bit_mapping["knowledge"]["register:r1"] = RegisterEntry(
            id="register:r1", category=KnowledgeCategory.REGISTER,
            status="confirmed", confidence=1.0, name="r1", encoding=1,
        )

        _mock_km(monkeypatch, [])
        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)

        # Should still have the single combined instruction entry
        assert "instruction:c_2b_000" in result["knowledge"]
        assert isinstance(result["knowledge"]["instruction:c_2b_000"], InstructionEntry)


class TestBuildContextAmbiguousFields:
    def test_ambiguous_section_present(self):
        """Context includes ambiguous fields section when they exist."""
        cluster = _make_branch_cluster()
        ta, bm = _make_branch_analyses(cluster)
        ambig = [bm.fields[0]]  # WORD1

        ctx = _build_context(cluster, ta, bm, {}, ambiguous_fields=ambig)
        assert "## Ambiguous Fields" in ctx
        assert "WORD1" in ctx
        assert 'split_instruction("WORD1")' in ctx

    def test_no_ambiguous_section_when_empty(self):
        """Context omits ambiguous fields section when none exist."""
        cluster = _make_branch_cluster()
        ta, bm = _make_branch_analyses(cluster)

        ctx = _build_context(cluster, ta, bm, {})
        assert "## Ambiguous Fields" not in ctx

    def test_related_entries_finds_split_variants(self):
        """Related KB entries lookup finds split variant entries via prefix match."""
        cluster = _make_branch_cluster()
        ta, bm = _make_branch_analyses(cluster)
        knowledge = {
            f"instruction:{cluster.id}:b": InstructionEntry(
                id=f"instruction:{cluster.id}:b",
                category=KnowledgeCategory.INSTRUCTION,
                status="hypothesis", confidence=0.9,
                cluster_id=cluster.id,
            ),
            f"instruction:{cluster.id}:bne": InstructionEntry(
                id=f"instruction:{cluster.id}:bne",
                category=KnowledgeCategory.INSTRUCTION,
                status="hypothesis", confidence=0.9,
                cluster_id=cluster.id,
            ),
        }

        ctx = _build_context(cluster, ta, bm, knowledge)
        assert f"instruction:{cluster.id}:b" in ctx
        assert f"instruction:{cluster.id}:bne" in ctx


class TestAutoRegisterRegisters:
    def test_creates_new_registers(self):
        bm = BitMapping(
            id="bm_test", cluster_id="test", iteration=1,
            fields=[
                FieldMapping("REG1", 0, 2, 3, 1.0, {"r0": 0, "r1": 1, "r3": 3}),
            ],
        )
        knowledge = {}
        changes = _auto_register_registers(bm, "c_test", 1, knowledge)
        assert len(changes) == 3
        assert "register:r0" in knowledge
        assert "register:r1" in knowledge
        assert "register:r3" in knowledge
        assert knowledge["register:r0"].encoding == 0
        assert knowledge["register:r3"].encoding == 3
        assert knowledge["register:r0"].evidence == ["c_test"]

    def test_corroborates_existing(self):
        bm = BitMapping(
            id="bm_test", cluster_id="test", iteration=2,
            fields=[
                FieldMapping("REG1", 0, 2, 3, 1.0, {"r0": 0}),
            ],
        )
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.8, evidence=["c_old"],
                name="r0", encoding=0,
            ),
        }
        changes = _auto_register_registers(bm, "c_test", 2, knowledge)
        assert any("CORROBORATE" in c for c in changes)
        r0 = knowledge["register:r0"]
        assert "c_test" in r0.evidence
        assert "c_old" in r0.evidence
        assert r0.confidence > 0.8

    def test_skips_non_reg_fields(self):
        bm = BitMapping(
            id="bm_test", cluster_id="test", iteration=1,
            fields=[
                FieldMapping("IMM1", 0, 7, 8, 0.9),
                FieldMapping("WORD1", 8, 9, 2, 1.0, {"b": 0, "bne": 1}),
            ],
        )
        knowledge = {}
        changes = _auto_register_registers(bm, "c_test", 1, knowledge)
        assert len(changes) == 0
        assert len(knowledge) == 0

    def test_no_duplicate_evidence(self):
        """Calling twice with same cluster doesn't duplicate evidence."""
        bm = BitMapping(
            id="bm_test", cluster_id="test", iteration=1,
            fields=[FieldMapping("REG1", 0, 2, 3, 1.0, {"r0": 0})],
        )
        knowledge = {}
        _auto_register_registers(bm, "c_test", 1, knowledge)
        _auto_register_registers(bm, "c_test", 2, knowledge)
        assert knowledge["register:r0"].evidence == ["c_test"]


class TestAutoPromote:
    def test_promotes_register_with_enough_evidence(self, pipeline_config):
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.9,
                evidence=["c1", "c2", "c3"],
                name="r0", encoding=0,
            ),
        }
        changes = _auto_promote(knowledge, pipeline_config)
        assert len(changes) == 1
        assert knowledge["register:r0"].status == "confirmed"

    def test_does_not_promote_low_confidence(self, pipeline_config):
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.5,
                evidence=["c1", "c2", "c3"],
                name="r0", encoding=0,
            ),
        }
        changes = _auto_promote(knowledge, pipeline_config)
        assert len(changes) == 0
        assert knowledge["register:r0"].status == "hypothesis"

    def test_does_not_promote_insufficient_evidence(self, pipeline_config):
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.95,
                evidence=["c1"],
                name="r0", encoding=0,
            ),
        }
        changes = _auto_promote(knowledge, pipeline_config)
        assert len(changes) == 0

    def test_skips_already_confirmed(self, pipeline_config):
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=1.0,
                evidence=["c1", "c2", "c3", "c4"],
                name="r0", encoding=0,
            ),
        }
        changes = _auto_promote(knowledge, pipeline_config)
        assert len(changes) == 0


class TestComputeSleighFragment:
    """`_compute_sleigh_fragment` builds a SleighFragment dict for an
    entry whose IMM field carries a recovered Solution. Returns None
    when no solution is present (backward compat).
    """

    def _make_cluster_with_solution_field(self):
        """Build a minimal cluster where IMM1 has a Solution attached.

        20 samples with raw_int = i * 4 in low bits, decoded_imm = i * 4
        (simple identity). The pipeline FieldMapping carries the
        serialized Solution; that's the trigger for fragment building.
        """
        from imm_recovery import Solution, solution_to_dict

        sol = Solution(
            f_name="identity",
            E=(0, 0, 1, 2, 4, 8, 16),  # shift_2 over 5 bits
            k=0, c=0, r=False,
            coverage=20, coverage_ratio=1.0,
        )

        members = []
        for i in range(20):
            raw = (i * 4) & 0xFF
            members.append(ClusterMember(
                address=0x1000 + i * 2,
                raw_bytes=raw.to_bytes(2, "little") + b"\x00\x00",
                text=f"ldi {i * 4}",
                bits=f"{raw:032b}",
                tokens=["ldi", "NUM"],
            ))
        from isatools.bit_analysis import identify_fixed_bits
        cluster = Cluster(
            id="c_4b_frag", size=4,
            type_pattern=("WORD", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members),
            members=members,
            status=ClusterStatus.PENDING,
        )
        ta = TextAnalysis(
            id="ta_c_4b_frag", cluster_id="c_4b_frag", iteration=0,
            pattern="ldi {IMM1}",
            placeholders={"IMM1": 1},
            description="load immediate",
        )
        field = FieldMapping(
            "IMM1", pos_start=24, pos_end=31, width=8,
            match_rate=1.0, encoding_type="shift_right_2",
            solution=solution_to_dict(sol),
            poc_coverage=1.0,
        )
        return cluster, ta, field

    def test_returns_dict_when_imm_field_has_solution(self):
        from agents.knowledge_manager import _compute_sleigh_fragment
        cluster, ta, field = self._make_cluster_with_solution_field()
        result = _compute_sleigh_fragment(cluster, ta, [field], mnemonic="ldi")
        assert result is not None
        assert "fields" in result
        assert "pattern" in result
        assert "display" in result
        # The display should reflect the supplied mnemonic.
        assert "ldi" in result["display"]

    def test_returns_none_when_no_imm_has_solution(self):
        """Backward compat: legacy entries without a Solution must not
        trigger fragment computation.
        """
        from agents.knowledge_manager import _compute_sleigh_fragment
        cluster, ta, field = self._make_cluster_with_solution_field()
        # Strip the Solution from the field.
        field.solution = None
        result = _compute_sleigh_fragment(cluster, ta, [field], mnemonic="ldi")
        assert result is None

    def test_auto_build_attaches_fragment_when_field_has_solution(self):
        from agents.knowledge_manager import _auto_build_instruction_entry
        cluster, ta, field = self._make_cluster_with_solution_field()
        bm = BitMapping(
            id=f"bm_{cluster.id}", cluster_id=cluster.id, iteration=0,
            fields=[field],
        )
        entry = _auto_build_instruction_entry(cluster, ta, bm, iteration=1)
        assert isinstance(entry, InstructionEntry)
        assert entry.sleigh_fragment is not None
        assert "pattern" in entry.sleigh_fragment


class TestVerifyBranchInfoViaSolution:
    """Solution-aware branch_info verification: when the field carries a
    recovered Solution, `_verify_branch_info` dispatches to a path that
    uses `Solution.reconstruct()` instead of the legacy linear formula.
    """

    def _build_pc_rel_cluster_with_solution(self, ok: bool):
        """Build a small MIPS-style PC-relative branch cluster with a
        Solution attached to IMM1.

        The Solution always computes `pc_next + (signed 16-bit imm)*4`.
        If `ok` is True, the cluster's labels match the Solution. If
        False, every label is off by 4 — Solution.reconstruct should
        predict the wrong value on every member.
        """
        from imm_recovery import Solution, solution_to_dict
        from isatools.bootstrap import tokenize_minimal

        # Build a tiny PC-rel branch: imm16 sign-extended × 4 + pc_next.
        # Bits [16:31] in MSB-first = LSB-first bits [0:15].
        # Solution: E = (0,0, bit0, bit1, ..., bit15) with sign-ext from bit15.
        # k = 0, c = 0, r = True.
        e_rows: list[int] = [0, 0]  # leading zeros → scale × 4
        for i in range(16):
            e_rows.append(1 << i)
        # Sign-extend: replicate top bit
        for _ in range(32 - len(e_rows)):
            e_rows.append(1 << 15)

        sol = Solution(
            f_name="identity",
            E=tuple(e_rows),
            k=0, c=0, r=True,
            coverage=3, coverage_ratio=1.0,
        )

        members = []
        for i, (word, target, addr) in enumerate([
            (0x1000fff7, 0x403940, 0x403960),  # imm=-9, target=0x403940
            (0x10000004, 0x403974, 0x403960),  # imm=+4, target=0x403974
            (0x10000000, 0x403964, 0x403960),  # imm=0, target=0x403964
        ]):
            actual_target = target if ok else (target + 4)
            text = f"beq $0,$0,0x{actual_target:08x}"
            bits = format(word, "032b")
            toks = tokenize_minimal(text)
            members.append(ClusterMember(
                address=addr, raw_bytes=word.to_bytes(4, "big"),
                text=text, bits=bits, tokens=toks,
            ))
        cluster = Cluster(id="c_4b_beq", size=4, type_pattern=("WORD",),
                          bit_mask="0" * 32, member_count=len(members),
                          members=members, status=ClusterStatus.PENDING)
        # The branch target is the LAST `NUM` token (the first two NUMs
        # are register numbers like `$0`).
        toks = members[0].tokens
        imm_col = len(toks) - 1 - toks[::-1].index("NUM")
        ta = TextAnalysis(id="ta", cluster_id="c_4b_beq", iteration=0,
                          pattern="beq {REG1},{REG2},{IMM1}",
                          placeholders={"IMM1": imm_col},
                          description="beq")
        bm = BitMapping(
            id="bm", cluster_id="c_4b_beq", iteration=0,
            fields=[FieldMapping(
                "IMM1", 16, 31, 16, 1.0,
                encoding_type="pc_relative_next_shift_2_twos_complement",
                solution=solution_to_dict(sol),
                poc_coverage=1.0,
            )],
        )
        return cluster, ta, bm

    def test_solution_path_used_when_field_has_solution(self):
        cluster, ta, bm = self._build_pc_rel_cluster_with_solution(ok=True)
        bi = {"field": "IMM1", "relative_to": "inst_next",
              "scale": 4, "signed": True}
        matches, total, failures, isa_switch = _verify_branch_info(
            cluster, ta, bm, bi,
        )
        assert (matches, total) == (3, 3)
        assert failures == []

    def test_solution_path_reports_failures_when_labels_diverge(self):
        cluster, ta, bm = self._build_pc_rel_cluster_with_solution(ok=False)
        bi = {"field": "IMM1", "relative_to": "inst_next",
              "scale": 4, "signed": True}
        matches, total, failures, isa_switch = _verify_branch_info(
            cluster, ta, bm, bi,
        )
        assert matches == 0
        assert total == 3
        assert failures  # at least one human-readable mismatch surfaced
        assert "(via Solution)" in failures[0]


class TestDowngradeOnLowPocCoverage:
    """Standalone test of the IMM-coverage downgrade rule."""

    def _make_entry(self, *, fields: list[FieldMapping], status: str = "confirmed"):
        return InstructionEntry(
            id="instruction:c_4b_xx",
            category=KnowledgeCategory.INSTRUCTION,
            status=status, confidence=0.93,
            evidence=["c_4b_xx"],
            cluster_id="c_4b_xx", size=4,
            opcode_mask="x" * 8 + "0" * 24, opcode_value="0" * 32,
            fields=fields,
            sample_count=200,
        )

    def test_downgrades_when_imm_field_has_low_poc_coverage(self):
        from agents.knowledge_manager import _downgrade_on_low_poc_coverage
        entry = self._make_entry(fields=[
            FieldMapping("IMM1", 0, 11, 12, 0.8, encoding_type="direct",
                         poc_coverage=0.80),
        ])
        msg = _downgrade_on_low_poc_coverage(entry, iteration=5)
        assert msg is not None
        assert "IMM-RESOLUTION-FAILED" in msg
        assert entry.status == "hypothesis"
        assert entry.confidence <= 0.5
        assert any("poc_coverage_low" in e for e in entry.evidence)

    def test_downgrades_when_imm_placeholder_unmapped(self):
        """Bug fix: an entry confirmed despite an IMM placeholder that
        the bit interpreter could not resolve (e.g. pi32v2's modified-
        immediate-with-NOT encoding) must be demoted — even though no
        `poc_coverage` value is present to fail the threshold check.
        """
        from agents.knowledge_manager import _downgrade_on_low_poc_coverage
        entry = self._make_entry(fields=[
            FieldMapping("REG1", 0, 4, 5, 1.0, encoding_type="direct"),
            FieldMapping("IMM1", 5, 16, 12, 1.0, encoding_type="direct"),
            # IMM2 missing from `fields` despite appearing in pattern
        ])
        entry.text_pattern = "[{REG1}+{IMM1}] &= {IMM2}"
        msg = _downgrade_on_low_poc_coverage(entry, iteration=5)
        assert msg is not None
        assert "IMM-RESOLUTION-FAILED" in msg
        assert "unmapped" in msg.lower()
        assert entry.status == "hypothesis"
        assert entry.confidence <= 0.5
        assert any("unmapped_imm: IMM2" in e for e in entry.evidence)

    def test_no_downgrade_when_all_imm_placeholders_mapped(self):
        """An entry whose pattern contains IMM1 and IMM2, both present
        in `fields`, must NOT be downgraded by the unmapped-IMM rule.
        """
        from agents.knowledge_manager import _downgrade_on_low_poc_coverage
        entry = self._make_entry(fields=[
            FieldMapping("IMM1", 0, 11, 12, 1.0, encoding_type="direct"),
            FieldMapping("IMM2", 12, 23, 12, 1.0, encoding_type="direct"),
        ])
        entry.text_pattern = "op {IMM1}, {IMM2}"
        msg = _downgrade_on_low_poc_coverage(entry, iteration=5)
        assert msg is None
        assert entry.status == "confirmed"

    def test_no_downgrade_when_coverage_meets_threshold(self):
        from agents.knowledge_manager import _downgrade_on_low_poc_coverage
        entry = self._make_entry(fields=[
            FieldMapping("IMM1", 0, 11, 12, 1.0, encoding_type="direct",
                         poc_coverage=0.96),
        ])
        msg = _downgrade_on_low_poc_coverage(entry, iteration=5)
        assert msg is None
        assert entry.status == "confirmed"

    def test_no_downgrade_when_no_imm_field_has_poc_coverage(self):
        """A pre-imm_recovery entry (no `poc_coverage` set) should not be
        touched — backward compatibility.
        """
        from agents.knowledge_manager import _downgrade_on_low_poc_coverage
        entry = self._make_entry(fields=[
            FieldMapping("IMM1", 0, 11, 12, 1.0, encoding_type="direct"),
        ])
        msg = _downgrade_on_low_poc_coverage(entry, iteration=5)
        assert msg is None
        assert entry.status == "confirmed"

    def test_idempotent_on_already_hypothesis_entry(self):
        from agents.knowledge_manager import _downgrade_on_low_poc_coverage
        entry = self._make_entry(
            status="hypothesis",
            fields=[FieldMapping(
                "IMM1", 0, 11, 12, 0.8, encoding_type="direct",
                poc_coverage=0.80,
            )],
        )
        # Already hypothesis — no further action.
        msg = _downgrade_on_low_poc_coverage(entry, iteration=5)
        assert msg is None
        assert entry.status == "hypothesis"
        # Evidence is NOT re-appended on repeat calls.
        assert sum(1 for e in entry.evidence if "poc_coverage_low" in e) == 0


class TestAutoPromoteD2Gate:
    """D2 overfit gate: a hypothesis instruction can't be confirmed until
    `sample_count >= 2 * variable_bits`. Stops POC equations from being
    trusted on under-sampled clusters where they may have overfit.
    """

    def _make_entry(
        self, *, opcode_mask: str, sample_count: int,
        confidence: float = 0.95, status: str = "hypothesis",
    ) -> InstructionEntry:
        return InstructionEntry(
            id="instruction:c_4b_xx",
            category=KnowledgeCategory.INSTRUCTION,
            status=status, confidence=confidence,
            evidence=["c_4b_xx"],
            cluster_id="c_4b_xx", size=4,
            opcode_mask=opcode_mask, opcode_value="0" * len(opcode_mask),
            sample_count=sample_count,
        )

    def test_blocks_promotion_when_samples_below_2x_variable_bits(
        self, pipeline_config,
    ):
        """Mask with 10 variable bits + 15 samples (< 20 = 2×10) stays
        hypothesis even though confidence + sample threshold are met.
        """
        entry = self._make_entry(
            opcode_mask="x" * 10 + "0" * 22,  # 10 variable bits
            sample_count=15,
        )
        knowledge = {entry.id: entry}
        changes = _auto_promote(knowledge, pipeline_config)
        assert changes == []
        assert entry.status == "hypothesis"

    def test_allows_promotion_when_samples_meet_2x_variable_bits(
        self, pipeline_config,
    ):
        """20 samples + 10 variable bits exactly meets the 2× gate."""
        entry = self._make_entry(
            opcode_mask="x" * 10 + "0" * 22,
            sample_count=20,
        )
        knowledge = {entry.id: entry}
        changes = _auto_promote(knowledge, pipeline_config)
        assert len(changes) == 1
        assert entry.status == "confirmed"

    def test_no_variable_bits_skips_d2_gate(self, pipeline_config):
        """Edge case: opcode_mask with no 'x' bits (constant instruction)
        skips the D2 gate — there's nothing to overfit on.
        """
        entry = self._make_entry(
            opcode_mask="0" * 32,
            sample_count=20,
        )
        knowledge = {entry.id: entry}
        changes = _auto_promote(knowledge, pipeline_config)
        assert len(changes) == 1
        assert entry.status == "confirmed"


class TestBuildRegisterFile:
    def test_creates_register_file(self):
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.9,
                name="r0", encoding=0,
            ),
            "register:r5": RegisterEntry(
                id="register:r5", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.8,
                name="r5", encoding=5,
            ),
            "register:r7": RegisterEntry(
                id="register:r7", category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=1.0,
                name="r7", encoding=7,
            ),
        }
        changes = _build_register_file(knowledge, 1)
        assert len(changes) == 1
        rf = knowledge["register_file:default"]
        assert isinstance(rf, RegisterFileEntry)
        assert rf.register_count == 3
        assert rf.encoding_width == 3  # ceil(log2(7+1)) = 3
        assert rf.max_encoding == 7
        assert rf.registers == ["register:r0", "register:r5", "register:r7"]

    def test_updates_existing_register_file(self):
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.9,
                name="r0", encoding=0,
            ),
            "register_file:default": RegisterFileEntry(
                id="register_file:default",
                category=KnowledgeCategory.REGISTER_FILE,
                status="hypothesis", confidence=0.5,
                file_name="default", register_count=1,
            ),
        }
        changes = _build_register_file(knowledge, 2)
        assert any("AUTO-UPDATE" in c for c in changes)
        rf = knowledge["register_file:default"]
        assert rf.register_count == 1
        assert rf.last_updated == 2

    def test_excludes_rejected(self):
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="rejected", confidence=0.1,
                name="r0", encoding=0,
            ),
        }
        changes = _build_register_file(knowledge, 1)
        assert len(changes) == 0

    def test_special_roles(self):
        knowledge = {
            "register:sp": RegisterEntry(
                id="register:sp", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.9,
                name="sp", encoding=28, role="sp",
            ),
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.9,
                name="r0", encoding=0,
            ),
        }
        _build_register_file(knowledge, 1)
        rf = knowledge["register_file:default"]
        assert rf.special_roles == {"sp": "register:sp"}


class TestDetectConflicts:
    def test_register_encoding_conflict(self):
        cluster = _make_sample_cluster()
        bm = BitMapping(
            id="bm_test", cluster_id=cluster.id, iteration=1,
            fields=[FieldMapping("REG1", 0, 2, 3, 0.8, {"r0": 7})],
        )
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=0.95,
                evidence=["c1", "c2", "c3", "c4"],
                name="r0", encoding=0,
            ),
        }
        conflicts = _detect_conflicts(cluster, bm, knowledge)
        assert len(conflicts) == 1
        assert "encoding=0" in conflicts[0]
        assert "encoding=7" in conflicts[0]

    def test_no_conflict_when_encoding_matches(self):
        cluster = _make_sample_cluster()
        bm = BitMapping(
            id="bm_test", cluster_id=cluster.id, iteration=1,
            fields=[FieldMapping("REG1", 0, 2, 3, 1.0, {"r0": 0})],
        )
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=0.95,
                name="r0", encoding=0,
            ),
        }
        conflicts = _detect_conflicts(cluster, bm, knowledge)
        assert len(conflicts) == 0

    def test_opcode_overlap_detected(self):
        cluster = _make_sample_cluster()
        # Two instructions with same size and identical fixed bits
        knowledge = {
            f"instruction:{cluster.id}": InstructionEntry(
                id=f"instruction:{cluster.id}",
                category=KnowledgeCategory.INSTRUCTION,
                status="hypothesis", confidence=0.9,
                cluster_id=cluster.id,
                size=2,
                opcode_mask="00110xxxxxxxxxxx",
                opcode_value="0011000000000000",
            ),
            "instruction:c_2b_999": InstructionEntry(
                id="instruction:c_2b_999",
                category=KnowledgeCategory.INSTRUCTION,
                status="hypothesis", confidence=0.9,
                cluster_id="c_2b_999",
                size=2,
                opcode_mask="00110xxxxxxxxxxx",
                opcode_value="0011000000000000",
            ),
        }
        conflicts = _detect_conflicts(cluster, BitMapping(
            id="bm_test", cluster_id=cluster.id, iteration=1, fields=[],
        ), knowledge)
        assert any("Opcode overlap" in c for c in conflicts)


class TestToolValidation:
    def test_update_rejects_encoding_change_on_confirmed(self):
        """update_entry rejects encoding changes on confirmed registers."""
        from agents.tools import make_knowledge_manager_tools
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0", category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=0.95,
                evidence=["c1", "c2", "c3"],
                name="r0", encoding=0,
            ),
        }
        tools = make_knowledge_manager_tools(knowledge, [])
        update = next(t for t in tools if t.name == "update_entry")
        result = json.loads(update.invoke({
            "entry_id": "register:r0",
            "updates": {"encoding": 7},
        }))
        assert "error" in result
        assert "Cannot change encoding" in result["error"]

    def test_update_rejects_duplicate_role(self):
        """update_entry rejects assigning a role that another register has."""
        from agents.tools import make_knowledge_manager_tools
        knowledge = {
            "register:sp": RegisterEntry(
                id="register:sp", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.8,
                name="sp", encoding=28, role="sp",
            ),
            "register:r13": RegisterEntry(
                id="register:r13", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.7,
                name="r13", encoding=13,
            ),
        }
        tools = make_knowledge_manager_tools(knowledge, [])
        update = next(t for t in tools if t.name == "update_entry")
        result = json.loads(update.invoke({
            "entry_id": "register:r13",
            "updates": {"role": "sp"},
        }))
        assert "error" in result
        assert "already assigned" in result["error"]

    def test_update_allows_role_on_empty(self):
        """update_entry allows setting a role when no other register has it."""
        from agents.tools import make_knowledge_manager_tools
        knowledge = {
            "register:sp": RegisterEntry(
                id="register:sp", category=KnowledgeCategory.REGISTER,
                status="hypothesis", confidence=0.8,
                name="sp", encoding=28,
            ),
        }
        actions_out = []
        tools = make_knowledge_manager_tools(knowledge, actions_out)
        update = next(t for t in tools if t.name == "update_entry")
        result = json.loads(update.invoke({
            "entry_id": "register:sp",
            "updates": {"role": "sp"},
        }))
        assert "error" not in result
        assert len(actions_out) == 1

    def test_get_instructions_filters(self):
        """get_instructions filters by category and status."""
        from agents.tools import make_knowledge_manager_tools
        knowledge = {
            "instruction:c_4b_001": InstructionEntry(
                id="instruction:c_4b_001", category=KnowledgeCategory.INSTRUCTION,
                status="hypothesis", confidence=0.9,
                cluster_id="c_4b_001", size=4,
                text_pattern="add {REG1}, {REG2}",
                instr_category="alu", mnemonic="add",
            ),
            "instruction:c_4b_002": InstructionEntry(
                id="instruction:c_4b_002", category=KnowledgeCategory.INSTRUCTION,
                status="hypothesis", confidence=0.8,
                cluster_id="c_4b_002", size=4,
                text_pattern="ldr {REG1}, [{REG2}]",
                instr_category="load", mnemonic="ldr",
            ),
        }
        tools = make_knowledge_manager_tools(knowledge, [])
        get_instrs = next(t for t in tools if t.name == "get_instructions")

        # No filter
        result = json.loads(get_instrs.invoke({}))
        assert len(result) == 2

        # Filter by category
        result = json.loads(get_instrs.invoke({"category": "alu"}))
        assert len(result) == 1
        assert result[0]["mnemonic"] == "add"


class TestNodeAutoRegisters:
    def test_node_auto_registers_from_reg_fields(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        """The node auto-registers registers from REG fields deterministically."""
        def mock_make_tools(knowledge, actions_out=None, **kwargs):
            return []

        def mock_invoke(*args, **kwargs):
            return ('{"done": true}', [])

        monkeypatch.setattr("agents.knowledge_manager.make_knowledge_manager_tools", mock_make_tools)
        monkeypatch.setattr("agents.knowledge_manager.invoke_with_retries", mock_invoke)

        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)

        # Registers should be auto-created even with no LLM actions
        assert "register:r0" in result["knowledge"]
        assert "register:r1" in result["knowledge"]
        assert isinstance(result["knowledge"]["register:r0"], RegisterEntry)
        assert result["knowledge"]["register:r0"].encoding == 0

    def test_node_builds_register_file(self, state_with_bit_mapping, pipeline_config, monkeypatch):
        """The node builds a RegisterFileEntry from auto-registered registers."""
        def mock_make_tools(knowledge, actions_out=None, **kwargs):
            return []

        def mock_invoke(*args, **kwargs):
            return ('{"done": true}', [])

        monkeypatch.setattr("agents.knowledge_manager.make_knowledge_manager_tools", mock_make_tools)
        monkeypatch.setattr("agents.knowledge_manager.invoke_with_retries", mock_invoke)

        result = knowledge_manager_node(state_with_bit_mapping, pipeline_config)
        assert "register_file:default" in result["knowledge"]
        rf = result["knowledge"]["register_file:default"]
        assert isinstance(rf, RegisterFileEntry)
        assert rf.register_count == 2


class TestInferBranchInfoFromFields:
    """_infer_branch_info_from_fields parses encoding_type tags emitted by
    bit_interpreter into the branch_info dict consumed by the SLEIGH
    generator's Rel_* subtable builder.
    """

    def _fm(self, encoding_type: str) -> FieldMapping:
        return FieldMapping(
            name="IMM1", pos_start=0, pos_end=25,
            width=26, match_rate=1.0, value_mapping=None,
            encoding_type=encoding_type,
        )

    def test_returns_none_for_ambiguous_tags(self):
        # `direct` and `twos_complement` are common non-branch encodings —
        # leave the call to the LLM. Empty field list → None.
        assert _infer_branch_info_from_fields([self._fm("direct")]) is None
        assert _infer_branch_info_from_fields([self._fm("twos_complement")]) is None
        assert _infer_branch_info_from_fields([]) is None

    def test_shift_right_n_returns_absolute_branch_info(self):
        # MIPS J-type: 26-bit field, shift 2, no PC base. The BI tag
        # `shift_right_2` is overwhelmingly diagnostic of absolute jumps
        # (it implies pc_relative_* was empirically rejected), so we now
        # auto-fill as `relative_to: "absolute"` instead of leaving the
        # LLM to author the encoding facts. See the busybox/jal regression
        # this fix targets.
        info = _infer_branch_info_from_fields([self._fm("shift_right_2")])
        assert info == {
            "field": "IMM1", "relative_to": "absolute",
            "scale": 4, "signed": False,
        }
        # And other shift values:
        info1 = _infer_branch_info_from_fields([self._fm("shift_right_1")])
        assert info1["scale"] == 2
        info3 = _infer_branch_info_from_fields([self._fm("shift_right_3")])
        assert info3["scale"] == 8

    def test_pc_relative_start_unscaled(self):
        info = _infer_branch_info_from_fields([self._fm("pc_relative_start")])
        assert info == {
            "field": "IMM1", "relative_to": "inst_start",
            "scale": 1, "signed": False,
        }

    def test_pc_relative_start_scaled(self):
        info = _infer_branch_info_from_fields([self._fm("pc_relative_start_shift_2")])
        assert info["relative_to"] == "inst_start"
        assert info["scale"] == 4  # 2 ** 2
        assert info["signed"] is False

    def test_pc_relative_next_scaled(self):
        info = _infer_branch_info_from_fields([self._fm("pc_relative_next_shift_1")])
        assert info["relative_to"] == "inst_next"
        assert info["scale"] == 2  # 2 ** 1
        assert info["signed"] is False

    def test_pc_relative_with_twos_complement(self):
        info = _infer_branch_info_from_fields([self._fm("pc_relative_start_twos_complement")])
        assert info["scale"] == 1
        assert info["signed"] is True

    def test_pc_relative_shifted_and_signed(self):
        """Backward branches: composed shift + twos_complement."""
        info = _infer_branch_info_from_fields(
            [self._fm("pc_relative_start_shift_2_twos_complement")]
        )
        assert info["relative_to"] == "inst_start"
        assert info["scale"] == 4
        assert info["signed"] is True

    def test_picks_first_pc_relative_field(self):
        """If a cluster somehow has multiple, we pick the first."""
        fm1 = FieldMapping("IMM1", 0, 10, 11, 1.0, None, encoding_type="direct")
        fm2 = FieldMapping("IMM2", 11, 20, 10, 1.0, None, encoding_type="pc_relative_next")
        info = _infer_branch_info_from_fields([fm1, fm2])
        assert info is not None
        assert info["field"] == "IMM2"
        assert info["relative_to"] == "inst_next"


class TestAutoBuildPopulatesBranchInfo:
    """_auto_build_instruction_entry must read encoding_type off fields and
    populate branch_info for the SLEIGH generator.
    """

    def test_new_entry_gets_branch_info_from_pc_relative_field(self):
        cluster = _make_sample_cluster()  # reused only for id/size/member_count
        ta = TextAnalysis(
            id="ta_x", cluster_id=cluster.id, iteration=0,
            pattern="bl {IMM1}", placeholders={"IMM1": 1},
            description="branch-and-link",
        )
        bm = BitMapping(
            id=f"bm_{cluster.id}", cluster_id=cluster.id, iteration=0,
            fields=[FieldMapping(
                "IMM1", 0, 25, 26, 1.0, None,
                encoding_type="pc_relative_start_shift_2",
            )],
        )
        entry = _auto_build_instruction_entry(cluster, ta, bm, iteration=1)
        assert entry.branch_info is not None
        assert entry.branch_info["relative_to"] == "inst_start"
        assert entry.branch_info["scale"] == 4

    def test_direct_immediate_leaves_branch_info_none(self):
        cluster = _make_sample_cluster()
        ta = TextAnalysis(
            id="ta_x", cluster_id=cluster.id, iteration=0,
            pattern="addi {IMM1}", placeholders={"IMM1": 1},
            description="add immediate",
        )
        bm = BitMapping(
            id=f"bm_{cluster.id}", cluster_id=cluster.id, iteration=0,
            fields=[FieldMapping(
                "IMM1", 0, 10, 11, 1.0, None, encoding_type="direct",
            )],
        )
        entry = _auto_build_instruction_entry(cluster, ta, bm, iteration=1)
        assert entry.branch_info is None

    def test_correction_path_does_not_overwrite_existing_branch_info(self):
        """LLM-set branch_info on an existing entry must survive a re-run."""
        cluster = _make_sample_cluster()
        ta = TextAnalysis(
            id="ta_x", cluster_id=cluster.id, iteration=0,
            pattern="bl {IMM1}", placeholders={"IMM1": 1},
            description="bl",
        )
        bm = BitMapping(
            id=f"bm_{cluster.id}", cluster_id=cluster.id, iteration=0,
            fields=[FieldMapping(
                "IMM1", 0, 25, 26, 1.0, None,
                encoding_type="pc_relative_start_shift_2",
            )],
        )
        existing = InstructionEntry(
            id=f"instruction:{cluster.id}",
            category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=0.9,
            evidence=[cluster.id],
            cluster_id=cluster.id, size=cluster.size,
            opcode_mask="", opcode_value="",
            fields=[],
            text_pattern="bl {IMM1}", description="bl",
            sample_count=cluster.member_count,
            branch_info={  # pretend an earlier LLM pass set this
                "field": "IMM1", "relative_to": "inst_next",
                "scale": 4, "signed": False,
            },
        )
        result = _auto_build_instruction_entry(cluster, ta, bm, 2, existing=existing)
        # LLM's inst_next should be preserved even though tag says inst_start.
        assert result.branch_info["relative_to"] == "inst_next"


class TestVerifyBranchInfo:
    """Confirm the branch_info verifier catches the MIPS jal target bug."""

    def _build_jal_cluster(self, word: int, target: int, addr: int):
        """Build a 1-member MIPS jal-like cluster from a real encoding."""
        from isatools.bootstrap import tokenize_minimal
        text = f"jal 0x{target:08x}"
        bits = format(word, "032b")
        toks = tokenize_minimal(text)
        m = ClusterMember(address=addr, raw_bytes=word.to_bytes(4, "big"),
                          text=text, bits=bits, tokens=toks)
        cluster = Cluster(id="c_4b_jal", size=4, type_pattern=("WORD", "NUM"),
                          bit_mask="0" * 32, member_count=1, members=[m],
                          status=ClusterStatus.PENDING)
        ta = TextAnalysis(id="ta_c_4b_jal", cluster_id="c_4b_jal", iteration=0,
                          pattern="jal {IMM1}",
                          placeholders={"IMM1": toks.index("NUM")},
                          description="jump and link")
        bm = BitMapping(
            id="bm_c_4b_jal", cluster_id="c_4b_jal", iteration=0,
            fields=[FieldMapping("IMM1", 6, 31, 26, 1.0,
                                 encoding_type="shift_right_2")],
        )
        return cluster, ta, bm

    def test_rejects_inst_start_for_absolute_jump(self):
        # Real busybox sample: PC=0x00403960, bytes 0x0c100e18 → target 0x00403860
        cluster, ta, bm = self._build_jal_cluster(0x0c100e18, 0x00403860, 0x00403960)
        bi_wrong = {"field": "IMM1", "relative_to": "inst_start",
                    "scale": 4, "signed": False}
        matches, total, failures, isa_switch = _verify_branch_info(
            cluster, ta, bm, bi_wrong,
        )
        assert (matches, total) == (0, 1)
        assert failures and "predicted=0x8071c0" in failures[0]
        assert isa_switch is False

    def test_accepts_absolute_for_absolute_jump(self):
        cluster, ta, bm = self._build_jal_cluster(0x0c100e18, 0x00403860, 0x00403960)
        bi_ok = {"field": "IMM1", "relative_to": "absolute",
                 "scale": 4, "signed": False}
        matches, total, failures, isa_switch = _verify_branch_info(
            cluster, ta, bm, bi_ok,
        )
        assert (matches, total) == (1, 1)
        assert failures == []
        assert isa_switch is False

    def test_accepts_inst_next_signed_for_pc_relative_branch(self):
        # MIPS beq with backward offset: PC=0x403960, imm=-9 (signed) → target 0x40393c
        # 0x1000fff7 = beq $0,$0,0x40393c:  imm16 = 0xfff7 = -9,  inst_next + (-9)*4 = 0x403940
        word = 0x1000fff7  # imm = -9 → target = 0x403964 + (-9*4) = 0x403940
        target = 0x403940
        from isatools.bootstrap import tokenize_minimal
        text = f"beq $0,$0,0x{target:08x}"
        bits = format(word, "032b")
        toks = tokenize_minimal(text)
        imm_col = len(toks) - 1 - toks[::-1].index("NUM")
        m = ClusterMember(address=0x403960, raw_bytes=word.to_bytes(4, "big"),
                          text=text, bits=bits, tokens=toks)
        cluster = Cluster(id="c_4b_beq", size=4, type_pattern=("WORD",),
                          bit_mask="0" * 32, member_count=1, members=[m],
                          status=ClusterStatus.PENDING)
        ta = TextAnalysis(id="ta", cluster_id="c_4b_beq", iteration=0,
                          pattern="beq {REG1},{REG2},{IMM1}",
                          placeholders={"IMM1": imm_col}, description="beq")
        bm = BitMapping(
            id="bm", cluster_id="c_4b_beq", iteration=0,
            fields=[FieldMapping(
                "IMM1", 16, 31, 16, 1.0,
                encoding_type="pc_relative_next_shift_2_twos_complement",
            )],
        )
        bi = {"field": "IMM1", "relative_to": "inst_next",
              "scale": 4, "signed": True}
        matches, total, failures, isa_switch = _verify_branch_info(
            cluster, ta, bm, bi,
        )
        assert (matches, total) == (1, 1)
        assert failures == []
        assert isa_switch is False

    def test_returns_zero_total_when_unverifiable(self):
        # branch_info.field does not match any FieldMapping.name → cannot verify.
        cluster, ta, bm = self._build_jal_cluster(0x0c100e18, 0x00403860, 0x00403960)
        bi = {"field": "DOES_NOT_EXIST", "relative_to": "absolute",
              "scale": 4, "signed": False}
        matches, total, _, isa_switch = _verify_branch_info(cluster, ta, bm, bi)
        assert total == 0
        assert isa_switch is False

    def test_detects_isa_switch_bit_pattern(self):
        # MIPS jalx: same arithmetic as jal (absolute/4/unsigned), but the
        # disassembler OR's an ISA-mode bit into the label LSB. Synthesize a
        # 2-member cluster: one exact match + one off-by-one (LSB set).
        # The verifier should return isa_switch=True and treat the off-by-one
        # as a non-fatal ISA-switch signature, not a hard failure.
        from isatools.bootstrap import tokenize_minimal

        # Member 1: exact match. imm26=0x00100E18, raw*4 = 0x00403860.
        w1, t1, a1 = 0x0c100e18, 0x00403860, 0x00403960
        text1 = f"jalx 0x{t1:08x}"
        toks1 = tokenize_minimal(text1)
        m1 = ClusterMember(address=a1, raw_bytes=w1.to_bytes(4, "big"),
                           text=text1, bits=format(w1, "032b"), tokens=toks1)

        # Member 2: ISA-switch bit set. imm26=0x00202778, raw*4 = 0x00809DE0,
        # but displayed target is 0x00809DE1 (LSB=1 → MIPS16/microMIPS).
        w2, t2, a2 = 0x74202778, 0x00809DE1, 0x00407160
        text2 = f"jalx 0x{t2:08x}"
        toks2 = tokenize_minimal(text2)
        m2 = ClusterMember(address=a2, raw_bytes=w2.to_bytes(4, "big"),
                           text=text2, bits=format(w2, "032b"), tokens=toks2)

        cluster = Cluster(id="c_4b_jalx", size=4, type_pattern=("WORD", "NUM"),
                          bit_mask="0" * 32, member_count=2, members=[m1, m2],
                          status=ClusterStatus.PENDING)
        ta = TextAnalysis(id="ta_c_4b_jalx", cluster_id="c_4b_jalx", iteration=0,
                          pattern="jalx {IMM1}",
                          placeholders={"IMM1": toks1.index("NUM")},
                          description="jump and link, exchange ISA")
        bm = BitMapping(
            id="bm_c_4b_jalx", cluster_id="c_4b_jalx", iteration=0,
            fields=[FieldMapping("IMM1", 6, 31, 26, 1.0,
                                 encoding_type="shift_right_2")],
        )
        bi = {"field": "IMM1", "relative_to": "absolute",
              "scale": 4, "signed": False}
        matches, total, failures, isa_switch = _verify_branch_info(
            cluster, ta, bm, bi,
        )
        assert (matches, total) == (1, 2)
        assert failures == []  # off-by-one doesn't count as a hard failure
        assert isa_switch is True


class TestBranchNumRegex:
    """`_BRANCH_NUM_RE` must extract numeric literals while skipping digits
    inside identifiers (e.g., register names like `r10`).

    Bug it guards against: an earlier lookbehind `(?<![a-zA-Z_])` only
    excluded letters and underscores. For multi-digit register names like
    `r10` it admitted the trailing `0` as a separate match (preceded by
    digit `1`, which the lookbehind allowed). This shifted `num_index` for
    every sample with such a register, scrambling label extraction in
    `_verify_branch_info` and making the verify match-rate unreliable.
    """

    def test_skips_digits_inside_multi_digit_register_name(self):
        from agents.knowledge_manager import _BRANCH_NUM_RE
        # 'r10' must contribute zero numbers; '16' and '22' contribute one each.
        nums = _BRANCH_NUM_RE.findall("if (r10 != 16) goto 22")
        assert nums == ["16", "22"], (
            f"expected ['16', '22']; got {nums} (regex captured a digit "
            f"from inside 'r10')"
        )

    def test_extracts_single_digit_register_and_imm_correctly(self):
        from agents.knowledge_manager import _BRANCH_NUM_RE
        # Single-digit reg 'r0' should still skip cleanly.
        nums = _BRANCH_NUM_RE.findall("if (r0 != 5) goto 10")
        assert nums == ["5", "10"]

    def test_extracts_hex_literals(self):
        from agents.knowledge_manager import _BRANCH_NUM_RE
        nums = _BRANCH_NUM_RE.findall("call 0xdeadbeef")
        assert nums == ["0xdeadbeef"]

    def test_extracts_negative_literals(self):
        from agents.knowledge_manager import _BRANCH_NUM_RE
        nums = _BRANCH_NUM_RE.findall("if (r0 != 88) goto -62")
        assert nums == ["88", "-62"]


class TestSearchBranchInfo:
    """`_search_branch_info` tries the 18-combination (relative_to, signed,
    scale) grid against the cluster's samples and returns the best-matching
    formula if ≥0.95 rate, else None."""

    def _build_backward_branch_cluster(self):
        """Build a synthetic MIPS-like beq cluster with backward offsets:
        operand is inst_next + sext_16(imm16) * 4, where imm16 is negative.
        Default formula `(absolute, unsigned, scale=2)` (a common wrong
        guess) should miss; `(inst_next, signed, scale=4)` should match."""
        from isatools.bootstrap import tokenize_minimal
        members = []
        # imm16 values (signed): -1, -2, -3, -4 → targets at pc+4 + imm*4
        for imm in [-1, -2, -3, -4]:
            pc = 0x401000 + (-imm) * 0x100   # any address; just make distinct
            target = pc + 4 + imm * 4
            imm_unsigned = (imm + (1 << 16)) & 0xFFFF
            word = 0x10000000 | imm_unsigned   # beq $0,$0,imm16
            text = f"beq $0,$0,0x{target:08x}"
            toks = tokenize_minimal(text)
            members.append(ClusterMember(
                address=pc, raw_bytes=word.to_bytes(4, "big"),
                text=text, bits=format(word, "032b"), tokens=toks,
            ))
        # Branch target is the LAST NUM token, not the first ($0 registers
        # tokenize as NUMs too).
        imm_col = len(members[0].tokens) - 1 - members[0].tokens[::-1].index("NUM")
        cluster = Cluster(
            id="c_4b_beq", size=4, type_pattern=("WORD",),
            bit_mask="0" * 32, member_count=4, members=members,
            status=ClusterStatus.PENDING,
        )
        ta = TextAnalysis(
            id="ta_c_4b_beq", cluster_id="c_4b_beq", iteration=0,
            pattern="beq $0,$0,{IMM1}",
            placeholders={"IMM1": imm_col},
            description="branch if equal",
        )
        bm = BitMapping(
            id="bm_c_4b_beq", cluster_id="c_4b_beq", iteration=0,
            fields=[FieldMapping("IMM1", 16, 31, 16, 1.0)],
        )
        return cluster, ta, bm

    def test_finds_correct_formula_for_pc_relative_signed_branch(self):
        cluster, ta, bm = self._build_backward_branch_cluster()
        # Wrong formula (a common LLM/default mistake): absolute + unsigned.
        wrong = {"field": "IMM1", "relative_to": "absolute",
                 "scale": 2, "signed": False}
        # Confirm it's wrong:
        matches, total, _, _ = _verify_branch_info(cluster, ta, bm, wrong)
        assert matches < total
        # Search finds the right one.
        result = _search_branch_info(cluster, ta, bm, wrong)
        assert result is not None
        f = result["formula"]
        assert f["relative_to"] == "inst_next"
        assert f["signed"] is True
        assert f["scale"] == 4
        assert result["rate"] == 1.0

    def test_returns_none_when_no_grid_formula_matches(self):
        """If the encoding needs something outside the standard grid (e.g.
        a scale not in {1, 2, 4}), the search finds nothing → None."""
        from isatools.bootstrap import tokenize_minimal
        # Construct: target = pc + imm * 3. Scale 3 isn't in the grid,
        # so no (relative_to, signed, scale ∈ {1,2,4}) combination works.
        members = []
        for imm in [0x10, 0x20, 0x30, 0x40]:
            pc = 0x500000 + imm * 0x100
            target = pc + imm * 3
            word = (0x55 << 24) | (imm << 16)
            text = f"weird {target:#010x}"
            toks = tokenize_minimal(text)
            members.append(ClusterMember(
                address=pc, raw_bytes=word.to_bytes(4, "big"),
                text=text, bits=format(word, "032b"), tokens=toks,
            ))
        imm_col = len(members[0].tokens) - 1 - members[0].tokens[::-1].index("NUM")
        cluster = Cluster(
            id="c_4b_weird", size=4, type_pattern=("WORD",),
            bit_mask="0" * 32, member_count=4, members=members,
            status=ClusterStatus.PENDING,
        )
        ta = TextAnalysis(
            id="ta", cluster_id="c_4b_weird", iteration=0,
            pattern="weird {IMM1}", placeholders={"IMM1": imm_col},
            description="",
        )
        bm = BitMapping(
            id="bm", cluster_id="c_4b_weird", iteration=0,
            fields=[FieldMapping("IMM1", 8, 15, 8, 1.0)],
        )
        wrong = {"field": "IMM1", "relative_to": "absolute",
                 "scale": 1, "signed": False}
        assert _search_branch_info(cluster, ta, bm, wrong) is None

    def test_returns_none_when_no_field(self):
        cluster, ta, bm = self._build_backward_branch_cluster()
        # branch_info without a `field` key — nothing to verify against.
        empty = {"relative_to": "absolute", "scale": 1, "signed": False}
        assert _search_branch_info(cluster, ta, bm, empty) is None

    def test_preserves_isa_switch_bit_annotation(self):
        """If the input formula has `isa_switch_bit=True`, the output
        formula should preserve it — that annotation is informational for
        downstream consumers and isn't affected by relative_to/signed/scale."""
        cluster, ta, bm = self._build_backward_branch_cluster()
        wrong = {"field": "IMM1", "relative_to": "absolute",
                 "scale": 2, "signed": False, "isa_switch_bit": True}
        result = _search_branch_info(cluster, ta, bm, wrong)
        assert result is not None
        assert result["formula"].get("isa_switch_bit") is True
