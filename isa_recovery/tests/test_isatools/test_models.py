"""Tests for isatools.models — all enums, dataclasses, properties, and validation."""

import pytest
from isatools.models import (
    FieldType, TokenType, KnowledgeStatus, ManagerAction, SupervisorDecision,
    RawInstruction, TextToken, InstructionInstance, InstructionGroup,
    BitField, ISAEntry, KnowledgeChange, KnowledgeEntry,
    Conflict, ManagerActionLog, UnknownInstruction, DisassemblyStats,
    AgentLogEntry, IterationSummary,
)


# ── Enum tests ──

class TestFieldType:
    def test_values(self):
        assert FieldType.REGISTER.value == "register"
        assert FieldType.IMMEDIATE.value == "immediate"
        assert FieldType.LABEL.value == "label"
        assert FieldType.FLAG.value == "flag"
        assert FieldType.SUB_OPCODE.value == "sub_opcode"
        assert FieldType.UNKNOWN.value == "unknown"

    def test_member_count(self):
        assert len(FieldType) == 6


class TestTokenType:
    def test_values(self):
        assert TokenType.REGISTER.value == "register"
        assert TokenType.IMMEDIATE.value == "immediate"
        assert TokenType.LABEL.value == "label"
        assert TokenType.OPERATOR.value == "operator"
        assert TokenType.BRACKET.value == "bracket"
        assert TokenType.PUNCTUATION.value == "punctuation"
        assert TokenType.KEYWORD.value == "keyword"
        assert TokenType.UNKNOWN.value == "unknown"

    def test_member_count(self):
        assert len(TokenType) == 8


class TestKnowledgeStatus:
    def test_values(self):
        assert KnowledgeStatus.HYPOTHESIS.value == "hypothesis"
        assert KnowledgeStatus.CONFIRMED.value == "confirmed"
        assert KnowledgeStatus.REVISED.value == "revised"
        assert KnowledgeStatus.DEPRECATED.value == "deprecated"


class TestManagerAction:
    def test_values(self):
        assert ManagerAction.ADDED.value == "added"
        assert ManagerAction.MERGED.value == "merged"
        assert ManagerAction.REJECTED.value == "rejected"
        assert ManagerAction.CONFLICT.value == "conflict"
        assert ManagerAction.UPDATED.value == "updated"


class TestSupervisorDecision:
    def test_values(self):
        assert SupervisorDecision.CONTINUE.value == "continue"
        assert SupervisorDecision.TERMINATE.value == "terminate"
        assert SupervisorDecision.PAUSE.value == "pause"


# ── RawInstruction ──

class TestRawInstruction:
    def test_creation(self):
        ri = RawInstruction(address=0x1000, raw_bytes=b"\x08\x40", text="r0 = b[r0+0]", size=2)
        assert ri.address == 0x1000
        assert ri.raw_bytes == b"\x08\x40"
        assert ri.text == "r0 = b[r0+0]"
        assert ri.size == 2

    def test_size_validation_passes(self):
        ri = RawInstruction(address=0, raw_bytes=b"\x01\x02\x03\x04", text="nop", size=4)
        assert ri.size == 4

    def test_size_validation_fails(self):
        with pytest.raises(ValueError, match="size.*must equal len"):
            RawInstruction(address=0, raw_bytes=b"\x01\x02", text="nop", size=3)


# ── TextToken ──

class TestTextToken:
    def test_creation(self):
        tok = TextToken(value="r3", token_type=TokenType.UNKNOWN, position=0, char_offset=0)
        assert tok.value == "r3"
        assert tok.token_type == TokenType.UNKNOWN


# ── InstructionGroup ──

class TestInstructionGroup:
    def _make_instance(self, bits: str) -> InstructionInstance:
        return InstructionInstance(
            address=0, raw_bytes=b"\x00", raw_bits=bits,
            text="nop", tokens=[], parsed_operands={},
        )

    def test_count_property(self):
        group = InstructionGroup(
            structural_pattern="{unk0} = {unk1}",
            size=2,
            operand_roles={},
            instances=[self._make_instance("0000000000000000") for _ in range(5)],
            text_pattern_examples=["r0 = r1"],
        )
        assert group.count == 5

    def test_all_bits_property(self):
        bits = ["1010101010101010", "0101010101010101", "1111000011110000"]
        group = InstructionGroup(
            structural_pattern="test",
            size=2,
            operand_roles={},
            instances=[self._make_instance(b) for b in bits],
            text_pattern_examples=[],
        )
        assert group.all_bits == bits

    def test_empty_group(self):
        group = InstructionGroup(
            structural_pattern="empty",
            size=2,
            operand_roles={},
            instances=[],
            text_pattern_examples=[],
        )
        assert group.count == 0
        assert group.all_bits == []


# ── BitField ──

class TestBitField:
    def test_creation_minimal(self):
        bf = BitField(name="dest", bit_range=(9, 6), field_type=FieldType.REGISTER, width=4)
        assert bf.name == "dest"
        assert bf.bit_range == (9, 6)
        assert bf.value_mapping is None
        assert bf.signed is False
        assert bf.shift == 0

    def test_creation_full(self):
        bf = BitField(
            name="imm", bit_range=(7, 0), field_type=FieldType.IMMEDIATE,
            width=8, signed=True, shift=2,
        )
        assert bf.signed is True
        assert bf.shift == 2


# ── ISAEntry ──

class TestISAEntry:
    def test_creation_with_defaults(self):
        entry = ISAEntry(
            id="load_reg_offset",
            text_pattern="{reg} = [{reg} + {imm}]",
            size=2,
            opcode_mask="1111110000000000",
            opcode_value="0011110000000000",
            fields=[],
            display_pattern="ld reg_d, [reg_s + imm]",
            semantic_description="Load word from register + offset",
        )
        assert entry.pcode_hint is None
        assert entry.sample_count == 0
        assert entry.confidence == 0.0
        assert entry.history == []

    def test_history_default_factory(self):
        e1 = ISAEntry(id="a", text_pattern="", size=2, opcode_mask="", opcode_value="",
                       fields=[], display_pattern="", semantic_description="")
        e2 = ISAEntry(id="b", text_pattern="", size=2, opcode_mask="", opcode_value="",
                       fields=[], display_pattern="", semantic_description="")
        e1.history.append("change1")
        assert e2.history == []  # independent lists


# ── KnowledgeChange ──

class TestKnowledgeChange:
    def test_creation(self):
        kc = KnowledgeChange(
            iteration=1, agent="pattern_finder", action="created",
            old_status=None, new_status="hypothesis",
            old_confidence=None, new_confidence=0.4,
            reasoning="Token r0 appears frequently",
            evidence={"count": 203}, timestamp="2024-01-01T00:00:00",
        )
        assert kc.action == "created"
        assert kc.old_status is None


# ── KnowledgeEntry ──

class TestKnowledgeEntry:
    def test_creation_with_default_history(self):
        ke = KnowledgeEntry(
            id="register:r0", category="register",
            value={"name": "r0", "encoding": 0, "bit_width": 4},
            confidence=0.4, status=KnowledgeStatus.HYPOTHESIS,
            created_iteration=1, last_updated_iteration=1,
        )
        assert ke.history == []
        assert ke.status == KnowledgeStatus.HYPOTHESIS

    def test_history_default_factory_independence(self):
        e1 = KnowledgeEntry(id="a", category="register", value={}, confidence=0.5,
                             status=KnowledgeStatus.HYPOTHESIS, created_iteration=1,
                             last_updated_iteration=1)
        e2 = KnowledgeEntry(id="b", category="register", value={}, confidence=0.5,
                             status=KnowledgeStatus.HYPOTHESIS, created_iteration=1,
                             last_updated_iteration=1)
        e1.history.append(KnowledgeChange(
            iteration=1, agent="test", action="created",
            old_status=None, new_status="hypothesis",
            old_confidence=None, new_confidence=0.5,
            reasoning="test", evidence={}, timestamp="now",
        ))
        assert len(e2.history) == 0


# ── Conflict ──

class TestConflict:
    def test_creation(self):
        c = Conflict(
            existing_entry_id="load_reg", proposed_entry_id="load_reg2",
            overlapping_bits="001111xxxxxxxxxx", conflict_type="sub_opcode",
            details="Proposed is more specific",
        )
        assert c.conflict_type == "sub_opcode"


# ── ManagerActionLog ──

class TestManagerActionLog:
    def test_creation_with_defaults(self):
        log = ManagerActionLog(
            action=ManagerAction.ADDED, entry_id="load_reg",
            details="Added new entry", reasoning="No conflicts",
        )
        assert log.before is None
        assert log.after is None


# ── UnknownInstruction ──

class TestUnknownInstruction:
    def test_creation_with_default_priority(self):
        ui = UnknownInstruction(
            text_pattern="{unk0} = {unk1}",
            size=2, frequency=100,
            sample_addresses=[0x1000, 0x1002],
            sample_texts=["r0 = r1", "r2 = r3"],
        )
        assert ui.priority == 0.0


# ── DisassemblyStats ──

class TestDisassemblyStats:
    def test_creation(self):
        ds = DisassemblyStats(
            total_instructions=1000, decoded_instructions=500,
            failed_instructions=500, coverage_percent=50.0,
            functions_detected=10, functions_with_clean_cfg=8,
            unknown_distribution=[], reference_match_rate=0.95,
            mismatches=[],
        )
        assert ds.coverage_percent == 50.0


# ── AgentLogEntry ──

class TestAgentLogEntry:
    def test_creation(self):
        ale = AgentLogEntry(
            agent="pattern_finder", iteration=1,
            timestamp="2024-01-01T00:00:00",
            tools_called=[{"name": "tokenize_text"}],
            reasoning="Analyzing tokens",
            knowledge_changes=["register:r0"],
            output_summary="Found 13 register candidates",
        )
        assert ale.agent == "pattern_finder"


# ── IterationSummary ──

class TestIterationSummary:
    def test_creation(self):
        summary = IterationSummary(
            iteration=1, coverage_before=0.0, coverage_after=5.3,
            coverage_delta=5.3, instructions_learned=["load_reg_offset"],
            knowledge_entries_created=15, knowledge_entries_confirmed=13,
            knowledge_entries_revised=0, knowledge_entries_deprecated=0,
            conflicts_resolved=0,
            target_description="byte pattern 0x__3c",
            supervisor_decision="continue",
            supervisor_reasoning="Coverage increasing",
            duration_seconds=12.5, agent_logs=[],
        )
        assert summary.coverage_delta == 5.3
