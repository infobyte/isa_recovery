"""Tests for v4 checkpoint — save and load pipeline state."""

import json

import pytest

from agents.checkpoint import (
    load_checkpoint,
    reconstruct_bit_mappings,
    reconstruct_text_analyses,
    reconstruct_v4_knowledge,
    save_checkpoint,
)
from agents.models import (
    AddressingModeEntry,
    BitMapping,
    FieldMapping,
    InstructionEntry,
    KnowledgeCategory,
    RegisterEntry,
    TextAnalysis,
    TraitEntry,
)


class TestSaveCheckpoint:
    def test_creates_file(self, tmp_path):
        state = {"iteration": 3, "coverage": 0.5}
        path = save_checkpoint(state, str(tmp_path))
        assert path.exists()
        assert path.name == "checkpoint.json"

    def test_round_trip_scalars(self, tmp_path):
        state = {
            "iteration": 5,
            "coverage": 0.42,
            "endianness": "big",
        }
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        assert loaded["iteration"] == 5
        assert loaded["coverage"] == pytest.approx(0.42)
        assert loaded["endianness"] == "big"

    def test_saves_knowledge(self, tmp_path):
        knowledge = {
            "register:r0": RegisterEntry(
                id="register:r0",
                category=KnowledgeCategory.REGISTER,
                status="hypothesis",
                confidence=0.9,
                name="r0",
                encoding=0,
            ),
        }
        state = {"iteration": 1, "knowledge": knowledge}
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        assert "register:r0" in loaded["knowledge"]
        entry = loaded["knowledge"]["register:r0"]
        assert entry["confidence"] == 0.9

    def test_creates_parent_dirs(self, tmp_path):
        deep = tmp_path / "a" / "b" / "c"
        save_checkpoint({"iteration": 0}, str(deep))
        assert (deep / "checkpoint.json").exists()


class TestLoadCheckpoint:
    def test_returns_none_when_missing(self, tmp_path):
        result = load_checkpoint(str(tmp_path))
        assert result is None

    def test_reads_valid_json(self, tmp_path):
        data = {"iteration": 7, "coverage": 0.33}
        (tmp_path / "checkpoint.json").write_text(json.dumps(data))
        loaded = load_checkpoint(str(tmp_path))
        assert loaded["iteration"] == 7


class TestReconstructTextAnalyses:
    def test_round_trip(self, tmp_path):
        ta = TextAnalysis(
            id="ta_c_2b_000",
            cluster_id="c_2b_000",
            iteration=1,
            pattern="{REG1} = [{REG2} + {IMM1}]",
            placeholders={"REG1": 0, "REG2": 1, "IMM1": 2},
            description="load register",
            notes=["inferred from 12 members"],
        )
        state = {"iteration": 1, "text_analyses": {"ta_c_2b_000": ta}}
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        rebuilt = reconstruct_text_analyses(loaded["text_analyses"])

        assert isinstance(rebuilt["ta_c_2b_000"], TextAnalysis)
        r = rebuilt["ta_c_2b_000"]
        assert r.id == ta.id
        assert r.pattern == ta.pattern
        assert r.placeholders == ta.placeholders
        assert r.notes == ta.notes


class TestReconstructBitMappings:
    def test_round_trip(self, tmp_path):
        bm = BitMapping(
            id="bm_c_4b_001",
            cluster_id="c_4b_001",
            iteration=2,
            fields=[
                FieldMapping(name="REG1", pos_start=4, pos_end=7, width=4, match_rate=0.95,
                             value_mapping={"r0": 0, "r1": 1}),
                FieldMapping(name="IMM1", pos_start=0, pos_end=3, width=4, match_rate=0.88),
            ],
            unmapped_placeholders=["FLAG"],
            unmapped_bit_ranges=[(15, 12)],
            notes=["partial mapping"],
        )
        state = {"iteration": 2, "bit_mappings": {"bm_c_4b_001": bm}}
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        rebuilt = reconstruct_bit_mappings(loaded["bit_mappings"])

        assert isinstance(rebuilt["bm_c_4b_001"], BitMapping)
        r = rebuilt["bm_c_4b_001"]
        assert len(r.fields) == 2
        assert isinstance(r.fields[0], FieldMapping)
        assert r.fields[0].name == "REG1"
        assert r.fields[0].value_mapping == {"r0": 0, "r1": 1}
        assert r.fields[1].value_mapping is None
        assert r.unmapped_bit_ranges == [(15, 12)]
        assert r.unmapped_placeholders == ["FLAG"]


class TestReconstructKnowledge:
    def test_register_round_trip(self, tmp_path):
        reg = RegisterEntry(
            id="register:r0", category=KnowledgeCategory.REGISTER,
            status="confirmed", confidence=0.95,
            evidence=["c_2b_000"], created_iteration=1, last_updated=2,
            name="r0", encoding=0,
        )
        state = {"iteration": 2, "knowledge": {"register:r0": reg}}
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        rebuilt = reconstruct_v4_knowledge(loaded["knowledge"])

        r = rebuilt["register:r0"]
        assert isinstance(r, RegisterEntry)
        assert r.name == "r0"
        assert r.encoding == 0
        assert r.category == KnowledgeCategory.REGISTER

    def test_instruction_round_trip(self, tmp_path):
        instr = InstructionEntry(
            id="instruction:c_4b_001", category=KnowledgeCategory.INSTRUCTION,
            status="hypothesis", confidence=0.8,
            evidence=["c_4b_001"], created_iteration=2, last_updated=3,
            cluster_id="c_4b_001", size=4,
            opcode_mask="11110000", opcode_value="10100000",
            fields=[FieldMapping(name="REG1", pos_start=4, pos_end=7, width=4, match_rate=0.9)],
            text_pattern="{REG1} = {IMM1}", description="load imm",
            sample_count=15,
        )
        state = {"iteration": 3, "knowledge": {"instruction:c_4b_001": instr}}
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        rebuilt = reconstruct_v4_knowledge(loaded["knowledge"])

        r = rebuilt["instruction:c_4b_001"]
        assert isinstance(r, InstructionEntry)
        assert len(r.fields) == 1
        assert isinstance(r.fields[0], FieldMapping)
        assert r.fields[0].name == "REG1"
        assert r.text_pattern == "{REG1} = {IMM1}"

    def test_addressing_mode_round_trip(self, tmp_path):
        am = AddressingModeEntry(
            id="addressing_mode:reg_offset", category=KnowledgeCategory.ADDRESSING_MODE,
            status="confirmed", confidence=0.9,
            pattern="[{REG} + {IMM}]",
            components=["REG", "IMM"],
            seen_in_instructions=["instruction:c_4b_001"],
        )
        state = {"iteration": 2, "knowledge": {"addressing_mode:reg_offset": am}}
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        rebuilt = reconstruct_v4_knowledge(loaded["knowledge"])

        r = rebuilt["addressing_mode:reg_offset"]
        assert isinstance(r, AddressingModeEntry)
        assert r.pattern == "[{REG} + {IMM}]"
        assert r.components == ["REG", "IMM"]

    def test_trait_round_trip(self, tmp_path):
        trait = TraitEntry(
            id="trait:instruction_sizes", category=KnowledgeCategory.TRAIT,
            status="confirmed", confidence=1.0,
            trait_type="instruction_sizes",
            value={"sizes": [2, 4], "total_instructions": 100},
        )
        state = {"iteration": 0, "knowledge": {"trait:instruction_sizes": trait}}
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        rebuilt = reconstruct_v4_knowledge(loaded["knowledge"])

        r = rebuilt["trait:instruction_sizes"]
        assert isinstance(r, TraitEntry)
        assert r.value["sizes"] == [2, 4]

    def test_unknown_category_skipped(self):
        raw = {"bogus:entry": {"category": "warp_drive", "id": "bogus:entry"}}
        result = reconstruct_v4_knowledge(raw)
        assert result == {}

    def test_instruction_round_trip_with_imm_recovery_fields(self, tmp_path):
        """InstructionEntry + FieldMapping carrying imm_recovery data
        (solution / poc_coverage / sleigh_fragment) round-trips through
        save → load → reconstruct.
        """
        from imm_recovery import Solution, solution_to_dict
        sol = Solution(
            f_name="identity",
            E=tuple(1 << i for i in range(8)),
            k=0, c=0, r=False,
            coverage=200, coverage_ratio=1.0,
        )
        imm_field = FieldMapping(
            name="IMM1", pos_start=24, pos_end=31, width=8,
            match_rate=1.0, encoding_type="direct",
            solution=solution_to_dict(sol),
            poc_coverage=1.0,
            poc_held_out_coverage=0.97,
        )
        instr = InstructionEntry(
            id="instruction:c_4b_001",
            category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=0.9,
            cluster_id="c_4b_001", size=4,
            fields=[imm_field],
            sleigh_fragment={"display": "test", "pattern": "op=0x1", "fields": [],
                             "disassembly_action": None, "warnings": [],
                             "instr_size_bits": 32},
        )
        state = {"iteration": 5, "knowledge": {"instruction:c_4b_001": instr}}
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        rebuilt = reconstruct_v4_knowledge(loaded["knowledge"])

        r = rebuilt["instruction:c_4b_001"]
        assert isinstance(r, InstructionEntry)
        assert r.sleigh_fragment == instr.sleigh_fragment
        f = r.fields[0]
        assert f.poc_coverage == 1.0
        assert f.poc_held_out_coverage == 0.97
        assert f.solution["f_name"] == "identity"
        assert f.solution["E"] == [1, 2, 4, 8, 16, 32, 64, 128]

    def test_old_instruction_dict_without_imm_recovery_fields(self):
        """Backward compat: a checkpoint dict that predates imm_recovery
        integration (no `solution` / `poc_coverage` / `sleigh_fragment`
        keys) reconstructs cleanly with those fields defaulting to None.
        """
        raw = {
            "instruction:c_4b_xx": {
                "id": "instruction:c_4b_xx",
                "category": "instruction",
                "status": "confirmed", "confidence": 0.9,
                "cluster_id": "c_4b_xx", "size": 4,
                "fields": [{
                    "name": "IMM1", "pos_start": 24, "pos_end": 31, "width": 8,
                    "match_rate": 1.0, "encoding_type": "direct",
                    # Note: no `solution`, `poc_coverage`, `poc_held_out_coverage`.
                }],
                "text_pattern": "ld {IMM1}",
                # Note: no `sleigh_fragment`.
            },
        }
        result = reconstruct_v4_knowledge(raw)
        r = result["instruction:c_4b_xx"]
        assert isinstance(r, InstructionEntry)
        assert r.sleigh_fragment is None
        f = r.fields[0]
        assert f.solution is None
        assert f.poc_coverage is None
        assert f.poc_held_out_coverage is None


# ── Sleigh Checkpoint ──


class TestSleighCheckpoint:
    def test_save_and_load(self, tmp_path):
        from agents.sleigh_generator import SleighGenerationState
        from agents.checkpoint import (
            save_sleigh_checkpoint, load_sleigh_checkpoint, checkpoint_path,
        )

        state = SleighGenerationState()
        state.status = "success"
        state.spec_text = "define endian=little;"
        state.compiles = True
        state.tool_calls = 10
        state.llm_calls = 5
        state.files_written = {"isa.slaspec": "define endian=little;"}

        path = save_sleigh_checkpoint(state, str(tmp_path))
        assert path == checkpoint_path(str(tmp_path))
        assert path.exists()

        loaded = load_sleigh_checkpoint(str(tmp_path))
        assert loaded is not None
        assert loaded["status"] == "success"
        assert loaded["compiles"] is True
        assert loaded["tool_calls"] == 10

    def test_load_missing_returns_none(self, tmp_path):
        from agents.checkpoint import load_sleigh_checkpoint
        assert load_sleigh_checkpoint(str(tmp_path)) is None

    def test_unified_file(self, tmp_path):
        """SLEIGH state now lives under 'sleigh' in checkpoint.json."""
        import json
        from agents.sleigh_generator import SleighGenerationState
        from agents.checkpoint import save_sleigh_checkpoint, checkpoint_path

        state = SleighGenerationState()
        state.filled = 7
        state.total = 10
        save_sleigh_checkpoint(state, str(tmp_path))

        with open(checkpoint_path(str(tmp_path))) as f:
            raw = json.load(f)
        assert "sleigh" in raw
        assert raw["sleigh"]["filled"] == 7
        assert raw["sleigh"]["total"] == 10

    def test_pipeline_save_preserves_sleigh_section(self, tmp_path):
        from agents.sleigh_generator import SleighGenerationState
        from agents.checkpoint import save_sleigh_checkpoint

        state = SleighGenerationState()
        state.status = "success"
        state.filled = 3
        save_sleigh_checkpoint(state, str(tmp_path))

        # Now pipeline saves over the same file
        save_checkpoint({"iteration": 5, "coverage": 0.5}, str(tmp_path))

        loaded = load_checkpoint(str(tmp_path))
        assert loaded["iteration"] == 5
        assert "sleigh" in loaded
        assert loaded["sleigh"]["status"] == "success"
        assert loaded["sleigh"]["filled"] == 3



class TestDefaultSerializer:
    def test_enum(self):
        from agents.checkpoint import _default_serializer
        from agents.models import KnowledgeCategory
        assert _default_serializer(KnowledgeCategory.REGISTER) == "register"

    def test_bytes(self):
        from agents.checkpoint import _default_serializer
        assert _default_serializer(b"\x00\x01") == "0001"

    def test_tuple(self):
        from agents.checkpoint import _default_serializer
        assert _default_serializer((1, 2, 3)) == [1, 2, 3]

    def test_fallback_str(self):
        from agents.checkpoint import _default_serializer
        result = _default_serializer(object())
        assert isinstance(result, str)


class TestSaveCheckpointClusterStatuses:
    def test_saves_cluster_statuses(self, tmp_path):
        from agents.models import Cluster, ClusterStatus
        cluster = Cluster(
            id="c1", size=2, type_pattern=("WORD",), bit_mask="x",
            member_count=1, members=[], status=ClusterStatus.DONE,
        )
        state = {"iteration": 1, "clusters": {"c1": cluster}}
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        assert loaded["cluster_statuses"]["c1"] == "done"

    def test_saves_priority_clusters(self, tmp_path):
        state = {"iteration": 1, "priority_clusters": {"c3", "c1", "c2"}}
        save_checkpoint(state, str(tmp_path))
        loaded = load_checkpoint(str(tmp_path))
        assert loaded["priority_clusters"] == ["c1", "c2", "c3"]


class TestCheckpointTokenUsage:
    def test_roundtrip_restores_token_ledger(self, tmp_path):
        from agents.token_ledger import TokenLedger, TokenUsage, get_ledger, reset_ledger

        reset_ledger()
        ledger = get_ledger()
        ledger.record("text_interpreter", 0, TokenUsage(input_tokens=100, output_tokens=50))
        ledger.record("bit_interpreter", 1, TokenUsage(input_tokens=200, output_tokens=75))

        save_checkpoint({"iteration": 1, "coverage": 0.3}, str(tmp_path))

        reset_ledger()
        loaded = load_checkpoint(str(tmp_path))
        assert "token_usage" in loaded

        restored = TokenLedger()
        restored.load(loaded["token_usage"])
        assert restored.snapshot_for("text_interpreter", 0).input_tokens == 100
        assert restored.snapshot_for("bit_interpreter", 1).output_tokens == 75

        reset_ledger()
