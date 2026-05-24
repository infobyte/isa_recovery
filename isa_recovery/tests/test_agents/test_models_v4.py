"""Tests for v4 blackboard pipeline data types."""

from dataclasses import asdict

from agents.models import (
    AddressingModeEntry,
    BitMapping,
    Cluster,
    ClusterMember,
    ClusterStatus,
    FieldMapping,
    InstructionEntry,
    KnowledgeCategory,
    KnowledgeEntryV4,
    RegisterEntry,
    SupervisorOutput,
    TextAnalysis,
    TraitEntry,
)


class TestEnums:
    def test_cluster_status_values(self):
        assert ClusterStatus.PENDING.value == "pending"
        assert ClusterStatus.TEXT_DONE.value == "text_done"
        assert ClusterStatus.BITS_DONE.value == "bits_done"
        assert ClusterStatus.DONE.value == "done"
        assert ClusterStatus.SPLIT.value == "split"
        assert len(ClusterStatus) == 5

    def test_knowledge_category_values(self):
        assert KnowledgeCategory.REGISTER.value == "register"
        assert KnowledgeCategory.REGISTER_FILE.value == "register_file"
        assert KnowledgeCategory.INSTRUCTION.value == "instruction"
        assert KnowledgeCategory.ADDRESSING_MODE.value == "addressing_mode"
        assert KnowledgeCategory.FLAG_MODEL.value == "flag_model"
        assert KnowledgeCategory.TRAIT.value == "trait"
        assert len(KnowledgeCategory) == 6


class TestClusterMember:
    def test_construction(self):
        m = ClusterMember(
            address=0x1000,
            raw_bytes=b"\x01\x02",
            text="r3 = r7",
            bits="0000000100000010",
            tokens=["r3", "=", "r7"],
        )
        assert m.address == 0x1000
        assert m.raw_bytes == b"\x01\x02"
        assert m.text == "r3 = r7"
        assert m.bits == "0000000100000010"
        assert m.tokens == ["r3", "=", "r7"]

    def test_dict_round_trip(self):
        m = ClusterMember(
            address=0x100, raw_bytes=b"\xAB", text="nop", bits="10101011", tokens=["nop"]
        )
        d = asdict(m)
        assert d["address"] == 0x100
        assert d["text"] == "nop"
        m2 = ClusterMember(**d)
        assert m2 == m


class TestCluster:
    def _make_cluster(self, **overrides):
        defaults = dict(
            id="c_2b_001",
            size=2,
            type_pattern=("WORD", "=", "WORD"),
            bit_mask="01x0xx110x001100",
            member_count=5,
            members=[
                ClusterMember(
                    address=0x100 + i,
                    raw_bytes=b"\x00\x01",
                    text=f"r{i} = r0",
                    bits="0100001100001100",
                    tokens=[f"r{i}", "=", "r0"],
                )
                for i in range(5)
            ],
        )
        defaults.update(overrides)
        return Cluster(**defaults)

    def test_construction(self):
        c = self._make_cluster()
        assert c.id == "c_2b_001"
        assert c.size == 2
        assert c.type_pattern == ("WORD", "=", "WORD")
        assert c.member_count == 5
        assert len(c.members) == 5
        assert c.status == ClusterStatus.PENDING

    def test_status_default_pending(self):
        c = self._make_cluster()
        assert c.status == ClusterStatus.PENDING

    def test_status_transitions(self):
        c = self._make_cluster()
        c.status = ClusterStatus.TEXT_DONE
        assert c.status == ClusterStatus.TEXT_DONE
        c.status = ClusterStatus.BITS_DONE
        assert c.status == ClusterStatus.BITS_DONE
        c.status = ClusterStatus.DONE
        assert c.status == ClusterStatus.DONE

    def test_dict_round_trip(self):
        c = self._make_cluster(members=[])
        d = asdict(c)
        assert d["id"] == "c_2b_001"
        assert d["status"] == ClusterStatus.PENDING
        assert d["type_pattern"] == ("WORD", "=", "WORD")


class TestTextAnalysis:
    def test_construction(self):
        ta = TextAnalysis(
            id="ta_c_2b_001",
            cluster_id="c_2b_001",
            iteration=1,
            pattern="{REG1} = [{REG2} + {IMM1}]",
            placeholders={"REG1": 0, "REG2": 2, "IMM1": 4},
            description="load from register+offset into register",
        )
        assert ta.id == "ta_c_2b_001"
        assert ta.cluster_id == "c_2b_001"
        assert ta.pattern == "{REG1} = [{REG2} + {IMM1}]"
        assert ta.placeholders["REG1"] == 0
        assert ta.notes == []

    def test_with_notes(self):
        ta = TextAnalysis(
            id="ta_c_2b_001",
            cluster_id="c_2b_001",
            iteration=1,
            pattern="{REG1} = {REG2}",
            placeholders={"REG1": 0, "REG2": 2},
            description="register move",
            notes=["column 1 always '='", "might be assignment"],
        )
        assert len(ta.notes) == 2

    def test_dict_round_trip(self):
        ta = TextAnalysis(
            id="ta_x",
            cluster_id="x",
            iteration=0,
            pattern="{IMM1}",
            placeholders={"IMM1": 0},
            description="immediate only",
        )
        d = asdict(ta)
        assert d["placeholders"] == {"IMM1": 0}
        ta2 = TextAnalysis(**d)
        assert ta2 == ta


class TestFieldMapping:
    def test_register_mapping(self):
        fm = FieldMapping(
            name="REG1",
            pos_start=3,
            pos_end=5,
            width=3,
            match_rate=1.0,
            value_mapping={"r0": 0, "r1": 1, "r3": 3},
        )
        assert fm.name == "REG1"
        assert fm.width == 3
        assert fm.value_mapping["r3"] == 3

    def test_immediate_mapping(self):
        fm = FieldMapping(
            name="IMM1",
            pos_start=8,
            pos_end=15,
            width=8,
            match_rate=0.95,
            value_mapping=None,
        )
        assert fm.value_mapping is None
        assert fm.width == 8


class TestBitMapping:
    def test_construction(self):
        bm = BitMapping(
            id="bm_c_2b_001",
            cluster_id="c_2b_001",
            iteration=1,
            fields=[
                FieldMapping("REG1", 3, 5, 3, 1.0, {"r0": 0, "r1": 1}),
                FieldMapping("IMM1", 8, 15, 8, 0.95),
            ],
        )
        assert len(bm.fields) == 2
        assert bm.unmapped_placeholders == []
        assert bm.unmapped_bit_ranges == []

    def test_with_unmapped(self):
        bm = BitMapping(
            id="bm_x",
            cluster_id="x",
            iteration=1,
            fields=[],
            unmapped_placeholders=["UNKNOWN1"],
            unmapped_bit_ranges=[(7, 6)],
            notes=["could not correlate UNKNOWN1"],
        )
        assert bm.unmapped_placeholders == ["UNKNOWN1"]
        assert bm.unmapped_bit_ranges == [(7, 6)]

    def test_dict_round_trip(self):
        bm = BitMapping(
            id="bm_x",
            cluster_id="x",
            iteration=0,
            fields=[FieldMapping("REG1", 0, 3, 4, 1.0)],
        )
        d = asdict(bm)
        assert d["fields"][0]["name"] == "REG1"


class TestKnowledgeEntries:
    def test_base_entry(self):
        e = KnowledgeEntryV4(
            id="test:1",
            category=KnowledgeCategory.REGISTER,
            status="hypothesis",
            confidence=0.5,
        )
        assert e.evidence == []
        assert e.created_iteration == 0
        assert e.last_updated == 0

    def test_register_entry(self):
        r = RegisterEntry(
            id="register:r0",
            category=KnowledgeCategory.REGISTER,
            status="confirmed",
            confidence=0.95,
            evidence=["c_2b_001", "c_2b_003"],
            name="r0",
            encoding=0,
        )
        assert isinstance(r, KnowledgeEntryV4)
        assert r.name == "r0"
        assert r.encoding == 0
        assert r.category == KnowledgeCategory.REGISTER

    def test_instruction_entry(self):
        ie = InstructionEntry(
            id="instruction:c_4b_033",
            category=KnowledgeCategory.INSTRUCTION,
            status="hypothesis",
            confidence=0.8,
            evidence=["c_4b_033"],
            cluster_id="c_4b_033",
            size=4,
            opcode_mask="01x0xx110x001100",
            opcode_value="0100001100001100",
            fields=[FieldMapping("REG1", 3, 5, 3, 1.0)],
            text_pattern="{REG1} = [{REG2} + {IMM1}]",
            description="memory load",
            sample_count=15,
        )
        assert isinstance(ie, KnowledgeEntryV4)
        assert ie.cluster_id == "c_4b_033"
        assert len(ie.fields) == 1

    def test_addressing_mode_entry(self):
        am = AddressingModeEntry(
            id="addressing_mode:reg_offset",
            category=KnowledgeCategory.ADDRESSING_MODE,
            status="hypothesis",
            confidence=0.7,
            pattern="[{REG} + {IMM}]",
            components=["register", "immediate"],
            seen_in_instructions=["instruction:c_4b_033"],
        )
        assert isinstance(am, KnowledgeEntryV4)
        assert am.pattern == "[{REG} + {IMM}]"

    def test_trait_entry(self):
        t = TraitEntry(
            id="trait:instruction_sizes",
            category=KnowledgeCategory.TRAIT,
            status="confirmed",
            confidence=1.0,
            trait_type="instruction_sizes",
            value={"sizes": [2, 4], "total": 51},
        )
        assert isinstance(t, KnowledgeEntryV4)
        assert t.value["sizes"] == [2, 4]

    def test_inheritance_chain(self):
        """All typed entries are KnowledgeEntryV4 subclasses."""
        for cls in (RegisterEntry, InstructionEntry, AddressingModeEntry, TraitEntry):
            assert issubclass(cls, KnowledgeEntryV4)

    def test_dict_round_trip_register(self):
        r = RegisterEntry(
            id="register:r3",
            category=KnowledgeCategory.REGISTER,
            status="hypothesis",
            confidence=0.6,
            name="r3",
            encoding=3,
        )
        d = asdict(r)
        assert d["name"] == "r3"
        assert d["encoding"] == 3
        assert d["category"] == KnowledgeCategory.REGISTER

    def test_dict_round_trip_instruction(self):
        ie = InstructionEntry(
            id="instruction:x",
            category=KnowledgeCategory.INSTRUCTION,
            status="hypothesis",
            confidence=0.5,
            cluster_id="x",
            size=2,
            opcode_mask="xxxx",
            opcode_value="0000",
            fields=[],
            text_pattern="{IMM1}",
            description="bare immediate",
            sample_count=3,
        )
        d = asdict(ie)
        assert d["cluster_id"] == "x"
        assert d["fields"] == []


class TestSupervisorOutput:
    def test_continue(self):
        so = SupervisorOutput(decision="continue", reasoning="work looks good")
        assert so.decision == "continue"
        assert so.correction_target is None
        assert so.correction_feedback is None

    def test_correct(self):
        so = SupervisorOutput(
            decision="correct",
            reasoning="bit mapping missed a field",
            correction_target="bit_interpreter",
            correction_feedback="Re-examine bits 7-5, they correlate with IMM1",
        )
        assert so.correction_target == "bit_interpreter"

    def test_escalate(self):
        so = SupervisorOutput(decision="escalate", reasoning="conflicting encodings")
        assert so.decision == "escalate"

    def test_terminate(self):
        so = SupervisorOutput(decision="terminate", reasoning="all clusters processed")
        assert so.decision == "terminate"

    def test_dict_round_trip(self):
        so = SupervisorOutput(decision="continue", reasoning="ok")
        d = asdict(so)
        so2 = SupervisorOutput(**d)
        assert so2 == so
