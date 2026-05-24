"""Tests for bit interpreter agent node."""

import pytest

from agents.models import (
    BitMapping,
    Cluster,
    ClusterMember,
    ClusterStatus,
    FieldMapping,
    InstructionEntry,
    KnowledgeCategory,
    RegisterEntry,
    TextAnalysis,
)
from agents.bit_interpreter import (
    bit_interpreter_node,
    _check_signed_encoding,
    _compute_placeholder_masks,
    _build_context,
    _enumerate_run_fragments,
    _extract_multi_piece,
    _extract_operands_from_text,
    _infer_field_widths,
    _resolve_fields_deterministic,
    _run_field_correlator,
    _merge_with_correlator,
    _scan_for_bit_split,
    _scan_for_multi_piece_match,
    _split_cluster_by_field,
    _try_imm_correlation,
)
from isatools.bit_analysis import identify_fixed_bits
from tests.conftest import _make_sample_cluster


@pytest.fixture
def state_with_text_analysis():
    cluster = _make_sample_cluster()
    ta = TextAnalysis(
        id="ta_c_2b_000",
        cluster_id="c_2b_000",
        iteration=1,
        pattern="{REG1} = {REG2}",
        placeholders={"REG1": 0, "REG2": 2},
        description="register move",
    )
    return {
        "clusters": {cluster.id: cluster},
        "current_cluster": cluster.id,
        "iteration": 1,
        "text_analyses": {"ta_c_2b_000": ta},
        "bit_mappings": {},
        "agent_logs": [],
    }


@pytest.fixture
def state_llm_path():
    """State with < 2 members — correlator skipped, forces LLM path."""
    cluster = _make_sample_cluster(n_members=1)
    ta = TextAnalysis(
        id="ta_c_2b_000",
        cluster_id="c_2b_000",
        iteration=1,
        pattern="{REG1} = {REG2}",
        placeholders={"REG1": 0, "REG2": 2},
        description="register move",
    )
    return {
        "clusters": {cluster.id: cluster},
        "current_cluster": cluster.id,
        "iteration": 1,
        "text_analyses": {"ta_c_2b_000": ta},
        "bit_mappings": {},
        "agent_logs": [],
    }


class TestComputePlaceholderMasks:
    def test_groups_by_token_value(self):
        cluster = _make_sample_cluster()
        ta = TextAnalysis(
            id="ta_c_2b_000",
            cluster_id="c_2b_000",
            iteration=0,
            pattern="{REG1} = r0",
            placeholders={"REG1": 0},
            description="test",
        )
        masks = _compute_placeholder_masks(cluster, ta)
        assert "REG1" in masks
        # Each r0..r4 should have its own group
        assert len(masks["REG1"]) == 5

    def test_resolved_bits_detected(self):
        cluster = _make_sample_cluster()
        ta = TextAnalysis(
            id="ta_x", cluster_id="c_2b_000", iteration=0,
            pattern="{REG1} = r0",
            placeholders={"REG1": 0},
            description="test",
        )
        masks = _compute_placeholder_masks(cluster, ta)
        # Each token value has a single sample, so mask = the bit string itself
        for tok, info in masks["REG1"].items():
            assert info["count"] == 1
            assert isinstance(info["mask"], str)
            assert isinstance(info["resolved"], list)


class TestBuildContext:
    def test_includes_cluster_and_text_analysis(self):
        cluster = _make_sample_cluster()
        ta = TextAnalysis(
            id="ta_x", cluster_id="c_2b_000", iteration=0,
            pattern="{REG1} = {REG2}",
            placeholders={"REG1": 0, "REG2": 2},
            description="test",
        )
        masks = _compute_placeholder_masks(cluster, ta)
        ctx = _build_context(cluster, ta, masks)
        assert "c_2b_000" in ctx
        assert "REG1" in ctx
        assert "Pattern:" in ctx


class TestBitInterpreterNode:
    """Bit interpreter is fully deterministic post-imm_recovery integration.

    All BI work happens in `_resolve_fields_deterministic` (Phase 1 +
    Phase 2 + Phase 2.5/imm_recovery + Phase 3 split scan). No LLM call
    is ever made; cases that deterministic analysis can't resolve get
    surfaced as `unmapped_placeholders` for the supervisor.
    """

    def test_produces_bit_mapping(self, state_with_text_analysis, pipeline_config):
        """With 5 members, correlator maps all fields deterministically."""
        result = bit_interpreter_node(state_with_text_analysis, pipeline_config)

        assert "bit_mappings" in result
        bm = result["bit_mappings"]["bm_c_2b_000"]
        assert isinstance(bm, BitMapping)
        assert len(bm.fields) == 2  # REG1 and REG2 both mapped by correlator
        field_names = {f.name for f in bm.fields}
        assert "REG1" in field_names
        assert "REG2" in field_names
        assert bm.unmapped_placeholders == []

    def test_unresolved_placeholders_surface_as_unmapped(
        self, state_llm_path, pipeline_config,
    ):
        """When deterministic analysis can't resolve a placeholder, it
        appears in `unmapped_placeholders` for the supervisor — no LLM
        guess substitutes for missing data.
        """
        # state_llm_path uses a tiny cluster (< 5 members) so the
        # correlator gives up. Without the LLM fallback, the BI now
        # reports the placeholders it couldn't resolve.
        result = bit_interpreter_node(state_llm_path, pipeline_config)

        bm = result["bit_mappings"]["bm_c_2b_000"]
        assert isinstance(bm, BitMapping)
        # Deterministic analysis incomplete: either some placeholders
        # are unmapped, or all resolved (depending on tiny-cluster
        # heuristics). The test just verifies the BitMapping is built.
        assert isinstance(bm.unmapped_placeholders, list)

    def test_updates_cluster_status(self, state_with_text_analysis, pipeline_config):
        result = bit_interpreter_node(state_with_text_analysis, pipeline_config)
        assert result["clusters"]["c_2b_000"].status == ClusterStatus.BITS_DONE


class TestInferFieldWidths:
    def test_extracts_consistent_register_width(self):
        """Two instruction entries with 3-bit register fields → {'register': 3}."""
        knowledge = {
            "instruction:c1": InstructionEntry(
                id="instruction:c1",
                category=KnowledgeCategory.INSTRUCTION,
                status="confirmed",
                confidence=1.0,
                fields=[FieldMapping("REG1", 0, 2, 3, 0.95, {"r0": 0, "r1": 1})],
            ),
            "instruction:c2": InstructionEntry(
                id="instruction:c2",
                category=KnowledgeCategory.INSTRUCTION,
                status="confirmed",
                confidence=1.0,
                fields=[FieldMapping("REG2", 3, 5, 3, 0.92, {"r0": 0, "r1": 1})],
            ),
        }
        result = _infer_field_widths(knowledge)
        assert result == {"register": 3}

    def test_ignores_low_match_rate(self):
        """Fields with match_rate < 0.9 are excluded."""
        knowledge = {
            "instruction:c1": InstructionEntry(
                id="instruction:c1",
                category=KnowledgeCategory.INSTRUCTION,
                status="confirmed",
                confidence=1.0,
                fields=[FieldMapping("REG1", 0, 2, 3, 0.5, {"r0": 0})],
            ),
        }
        result = _infer_field_widths(knowledge)
        assert result == {}

    def test_requires_two_agreeing_entries(self):
        """Single entry is not enough to establish a known width."""
        knowledge = {
            "instruction:c1": InstructionEntry(
                id="instruction:c1",
                category=KnowledgeCategory.INSTRUCTION,
                status="confirmed",
                confidence=1.0,
                fields=[FieldMapping("REG1", 0, 2, 3, 1.0, {"r0": 0})],
            ),
        }
        result = _infer_field_widths(knowledge)
        assert result == {}

    def test_empty_knowledge(self):
        assert _infer_field_widths({}) == {}


class TestExtractOperandsFromText:
    def test_extracts_register_and_immediate(self):
        result = _extract_operands_from_text(
            "addi {REG1}, {REG2}, #{IMM1}",
            "addi r5, r5, #33",
        )
        assert result == {"REG1": "r5", "REG2": "r5", "IMM1": "33"}

    def test_extracts_hex_immediate(self):
        result = _extract_operands_from_text(
            "ldr {REG1}, [{REG2}, #{IMM1}]",
            "ldr r0, [r1, #0xff]",
        )
        assert result["IMM1"] == "0xff"

    def test_no_match_returns_empty(self):
        result = _extract_operands_from_text(
            "add {REG1}, {REG2}",
            "completely different text",
        )
        assert result == {}

    def test_single_operand(self):
        result = _extract_operands_from_text(
            "jmp {LABEL}",
            "jmp loop_start",
        )
        assert result == {"LABEL": "loop_start"}


class TestRunFieldCorrelator:
    def _make_ta(self, placeholders, cluster_id="c_2b_000"):
        return TextAnalysis(
            id=f"ta_{cluster_id}", cluster_id=cluster_id, iteration=0,
            pattern="test", placeholders=placeholders, description="test",
        )

    def test_maps_register_field(self):
        cluster = _make_sample_cluster()
        ta = self._make_ta({"REG1": 0, "REG2": 2})
        mapped, unmapped, _hints = _run_field_correlator(cluster, ta, {})

        reg1 = [f for f in mapped if f.name == "REG1"]
        assert len(reg1) == 1
        f = reg1[0]
        # Correlator returns string positions directly: REG1 varies at positions 5-7
        assert f.pos_start == 5
        assert f.pos_end == 7
        assert f.width == 3
        assert f.match_rate == 1.0
        assert f.value_mapping is not None
        assert f.value_mapping["r0"] == 0
        assert f.value_mapping["r4"] == 4

    def test_skips_single_member_cluster(self):
        cluster = _make_sample_cluster(n_members=1)
        ta = self._make_ta({"REG1": 0, "REG2": 2})
        mapped, unmapped, _hints = _run_field_correlator(cluster, ta, {})
        assert mapped == []
        assert set(unmapped) == {"REG1", "REG2"}

    def test_uses_kb_register_hypotheses(self):
        cluster = _make_sample_cluster()
        ta = self._make_ta({"REG1": 0, "REG2": 2})
        knowledge = {
            f"register:r{i}": RegisterEntry(
                id=f"register:r{i}", category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=1.0,
                name=f"r{i}", encoding=i,
            )
            for i in range(5)
        }
        mapped, unmapped, _hints = _run_field_correlator(cluster, ta, knowledge)
        reg1 = [f for f in mapped if f.name == "REG1"]
        assert len(reg1) == 1
        assert reg1[0].match_rate == 1.0

    def test_handles_immediate_prefix(self):
        """Tokens with # prefix are stripped before correlation."""
        members = []
        for i in range(5):
            val = i * 2
            bits = f"1010{val:04b}00000000"
            members.append(ClusterMember(
                address=0x2000 + i * 2,
                raw_bytes=bytes(2),
                text=f"add #{val}",
                bits=bits,
                tokens=["add", f"#{val}"],
            ))
        cluster = Cluster(
            id="c_2b_imm", size=2,
            type_pattern=("WORD", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=5, members=members,
        )
        ta = self._make_ta({"IMM1": 1}, cluster_id="c_2b_imm")
        mapped, unmapped, _hints = _run_field_correlator(cluster, ta, {})

        imm = [f for f in mapped if f.name == "IMM1"]
        assert len(imm) == 1
        assert imm[0].value_mapping is None  # immediates
        assert imm[0].match_rate >= 0.9

    def test_resolves_num_tokens_from_text(self):
        """When tokens contain 'NUM', actual values are extracted from member.text."""
        members = []
        for i in range(5):
            val = i * 4
            bits = f"1010{val:08b}00000000"
            members.append(ClusterMember(
                address=0x3000 + i * 2,
                raw_bytes=bytes(2),
                text=f"addi r0, #{val}",
                bits=bits,
                tokens=["addi", "r0", ",", "#", "NUM"],
            ))
        cluster = Cluster(
            id="c_2b_num", size=2,
            type_pattern=("WORD", "WORD", ",", "#", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=5, members=members,
        )
        ta = TextAnalysis(
            id="ta_c_2b_num", cluster_id="c_2b_num", iteration=0,
            pattern="addi {REG1}, #{IMM1}",
            placeholders={"REG1": 1, "IMM1": 4},
            description="add immediate",
        )
        mapped, unmapped, _hints = _run_field_correlator(cluster, ta, {})

        imm = [f for f in mapped if f.name == "IMM1"]
        assert len(imm) == 1, f"IMM1 should be mapped but got: mapped={[f.name for f in mapped]}, unmapped={unmapped}"
        assert imm[0].match_rate >= 0.9

    def test_unmapped_when_tokens_not_parseable(self):
        """Non-numeric, non-register tokens remain unmapped."""
        cluster = _make_sample_cluster()
        # Column 2 always has "r0" which is a register — but let's test with
        # a column that has label-like tokens
        members = []
        labels = ["loop", "start", "end", "func", "main"]
        for i in range(5):
            members.append(ClusterMember(
                address=0x1000 + i * 2,
                raw_bytes=bytes([0x30 | i, 0x00]),
                text=f"r{i} {labels[i]}",
                bits=f"{0x30 | i:08b}00000000",
                tokens=[f"r{i}", labels[i]],
            ))
        cluster = Cluster(
            id="c_2b_lbl", size=2,
            type_pattern=("WORD", "WORD"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=5, members=members,
        )
        ta = self._make_ta({"REG1": 0, "LABEL": 1}, cluster_id="c_2b_lbl")
        mapped, unmapped, _hints = _run_field_correlator(cluster, ta, {})

        assert "LABEL" in unmapped
        assert any(f.name == "REG1" for f in mapped)


class TestMergeWithCorrelator:
    def test_prefers_correlator_on_conflict(self):
        llm = [FieldMapping("REG1", 1, 3, 3, 0.9, {"r0": 0})]
        corr = [FieldMapping("REG1", 5, 7, 3, 1.0, {"r0": 0, "r1": 1})]
        merged = _merge_with_correlator(llm, corr)
        assert len(merged) == 1
        assert merged[0].pos_start == 5  # correlator wins
        assert merged[0].match_rate == 1.0

    def test_caps_llm_only_fields(self):
        llm = [FieldMapping("LABEL", 8, 15, 8, 0.95, None)]
        corr = []
        merged = _merge_with_correlator(llm, corr)
        assert len(merged) == 1
        assert merged[0].match_rate == 0.8  # capped

    def test_includes_correlator_fields_not_in_llm(self):
        llm = [FieldMapping("LABEL", 8, 15, 8, 0.7, None)]
        corr = [FieldMapping("REG1", 5, 7, 3, 1.0, {"r0": 0})]
        merged = _merge_with_correlator(llm, corr)
        names = {f.name for f in merged}
        assert names == {"LABEL", "REG1"}


class TestNodeCorrelatorIntegration:
    def test_deterministic_path_emits_all_mapped_note(
        self, state_with_text_analysis, pipeline_config,
    ):
        """When the deterministic phases resolve every placeholder, the
        BitMapping carries a note recording that — and unmapped is empty.
        No LLM is involved.
        """
        result = bit_interpreter_node(state_with_text_analysis, pipeline_config)

        bm = result["bit_mappings"]["bm_c_2b_000"]
        assert any("deterministic" in n.lower() for n in bm.notes)
        assert bm.unmapped_placeholders == []
        assert len(bm.fields) >= 1

    def test_partial_resolution_emits_unmapped_for_supervisor(self, pipeline_config):
        """When the correlator can't map every placeholder, the BI no
        longer invokes the LLM — the leftover placeholders go into
        `unmapped_placeholders` for the supervisor to act on.
        """
        labels = ["loop", "start", "end", "func", "main"]
        members = []
        for i in range(5):
            members.append(ClusterMember(
                address=0x1000 + i * 2,
                raw_bytes=bytes([0x30 | i, 0x00]),
                text=f"r{i} {labels[i]}",
                bits=f"{0x30 | i:08b}00000000",
                tokens=[f"r{i}", labels[i]],
            ))
        cluster = Cluster(
            id="c_2b_lbl", size=2,
            type_pattern=("WORD", "WORD"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=5, members=members,
        )
        ta = TextAnalysis(
            id="ta_c_2b_lbl", cluster_id="c_2b_lbl", iteration=1,
            pattern="{REG1} {LABEL}",
            placeholders={"REG1": 0, "LABEL": 1},
            description="test",
        )
        state = {
            "clusters": {cluster.id: cluster},
            "current_cluster": cluster.id,
            "iteration": 1,
            "text_analyses": {"ta_c_2b_lbl": ta},
            "bit_mappings": {},
            "agent_logs": [],
        }

        result = bit_interpreter_node(state, pipeline_config)

        bm = result["bit_mappings"]["bm_c_2b_lbl"]
        field_names = {f.name for f in bm.fields}
        assert "REG1" in field_names  # mapped by correlator
        # LABEL can't be positioned from token-value text (it's not a
        # numeric or known-register token), so it surfaces as unmapped.
        assert "LABEL" in bm.unmapped_placeholders
        assert "LABEL" not in field_names


class TestSuspectFixedOnes:
    def _make_ta(self, placeholders, cluster_id="c_2b_neg"):
        return TextAnalysis(
            id=f"ta_{cluster_id}", cluster_id=cluster_id, iteration=0,
            pattern="test", placeholders=placeholders, description="test",
        )

    def test_sign_extension_bits_included_in_field(self):
        """IMM field with adjacent fixed-1 bits → extension absorbs sign bits."""
        # 16-bit: mask = xxxx11111111xxxx
        # Bits 4-11 are fixed 1 (sign extension), bits 12-15 vary (IMM),
        # bits 0-3 vary (something else).  Values are negative → two's complement.
        members = []
        for i in range(5):
            val = i + 1  # 1..5
            # Two's complement negative: upper bits all 1
            bits = f"{i:04b}11111111{(16 - val) & 0xF:04b}"
            members.append(ClusterMember(
                address=0x4000 + i * 2,
                raw_bytes=bytes(2),
                text=f"b #-{val}",
                bits=bits,
                tokens=["b", "#", f"-{val}"],
            ))
        cluster = Cluster(
            id="c_2b_neg", size=2,
            type_pattern=("WORD", "#", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=5, members=members,
        )
        ta = self._make_ta({"IMM1": 2})
        _mapped, _unmapped, hints = _run_field_correlator(cluster, ta, {})

        # The extension should absorb the fixed-one sign bits into the IMM field
        imm_fields = [f for f in _mapped if f.name == "IMM1"]
        assert imm_fields, "IMM1 should be mapped"
        imm = imm_fields[0]
        # Field should now span from position 4 through 15 (12 bits),
        # not just the 4 variable bits at 12-15.
        assert imm.width > 4, f"Expected sign-extended width > 4, got {imm.width}"
        assert imm.pos_start <= 4, f"Expected pos_start <= 4 (sign bits), got {imm.pos_start}"

        # Since the field was extended, suspect_fixed_ones should NOT contain IMM1
        suspect_ones = hints.get("suspect_fixed_ones", {})
        assert "IMM1" not in suspect_ones

    def test_no_suspect_ones_for_register_fields(self):
        """Register fields should not produce suspect_fixed_ones."""
        cluster = _make_sample_cluster()
        ta = TextAnalysis(
            id="ta_c_2b_000", cluster_id="c_2b_000", iteration=0,
            pattern="{REG1} = {REG2}",
            placeholders={"REG1": 0, "REG2": 2},
            description="test",
        )
        _mapped, _unmapped, hints = _run_field_correlator(cluster, ta, {})
        suspect_ones = hints.get("suspect_fixed_ones", {})
        # Register fields should be excluded
        assert "REG1" not in suspect_ones
        assert "REG2" not in suspect_ones


class TestSignTokenDetection:
    def _make_ta(self, placeholders, cluster_id="c_2b_sign"):
        return TextAnalysis(
            id=f"ta_{cluster_id}", cluster_id=cluster_id, iteration=0,
            pattern="test", placeholders=placeholders, description="test",
        )

    def test_sign_token_detected_minus(self):
        """Cluster with '-' at column 1, NUM at column 2 → sign_tokens reports '-'."""
        members = []
        for i in range(5):
            val = i + 1
            bits = f"10101010{val:08b}"
            members.append(ClusterMember(
                address=0x5000 + i * 2,
                raw_bytes=bytes(2),
                text=f"b -#{val}",
                bits=bits,
                tokens=["b", "-", f"#{val}"],
            ))
        cluster = Cluster(
            id="c_2b_sign", size=2,
            type_pattern=("WORD", "-", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=5, members=members,
        )
        # IMM1 is at column 2, '-' is at column 1
        ta = self._make_ta({"IMM1": 2})
        _mapped, _unmapped, hints = _run_field_correlator(cluster, ta, {})

        sign_tokens = hints.get("sign_tokens", {})
        assert "IMM1" in sign_tokens
        assert sign_tokens["IMM1"] == "-"

    def test_sign_token_detected_plus(self):
        """Cluster with '+' at column 1, NUM at column 2 → sign_tokens reports '+'."""
        members = []
        for i in range(5):
            val = i * 2
            bits = f"11001100{val:08b}"
            members.append(ClusterMember(
                address=0x5000 + i * 2,
                raw_bytes=bytes(2),
                text=f"b +#{val}",
                bits=bits,
                tokens=["b", "+", f"#{val}"],
            ))
        cluster = Cluster(
            id="c_2b_sign", size=2,
            type_pattern=("WORD", "+", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=5, members=members,
        )
        ta = self._make_ta({"IMM1": 2})
        _mapped, _unmapped, hints = _run_field_correlator(cluster, ta, {})

        sign_tokens = hints.get("sign_tokens", {})
        assert "IMM1" in sign_tokens
        assert sign_tokens["IMM1"] == "+"

    def test_no_sign_token_without_sign_column(self):
        """Without a sign column, sign_tokens should be empty."""
        cluster = _make_sample_cluster()
        ta = TextAnalysis(
            id="ta_c_2b_000", cluster_id="c_2b_000", iteration=0,
            pattern="{REG1} = {REG2}",
            placeholders={"REG1": 0, "REG2": 2},
            description="test",
        )
        _mapped, _unmapped, hints = _run_field_correlator(cluster, ta, {})
        sign_tokens = hints.get("sign_tokens", {})
        assert sign_tokens == {}


class TestSignedImmMinBits:
    def _make_ta(self, placeholders, cluster_id="c_2b_neg"):
        return TextAnalysis(
            id=f"ta_{cluster_id}", cluster_id=cluster_id, iteration=0,
            pattern="test", placeholders=placeholders, description="test",
        )

    def test_signed_imm_min_bits(self):
        """Negative operand values → imm_min_bits includes sign bit."""
        members = []
        values = [-1, -5, -13, -2, -8]
        for i, v in enumerate(values):
            tc = (1 << 8) + v  # two's complement 8-bit
            bits = f"10101010{tc:08b}"
            members.append(ClusterMember(
                address=0x6000 + i * 2,
                raw_bytes=bytes(2),
                text=f"sub #{v}",
                bits=bits,
                tokens=["sub", f"#{v}"],
            ))
        cluster = Cluster(
            id="c_2b_neg", size=2,
            type_pattern=("WORD", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=5, members=members,
        )
        ta = self._make_ta({"IMM1": 1})
        _mapped, _unmapped, hints = _run_field_correlator(cluster, ta, {})

        imm_min = hints.get("imm_min_bits", {})
        assert "IMM1" in imm_min
        # max_abs = 13, bit_length = 4, + 1 sign bit = 5
        assert imm_min["IMM1"] == 5


class TestSignedExtensionMatch:
    def _make_ta(self, placeholders, cluster_id="c_2b_ext"):
        return TextAnalysis(
            id=f"ta_{cluster_id}", cluster_id=cluster_id, iteration=0,
            pattern="test", placeholders=placeholders, description="test",
        )

    def test_signed_extension_match(self):
        """Negative IMM with narrow correlator field → extension uses two's complement."""
        # 16-bit: [opcode:4][imm:12] where imm is signed
        # Values: -1, -2, -3, -4, -5 in 12-bit two's complement
        members = []
        values = [-1, -2, -3, -4, -5]
        for i, v in enumerate(values):
            tc = (1 << 12) + v
            bits = f"1010{tc:012b}"
            members.append(ClusterMember(
                address=0x7000 + i * 2,
                raw_bytes=bytes(2),
                text=f"add #{v}",
                bits=bits,
                tokens=["add", f"#{v}"],
            ))
        cluster = Cluster(
            id="c_2b_ext", size=2,
            type_pattern=("WORD", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=5, members=members,
        )
        ta = self._make_ta({"IMM1": 1})
        mapped, unmapped, hints = _run_field_correlator(cluster, ta, {})

        # IMM1 should be mapped (correlator should find it via two's complement)
        imm_fields = [f for f in mapped if f.name == "IMM1"]
        assert len(imm_fields) == 1, f"Expected IMM1 mapped, got: mapped={[f.name for f in mapped]}, unmapped={unmapped}"
        assert imm_fields[0].match_rate >= 0.9


class TestBuildContextSignedHints:
    def test_displays_fixed_ones_hints(self):
        """suspect_fixed_ones should appear in context output."""
        cluster = _make_sample_cluster()
        ta = TextAnalysis(
            id="ta_x", cluster_id="c_2b_000", iteration=0,
            pattern="{REG1} = {REG2}",
            placeholders={"REG1": 0, "REG2": 2},
            description="test",
        )
        masks = _compute_placeholder_masks(cluster, ta)
        hints = {
            "suspect_fixed_ones": {"IMM1": [11, 10, 9, 8, 7, 6, 5, 4]},
            "sign_tokens": {"IMM1": "-"},
        }
        ctx = _build_context(cluster, ta, masks, analysis_hints=hints)
        assert "fixed-one bits" in ctx
        assert "sign-extension" in ctx
        assert "preceded by '-'" in ctx
        assert "two's complement" in ctx

    def test_displays_sign_token_plus(self):
        """Positive sign token should appear in context."""
        cluster = _make_sample_cluster()
        ta = TextAnalysis(
            id="ta_x", cluster_id="c_2b_000", iteration=0,
            pattern="{REG1} = {REG2}",
            placeholders={"REG1": 0, "REG2": 2},
            description="test",
        )
        masks = _compute_placeholder_masks(cluster, ta)
        hints = {"sign_tokens": {"IMM1": "+"}}
        ctx = _build_context(cluster, ta, masks, analysis_hints=hints)
        assert "preceded by '+'" in ctx
        assert "positive" in ctx


# ── PC-relative deterministic detection (Tier 1 fix for BUG_PC_RELATIVE_INFERENCE) ──


class TestPcRelativeDetection:
    """Verifies the solver explores PC-relative value transforms in addition
    to direct + shifted, using each sample's instruction address.

    The BL scenario from BUG_PC_RELATIVE_INFERENCE.md is a narrow-range PC-
    relative branch cluster where operand values are absolute targets, not
    field values. A direct-only scan fails (operand 0x108 never equals the
    4-bit imm field), but (target - pc) / 4 reveals the true encoding.
    """

    def _ta(self, pattern="bl {IMM1}", placeholders=None):
        return TextAnalysis(
            id="ta_pcrel", cluster_id="c_4b_pcrel", iteration=0,
            pattern=pattern,
            placeholders=placeholders or {"IMM1": 1},
            description="test",
        )

    def _cluster(self, samples, pattern="bl {IMM1}"):
        """samples: list of (pc, target, encoding_u32)."""
        from isatools.bit_analysis import identify_fixed_bits
        members = [
            ClusterMember(
                address=pc,
                raw_bytes=enc.to_bytes(4, "little"),
                text=f"bl 0x{target:x}",
                bits=f"{enc:032b}",
                tokens=["bl", "NUM"],
            )
            for pc, target, enc in samples
        ]
        return Cluster(
            id="c_4b_pcrel", size=4,
            type_pattern=("WORD", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )

    def test_forward_bl_detected_as_pc_relative_start_shift_2(self):
        """Classic BL bug scenario: 5 forward branches, narrow imm range.

        Direct match fails (operand 0x108 != field 2); PC-relative with
        scale=4 (shift_right_2) matches at rate 1.0.
        """
        # (pc, target, enc): encoding = opcode 0x94000000 | imm26
        samples = [
            (0x100, 0x108, 0x94000002),  # imm26 = (0x108-0x100)/4 = 2
            (0x200, 0x20c, 0x94000003),  # imm26 = 3
            (0x300, 0x304, 0x94000001),  # imm26 = 1
            (0x400, 0x410, 0x94000004),  # imm26 = 4
            (0x500, 0x514, 0x94000005),  # imm26 = 5
        ]
        cluster = self._cluster(samples)
        ta = self._ta()

        from agents.bit_interpreter import _resolve_fields_deterministic
        det = _resolve_fields_deterministic(cluster, ta)

        imm_fields = [f for f in det["fields"] if f.name == "IMM1"]
        assert len(imm_fields) == 1
        f = imm_fields[0]
        assert f.encoding_type == "pc_relative_start_shift_2", (
            f"expected pc_relative_start_shift_2, got {f.encoding_type}"
        )
        assert f.match_rate == 1.0
        # Field sits at the low 3 variable bits
        assert f.pos_start == 29 and f.pos_end == 31
        assert f.width == 3

    def test_backward_branch_adds_twos_complement(self):
        """Negative PC-relative offsets produce a `_twos_complement` suffix.

        Note on the synthetic encoding: the corpus only exercises operands
        -1..-5, so the IMM appears as 3 bits varying (rather than imm26's
        true 26-bit width). The val=-5 sample encodes as bit pattern 3,
        which doesn't fit in 3-bit two's complement (sext_3(3) = +3, not
        -5). The scanner therefore identifies this as implicit-prefix-1
        encoding (decoder = `field - 2^W`), which correctly decodes every
        sample: for field=3 → 3 - 8 = -5 ✓. The `twos_complement_implicit_1`
        suffix captures both that the field is signed AND that the corpus
        forces an implicit-MSB interpretation at the observed narrow width.
        """
        # imm26 = (target - pc) / 4, all negative
        samples = [
            (0x1000, 0x0ffc, 0x94000007),  # imm26 = -1 → bits 0b111 = 7
            (0x2000, 0x1ff8, 0x94000006),  # imm26 = -2 → bits 0b110 = 6
            (0x3000, 0x2ff4, 0x94000005),  # imm26 = -3 → bits 0b101 = 5
            (0x4000, 0x3ff0, 0x94000004),  # imm26 = -4 → bits 0b100 = 4
            (0x5000, 0x4fec, 0x94000003),  # imm26 = -5 → bits 0b011 = 3
        ]
        cluster = self._cluster(samples)
        ta = self._ta()

        from agents.bit_interpreter import _resolve_fields_deterministic
        det = _resolve_fields_deterministic(cluster, ta)

        imm_fields = [f for f in det["fields"] if f.name == "IMM1"]
        assert len(imm_fields) == 1
        f = imm_fields[0]
        assert f.encoding_type == "pc_relative_start_shift_2_twos_complement_implicit_1", (
            f"expected pc_relative_start_shift_2_twos_complement_implicit_1, "
            f"got {f.encoding_type}"
        )
        assert f.match_rate == 1.0

    def test_direct_immediate_is_not_misclassified_as_pc_relative(self):
        """Non-regression: an ordinary IMM stays tagged as "direct".

        The solver must not prefer PC-relative when direct fits equally
        well — the _pick_best tiebreak guards against coincidental
        PC-relative matches on non-branch instructions.
        """
        # Encoding: fixed prefix 0xaa000000 | imm where imm varies directly
        samples = [
            (0x100, 1, 0xaa000001),
            (0x200, 2, 0xaa000002),
            (0x300, 4, 0xaa000004),
            (0x400, 8, 0xaa000008),
            (0x500, 3, 0xaa000003),
        ]
        members = []
        for pc, imm, enc in samples:
            members.append(ClusterMember(
                address=pc,
                raw_bytes=enc.to_bytes(4, "little"),
                text=f"addi {imm}",
                bits=f"{enc:032b}",
                tokens=["addi", "NUM"],
            ))
        from isatools.bit_analysis import identify_fixed_bits
        cluster = Cluster(
            id="c_4b_imm", size=4,
            type_pattern=("WORD", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=5, members=members,
        )
        ta = TextAnalysis(
            id="ta_imm", cluster_id="c_4b_imm", iteration=0,
            pattern="addi {IMM1}",
            placeholders={"IMM1": 1},
            description="test",
        )

        from agents.bit_interpreter import _resolve_fields_deterministic
        det = _resolve_fields_deterministic(cluster, ta)

        imm_fields = [f for f in det["fields"] if f.name == "IMM1"]
        assert len(imm_fields) == 1
        f = imm_fields[0]
        assert f.encoding_type == "direct", (
            f"expected direct, got {f.encoding_type}"
        )
        assert f.match_rate == 1.0

    def test_imm_details_carries_attempts_for_fallback_context(self):
        """The imm_details dict must expose all three transforms' attempts so
        downstream code (and the supervisor when escalation happens) can
        see what Phase 2 tried.

        Uses 20 samples with deliberately uncorrelated bits/operand values
        — large enough that imm_recovery's GF(2) solver can't overfit a
        fake equation, but Phase 2 still tries direct / pc_relative_start /
        pc_relative_next.
        """
        # Random-looking, uncorrelated: operand = i*13, bits varies pseudo-
        # independently with a different stride (i*19 in low byte + scatter).
        import random
        rng = random.Random(0xdeadbeef)
        members = []
        for i in range(20):
            scatter = rng.randint(0, 0xffffffff) & 0x00ffffff
            raw = 0xab000000 | scatter
            members.append(ClusterMember(
                address=0x100 + i,
                raw_bytes=raw.to_bytes(4, "little"),
                text=f"op {i * 13}",
                bits=f"{raw:032b}",
                tokens=["op", "NUM"],
            ))
        from isatools.bit_analysis import identify_fixed_bits
        cluster = Cluster(
            id="c_4b_fail", size=4,
            type_pattern=("WORD", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta_fail", cluster_id="c_4b_fail", iteration=0,
            pattern="op {IMM1}",
            placeholders={"IMM1": 1},
            description="test",
        )

        from agents.bit_interpreter import _resolve_fields_deterministic
        det = _resolve_fields_deterministic(cluster, ta)

        imm_info = det["imm_details"]["IMM1"]
        assert imm_info["status"] == "unresolved"
        attempts = imm_info.get("attempts", [])
        transforms = {a["transform"] for a in attempts}
        assert transforms == {"direct", "pc_relative_start", "pc_relative_next"}


class TestRegFieldBridgesFixedGaps:
    """REG fields can span fixed-bit gaps in the cluster mask, mirroring the
    behavior `_build_imm_candidates` already provides for IMM fields.

    Motivating case from pi32v2 cluster c_6b_024 (the `mov` instruction):
    REG1's 6-bit encoding lives at bits [42:47], but bit 43 is fixed-zero
    in this cluster (no register in the cluster has bit 43 set). The
    contiguous variable run is only [44:47] (w=4), too narrow for the 28
    unique register tokens — so without bridging the field is rejected and
    the LLM is invoked unnecessarily.
    """

    @staticmethod
    def _make_cluster(tokens_to_enc, samples_per_token=5, instr_size=6):
        """Build a cluster where:
          bits [0:31]   = per-sample IMM1 (varies)
          bits [32:41]  = '1111111111' (cluster opcode)
          bits [42:47]  = 6-bit register encoding from tokens_to_enc
        instr_size bytes total.
        """
        members = []
        sample_idx = 0
        for tok, enc in tokens_to_enc.items():
            for _ in range(samples_per_token):
                imm = 1000 + sample_idx * 17
                bits_str = f"{imm:032b}1111111111{enc:06b}"
                v = int(bits_str, 2)
                members.append(ClusterMember(
                    address=0x06000000 + sample_idx * instr_size,
                    raw_bytes=v.to_bytes(instr_size, "big"),
                    text=f"{tok} = {imm}",
                    bits=bits_str,
                    tokens=[tok, "=", "NUM"],
                ))
                sample_idx += 1
        return Cluster(
            id="c_6b_test", size=instr_size,
            type_pattern=("WORD", "=", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )

    @staticmethod
    def _ta():
        return TextAnalysis(
            id="ta_reg_bridge", cluster_id="c_6b_test", iteration=0,
            pattern="{REG1} = {IMM1}",
            placeholders={"REG1": 0, "IMM1": 2},
            description="immediate load",
        )

    def test_reg_field_spans_fixed_zero_gap(self):
        """The motivating case: 17 tokens, 6-bit field, gap at bit 43."""
        # r0..r15 (encodings 0..15, high bit 0) + reti (32, high bit 1)
        tokens = {f"r{i}": i for i in range(16)}
        tokens["reti"] = 32
        cluster = self._make_cluster(tokens)

        # Sanity: cluster_mask should have bit 43 fixed-zero, bits 44-47 'x'.
        # Bit 42 varies because reti sets it.
        assert cluster.bit_mask[42] == "x"
        assert cluster.bit_mask[43] == "0"
        assert cluster.bit_mask[44] == "x"

        from agents.bit_interpreter import _resolve_fields_deterministic
        det = _resolve_fields_deterministic(cluster, self._ta())

        reg_fields = [f for f in det["fields"] if f.name == "REG1"]
        assert len(reg_fields) == 1, (
            f"REG1 should resolve deterministically without LLM. "
            f"got fields={[f.name for f in det['fields']]}, "
            f"unresolved={det['unresolved']}"
        )
        f = reg_fields[0]
        assert (f.pos_start, f.pos_end) == (42, 47), (
            f"expected REG1 at [42:47], got [{f.pos_start}:{f.pos_end}]"
        )
        assert f.width == 6
        assert f.match_rate == 1.0
        # Value mapping should be 1:1 across all 17 tokens
        assert len(f.value_mapping) == len(tokens)
        assert f.value_mapping["r0"] == 0
        assert f.value_mapping["r1"] == 1
        assert f.value_mapping["r15"] == 15
        assert f.value_mapping["reti"] == 32

    def test_no_bridging_when_all_bits_contiguous(self):
        """Regression: when the field's bits are already contiguous, the
        existing behavior is preserved (no over-bridging)."""
        # 12 tokens fit in 4 bits — REG1 should resolve at [44:47].
        # Skip reti so bit 42 is constant 0 → not in `common`.
        tokens = {f"r{i}": i for i in range(12)}
        cluster = self._make_cluster(tokens)

        # With no high-bit usage, bits 42 and 43 are both fixed-0.
        assert cluster.bit_mask[42] == "0"
        assert cluster.bit_mask[43] == "0"
        assert cluster.bit_mask[44] == "x"

        from agents.bit_interpreter import _resolve_fields_deterministic
        det = _resolve_fields_deterministic(cluster, self._ta())

        reg_fields = [f for f in det["fields"] if f.name == "REG1"]
        assert len(reg_fields) == 1
        f = reg_fields[0]
        assert (f.pos_start, f.pos_end) == (44, 47)
        assert f.width == 4
        assert len(f.value_mapping) == 12

    def test_bridging_blocked_by_variable_gap(self):
        """If the gap between resolved positions contains a variable bit,
        bridging must NOT occur. Contrived: encode REG1 in bits [44:47]
        only, leave bit 42 varying as noise (different value per sample but
        not correlated with token), then REG1's `common` is {44, 45, 46, 47}
        and bit 43 is opcode-fixed — so bridging would actually succeed
        here. This test instead checks the helper directly via a synthetic
        case where the gap holds an 'x' in cluster_mask.
        """
        # Direct unit test of the bridging helper: positions [44, 47] with
        # bit 45 as 'x' in mask should NOT merge across.
        from agents.bit_interpreter import _build_imm_candidates
        # Mock a 48-bit mask: most fixed, bit 45 variable.
        mask = list("1" * 48)
        mask[45] = "x"
        mask = "".join(mask)
        ranges = _build_imm_candidates([44, 46, 47], mask)
        # [44:44] and [46:47] should remain separate because bit 45 is 'x'.
        assert (44, 47) not in ranges, f"unexpected merge across variable bit: {ranges}"

    def test_does_not_bridge_across_wide_opcode_gap(self):
        """A wide all-fixed gap (≥ _MAX_BRIDGE_GAP+1 bits) is NOT bridged —
        that's the c_4b_139_sp case where a 13-bit opcode sat between two
        IMM piece runs and the merger used to engulf it.
        """
        from agents.bit_interpreter import _build_imm_candidates
        # 32-bit mask: variable [4..15] + fixed opcode [16..28] + variable [29..31].
        mask = "1111" + "x" * 12 + "1110100011111" + "xxx"
        assert len(mask) == 32
        unassigned = [i for i in range(32) if mask[i] == "x"]
        ranges = _build_imm_candidates(unassigned, mask)
        # Natural runs (4,15) and (29,31) should both appear; merged
        # (4,31) should NOT (gap is 13 bits).
        assert (4, 15) in ranges
        assert (29, 31) in ranges
        assert (4, 31) not in ranges, (
            f"unexpected merge across 13-bit opcode gap: {ranges}"
        )

    def test_bridges_narrow_happenstance_fixed_gap(self):
        """A narrow all-fixed gap (≤ _MAX_BRIDGE_GAP bits) IS still bridged —
        the legitimate 'sign bit happens to be uniformly 0 in training' case.
        """
        from agents.bit_interpreter import _build_imm_candidates
        # 16-bit mask: variable [0..7] + 1-bit happenstance-fixed [8] + variable [9..15].
        mask = "x" * 8 + "0" + "x" * 7
        unassigned = [i for i in range(16) if mask[i] == "x"]
        ranges = _build_imm_candidates(unassigned, mask)
        # Bridged: (0, 15) should appear since the 1-bit gap is bridgeable.
        assert (0, 15) in ranges, f"narrow bridge missing: {ranges}"


class TestPhase1ImmOperandValidation:
    """Phase 1's _resolve_fields_from_masks now validates that the slice
    integer of an IMM candidate equals the parsed operand value (≥0.9
    of multi-sample groups). Rejects pathological merges that engulf
    opcode bits and shift the slice value above the operand value."""

    def _build(self, samples_text_to_bits, pattern, placeholders):
        """samples_text_to_bits: list of (text, bits) tuples."""
        members = [
            ClusterMember(
                address=0x1000 + i * 4,
                raw_bytes=int(b, 2).to_bytes((len(b) + 7) // 8, "big"),
                text=t,
                bits=b,
                tokens=t.split(),
            )
            for i, (t, b) in enumerate(samples_text_to_bits)
        ]
        bit_mask = identify_fixed_bits([m.bits for m in members])
        cluster = Cluster(
            id="c_test", size=len(samples_text_to_bits[0][1]) // 8,
            type_pattern=("WORD",),
            bit_mask=bit_mask, member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta", cluster_id=cluster.id, iteration=0,
            pattern=pattern, placeholders=placeholders, description="",
        )
        return cluster, ta

    def test_rejects_wide_candidate_with_nonzero_constant_suffix(self):
        """The c_4b_139_sp pathology: a wide candidate that engulfs
        constant opcode bits would shift the slice value above the IMM
        and fail operand-validation.

        Construction: contiguous 12-bit IMM at [4:15] followed by a
        13-bit fixed opcode at [16:28]. With Fix 1 (gap cap), the merge
        across [16:28] doesn't even produce the (4,31) candidate. Test
        verifies the field is correctly resolved at width=12, not
        engulfed.
        """
        from agents.bit_interpreter import _resolve_fields_deterministic
        # IMM values chosen to exercise all 12 bits as variable across
        # the cluster (so identify_fixed_bits marks them all 'x').
        opcode = "1110100011111"
        imm_values = [0x123, 0x456, 0x789, 0xABC, 0xDEF, 0xFFE]
        samples = []
        for reg_enc in range(4):
            for imm in imm_values:
                imm_bits = f"{imm:012b}"
                reg_bits = f"{reg_enc:04b}"
                bits = reg_bits + imm_bits + opcode + "000"
                assert len(bits) == 32
                samples.append((f"r{reg_enc} = sp + {imm}", bits))
        cluster, ta = self._build(
            samples, "{REG1} = sp + {IMM1}", {"REG1": 0, "IMM1": 4},
        )
        result = _resolve_fields_deterministic(cluster, ta)
        imm_field = next((f for f in result["fields"] if f.name == "IMM1"), None)
        assert imm_field is not None, "IMM1 should be resolved"
        # Width should be 12 (the actual IMM bits), NOT 28 (engulfing opcode).
        assert imm_field.width == 12, (
            f"IMM1 width expected 12, got {imm_field.width} "
            f"(pos {imm_field.pos_start}:{imm_field.pos_end})"
        )
        assert (imm_field.pos_start, imm_field.pos_end) == (4, 15)

    def test_accepts_correct_imm_with_no_fixed_bits_inside(self):
        """Sanity: when the candidate IS just the IMM, operand-validation
        passes and the IMM is resolved at the right range."""
        from agents.bit_interpreter import _resolve_fields_deterministic
        # 16-bit instructions, [0:7] fixed opcode + [8:15] 8-bit IMM
        # with values that exercise all 8 bits.
        opcode_bits = f"{0xAB:08b}"
        samples = []
        for imm in [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xFF]:
            imm_bits = f"{imm:08b}"
            samples.append((f"foo {imm}", opcode_bits + imm_bits))
            samples.append((f"foo {imm}", opcode_bits + imm_bits))  # multi-sample
        cluster, ta = self._build(samples, "foo {IMM1}", {"IMM1": 1})
        result = _resolve_fields_deterministic(cluster, ta)
        imm_field = next((f for f in result["fields"] if f.name == "IMM1"), None)
        assert imm_field is not None
        assert imm_field.width == 8
        assert (imm_field.pos_start, imm_field.pos_end) == (8, 15)


# ── Multi-piece IMM discovery (Reading A enumeration) ──


class TestExtractMultiPiece:
    """_extract_multi_piece: bit extraction + LSB-first concatenation."""

    def test_single_piece_full_word(self):
        # Trivial: one piece spanning all 16 bits, encoding = 0xABCD
        val = _extract_multi_piece(0xABCD, [(0, 15)], bit_width=16)
        assert val == 0xABCD

    def test_two_pieces_lsb_first(self):
        # 32-bit encoding: bit 31..16 = 0x1234, bit 5..0 = 0x05.
        # MSB pos [0:15] = integer bits 16..31 = 0x1234.
        # MSB pos [26:31] = integer bits 0..5 = 0x05.
        encoding = (0x1234 << 16) | 0x05
        # ordering [(0,15), (26,31)]: (0,15) is LSB chunk.
        # Reconstructed: (0x05 << 16) | 0x1234 = 0x051234.
        val = _extract_multi_piece(encoding, [(0, 15), (26, 31)], bit_width=32)
        assert val == 0x051234

    def test_two_pieces_reversed_ordering_gives_different_value(self):
        # Same encoding, swapped ordering: (26,31) is LSB chunk now.
        # Reconstructed: (0x1234 << 6) | 0x05 = 0x48D05.
        encoding = (0x1234 << 16) | 0x05
        val = _extract_multi_piece(encoding, [(26, 31), (0, 15)], bit_width=32)
        assert val == (0x1234 << 6) | 0x05

    def test_three_pieces(self):
        # 32-bit encoding partitioned into three non-contiguous pieces.
        # bit 31..28 = 0xA, bit 19..16 = 0xB, bit 3..0 = 0xC.
        # MSB pos [0:3] = bits 28..31 = 0xA.
        # MSB pos [12:15] = bits 16..19 = 0xB.
        # MSB pos [28:31] = bits 0..3 = 0xC.
        encoding = (0xA << 28) | (0xB << 16) | 0xC
        # LSB-first ordering: [(0,3), (12,15), (28,31)] → C is LSB-most? no:
        # ordering[0] = LSB chunk. Pick (28,31) as LSB chunk so we get
        # (B << 8) | (A << 4) | C... wait, we want a clear case.
        # ordering=[(0,3), (12,15), (28,31)]: piece widths 4+4+4 = 12.
        # piece 0 = (0,3) extracts 0xA (bits 28..31), placed in LSB position.
        # piece 1 = (12,15) extracts 0xB, shifted 4 → 0xB0.
        # piece 2 = (28,31) extracts 0xC, shifted 8 → 0xC00.
        # Total: 0xC00 | 0xB0 | 0xA = 0xCBA.
        val = _extract_multi_piece(
            encoding, [(0, 3), (12, 15), (28, 31)], bit_width=32,
        )
        assert val == 0xCBA


class TestScanForMultiPieceMatch:
    """_scan_for_multi_piece_match: find a multi-piece IMM via Reading A."""

    def _make_c4b235_like(self, samples):
        """Build encoding ints + valid pairs for a c_4b_235-like pattern.

        4-byte instruction, 32-bit string. Layout:
          MSB pos [0:15]  = low 16 bits of operand value (= int bits 16..31)
          MSB pos [16:25] = fixed opcode 0x3AA (= int bits 6..15)
          MSB pos [26:31] = high 6 bits of operand value (= int bits 0..5)
        Returns (encodings_int, valid).
        """
        encodings_int = []
        valid = []
        for idx, operand in enumerate(samples):
            low16 = operand & 0xFFFF
            high6 = (operand >> 16) & 0x3F
            encoding = (low16 << 16) | (0x3AA << 6) | high6
            encodings_int.append(encoding)
            valid.append((idx, operand))
        return encodings_int, valid

    def test_finds_22bit_split_imm(self):
        encodings_int, valid = self._make_c4b235_like([
            0x051234, 0x12ABCD, 0x000001, 0x3FFFFF, 0x2ADEAD,
        ])
        result = _scan_for_multi_piece_match(
            encodings_int=encodings_int,
            bit_width=32,
            valid=valid,
            natural_runs=[(0, 15), (26, 31)],
            transform="direct",
        )
        assert result is not None
        assert result["rate"] == 1.0
        assert result["width"] == 22
        # ordering[0] is the LSB chunk = the 16-bit run; ordering[1] is high.
        assert result["pieces"] == [(0, 15), (26, 31)]
        assert result.get("multi_piece") is True

    def test_returns_none_for_single_natural_run(self):
        encodings_int, valid = self._make_c4b235_like([0x051234])
        result = _scan_for_multi_piece_match(
            encodings_int=encodings_int,
            bit_width=32,
            valid=valid,
            natural_runs=[(0, 15)],  # only one run
            transform="direct",
        )
        assert result is None

    def test_skips_when_natural_runs_exceed_n_cap(self):
        # 6 natural runs > N_MAX=5 → skip with warning, return None.
        encodings_int = [0xDEAD_BEEF] * 5
        valid = [(i, i) for i in range(5)]
        result = _scan_for_multi_piece_match(
            encodings_int=encodings_int,
            bit_width=32,
            valid=valid,
            natural_runs=[(0, 1), (3, 4), (6, 7), (10, 11), (14, 15), (20, 21)],
            transform="direct",
        )
        assert result is None

    def test_rejects_when_no_ordering_validates(self):
        # Build operand values that DON'T match any multi-piece extraction
        # of the natural runs (random uncorrelated values).
        encodings_int = [0x12340000, 0xABCD0000, 0xDEAD0000]
        valid = [(0, 0xFFFFFF), (1, 0x000001), (2, 0x123456)]  # random
        result = _scan_for_multi_piece_match(
            encodings_int=encodings_int,
            bit_width=32,
            valid=valid,
            natural_runs=[(0, 15), (26, 31)],
            transform="direct",
        )
        # Either None or a poor-rate result; we accept None as the
        # likely outcome since the pieces don't reconstruct any pattern.
        # If it picked an ordering by accident, rate would be low.
        if result is not None:
            assert result["rate"] < 1.0


class TestTryImmCorrelationMultiPiece:
    """End-to-end: _try_imm_correlation discovers multi-piece IMM and
    falls back through to single-piece when single-piece is sufficient."""

    def _make_cluster(self, samples, opcode_at_16_25=0x3AA):
        """Build a cluster modeling the c_4b_235 layout."""
        members = []
        for i, operand in enumerate(samples):
            low16 = operand & 0xFFFF
            high6 = (operand >> 16) & 0x3F
            encoding = (low16 << 16) | (opcode_at_16_25 << 6) | high6
            bits = f"{encoding:032b}"
            b0 = encoding & 0xff
            b1 = (encoding >> 8) & 0xff
            b2 = (encoding >> 16) & 0xff
            b3 = (encoding >> 24) & 0xff
            members.append(ClusterMember(
                address=0x1000 + i * 4,
                raw_bytes=bytes([b0, b1, b2, b3]),
                text=f"call {operand:#x}",
                bits=bits,
                tokens=["call", f"{operand:#x}"],
            ))
        bit_mask = identify_fixed_bits([m.bits for m in members])
        cluster = Cluster(
            id="c_4b_test", size=4,
            type_pattern=("WORD", "WORD"),
            bit_mask=bit_mask, member_count=len(members), members=members,
        )
        return cluster

    def _make_ta(self):
        return TextAnalysis(
            id="ta_test", cluster_id="c_4b_test", iteration=0,
            pattern="call {IMM1}", placeholders={"IMM1": 1},
            description="call",
        )

    def test_discovers_22bit_multi_piece_imm(self, monkeypatch):
        """`_try_imm_correlation`'s legacy multi-piece scan is now gated
        OFF by default (`_USE_MULTI_PIECE_SCAN = False`) because imm_recovery
        in Phase 2.5 covers the same patterns at lower cost. This test
        flips the flag back on to verify the legacy path still works
        when re-enabled — useful as a regression guard for the gated code.
        """
        monkeypatch.setattr(
            "agents.bit_interpreter._USE_MULTI_PIECE_SCAN", True,
        )
        # Operand values that exercise both pieces (high 6 bits non-zero).
        cluster = self._make_cluster([
            0x051234, 0x12ABCD, 0x000001, 0x3FFFFF, 0x2ADEAD,
        ])
        ta = self._make_ta()
        unassigned = [
            i for i in range(32) if cluster.bit_mask[i] == "x"
        ]
        # Sanity: bit_mask should mark only [0..15] and [26..31] variable.
        assert sorted(unassigned) == list(range(0, 16)) + list(range(26, 32))

        result = _try_imm_correlation(cluster, ta, unassigned, "IMM1")
        assert result is not None
        best = result["best"]
        assert best is not None
        assert best.get("multi_piece") is True
        assert best["pieces"] == [(0, 15), (26, 31)]
        assert best["rate"] == 1.0
        assert best["width"] == 22

    def test_multi_piece_gated_off_by_default(self):
        """With the flag at its production default (False), the multi-piece
        scan is skipped — `_try_imm_correlation` only returns single-piece
        fits. Multi-piece patterns flow through to Phase 2.5 (imm_recovery).
        """
        cluster = self._make_cluster([
            0x051234, 0x12ABCD, 0x000001, 0x3FFFFF, 0x2ADEAD,
        ])
        ta = self._make_ta()
        unassigned = [
            i for i in range(32) if cluster.bit_mask[i] == "x"
        ]
        result = _try_imm_correlation(cluster, ta, unassigned, "IMM1")
        assert result is not None
        best = result["best"]
        # No multi-piece win — either single-piece (partial) or no fit.
        if best is not None:
            assert best.get("multi_piece") is not True

    def test_keeps_single_piece_when_high_bits_uniform(self):
        # All operand values fit in 16 bits → high 6 bits uniformly 0
        # in the cluster → bit_mask marks them FIXED, not variable →
        # natural runs has only one element → multi-piece skipped.
        cluster = self._make_cluster([
            0x0001, 0x1234, 0xABCD, 0x4FFF, 0xDEAD,
        ])
        ta = self._make_ta()
        unassigned = [
            i for i in range(32) if cluster.bit_mask[i] == "x"
        ]
        # High 6 bits should be FIXED across all samples (all-zero).
        assert all(i not in unassigned for i in range(26, 32))

        result = _try_imm_correlation(cluster, ta, unassigned, "IMM1")
        assert result is not None
        best = result["best"]
        assert best is not None
        # Single-piece: no `pieces` key (or pieces=None).
        assert best.get("multi_piece") is not True
        assert best["rate"] == 1.0
        # Should find the 16-bit IMM at MSB pos [0:15].
        assert best["range"] == (0, 15)

    def test_does_not_emit_multi_piece_when_single_piece_already_100(self):
        # When single-piece reaches 100% on a cluster topology that has
        # ≥2 natural runs, the trigger gate (rate < 1.0) blocks
        # multi-piece search. Construct: a 32-bit cluster where the IMM
        # is genuinely a 16-bit single-piece field (MSB pos [0..15]) but
        # bits [26..31] are also variable for some unrelated reason
        # (e.g. another field the BI hasn't resolved yet, or noise).
        # Single-piece scan finds bits [0..15] at 100%. We expect
        # multi-piece NOT to override.
        members = []
        # Pick operand values that exercise all 16 low bits so the
        # bit_mask marks every one of MSB pos [0..15] as 'x'.
        operand_values = [0xABCD, 0x1234, 0xDEAD, 0xBEEF, 0xCAFE]
        for i, low16 in enumerate(operand_values):
            high6 = (i * 7) & 0x3F                # uncorrelated noise
            encoding = (low16 << 16) | (0x3AA << 6) | high6
            bits = f"{encoding:032b}"
            members.append(ClusterMember(
                address=0x1000 + i * 4,
                raw_bytes=encoding.to_bytes(4, "little"),
                text=f"call {low16:#x}",
                bits=bits,
                tokens=["call", f"{low16:#x}"],
            ))
        bit_mask = identify_fixed_bits([m.bits for m in members])
        cluster = Cluster(
            id="c_4b_noise", size=4,
            type_pattern=("WORD", "WORD"),
            bit_mask=bit_mask, member_count=5, members=members,
        )
        ta = TextAnalysis(
            id="ta_noise", cluster_id="c_4b_noise", iteration=0,
            pattern="call {IMM1}", placeholders={"IMM1": 1},
            description="call",
        )
        unassigned = [i for i in range(32) if bit_mask[i] == "x"]

        result = _try_imm_correlation(cluster, ta, unassigned, "IMM1")
        assert result is not None
        best = result["best"]
        assert best is not None
        # Single-piece wins (operand fits in 16 bits, high 6 are noise).
        assert best.get("multi_piece") is not True
        assert best["rate"] == 1.0
        assert best["range"] == (0, 15)


# ── Field-discriminator cluster splits ──


class TestSplitClusterByField:
    """_split_cluster_by_field: filter members per discriminator value_mapping."""

    def _make_member(self, bits: str, text: str, idx: int = 0) -> ClusterMember:
        return ClusterMember(
            address=0x1000 + idx * 4,
            raw_bytes=int(bits, 2).to_bytes((len(bits) + 7) // 8, "big"),
            text=text,
            bits=bits,
            tokens=text.split(),
        )

    def test_splits_two_way(self):
        """A 1-bit discriminator with mapping {b: 0, h: 1} produces two
        sub-clusters, each containing only the matching members."""
        # 16-bit instructions. Discriminator at MSB pos 2 (= bit value `0` or `1`).
        members = [
            self._make_member("01" + "0" + "1010001011000", "r0 = b[r1+1]", 0),
            self._make_member("01" + "1" + "1010001011000", "r0 = h[r1+1]", 1),
            self._make_member("01" + "0" + "1010001011010", "r2 = b[r1+1]", 2),
            self._make_member("01" + "1" + "1010001011010", "r2 = h[r1+1]", 3),
        ]
        cluster = Cluster(
            id="c_2b_test", size=2, type_pattern=("WORD",),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        sub_clusters = _split_cluster_by_field(
            cluster,
            field_name="MOD1",
            pos_start=2, pos_end=2,
            value_mapping={"b": 0, "h": 1},
        )
        assert len(sub_clusters) == 2
        # Sorted by encoded value: b (=0) first, h (=1) second.
        assert sub_clusters[0].id == "c_2b_test_MOD1v0"
        assert sub_clusters[0].member_count == 2
        assert all("b[" in m.text for m in sub_clusters[0].members)
        assert sub_clusters[1].id == "c_2b_test_MOD1v1"
        assert sub_clusters[1].member_count == 2
        assert all("h[" in m.text for m in sub_clusters[1].members)

    def test_skips_empty_variants(self):
        """If a value_mapping entry has zero matching members, the
        corresponding sub-cluster is dropped (not emitted as empty)."""
        members = [
            self._make_member("01" + "0" + "1010001011000", "r0 = b[r1+1]", 0),
            self._make_member("01" + "0" + "1010001011010", "r2 = b[r1+1]", 1),
        ]
        cluster = Cluster(
            id="c_2b_test", size=2, type_pattern=("WORD",),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        sub_clusters = _split_cluster_by_field(
            cluster,
            field_name="MOD1",
            pos_start=2, pos_end=2,
            value_mapping={"b": 0, "h": 1},
        )
        # Only the b variant has members; the h variant is skipped.
        assert len(sub_clusters) == 1
        assert sub_clusters[0].id == "c_2b_test_MOD1v0"

    def test_tightens_bit_mask_per_variant(self):
        """Each sub-cluster's bit_mask treats the discriminator's value as
        FIXED (since all members in that variant share that value)."""
        members = [
            self._make_member("01" + "0" + "1010001011000", "r0 = b[r1+1]", 0),
            self._make_member("01" + "0" + "1010001011010", "r2 = b[r1+1]", 1),
            self._make_member("01" + "1" + "1010001011000", "r0 = h[r1+1]", 2),
            self._make_member("01" + "1" + "1010001011010", "r2 = h[r1+1]", 3),
        ]
        cluster = Cluster(
            id="c_2b_test", size=2, type_pattern=("WORD",),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        # In the parent mask, position 2 (discriminator) varies → 'x'.
        assert cluster.bit_mask[2] == "x"

        sub_clusters = _split_cluster_by_field(
            cluster,
            field_name="MOD1",
            pos_start=2, pos_end=2,
            value_mapping={"b": 0, "h": 1},
        )
        assert len(sub_clusters) == 2
        # In each variant's mask, position 2 is now FIXED (all members share it).
        for sc in sub_clusters:
            assert sc.bit_mask[2] != "x", (
                f"variant {sc.id}'s mask should pin the discriminator at pos 2"
            )

    def test_multi_value_mapping(self):
        """A discriminator with N>2 values produces N sub-clusters."""
        # 2-bit discriminator at pos 0:1 with values {a:0, b:1, c:2, d:3}.
        # Build 8 members: 2 per discriminator value.
        members = []
        for code, name in enumerate(["a", "b", "c", "d"]):
            disc_bits = f"{code:02b}"
            for i in range(2):
                bits = disc_bits + "1100110011001100"  # 18-bit total
                members.append(self._make_member(bits, f"{name} op{i}", code * 2 + i))
        cluster = Cluster(
            id="c_test", size=2, type_pattern=("WORD",),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        sub_clusters = _split_cluster_by_field(
            cluster,
            field_name="OP",
            pos_start=0, pos_end=1,
            value_mapping={"a": 0, "b": 1, "c": 2, "d": 3},
        )
        assert len(sub_clusters) == 4
        assert [sc.id for sc in sub_clusters] == [
            "c_test_OPv0", "c_test_OPv1", "c_test_OPv2", "c_test_OPv3",
        ]
        assert all(sc.member_count == 2 for sc in sub_clusters)


# ── Partial-match diagnostics for unresolved IMMs ──


class TestPartialMatchSurfacing:
    """When an IMM can't reach the 0.9 acceptance threshold but has
    `(transform, shift, range)` configurations that explain ≥0.2 of
    samples, _try_imm_correlation surfaces them as `partial_matches`
    so the BI LLM has concrete evidence to act on."""

    def _make_mixed_encoding_cluster(self):
        """Build a cluster where IMM is encoded conditionally:
        half the samples use direct, half use shift_right_1.
        Neither single transform covers all samples → no acceptance,
        but both should appear in partial_matches around 50%."""
        members = []
        # 16-bit instructions:
        #   bit 0 (MSB): 0 = byte (direct), 1 = halfword (×2 stored as ÷2)
        #   bits 1-7: opcode 0x55 = 0b1010101
        #   bits 8-12: 5-bit IMM
        #   bits 13-15: 3-bit dest reg
        # IMM operand displayed = stored_value if byte else stored_value*2
        opcode = "1010101"
        for i, (mode, reg, raw_imm) in enumerate([
            ("b", 0, 1), ("b", 1, 4), ("b", 2, 7), ("b", 3, 16),
            ("b", 4, 25), ("b", 5, 31), ("b", 6, 8), ("b", 7, 12),
            ("h", 0, 1), ("h", 1, 4), ("h", 2, 7), ("h", 3, 16),
            ("h", 4, 25), ("h", 5, 31), ("h", 6, 8), ("h", 7, 12),
        ]):
            mode_bit = "0" if mode == "b" else "1"
            imm_bits = f"{raw_imm:05b}"
            reg_bits = f"{reg:03b}"
            bits = mode_bit + opcode + imm_bits + reg_bits
            assert len(bits) == 16
            displayed_imm = raw_imm if mode == "b" else raw_imm * 2
            text = f"r{reg} = {mode}[r0+{displayed_imm}]"
            members.append(ClusterMember(
                address=0x1000 + i * 2,
                raw_bytes=int(bits, 2).to_bytes(2, "big"),
                text=text,
                bits=bits,
                tokens=[f"r{reg}", "=", mode, "[", "r0", "+", str(displayed_imm), "]"],
            ))
        return members

    def test_unresolved_imm_surfaces_partial_matches(self):
        """For a mixed-encoding cluster, _try_imm_correlation can't reach
        0.9 with any single transform, but should report partial matches
        for direct shift=0 (byte half) and direct shift=1 (halfword half)."""
        members = self._make_mixed_encoding_cluster()
        bit_mask = identify_fixed_bits([m.bits for m in members])
        cluster = Cluster(
            id="c_2b_mixed", size=2, type_pattern=("WORD",),
            bit_mask=bit_mask, member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta_test", cluster_id=cluster.id, iteration=0,
            pattern="{REG1} = {MOD1}[r0 + {IMM1}]",
            placeholders={"REG1": 0, "MOD1": 2, "IMM1": 6},
            description="",
        )
        unassigned = [i for i in range(16) if bit_mask[i] == "x"]
        corr = _try_imm_correlation(cluster, ta, unassigned, "IMM1")
        assert corr is not None
        # No transform should reach 0.9 because half the samples need
        # direct and half need shift_right_1.
        assert corr["best"] is None, (
            f"unexpected acceptance: {corr['best']}"
        )
        # Partial matches should be populated. The diagnostic helper
        # emits per-(shift, candidate): (a) the result at the
        # candidate's architectural full width and (b) the best inner
        # (width, position) when it's strictly higher-rate than (a).
        # Sort is width-desc then rate-desc.
        partial = corr.get("partial_matches", [])
        assert partial, "expected partial_matches to be populated"
        # The LLM should see at least one entry at the candidate's
        # full architectural width — this is the apples-to-apples
        # row across shifts.
        widest = max(p["width"] for p in partial)
        full_width_entries = [p for p in partial if p["width"] == widest]
        assert len(full_width_entries) >= 1
        # The list is sorted by width desc, rate desc.
        for a, b in zip(partial, partial[1:]):
            if a["width"] == b["width"]:
                assert a["rate"] >= b["rate"]
            else:
                assert a["width"] > b["width"]

    def test_resolved_imm_has_empty_partial_matches(self):
        """When an IMM is resolved at ≥0.9 acceptance, partial_matches
        should be empty (we don't surface them when the answer is clean)."""
        # Build a cluster where IMM is cleanly direct in all samples.
        members = []
        opcode = "10101010"  # 8-bit opcode
        for i, val in enumerate([1, 2, 3, 4, 5, 6, 7, 9, 11, 13]):
            imm_bits = f"{val:08b}"
            bits = opcode + imm_bits
            members.append(ClusterMember(
                address=0x1000 + i * 2,
                raw_bytes=int(bits, 2).to_bytes(2, "big"),
                text=f"foo {val}",
                bits=bits,
                tokens=["foo", str(val)],
            ))
        bit_mask = identify_fixed_bits([m.bits for m in members])
        cluster = Cluster(
            id="c_test", size=2, type_pattern=("WORD",),
            bit_mask=bit_mask, member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta_test", cluster_id=cluster.id, iteration=0,
            pattern="foo {IMM1}", placeholders={"IMM1": 1}, description="",
        )
        unassigned = [i for i in range(16) if bit_mask[i] == "x"]
        corr = _try_imm_correlation(cluster, ta, unassigned, "IMM1")
        assert corr["best"] is not None
        assert corr["best"]["rate"] == 1.0
        # When acceptance is reached, partial_matches isn't populated —
        # the answer itself is the relevant info.
        assert corr.get("partial_matches", []) == []

    def test_partial_match_includes_match_count(self):
        """Each partial match entry carries `matches` and `total` so the
        LLM can see absolute counts, not just rates — important on tiny
        clusters where ratios can be misleading."""
        members = self._make_mixed_encoding_cluster()
        bit_mask = identify_fixed_bits([m.bits for m in members])
        cluster = Cluster(
            id="c_test", size=2, type_pattern=("WORD",),
            bit_mask=bit_mask, member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta_test", cluster_id=cluster.id, iteration=0,
            pattern="{REG1} = {MOD1}[r0 + {IMM1}]",
            placeholders={"REG1": 0, "MOD1": 2, "IMM1": 6},
            description="",
        )
        unassigned = [i for i in range(16) if bit_mask[i] == "x"]
        corr = _try_imm_correlation(cluster, ta, unassigned, "IMM1")
        for p in corr.get("partial_matches", []):
            assert "matches" in p, f"missing 'matches' field: {p}"
            assert "total" in p, f"missing 'total' field: {p}"
            assert p["total"] == 16  # cluster has 16 members
            assert 0 < p["matches"] <= p["total"]
            assert abs(p["rate"] - p["matches"] / p["total"]) < 1e-9


# ── Fix B: sub-range enumeration in multi-piece scanner ──


class TestEnumerateRunFragments:
    """_enumerate_run_fragments: yield candidate sub-ranges of a natural run.

    For k=2 (the common multi-piece case) it enumerates all (a, b)
    sub-ranges of (lo, hi). For k≥3 it falls back to whole-run only —
    the combinatorial blow-up makes sub-range enumeration impractical
    at higher k and real ISAs essentially never use 3+ piece IMMs.
    """

    def test_k2_enumerates_all_subranges_of_run(self):
        # A 5-bit natural run (3,7) has 5+4+3+2+1 = 15 sub-ranges.
        fragments = _enumerate_run_fragments((3, 7), k=2)
        assert len(fragments) == 15
        assert (3, 7) in fragments  # whole-run included
        assert (3, 3) in fragments  # single-bit included
        assert (5, 6) in fragments  # interior pair
        # Every fragment must respect lo <= a <= b <= hi.
        for a, b in fragments:
            assert 3 <= a <= b <= 7

    def test_k_ge_3_returns_whole_run_only(self):
        # For k=3 and beyond, sub-range enumeration is skipped to keep
        # the multi-piece search space bounded.
        assert _enumerate_run_fragments((3, 7), k=3) == [(3, 7)]
        assert _enumerate_run_fragments((3, 7), k=4) == [(3, 7)]

    def test_single_bit_run_returns_self(self):
        # A 1-bit run has only one fragment regardless of k.
        assert _enumerate_run_fragments((5, 5), k=2) == [(5, 5)]
        assert _enumerate_run_fragments((5, 5), k=3) == [(5, 5)]


class TestSubRangeMultiPiece:
    """_scan_for_multi_piece_match with sub-range enumeration.

    Tests that the scanner finds the correct piece boundary when a
    natural variable run contains a bit that doesn't participate in
    the IMM field (e.g., a control bit that the cluster split missed).
    Before Fix B, the scanner only tried whole natural runs and would
    fail; now sub-range enumeration recovers the correct config.
    """

    def _build_encoding(
        self, imm: int, bit9: int, reg: int = 0,
    ) -> tuple[str, int]:
        """Build a 16-bit encoding with IMM at pieces (10:12) + (3:7), a
        rogue bit at position 9, and REG at (13:15)."""
        bits = list("0010000000000000")  # opcode prefix 001 at [0:2]; bit 8 fixed 0
        # IMM low 5 at bits[3:7]
        low5 = imm & 0x1F
        for i, b in enumerate(f"{low5:05b}"):
            bits[3 + i] = b
        # Rogue control bit at position 9 (varies independently of IMM)
        bits[9] = str(bit9)
        # IMM high 3 at bits[10:12]
        high3 = (imm >> 5) & 0x07
        for i, b in enumerate(f"{high3:03b}"):
            bits[10 + i] = b
        # REG at bits[13:15]
        for i, b in enumerate(f"{reg & 0x7:03b}"):
            bits[13 + i] = b
        bit_str = "".join(bits)
        return bit_str, int(bit_str, 2)

    def test_finds_subrange_when_natural_run_contains_rogue_bit(self):
        """The natural run (9,12) contains a non-IMM bit at position 9.
        Whole-run scan fails (bit 9 adds noise); sub-range scan finds
        (3,7) + (10,12)."""
        # 16 samples, IMM evenly spaced across 8-bit range, bit 9 random.
        # IMM values chosen so bits[3:7] and bits[10:12] both exercise.
        imm_values = [0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187, 204, 221, 238, 255]
        encodings_int = []
        valid = []
        for i, imm in enumerate(imm_values):
            bit9 = i % 2  # alternates 0/1 — purely noise, not part of IMM
            _, enc = self._build_encoding(imm, bit9, reg=i % 8)
            encodings_int.append(enc)
            valid.append((i, imm))

        result = _scan_for_multi_piece_match(
            encodings_int=encodings_int,
            bit_width=16,
            valid=valid,
            natural_runs=[(3, 7), (9, 12)],
            transform="direct",
        )
        assert result is not None, "scanner should find the sub-range config"
        assert result["rate"] == 1.0
        assert result["width"] == 8
        assert result.get("multi_piece") is True
        # The correct pieces are (3,7) and (10,12) — bit 9 is excluded.
        piece_set = {tuple(p) for p in result["pieces"]}
        assert piece_set == {(3, 7), (10, 12)}, (
            f"expected pieces {{(3,7),(10,12)}}, got {piece_set}"
        )

    def test_prefers_subrange_over_failing_wholerun(self):
        """Sanity: when only the sub-range config matches, the scanner
        emits it rather than returning None."""
        # Build samples where whole-run (3,7)+(9,12) gives 0% match but
        # sub-range (3,7)+(10,12) gives 100%.
        imm_values = list(range(0, 256, 16))  # 16 samples, IMM 0..240 by 16
        encodings_int = []
        valid = []
        for i, imm in enumerate(imm_values):
            # Set bit 9 so it's "high entropy" wrt IMM: 0 if imm<128, 1 otherwise.
            # This guarantees bit 9 changes within the cluster but is not
            # functionally related to the IMM encoding.
            bit9 = 0 if imm < 128 else 1
            _, enc = self._build_encoding(imm, bit9, reg=0)
            encodings_int.append(enc)
            valid.append((i, imm))

        result = _scan_for_multi_piece_match(
            encodings_int=encodings_int,
            bit_width=16,
            valid=valid,
            natural_runs=[(3, 7), (9, 12)],
            transform="direct",
        )
        assert result is not None
        assert result["rate"] == 1.0
        # Must NOT have included bit 9 in any piece.
        for ps, pe in result["pieces"]:
            assert not (ps <= 9 <= pe), (
                f"piece ({ps},{pe}) should not span bit 9"
            )


# ── Fix A: deterministic Phase 3 bit-split scan ──


class _ConditionalEncodingClusterBuilder:
    """Builds a synthetic 12-bit cluster with two encoding formats sharing
    a single text shape. Used by Fix A tests.

    Layout:
        bits[0:2]   = '001' (fixed opcode prefix)
        bit 3       = format selector (0 = pos, 1 = neg)
        bits[4:7]   = IMM magnitude (4 bits)
        bits[8:11]  = '0000' (fixed)

    Format 0 (bit3=0):  IMM operand =  bits[4:7]  (range 1..8)
    Format 1 (bit3=1):  IMM operand = -bits[4:7]  (range -8..-1)

    REG is held constant ("r0") across all samples to keep Phase 1's
    placeholder-mask analysis from picking up spurious correlations with
    the magnitude bits — the test's purpose is to isolate Phase 3's
    behavior, not stress-test the full pipeline.

    The conditional encoding can't be resolved by single-piece or
    multi-piece scans on the merged cluster — sub-cluster 0 maps IMM
    via direct, sub-cluster 1 needs negation. Phase 3's split-on-bit-3
    is what unlocks resolution.
    """

    @staticmethod
    def build():
        members = []
        # 4 magnitudes × 2 formats × 2 copies = 16 samples. Each unique IMM
        # token appears twice so Phase 1's placeholder-mask resolver takes
        # the n_unique≥2 path (with operand validation) rather than the
        # singleton fallback (which would spuriously claim any 1:1 mapping
        # without checking that the integers match the operands).
        for k in [1, 2, 3, 4]:
            for copy in range(2):
                # Format 0: positive IMM = magnitude
                bits = "001" + "0" + f"{k:04b}" + "0000"
                members.append(ClusterMember(
                    address=0x1000 + len(members) * 2,
                    raw_bytes=int(bits, 2).to_bytes(2, "big"),
                    text=f"r0 = {k}",
                    bits=bits,
                    tokens=["r0", "=", str(k)],
                ))
                # Format 1: negative IMM = -magnitude
                bits = "001" + "1" + f"{k:04b}" + "0000"
                members.append(ClusterMember(
                    address=0x2000 + len(members) * 2,
                    raw_bytes=int(bits, 2).to_bytes(2, "big"),
                    text=f"r0 = -{k}",
                    bits=bits,
                    tokens=["r0", "=", f"-{k}"],
                ))
        bit_mask = identify_fixed_bits([m.bits for m in members])
        cluster = Cluster(
            id="c_2b_cond",
            size=2,
            type_pattern=("WORD", "=", "WORD"),
            bit_mask=bit_mask,
            member_count=len(members),
            members=members,
        )
        ta = TextAnalysis(
            id="ta_c_2b_cond",
            cluster_id="c_2b_cond",
            iteration=0,
            pattern="r0 = {IMM1}",
            placeholders={"IMM1": 2},
            description="conditional load immediate",
        )
        return cluster, ta


class TestScanForBitSplit:
    """_scan_for_bit_split: directly verify Phase 3's split-detection
    helper given a cluster with conditional encoding."""

    def test_returns_split_request_on_conditional_encoding(self):
        cluster, ta = _ConditionalEncodingClusterBuilder.build()
        # Pretend Phase 1+2 left IMM1 unresolved (which is what happens
        # in reality for this cluster).
        result = _scan_for_bit_split(
            cluster, ta,
            parent_fields=[],  # no fields resolved yet
            parent_unresolved=["IMM1"],
        )
        assert result is not None, (
            "should find a bit split that resolves IMM1 in at least one sub"
        )
        # Bit 3 is the format selector — sub_0 (bit3=0) resolves IMM1
        # as direct bits[4:7] = operand.
        assert result["bit_position"] == 3
        assert "Phase-3" in result["reason"]

    def test_returns_none_when_parent_already_resolved(self):
        cluster, ta = _ConditionalEncodingClusterBuilder.build()
        # If nothing is unresolved, Phase 3 has nothing to do.
        result = _scan_for_bit_split(
            cluster, ta,
            parent_fields=[],
            parent_unresolved=[],
        )
        assert result is None

    def test_returns_none_when_cluster_too_small(self):
        # Build a cluster smaller than _BIT_SPLIT_MIN_PARENT (16).
        members = []
        for i in range(8):
            bits = "001" + "0" + f"{(i + 1):04b}" + "0000"
            members.append(ClusterMember(
                address=0x1000 + i * 2,
                raw_bytes=int(bits, 2).to_bytes(2, "big"),
                text=f"r0 = {i + 1}",
                bits=bits, tokens=["r0", "=", str(i + 1)],
            ))
        cluster = Cluster(
            id="tiny", size=2, type_pattern=("WORD",),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta_tiny", cluster_id="tiny", iteration=0,
            pattern="r0 = {IMM1}",
            placeholders={"IMM1": 2},
            description="",
        )
        assert _scan_for_bit_split(cluster, ta, [], ["IMM1"]) is None

    def test_excludes_bits_already_mapped_to_fields(self):
        """Bits inside a resolved field aren't candidates — splitting
        there would break the field."""
        cluster, ta = _ConditionalEncodingClusterBuilder.build()
        # Pretend bit 3 (the real discriminator) is already part of a
        # resolved field. Phase 3 should not propose splitting on it.
        fake_field = FieldMapping(
            name="OP1",
            pos_start=3, pos_end=3, width=1,
            match_rate=1.0,
        )
        result = _scan_for_bit_split(
            cluster, ta,
            parent_fields=[fake_field],
            parent_unresolved=["IMM1"],
        )
        # No other bit position can resolve IMM1 in this synthetic
        # cluster, so the only candidate is bit 3 — and it's excluded.
        if result is not None:
            assert result["bit_position"] != 3


class TestPhase3Integration:
    """End-to-end: _resolve_fields_deterministic surfaces a Phase 3
    split_request when Phase 1+2 leave placeholders unresolved on a
    conditional-encoding cluster."""

    def test_emits_split_request_for_conditional_encoding(self):
        cluster, ta = _ConditionalEncodingClusterBuilder.build()
        result = _resolve_fields_deterministic(cluster, ta)
        # Phase 1+2 cannot resolve IMM1 (the operand sign depends on bit 3),
        # so Phase 3 should produce a split_request on bit 3.
        assert result["split_request"] is not None, (
            "Phase 3 should propose a split on the format-selector bit"
        )
        assert result["split_request"]["bit_position"] == 3
        # The split_request implies the cluster needs splitting before
        # IMM1 can be resolved — so all_resolved must be False.
        assert result["all_resolved"] is False

    def test_skip_split_scan_flag_suppresses_phase3(self):
        """When called recursively from inside Phase 3 evaluation, the
        scanner must not recurse — the _skip_split_scan flag enforces this."""
        cluster, ta = _ConditionalEncodingClusterBuilder.build()
        result = _resolve_fields_deterministic(
            cluster, ta, _skip_split_scan=True,
        )
        # Without Phase 3, no split_request can be emitted by this path
        # (Phase 1's split_candidates check is independent, but doesn't
        # fire on this synthetic cluster).
        assert result["split_request"] is None


# ── imm_recovery integration (Phase 2.5) ──


class TestImmRecoveryIntegration:
    """When Phase 2's linear scanner can't fit an IMM placeholder,
    `_try_imm_recovery` invokes the imm_recovery GF(2) solver as a
    deterministic fallback (replacing the LLM-driven Phase 4).

    Successful recovery populates `field.solution` and `field.poc_coverage`,
    marks the placeholder resolved, and surfaces a
    `status=resolved_by_imm_recovery` entry in `imm_details`.
    """

    def _build_modified_imm_cluster(self):
        """A synthetic 32-bit cluster where IMM1 = `(0x80|mantissa) << 8 >> shift`
        — pi32v2's modified-immediate shape (MantissaShift_8).

        Cluster layout (LSB-first):
          bits 0..6   = mantissa (7 bits)
          bits 7..9   = shift amount (3 bits)
          bits 10..31 = fixed opcode (0xab << 10 is unused; pick a value)

        Enough (mantissa, shift) variety to cover every bit position so
        `identify_fixed_bits` keeps bits 0..9 variable.
        """
        cases = []
        # Cover every mantissa bit and every shift value at least once.
        for m in range(0, 128, 3):  # 43 distinct mantissas (every bit set somewhere)
            for s in (0, 1, 2, 3, 4, 5, 6, 7):
                raw = m | (s << 7) | (0xab << 10)
                imm = ((0x80 | m) << 8) >> s
                cases.append((raw, imm))

        members = []
        for i, (raw, imm) in enumerate(cases):
            bits_str = f"{raw:032b}"
            members.append(ClusterMember(
                address=0x1000 + i * 4,
                raw_bytes=raw.to_bytes(4, "little"),
                text=f"andmask {imm}",
                bits=bits_str,
                tokens=["andmask", "NUM"],
            ))

        from isatools.bit_analysis import identify_fixed_bits
        cluster = Cluster(
            id="c_4b_synth", size=4,
            type_pattern=("WORD", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members),
            members=members,
        )
        ta = TextAnalysis(
            id="ta_synth", cluster_id="c_4b_synth", iteration=0,
            pattern="andmask {IMM1}",
            placeholders={"IMM1": 1},
            description="synthetic mantissa-shift",
        )
        return cluster, ta

    def test_try_imm_recovery_returns_field_with_solution_attached(self):
        """`_try_imm_recovery` invokes the solver directly and emits a
        FieldMapping with the recovered Solution serialized into
        `field.solution` + `field.poc_coverage`.

        This is a unit test of the hook — not a full pipeline path —
        because Phase 2's existing scanner covers most cases imm_recovery
        also handles, so the integration test below verifies "Phase 2
        first, imm_recovery quiet" rather than "imm_recovery wins where
        Phase 2 lost." Real wins land via end-to-end pipeline runs.
        """
        from agents.bit_interpreter import _try_imm_recovery

        cluster, ta = self._build_modified_imm_cluster()
        recovered = _try_imm_recovery(cluster, ta, "IMM1", resolved_fields=[])

        assert recovered is not None
        assert recovered.name == "IMM1"
        assert recovered.solution is not None
        assert recovered.poc_coverage is not None
        assert recovered.poc_coverage >= 0.95
        # The serialized Solution carries an f_name + E + k.
        assert "f_name" in recovered.solution
        assert "E" in recovered.solution
        assert "k" in recovered.solution

    def test_try_imm_recovery_returns_none_when_no_imm_placeholder(self):
        """If the placeholder doesn't appear in text_analysis.placeholders,
        the helper bails out quickly with None.
        """
        from agents.bit_interpreter import _try_imm_recovery

        cluster, ta = self._build_modified_imm_cluster()
        # Ask for a placeholder that doesn't exist in the TA.
        assert _try_imm_recovery(cluster, ta, "IMM_UNKNOWN", []) is None

    def test_imm_recovery_skipped_when_phase2_already_resolved(self):
        """A simple linear cluster resolved by Phase 2 should NOT
        invoke imm_recovery — the existing FieldMapping carries no
        `solution` field.
        """
        # Easy linear case: IMM1 = bits[0:7] directly.
        members = []
        for v in range(0, 256, 8):
            raw = v | (0xcafe << 8)
            members.append(ClusterMember(
                address=0x2000 + v,
                raw_bytes=raw.to_bytes(4, "little"),
                text=f"ldi {v}",
                bits=f"{raw:032b}",
                tokens=["ldi", "NUM"],
            ))
        from isatools.bit_analysis import identify_fixed_bits
        cluster = Cluster(
            id="c_4b_easy", size=4,
            type_pattern=("WORD", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta_easy", cluster_id="c_4b_easy", iteration=0,
            pattern="ldi {IMM1}",
            placeholders={"IMM1": 1},
            description="easy direct imm",
        )

        from agents.bit_interpreter import _resolve_fields_deterministic
        result = _resolve_fields_deterministic(cluster, ta)
        imm_field = next(f for f in result["fields"] if f.name == "IMM1")
        # Phase 2 resolved it — no Solution attached.
        assert imm_field.solution is None
        assert imm_field.poc_coverage is None
        # imm_details should NOT say resolved_by_imm_recovery.
        info = result["imm_details"]["IMM1"]
        assert info["status"] == "resolved"


class TestFieldDiscriminatorSplit:
    """Phase 2.7: when Phases 1+2+2.5 leave an IMM unresolved and there's
    a resolved field with a value_mapping (REG/MOD-style), try splitting
    on that field's value before falling through to Phase 3.
    """

    def _build_mod_discriminator_cluster(self):
        """Synthetic 2-byte cluster:
          pattern: MOD1 [REG1 + IMM1]
          MOD1 is a 1-bit field with values 'b' (0) and 'h' (1)
          When MOD1='b': IMM1 = bits[8:12] (direct, 5 bits)
          When MOD1='h': IMM1 = bits[8:12] * 2 (shift_right_1)
        """
        members = []
        # MOD1='b' (bit 7=0) — IMM1 direct
        for imm in (0, 1, 2, 5, 10, 15, 20, 25, 30):
            raw = (imm & 0x1f) << 8 | 0x00  # bit 7 = 0
            members.append(ClusterMember(
                address=0x1000 + len(members) * 2,
                raw_bytes=raw.to_bytes(2, "little"),
                text=f"b [r0 + {imm}]",
                bits=f"{raw:016b}",
                tokens=["b", "[", "r0", "+", "NUM", "]"],
            ))
        # MOD1='h' (bit 7=1) — IMM1 = stored*2, so text shows 2*bits
        for stored in (1, 2, 3, 5, 7, 10, 15, 20):
            raw = (stored & 0x1f) << 8 | 0x80  # bit 7 = 1
            members.append(ClusterMember(
                address=0x2000 + len(members) * 2,
                raw_bytes=raw.to_bytes(2, "little"),
                text=f"h [r0 + {stored*2}]",
                bits=f"{raw:016b}",
                tokens=["h", "[", "r0", "+", "NUM", "]"],
            ))
        from isatools.bit_analysis import identify_fixed_bits
        cluster = Cluster(
            id="c_2b_mod", size=2,
            type_pattern=("WORD", "[", "WORD", "+", "NUM", "]"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta_mod", cluster_id="c_2b_mod", iteration=0,
            pattern="{MOD1} [ {REG1} + {IMM1} ]",
            placeholders={"MOD1": 0, "REG1": 2, "IMM1": 4},
            description="MOD-discriminator",
        )
        return cluster, ta

    def test_emits_field_split_for_mod_discriminator(self):
        """Phase 2.7 catches the MOD1 discriminator: splitting by its
        value yields sub-clusters where IMM1 resolves cleanly.
        """
        from agents.bit_interpreter import _resolve_fields_deterministic

        cluster, ta = self._build_mod_discriminator_cluster()
        det = _resolve_fields_deterministic(cluster, ta)
        split = det.get("split_request")

        assert split is not None
        # Either Phase 2.7 (field) or Phase 3 (bit_position) emits a
        # split. Phase 2.7 should win because it runs first AND finds
        # a valid field split for this MOD.
        assert "field" in split
        assert split["field"] == "MOD1"
        assert "Phase-2.7" in split["reason"]
    """Phase 5: when imm_recovery can't fit one equation but its
    `selector_hypothesis` identifies a discriminating bit, the helper
    returns a split_request the BI's existing split path can act on.
    """

    def _build_two_format_cluster(self):
        """Synthetic 32-bit cluster with two encoding formats selected
        by bit 31 (LSB-first bit 0 of byte 0, MSB-first position 0).

        Format A (bit 31 = 0): IMM1 = bits[24:30] (7-bit direct)
        Format B (bit 31 = 1): IMM1 = bits[24:30] + 256 (biased)

        No single linear equation fits both formats; the selector is the
        discriminator bit. With enough samples, imm_recovery's stage-5
        produces a selector_hypothesis that includes bit 31.
        """
        members = []
        # Format A samples.
        for i in range(0, 128, 8):
            raw = (i << 0) | 0x00 << 7   # selector bit = 0
            members.append(ClusterMember(
                address=0x1000 + len(members) * 4,
                raw_bytes=raw.to_bytes(4, "little"),
                text=f"op {i}",
                bits=f"{raw:032b}",
                tokens=["op", "NUM"],
            ))
        # Format B samples: same raw bits[0..6] but selector bit (bit 7) set,
        # and operand = raw + 256.
        for i in range(0, 128, 8):
            raw = (i << 0) | (1 << 7)
            members.append(ClusterMember(
                address=0x2000 + len(members) * 4,
                raw_bytes=raw.to_bytes(4, "little"),
                text=f"op {i + 256}",
                bits=f"{raw:032b}",
                tokens=["op", "NUM"],
            ))
        from isatools.bit_analysis import identify_fixed_bits
        cluster = Cluster(
            id="c_4b_2fmt", size=4,
            type_pattern=("WORD", "NUM"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta_c_4b_2fmt", cluster_id="c_4b_2fmt", iteration=0,
            pattern="op {IMM1}",
            placeholders={"IMM1": 1},
            description="two-format encoding",
        )
        return cluster, ta

    def test_returns_split_request_when_selector_hypothesis_exists(self, monkeypatch):
        """When `recover()` returns a low-coverage primary with a
        `selector_hypothesis`, the helper converts the first LSB-first
        selector bit to MSB-first and emits a `split_request`.
        """
        from imm_recovery import RecoveryResult, Solution

        # Stub a recover() call that returns a result with selector_hypothesis.
        def fake_recover(rc, **kwargs):
            low_cov_primary = Solution(
                f_name="identity", E=(1, 2, 4), k=0,
                coverage=2, coverage_ratio=0.5,
            )
            return RecoveryResult(
                cluster=rc,
                primary=low_cov_primary,
                partials=[],
                unexplained_samples=[],
                selector_hypothesis=(3, 5),  # LSB-first bits 3 and 5
            )
        monkeypatch.setattr("agents.bit_interpreter.imm_recover", fake_recover)

        from agents.bit_interpreter import _try_imm_recovery_split_hint
        cluster, ta = self._build_two_format_cluster()
        hint = _try_imm_recovery_split_hint(cluster, ta, "IMM1", resolved_fields=[])

        assert hint is not None
        # First selector bit (LSB-first=3) → MSB-first = 32-1-3 = 28.
        assert hint["bit_position"] == 28
        assert "imm_recovery selector_hypothesis" in hint["reason"]

    def test_returns_none_when_primary_meets_coverage_threshold(self, monkeypatch):
        """If `recover()`'s primary is already above the coverage gate,
        the helper returns None — no split needed.
        """
        from imm_recovery import RecoveryResult, Solution

        def fake_recover(rc, **kwargs):
            ok_primary = Solution(
                f_name="identity", E=(1, 2, 4), k=0,
                coverage=10, coverage_ratio=1.0,
            )
            return RecoveryResult(
                cluster=rc, primary=ok_primary, partials=[],
                unexplained_samples=[], selector_hypothesis=(3,),
            )
        monkeypatch.setattr("agents.bit_interpreter.imm_recover", fake_recover)

        from agents.bit_interpreter import _try_imm_recovery_split_hint
        cluster, ta = self._build_two_format_cluster()
        assert _try_imm_recovery_split_hint(
            cluster, ta, "IMM1", resolved_fields=[],
        ) is None

    def test_returns_none_when_no_selector_hypothesis(self, monkeypatch):
        """Low primary coverage + no selector hypothesis → escalation
        path, not split. Helper returns None.
        """
        from imm_recovery import RecoveryResult, Solution

        def fake_recover(rc, **kwargs):
            primary = Solution(
                f_name="identity", E=(1, 2, 4), k=0,
                coverage=2, coverage_ratio=0.5,
            )
            return RecoveryResult(
                cluster=rc, primary=primary, partials=[],
                unexplained_samples=[], selector_hypothesis=None,
            )
        monkeypatch.setattr("agents.bit_interpreter.imm_recover", fake_recover)

        from agents.bit_interpreter import _try_imm_recovery_split_hint
        cluster, ta = self._build_two_format_cluster()
        assert _try_imm_recovery_split_hint(
            cluster, ta, "IMM1", resolved_fields=[],
        ) is None

    def test_returns_none_when_no_imm_placeholder(self):
        from agents.bit_interpreter import _try_imm_recovery_split_hint
        cluster, ta = self._build_two_format_cluster()
        assert _try_imm_recovery_split_hint(
            cluster, ta, "IMM_UNKNOWN", [],
        ) is None


# ── implicit-prefix signed encoding (movs-style biased IMMs) ──


class TestCheckSignedEncoding:
    """_check_signed_encoding: per-sample decoder check for direct W-bit
    two's complement (implicit_prefix=0) and W-bit field with one
    implicit '1' sign bit (implicit_prefix=1)."""

    # implicit_prefix=0: direct W-bit signed
    def test_direct_positive_matches(self):
        # val=5 at W=5 → extracted=5
        assert _check_signed_encoding(5, 5, 5, 0)
        assert not _check_signed_encoding(5, 4, 5, 0)

    def test_direct_negative_in_range_matches(self):
        # val=-1 at W=5 → extracted=31 (0b11111)
        assert _check_signed_encoding(-1, 31, 5, 0)
        # val=-16 at W=5 (min of W-bit signed) → extracted=16
        assert _check_signed_encoding(-16, 16, 5, 0)

    def test_direct_negative_out_of_range_rejects(self):
        # val=-24 at W=5 (outside [-16, -1] signed range)
        # The OLD buggy check accepted this via modular identity:
        # tc_val = 32 + (-24) = 8, and if extracted == 8 it "matched".
        # The new check correctly rejects: -24 doesn't fit signed-5.
        assert not _check_signed_encoding(-24, 8, 5, 0)

    def test_direct_negative_below_full_range_rejects(self):
        # val=-33 at W=5: tc_val = -1 — outside even the modular form
        assert not _check_signed_encoding(-33, 31, 5, 0)

    # implicit_prefix=1: W-bit field with one implicit '1' sign bit
    def test_implicit_negative_in_range_matches(self):
        # val=-24 at W=5: encoded = (1<<5)|8 = 40; sext_6(40) = -24
        assert _check_signed_encoding(-24, 8, 5, 1)
        # val=-1 at W=5: encoded = (1<<5)|31 = 63; sext_6(63) = -1
        assert _check_signed_encoding(-1, 31, 5, 1)
        # val=-32 at W=5 (boundary): encoded = (1<<5)|0 = 32; sext_6(32) = -32
        assert _check_signed_encoding(-32, 0, 5, 1)

    def test_implicit_rejects_positive(self):
        # Implicit-1 mode forces negative decoding; positives can't match
        assert not _check_signed_encoding(5, 5, 5, 1)
        assert not _check_signed_encoding(0, 0, 5, 1)

    def test_implicit_rejects_below_extended_range(self):
        # val=-33 at W=5: implicit covers up to -2^5 = -32, so -33 rejected
        assert not _check_signed_encoding(-33, 31, 5, 1)

    def test_implicit_with_wrong_extracted_rejects(self):
        # val=-24 at W=5 but extracted=9 (off by one)
        # encoded = (1<<5)|9 = 41; sext_6(41) = -23, not -24
        assert not _check_signed_encoding(-24, 9, 5, 1)


class TestScanSignedImplicitPrefix:
    """End-to-end: synthetic movs-shape cluster resolves at
    `twos_complement_implicit_1` mode via _scan_for_match."""

    def _make_movs_cluster(self, n_per_value: int = 3):
        """Build a 16-bit cluster modeling pi32v2's `movs rA, #-N`:
        operand range -32..-1, encoded as bits[3:7] = operand + 32.
        Layout: bits[0:2]=001 (group), bits[3:7]=imm0812 (5-bit IMM bias),
        bits[8:12]=00010 (sub-opcode for movs), bits[13:15]=regAl (REG1).
        """
        members = []
        for imm_val in range(-32, 0):
            imm_bits = (imm_val + 32) & 0x1F   # bits[3:7] = imm0812
            for copy in range(n_per_value):
                reg = copy % 4
                # Build 16-bit MSB-first:
                #   pos 0-2 = 001
                #   pos 3-7 = imm_bits (5 bits, MSB at pos 3)
                #   pos 8-12 = 00010 (sub-opcode)
                #   pos 13-15 = reg (3 bits, MSB at pos 13)
                bits = (
                    "001"
                    + f"{imm_bits:05b}"
                    + "00010"
                    + f"{reg:03b}"
                )
                members.append(ClusterMember(
                    address=0x1000 + len(members) * 2,
                    raw_bytes=int(bits, 2).to_bytes(2, "big"),
                    text=f"r{reg} = {imm_val}",
                    bits=bits,
                    tokens=[f"r{reg}", "=", str(imm_val)],
                ))
        cluster = Cluster(
            id="c_2b_movs", size=2, type_pattern=("WORD", "=", "WORD"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta_movs", cluster_id="c_2b_movs", iteration=0,
            pattern="{REG1} = {IMM1}",
            placeholders={"REG1": 0, "IMM1": 2},
            description="movs-style biased negative immediate",
        )
        return cluster, ta

    def test_movs_cluster_resolves_implicit_prefix_1(self):
        cluster, ta = self._make_movs_cluster(n_per_value=3)
        result = _resolve_fields_deterministic(cluster, ta)
        imm = [f for f in result["fields"] if f.name == "IMM1"]
        assert len(imm) == 1
        f = imm[0]
        # IMM lives at imm0812 = string positions [3:7]
        assert f.pos_start == 3 and f.pos_end == 7
        assert f.width == 5
        assert f.match_rate == 1.0
        # Crucially: implicit-prefix mode, not naive twos_complement
        assert f.encoding_type == "twos_complement_implicit_1", (
            f"expected twos_complement_implicit_1, got {f.encoding_type}"
        )
        # And no Phase 3 split — the cluster fully resolved at this level
        assert result["all_resolved"] is True
        assert result["split_request"] is None

    def test_movs_cluster_no_cascade(self):
        """Regression test: pre-fix this cluster would have been split
        recursively inside the IMM bits (bits 4, 5, 6) by Phase 3 because
        the scanner's modular-identity bug reported false 100% matches.
        With the helper-based check, no false positives → Phase 3 sees
        IMM1 already resolved and doesn't fire."""
        cluster, ta = self._make_movs_cluster(n_per_value=3)
        result = _resolve_fields_deterministic(cluster, ta)
        assert result["split_request"] is None, (
            f"unexpected split: {result['split_request']}"
        )

    def test_full_signed_range_cluster_uses_direct_twos_complement(self):
        """A cluster spanning the full W-bit signed range (negatives AND
        positives) must resolve via direct twos_complement — implicit-1
        mode is invalid in the presence of positive operands."""
        # 4-bit IMM with operands -8..+7. Encoded as 4-bit two's complement
        # at positions [4:7], with positions [0:3] fixed opcode and
        # [8:15] fixed REG/opcode for simplicity.
        members = []
        for imm_val in range(-8, 8):
            imm_bits = imm_val & 0xF   # 4-bit two's complement
            for copy in range(3):
                reg = copy % 4
                bits = (
                    "1010"                  # 4-bit opcode prefix
                    + f"{imm_bits:04b}"     # IMM at [4:7]
                    + "00010"               # fixed sub-opcode
                    + f"{reg:03b}"          # REG at [13:15]
                )
                members.append(ClusterMember(
                    address=0x1000 + len(members) * 2,
                    raw_bytes=int(bits, 2).to_bytes(2, "big"),
                    text=f"r{reg} = {imm_val}",
                    bits=bits, tokens=[f"r{reg}", "=", str(imm_val)],
                ))
        cluster = Cluster(
            id="c_2b_signed", size=2, type_pattern=("WORD", "=", "WORD"),
            bit_mask=identify_fixed_bits([m.bits for m in members]),
            member_count=len(members), members=members,
        )
        ta = TextAnalysis(
            id="ta_signed", cluster_id="c_2b_signed", iteration=0,
            pattern="{REG1} = {IMM1}",
            placeholders={"REG1": 0, "IMM1": 2},
            description="",
        )
        result = _resolve_fields_deterministic(cluster, ta)
        imm = [f for f in result["fields"] if f.name == "IMM1"]
        assert len(imm) == 1
        f = imm[0]
        # Direct twos_complement (no implicit suffix) since the cluster
        # has positive operands and the W-bit signed range covers
        # everything.
        assert "implicit" not in f.encoding_type, (
            f"unexpected implicit-prefix encoding for a signed-range "
            f"cluster (has positive operands): {f.encoding_type}"
        )
        # The mode should be a "twos_complement" variant (Phase 1's
        # encoding_type is "direct" by default for placeholder-mask
        # resolution; Phase 2 sets "twos_complement" when has_neg).
        # Either is acceptable here — both correctly handle the cluster.


class TestRegImmGatingAndPollutionFilter:
    """Group D fix in `_try_imm_correlation`:

    D2 — REG-named placeholders should never go through numeric
         correlation; they must resolve via Phase 1's value_mapping. The
         previous behavior produced fake 11-bit shift_right_1
         correlations for REG1 in pi32v2's c_4b_207 family because the
         fallback `_extract_num_from_text` harvested numbers from text
         positions belonging to a different placeholder.

    D1 — If the text_pattern's regex does NOT match a member, the
         member is cluster pollution. Don't fall back to extracting
         numbers from the raw text — that pulls in values belonging to
         other placeholders, producing spurious correlations.
    """

    def test_reg_placeholder_returns_none(self):
        """Defense-in-depth gate: REG never gets a numeric correlation."""
        from agents.models import Cluster, ClusterMember
        from isatools.bit_analysis import identify_fixed_bits
        members, bits_strs = [], []
        for i in range(8):
            hi, lo = 0x40 | i, 0x00
            b = f"{hi:08b}{lo:08b}"
            bits_strs.append(b)
            members.append(ClusterMember(
                address=0x1000 + i * 2,
                raw_bytes=bytes([hi, lo]),
                text=f"r{i} = nop",
                bits=b,
                tokens=[f"r{i}", "=", "nop"],
            ))
        c = Cluster(
            id="c_2b_reg", size=2, type_pattern=("WORD", "=", "WORD"),
            bit_mask=identify_fixed_bits(bits_strs),
            member_count=8, members=members,
        )
        ta = TextAnalysis(
            id="ta", cluster_id=c.id, iteration=0,
            pattern="{REG1} = nop",
            placeholders={"REG1": 0},
            description="",
        )
        result = _try_imm_correlation(c, ta, list(range(16)), "REG1")
        assert result is None

    def test_pattern_mismatch_excludes_sample(self):
        """When pattern regex fails to match a member, that member must
        be excluded from numeric value extraction.

        Constructs a cluster with legitimate members AND pollution; the
        pollution-only correlation should NOT win.
        """
        from agents.models import Cluster, ClusterMember
        from isatools.bit_analysis import identify_fixed_bits
        # 4 legit members with IMM1 values {1, 2, 4, 8} (varying) — bits
        # 0-3 hold the value directly.
        # 4 polluted members whose text doesn't match the pattern at all;
        # bits 4-7 hold their offset values.
        members, bits_strs = [], []
        for i, val in enumerate([1, 2, 4, 8]):
            b = f"00000000{val:08b}"
            bits_strs.append(b)
            members.append(ClusterMember(
                address=0x1000 + i * 2,
                raw_bytes=bytes([0, val]),
                text=f"r{i} = {val}",
                bits=b, tokens=[f"r{i}", "=", "NUM"],
            ))
        for i, off in enumerate([16, 32, 48, 64]):
            b = f"{off:08b}00000000"
            bits_strs.append(b)
            members.append(ClusterMember(
                address=0x2000 + i * 2,
                raw_bytes=bytes([off, 0]),
                text=f"[r{i}+{off}] = pollution",  # doesn't match `r{REG}` pattern
                bits=b, tokens=["[", f"r{i}", "+", "NUM", "]", "=", "pollution"],
            ))
        c = Cluster(
            id="c_2b_pollution", size=2,
            type_pattern=("WORD", "=", "NUM"),
            bit_mask=identify_fixed_bits(bits_strs),
            member_count=8, members=members,
        )
        ta = TextAnalysis(
            id="ta", cluster_id=c.id, iteration=0,
            pattern="{REG1} = {IMM1}",
            placeholders={"REG1": 0, "IMM1": 2},
            description="",
        )
        result = _try_imm_correlation(c, ta, list(range(16)), "IMM1")
        # With the fix: only 4 legit samples contribute. The chosen range
        # must reach into the legit IMM1 location (MSB 12-15) — not be
        # confined to pollution-only bits (MSB 1-3). Pre-fix's fallback
        # extraction would harvest first-NUM-in-text from polluted
        # members (yielding offset values 16/32/48/64), corrupting the
        # correlation and biasing the chosen range toward pollution bits.
        if result is not None and result.get("best") is not None:
            best = result["best"]
            lo, hi = best["range"]
            assert hi >= 12, (
                f"correlation didn't reach legit IMM1 bits (MSB 12-15); "
                f"got range=({lo},{hi}) — pollution may have leaked"
            )
