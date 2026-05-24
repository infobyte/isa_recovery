"""Tests for isatools.bit_analysis — bit-level analysis with crafted encodings."""

import pytest

from isatools.bit_analysis import (
    detect_split_fields,
    extract_bit_range,
    field_correlator,
    identify_fixed_bits,
)
from isatools.exceptions import InsufficientDataError


# ── Test data: 16-bit format [opcode:6][dest:4][src:4][flags:2] ──

def _make_encoding(opcode: int, dest: int, src: int, flags: int) -> str:
    """Build 16-bit encoding: [opcode:6][dest:4][src:4][flags:2]."""
    return f"{opcode:06b}{dest:04b}{src:04b}{flags:02b}"


# 20+ encodings with opcode=0b001111, varied dest/src/flags
TEST_ENCODINGS = [
    _make_encoding(0b001111, 0, 0, 0b00),
    _make_encoding(0b001111, 1, 0, 0b00),
    _make_encoding(0b001111, 2, 0, 0b00),
    _make_encoding(0b001111, 3, 0, 0b00),
    _make_encoding(0b001111, 4, 1, 0b00),
    _make_encoding(0b001111, 5, 1, 0b00),
    _make_encoding(0b001111, 6, 2, 0b00),
    _make_encoding(0b001111, 7, 2, 0b01),
    _make_encoding(0b001111, 8, 3, 0b01),
    _make_encoding(0b001111, 9, 3, 0b01),
    _make_encoding(0b001111, 10, 4, 0b10),
    _make_encoding(0b001111, 11, 5, 0b10),
    _make_encoding(0b001111, 12, 6, 0b10),
    _make_encoding(0b001111, 0, 7, 0b11),
    _make_encoding(0b001111, 1, 8, 0b11),
    _make_encoding(0b001111, 2, 9, 0b00),
    _make_encoding(0b001111, 3, 10, 0b00),
    _make_encoding(0b001111, 4, 11, 0b01),
    _make_encoding(0b001111, 5, 12, 0b01),
    _make_encoding(0b001111, 6, 0, 0b10),
]

TEST_OPERANDS = [
    {"dest": "r0", "src": "r0"},
    {"dest": "r1", "src": "r0"},
    {"dest": "r2", "src": "r0"},
    {"dest": "r3", "src": "r0"},
    {"dest": "r4", "src": "r1"},
    {"dest": "r5", "src": "r1"},
    {"dest": "r6", "src": "r2"},
    {"dest": "r7", "src": "r2"},
    {"dest": "r8", "src": "r3"},
    {"dest": "r9", "src": "r3"},
    {"dest": "r10", "src": "r4"},
    {"dest": "r11", "src": "r5"},
    {"dest": "r12", "src": "r6"},
    {"dest": "r0", "src": "r7"},
    {"dest": "r1", "src": "r8"},
    {"dest": "r2", "src": "r9"},
    {"dest": "r3", "src": "r10"},
    {"dest": "r4", "src": "r11"},
    {"dest": "r5", "src": "r12"},
    {"dest": "r6", "src": "r0"},
]

REGISTER_HYPOTHESES = {f"r{i}": i for i in range(16)}


# ── identify_fixed_bits ──

class TestIdentifyFixedBits:
    def test_opcode_mask(self):
        mask = identify_fixed_bits(TEST_ENCODINGS)
        assert len(mask) == 16
        # First 6 bits: 001111
        assert mask[:6] == "001111"
        # Bits 6-13 should be 'x' (variable)
        assert all(c == "x" for c in mask[6:14])

    def test_single_disagreement_forces_x(self):
        # Strict semantics: one disagreeing sample flips the position to 'x',
        # regardless of the majority. This is the behavior that distinguishes
        # strict masking from the old threshold-based approach.
        encodings = [
            "00000000",
            "00000000",
            "00000000",
            "00000000",
            "00000001",  # single disagreement at position 7
        ]
        mask = identify_fixed_bits(encodings)
        assert mask == "000000" + "0" + "x"
        # Positions 0–6: all samples agree on '0' → fixed
        # Position 7: 4 samples have '0', 1 has '1' → 'x'

    def test_all_agree(self):
        encodings = ["10110010", "10110010", "10110010"]
        assert identify_fixed_bits(encodings) == "10110010"

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            identify_fixed_bits([])


# ── extract_bit_range ──

class TestExtractBitRange:
    def test_dest_field(self):
        # Dest is bits 6-9 (4-bit field)
        values = extract_bit_range(TEST_ENCODINGS, 9, 6)
        # First encoding: dest=0, second: dest=1, etc.
        assert values[0] == 0
        assert values[1] == 1
        assert values[2] == 2
        assert values[3] == 3


# ── field_correlator ──

class TestFieldCorrelator:
    def test_finds_dest_correlation(self):
        results = field_correlator(
            TEST_ENCODINGS, TEST_OPERANDS, REGISTER_HYPOTHESES,
        )
        # Should find dest at bits 6-9
        dest_result = next(r for r in results if r["operand"] == "dest")
        assert dest_result["exact_match"] is True
        assert dest_result["bit_range"] == (9, 6)
        assert dest_result["mapping_type"] == "register"

    def test_finds_src_correlation(self):
        results = field_correlator(
            TEST_ENCODINGS, TEST_OPERANDS, REGISTER_HYPOTHESES,
        )
        src_result = next(r for r in results if r["operand"] == "src")
        assert src_result["exact_match"] is True
        assert src_result["bit_range"] == (13, 10)

    def test_insufficient_data(self):
        with pytest.raises(InsufficientDataError):
            field_correlator(
                TEST_ENCODINGS[:1], TEST_OPERANDS[:1], REGISTER_HYPOTHESES,
            )

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            field_correlator(
                TEST_ENCODINGS, TEST_OPERANDS[:5], REGISTER_HYPOTHESES,
            )

    def test_signed_immediate_correlation(self):
        """Negative immediates should match via two's complement."""
        # 16-bit: [opcode:8][imm:8]  — imm is signed 8-bit
        # -1 → 0xFF (255), -5 → 0xFB (251), -13 → 0xF3 (243), -32 → 0xE0 (224)
        values = [-1, -5, -13, -32, -2]
        encodings = []
        operands = []
        for v in values:
            tc = (1 << 8) + v  # two's complement in 8 bits
            encodings.append(f"10101010{tc:08b}")
            operands.append({"imm": str(v)})

        results = field_correlator(encodings, operands)
        imm_result = next(r for r in results if r["operand"] == "imm")
        assert imm_result["correlation"] >= 0.9
        # Correlator finds minimal-width field (tc lower bits always match)
        # Just verify the field falls within the 8-bit IMM region
        end, start = imm_result["bit_range"]
        assert end == 15  # must include LSB end
        assert start >= 8  # must be within the IMM region

    def test_signed_positive_mix(self):
        """Mix of positive and negative immediates should still correlate."""
        # 16-bit: [opcode:8][imm:8] — signed 8-bit values
        values = [3, -1, 7, -5, 10]
        encodings = []
        operands = []
        for v in values:
            if v < 0:
                tc = (1 << 8) + v
            else:
                tc = v
            encodings.append(f"11001100{tc:08b}")
            operands.append({"imm": str(v)})

        results = field_correlator(encodings, operands)
        imm_result = next(r for r in results if r["operand"] == "imm")
        assert imm_result["correlation"] >= 0.9
        # Field must be within the 8-bit IMM region
        end, start = imm_result["bit_range"]
        assert end == 15
        assert start >= 8


# ── detect_split_fields ──

class TestDetectSplitFields:
    def test_split_field(self):
        # Split field: bits 4-5 are high part, bits 8-9 are low part
        # value = (high << 2) | low, range 0..15 fits in 2+2 bits
        encodings = []
        values = []
        for v in range(16):  # 16 values, ensures >= 5 samples
            low = v & 0b11
            high = (v >> 2) & 0b11
            # Format: [fixed:4][high:2][fixed:2][low:2][fixed:6]
            enc = f"0011{high:02b}00{low:02b}001100"
            encodings.append(enc)
            values.append(v)

        result = detect_split_fields(encodings, values)
        assert result is not None
        assert len(result) == 2

    def test_insufficient_data(self):
        with pytest.raises(InsufficientDataError):
            detect_split_fields(["0000"] * 3, [0, 1, 2])
