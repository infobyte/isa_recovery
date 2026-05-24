"""Tests for isatools.binary_utils — objdump parsing, byte/bit ops."""

import os
import tempfile
from pathlib import Path

import pytest

from isatools.binary_utils import (
    bits_to_int,
    bytes_to_bits,
    compute_base_address,
    compute_instruction_size_distribution,
    get_instruction_context,
    parse_objdump,
    slice_bytes,
    validate_bytes_against_binary,
)
from isatools.exceptions import (
    OutOfBoundsError,
    ParseError,
)
from isatools.models import RawInstruction

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "fixtures")
SAMPLE_OBJDUMP = os.path.join(FIXTURES, "sample_objdump.txt")
SAMPLE_BINARY = os.path.join(FIXTURES, "sample_binary.bin")


# ── parse_objdump ──

class TestParseObjdump:
    def test_parse_sample(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        assert len(instructions) == 51

    def test_sorted_by_address(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        addresses = [i.address for i in instructions]
        assert addresses == sorted(addresses)

    def test_first_instruction(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        first = instructions[0]
        assert first.address == 0x1000
        assert first.raw_bytes == b"\x08\x40"
        assert first.size == 2
        assert "r0" in first.text

    def test_four_byte_instruction(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        # Third instruction: a0 f3 10 00 at 0x1004
        four_byte = [i for i in instructions if i.address == 0x1004][0]
        assert four_byte.size == 4
        assert four_byte.raw_bytes == b"\xa0\xf3\x10\x00"

    def test_skips_section_headers(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        # None of the instructions should have "Disassembly" in their text
        for inst in instructions:
            assert "Disassembly" not in inst.text

    def test_skips_symbol_labels(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        # No instruction should have "_start" or "init_data" as text
        for inst in instructions:
            assert "<_start>" not in inst.text
            assert "<init_data>" not in inst.text

    def test_skips_blank_lines(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        for inst in instructions:
            assert inst.text.strip() != ""

    def test_instruction_sizes(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        sizes = {inst.size for inst in instructions}
        assert sizes == {2, 4}

    def test_file_not_found(self):
        with pytest.raises(ParseError):
            parse_objdump("/nonexistent/file.txt")

    def test_empty_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("")
            f.flush()
            try:
                with pytest.raises(ParseError, match="No valid instruction"):
                    parse_objdump(f.name)
            finally:
                os.unlink(f.name)

    def test_no_instructions_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Disassembly of section .text:\n\n00001000 <_start>:\n")
            f.flush()
            try:
                with pytest.raises(ParseError, match="No valid instruction"):
                    parse_objdump(f.name)
            finally:
                os.unlink(f.name)

    def test_mixed_whitespace(self):
        """Tab and space variations should all parse correctly."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("    1000:\t08 40\t\tr0 = b[r0+0]\n")
            f.write("  1002:  4b 21    r1 = 0x4b\n")
            f.flush()
            try:
                instructions = parse_objdump(f.name)
                assert len(instructions) == 2
            finally:
                os.unlink(f.name)


# ── validate_bytes_against_binary ──

class TestValidateBytesAgainstBinary:
    def test_all_match(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        binary = Path(SAMPLE_BINARY).read_bytes()
        mismatches = validate_bytes_against_binary(instructions, binary, base_address=0x1000)
        assert mismatches == []

    def test_detects_mismatch(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        binary = Path(SAMPLE_BINARY).read_bytes()
        # Corrupt one byte
        corrupted = bytearray(binary)
        corrupted[0] = 0xFF
        mismatches = validate_bytes_against_binary(instructions, bytes(corrupted), base_address=0x1000)
        assert len(mismatches) == 1
        assert mismatches[0]["address"] == 0x1000

    def test_out_of_range(self):
        instructions = [RawInstruction(address=0x9999, raw_bytes=b"\x00\x00", text="nop", size=2)]
        binary = b"\x00" * 10
        mismatches = validate_bytes_against_binary(instructions, binary, base_address=0x9990)
        assert len(mismatches) == 1


# ── slice_bytes ──

class TestSliceBytes:
    def test_valid_slice(self):
        data = b"\x01\x02\x03\x04\x05"
        assert slice_bytes(data, 1, 3) == b"\x02\x03\x04"

    def test_out_of_bounds(self):
        with pytest.raises(OutOfBoundsError):
            slice_bytes(b"\x01\x02", 0, 5)

    def test_negative_offset(self):
        with pytest.raises(OutOfBoundsError):
            slice_bytes(b"\x01\x02", -1, 1)


# ── bytes_to_bits ──

class TestBytesToBits:
    def test_little_endian(self):
        result = bytes_to_bits(b"\x08\x40", "little")
        assert result == "0100000000001000"

    def test_big_endian(self):
        result = bytes_to_bits(b"\x08\x40", "big")
        assert result == "0000100001000000"

    def test_single_byte(self):
        assert bytes_to_bits(b"\xff", "big") == "11111111"
        assert bytes_to_bits(b"\x00", "big") == "00000000"

    def test_four_bytes_little(self):
        result = bytes_to_bits(b"\xa0\xf3\x10\x00", "little")
        assert len(result) == 32
        # 0x001010f3a0 reversed bytes: 00, 10, f3, a0
        assert result == "00000000000100001111001110100000"


# ── bits_to_int ──

class TestBitsToInt:
    def test_unsigned(self):
        assert bits_to_int("1010", signed=False) == 10

    def test_zero(self):
        assert bits_to_int("0000", signed=False) == 0

    def test_all_ones_unsigned(self):
        assert bits_to_int("1111", signed=False) == 15

    def test_signed_positive(self):
        assert bits_to_int("0101", signed=True) == 5

    def test_signed_negative(self):
        # 1111 in 4-bit two's complement = -1
        assert bits_to_int("1111", signed=True) == -1

    def test_signed_negative_more(self):
        # 1000 in 4-bit two's complement = -8
        assert bits_to_int("1000", signed=True) == -8

    def test_empty(self):
        assert bits_to_int("") == 0


# ── compute_instruction_size_distribution ──

class TestComputeInstructionSizeDistribution:
    def test_sample_distribution(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        dist = compute_instruction_size_distribution(instructions)
        assert 2 in dist
        assert 4 in dist
        assert dist[2] + dist[4] == 51

    def test_empty(self):
        assert compute_instruction_size_distribution([]) == {}


# ── get_instruction_context ──

class TestGetInstructionContext:
    def test_middle_instruction(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        ctx = get_instruction_context(instructions, 0x1008, window=2)
        assert len(ctx) == 5
        assert ctx[2].address == 0x1008

    def test_first_instruction(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        ctx = get_instruction_context(instructions, 0x1000, window=3)
        assert ctx[0].address == 0x1000
        assert len(ctx) <= 7

    def test_last_instruction(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        last_addr = instructions[-1].address
        ctx = get_instruction_context(instructions, last_addr, window=3)
        assert ctx[-1].address == last_addr

    def test_address_not_found(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        ctx = get_instruction_context(instructions, 0xDEAD, window=3)
        assert ctx == []


# ── compute_base_address ──

class TestComputeBaseAddress:
    def test_sample(self):
        instructions = parse_objdump(SAMPLE_OBJDUMP)
        assert compute_base_address(instructions) == 0x1000

    def test_empty(self):
        assert compute_base_address([]) == 0
