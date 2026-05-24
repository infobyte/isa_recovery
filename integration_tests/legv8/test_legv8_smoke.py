"""Smoke tests for the LEGv8 test case: parser, binary consistency, clustering.

Run:
    .venv/bin/python -m pytest integration_tests/legv8/test_legv8_smoke.py -v
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

# Add isa_recovery/ to path so top-level packages (agents, isatools, etc.) are importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "isa_recovery"))

from isatools.binary_utils import bytes_to_bits, parse_objdump
from isatools.bootstrap import cluster_instructions
from integration_tests.legv8.generate_legv8 import encode_r, disassemble, BASE_ADDR

LEGV8_DIR = Path(__file__).parent
ASM_PATH = LEGV8_DIR / "legv8.asm"
BIN_PATH = LEGV8_DIR / "legv8.bin"


@pytest.fixture(scope="module")
def instructions():
    return parse_objdump(str(ASM_PATH))


@pytest.fixture(scope="module")
def binary_data():
    return BIN_PATH.read_bytes()


@pytest.fixture(scope="module")
def clusters(instructions):
    return cluster_instructions(instructions, endianness="little")


# ── Test: parse objdump ──


def test_parse_objdump(instructions):
    """All 100 instructions parsed, each is 4 bytes."""
    assert len(instructions) == 1000
    for inst in instructions:
        assert inst.size == 4, f"Expected 4 bytes at 0x{inst.address:x}, got {inst.size}"


# ── Test: binary consistency ──


def test_binary_consistency(instructions, binary_data):
    """Objdump hex bytes match the raw binary file byte-for-byte."""
    assert len(binary_data) == 4000, f"Expected 4000 bytes, got {len(binary_data)}"
    for i, inst in enumerate(instructions):
        offset = i * 4
        bin_word = binary_data[offset : offset + 4]
        assert inst.raw_bytes == bin_word, (
            f"Mismatch at instruction {i} (0x{inst.address:x}): "
            f"objdump={inst.raw_bytes.hex()} vs binary={bin_word.hex()}"
        )


# ── Test: clustering ──


def test_clustering(clusters):
    """At least 8 clusters formed (expecting ~8 top-level token patterns)."""
    assert len(clusters) >= 8, f"Expected ≥8 clusters, got {len(clusters)}"


def test_cluster_diversity(clusters):
    """Each cluster with 2+ members has at least some variable bits."""
    for ci, cluster in enumerate(clusters):
        if len(cluster) < 2:
            continue
        bit_strings = [entry["bits"] for entry in cluster]
        width = len(bit_strings[0])
        # At least one bit position must vary
        has_variable = False
        for pos in range(width):
            vals = {bs[pos] for bs in bit_strings}
            if len(vals) > 1:
                has_variable = True
                break
        assert has_variable, f"Cluster {ci} has {len(cluster)} members but no variable bits"


# ── Test: bit string layout ──


def test_bit_string_layout():
    """Spot-check: ADD x1, x2, x3 produces correct bit positions.

    ADD opcode=0x458 (11 bits), rm=3, shamt=0, rn=2, rd=1
    Expected word: (0x458 << 21) | (3 << 16) | (0 << 10) | (2 << 5) | 1
                 = 0x8B030041
    LE bytes: 41 00 03 8B
    bits (after LE reversal): 10001011000000110000000001000001
    """
    word = encode_r(0x458, rm=3, shamt=0, rn=2, rd=1)
    assert word == 0x8B030041

    le_bytes = struct.pack("<I", word)
    assert le_bytes == b"\x41\x00\x03\x8b"

    bits = bytes_to_bits(le_bytes, "little")
    assert len(bits) == 32
    # bits[0:11] should be the opcode = 0x458 = 0b10001011000
    assert bits[:11] == "10001011000"
    # bits[11:16] = rm = 3 = 00011
    assert bits[11:16] == "00011"
    # bits[16:22] = shamt = 0
    assert bits[16:22] == "000000"
    # bits[22:27] = rn = 2 = 00010
    assert bits[22:27] == "00010"
    # bits[27:32] = rd = 1 = 00001
    assert bits[27:32] == "00001"

    # Verify disassembly
    text = disassemble(word, addr=BASE_ADDR, base_addr=BASE_ADDR)
    assert text == "add x1, x2, x3"
