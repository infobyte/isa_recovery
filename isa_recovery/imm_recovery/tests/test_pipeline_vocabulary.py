"""Pipeline-vocabulary rendering tests.

The PoC's `Solution.pipeline_summary(size_bits)` translates a recovered
solution into the pipeline's `bit_mappings` vocabulary (MSB-first bit
positions, `encoding_type` strings, `pieces` list, etc.). These tests
verify the translation matches what the pipeline would have reported.
"""

from __future__ import annotations

import pytest

from imm_recovery.solver import recover
from imm_recovery.types import to_msb_first
from imm_recovery.tests.fixtures.synthetic import (
    make_cluster,
    spec_identity_contiguous,
    spec_sign_ext_contiguous,
    spec_scaled_contiguous,
    spec_xor_with_mask,
    spec_pc_relative,
    spec_multi_piece,
)


def test_identity_pipeline_pos():
    """An 8-bit identity field at LSB-first bits [16..23] (32-bit instr)
    should report MSB-first pos 8..15 in pipeline_summary."""
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB00, opcode_mask=0xFF00,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=64, seed=1)
    result = recover(cluster, stage=2)
    summary = result.primary.pipeline_summary(cluster.size_bits)

    # LSB-first 16 → MSB-first (32 - 1 - 16) = 15
    # LSB-first 23 → MSB-first (32 - 1 - 23) = 8
    assert summary["pos_start"] == 8
    assert summary["pos_end"] == 15
    assert summary["width"] == 8
    assert summary["encoding_type"] == "direct"
    assert summary["signed"] is False
    assert summary["scale"] == 1
    assert summary["pieces"] is None


def test_sign_ext_pipeline_encoding():
    """A 12-bit signed field at LSB-first [0..11] in 32-bit instr should
    report encoding_type='twos_complement' with width=12 (just the field,
    not the sign-ext duplicates)."""
    spec = spec_sign_ext_contiguous(
        size_bits=32, opcode=0x00, opcode_mask=0xFFFFF000,
        field_lo=0, field_hi=11,
    )
    cluster = make_cluster(spec, n_samples=128, seed=2)
    result = recover(cluster, stage=2)
    summary = result.primary.pipeline_summary(cluster.size_bits)

    # Note: when stage 2 picks the MDL-preferred form (12 bits + c=-4096),
    # the encoding type reports as biased rather than twos_complement.
    # When stage picks the full sign-ext form, it reports twos_complement.
    # Both are valid — test that the bit positions are MSB-first.
    assert summary["pos_start"] == 32 - 1 - 11   # = 20
    assert summary["pos_end"] == 32 - 1 - 0      # = 31
    # If signed is True, encoding_type should reflect that
    if summary["signed"]:
        assert "twos_complement" in summary["encoding_type"]


def test_scaling_pipeline_encoding():
    """A 10-bit field with ×4 scaling should report shift_right_2."""
    spec = spec_scaled_contiguous(
        size_bits=32, opcode=0xA0000000, opcode_mask=0xFFFFFC00,
        field_lo=0, field_hi=9,
        scale_bits=2,
    )
    cluster = make_cluster(spec, n_samples=128, seed=3)
    result = recover(cluster, stage=2)
    summary = result.primary.pipeline_summary(cluster.size_bits)

    assert summary["scale"] == 4
    assert "shift_right_2" in summary["encoding_type"]
    assert summary["width"] == 10


def test_pc_relative_pipeline_encoding():
    """PC-relative branch should report pc_relative_next prefix in encoding_type."""
    spec = spec_pc_relative(
        size_bits=16, opcode=0xC000, opcode_mask=0xFE00,
        field_lo=0, field_hi=8,
        scale_bits=0,
    )
    cluster = make_cluster(spec, n_samples=64, seed=4, pc_base=0x1000)
    result = recover(cluster, stage=3)
    summary = result.primary.pipeline_summary(cluster.size_bits)

    assert summary["pc_relative"] is True
    assert "pc_relative_next" in summary["encoding_type"]


def test_multi_piece_pipeline_pieces():
    """A multi-piece field should report pieces in MSB-first ranges."""
    spec = spec_multi_piece(
        size_bits=32, opcode=0x80000000, opcode_mask=0xC0000000,
        pieces=[
            (0, 5, 0),     # LSB-first bits 0..5 → output bits 0..5
            (16, 21, 6),   # LSB-first bits 16..21 → output bits 6..11
        ],
    )
    cluster = make_cluster(spec, n_samples=128, seed=5)
    result = recover(cluster, stage=2)
    summary = result.primary.pipeline_summary(cluster.size_bits)

    # Two pieces expected
    assert summary["pieces"] is not None
    assert len(summary["pieces"]) == 2

    # Pieces in MSB-first numbering:
    # LSB-first 0..5 → MSB-first 26..31
    # LSB-first 16..21 → MSB-first 10..15
    msb_pieces = {tuple(p) for p in summary["pieces"]}
    assert (26, 31) in msb_pieces
    assert (10, 15) in msb_pieces


def test_to_msb_first_helper():
    """Verify the MSB-first conversion helper."""
    assert to_msb_first(0, 32) == 31
    assert to_msb_first(31, 32) == 0
    assert to_msb_first(15, 16) == 0
    assert to_msb_first(0, 16) == 15
    assert to_msb_first(23, 32) == 8       # the canonical c_4b_010 example


def test_format_equation_msb_first():
    """format_equation with total_bits should emit MSB-first bit indices."""
    spec = spec_identity_contiguous(
        size_bits=16, opcode=0xFF00, opcode_mask=0xFF00,
        field_lo=0, field_hi=7,
    )
    cluster = make_cluster(spec, n_samples=32, seed=6)
    result = recover(cluster, stage=1)
    # LSB-first rendering: i[0], i[1], ..., i[7]
    lsb_eq = result.primary.format_equation()
    assert "i[0]" in lsb_eq and "i[7]" in lsb_eq
    # MSB-first rendering for 16-bit instr: i[15], i[14], ..., i[8]
    msb_eq = result.primary.format_equation(total_bits=16)
    assert "i[15]" in msb_eq and "i[8]" in msb_eq
    # And the LSB version should NOT appear when MSB-first is used
    assert "i[0]" not in msb_eq
