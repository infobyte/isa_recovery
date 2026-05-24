"""Stage 1: linear encodings.

Covers identity, sign-ext, scaling (pre-shift), inversion (XOR mask),
forced-MSB, multi-piece, and bit replication. All are pure GF(2)
affine maps — solved in one fitting pass with weight-bounded search.
"""

from __future__ import annotations

import pytest

from imm_recovery.solver import recover
from imm_recovery.types import Cluster, Sample
from imm_recovery.tests.conftest import assert_full_coverage, assert_solution_round_trip
from imm_recovery.tests.fixtures.synthetic import (
    EncodingSpec,
    make_cluster,
    spec_identity_contiguous,
    spec_sign_ext_contiguous,
    spec_scaled_contiguous,
    spec_xor_with_mask,
    spec_multi_piece,
)


# ---------------------------------------------------------------------------
# Identity


def test_identity_8bit_field():
    """G08-style: 8-bit identity field at bits 16..23."""
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB00, opcode_mask=0xFF00,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=64, seed=1)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    assert_full_coverage(cluster, result.primary)


def test_identity_3bit_swi():
    """G20-style: tiny 3-bit field."""
    spec = spec_identity_contiguous(
        size_bits=16, opcode=0xF000, opcode_mask=0xFFF8,
        field_lo=0, field_hi=2,
    )
    cluster = make_cluster(spec, n_samples=8, seed=2)   # only 8 unique values
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


def test_identity_5bit_shift_count():
    """G36-style: 5-bit shift count."""
    spec = spec_identity_contiguous(
        size_bits=16, opcode=0x0000, opcode_mask=0xFFE0,
        field_lo=0, field_hi=4,
    )
    cluster = make_cluster(spec, n_samples=32, seed=3)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


def test_identity_16bit_full():
    """G45-style: 16-bit movz/movl/movh."""
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xF0000000, opcode_mask=0xFFFF0000,
        field_lo=0, field_hi=15,
    )
    cluster = make_cluster(spec, n_samples=128, seed=4)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


# ---------------------------------------------------------------------------
# Sign extension


def test_sign_ext_12bit_add_imm():
    """G29-style: 12-bit signed add immediate."""
    spec = spec_sign_ext_contiguous(
        size_bits=32, opcode=0x00, opcode_mask=0xFFFFF000,
        field_lo=0, field_hi=11,
    )
    cluster = make_cluster(spec, n_samples=128, seed=10)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


def test_sign_ext_5bit_lb_offset():
    """G40-style: 5-bit signed lb offset."""
    spec = spec_sign_ext_contiguous(
        size_bits=16, opcode=0x8000, opcode_mask=0xFFE0,
        field_lo=0, field_hi=4,
    )
    cluster = make_cluster(spec, n_samples=32, seed=11)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


# ---------------------------------------------------------------------------
# Pre-shifted (scaling)


def test_pre_shifted_x4():
    """G25-style: 10-bit field with x4 scale (add sp, #imm10)."""
    spec = spec_scaled_contiguous(
        size_bits=32, opcode=0xA0000000, opcode_mask=0xFFFFFC00,
        field_lo=0, field_hi=9,
        scale_bits=2,
    )
    cluster = make_cluster(spec, n_samples=128, seed=20)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    # The low 2 rows should be constant-0
    assert result.primary.E[0] == 0
    assert result.primary.E[1] == 0


def test_pre_shifted_x2():
    """G42-style: 6-bit sh offset (x2 scale)."""
    spec = spec_scaled_contiguous(
        size_bits=16, opcode=0x4000, opcode_mask=0xFFC0,
        field_lo=0, field_hi=5,
        scale_bits=1,
    )
    cluster = make_cluster(spec, n_samples=64, seed=21)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    assert result.primary.E[0] == 0


# ---------------------------------------------------------------------------
# XOR with full mask (notpackedimm12)


def test_xor_mask_8bit():
    """G14-style: complemented 8-bit field."""
    spec = spec_xor_with_mask(
        size_bits=32, opcode=0xFF000000, opcode_mask=0xFFFF0000,
        field_lo=0, field_hi=7,
    )
    cluster = make_cluster(spec, n_samples=64, seed=30)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    # k should be all-ones over the 8 bits
    assert result.primary.k == 0xFF


# ---------------------------------------------------------------------------
# Multi-piece


def test_multi_piece_two_pieces():
    """Multi-piece with two disjoint ranges."""
    spec = spec_multi_piece(
        size_bits=32, opcode=0x80000000, opcode_mask=0xC0000000,
        pieces=[
            (0, 5, 0),     # instr[0..5] -> imm[0..5]
            (16, 21, 6),   # instr[16..21] -> imm[6..11]
        ],
    )
    cluster = make_cluster(spec, n_samples=128, seed=40)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


def test_multi_piece_three_pieces():
    """G47-style: three disjoint pieces."""
    spec = spec_multi_piece(
        size_bits=48, opcode=0xC00000000000, opcode_mask=0xF00000000000,
        pieces=[
            (0, 3, 16),     # w0[0..3] -> imm[16..19]
            (24, 27, 8),    # w1[8..11] -> imm[8..11]
            (18, 19, 2),    # w1[2..3] -> imm[2..3]
        ],
    )
    cluster = make_cluster(spec, n_samples=64, seed=41)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


# ---------------------------------------------------------------------------
# Bit replication (byte/halfword splat)


def test_byte_replication():
    """G09-style: imm1623 splatted 4x across 32 bits."""
    # E: each output bit k sources from input bit (16 + (k % 8))
    E = tuple(1 << (16 + (k % 8)) for k in range(32))
    spec = EncodingSpec(
        size_bits=32, fixed_mask=0xFF000000, fixed_value=0x55000000,
        E=E, imm_width=32,
    )
    cluster = make_cluster(spec, n_samples=64, seed=50)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


# ---------------------------------------------------------------------------
# Forced-MSB / set-bit


def test_forced_msb_5bit_to_8bit():
    """G43-style core: 5-bit field with bits 5..7 forced to 1."""
    # output bits 0..4 = input bits 8..12, output bits 5..7 = 1, ...
    E = list(1 << (8 + i) for i in range(5))   # bits 0..4 from input 8..12
    # Add the high zeros for completeness — output is 8 bits wide
    while len(E) < 8:
        E.append(0)
    k = 0b11100000   # set bits 5, 6, 7
    spec = EncodingSpec(
        size_bits=16, fixed_mask=0xE000, fixed_value=0xE000,
        E=tuple(E), k=k, imm_width=8,
    )
    cluster = make_cluster(spec, n_samples=32, seed=60)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


# ---------------------------------------------------------------------------
# Quality checks


def test_unique_solution_under_low_coverage_partials():
    """With plenty of samples, primary should be unique and have full coverage."""
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0x10000000, opcode_mask=0xFFFF0000,
        field_lo=0, field_hi=15,
    )
    cluster = make_cluster(spec, n_samples=200, seed=70)
    result = recover(cluster, stage=1)
    assert result.primary is not None
    assert result.primary.coverage_ratio == 1.0
    # No partials should beat the primary
    assert all(p.coverage <= result.primary.coverage for p in result.partials)


def test_no_samples_yields_empty_result():
    cluster = Cluster(
        size_bits=32, fixed_mask=0xFFFF, fixed_value=0x0010,
        samples=(),
    )
    result = recover(cluster, stage=1)
    assert result.primary is None
    assert result.unexplained_samples == []
