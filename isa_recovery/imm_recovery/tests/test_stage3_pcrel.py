"""Stage 3: PC-relative branch targets.

The decoded immediate is the absolute target address: target = pc_next + offset.
The solver must subtract pc_next per sample and then fit the resulting offset.

Stage 3 must not regress Stages 1+2.
"""

from __future__ import annotations

import pytest

from imm_recovery.solver import recover
from imm_recovery.types import Sample
from imm_recovery.tests.conftest import assert_full_coverage, assert_solution_round_trip
from imm_recovery.tests.fixtures.synthetic import (
    EncodingSpec,
    make_cluster,
    spec_identity_contiguous,
    spec_pc_relative,
    spec_biased,
)


def test_pc_relative_9bit_signed():
    """G01-style: 9-bit signed PC-relative target."""
    spec = spec_pc_relative(
        size_bits=16, opcode=0xC000, opcode_mask=0xFE00,
        field_lo=0, field_hi=8,
        scale_bits=0,
    )
    cluster = make_cluster(spec, n_samples=64, seed=200, pc_base=0x1000)
    result = recover(cluster, stage=3)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    assert result.primary.r is True


def test_pc_relative_12bit_scaled():
    """Scaled PC-relative branch (offset shifted left by 1)."""
    spec = spec_pc_relative(
        size_bits=16, opcode=0x8000, opcode_mask=0xF000,
        field_lo=0, field_hi=10,
        scale_bits=1,
    )
    cluster = make_cluster(spec, n_samples=64, seed=201, pc_base=0x2000)
    result = recover(cluster, stage=3)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    assert result.primary.r is True


def test_pc_relative_23bit_long_branch():
    """G06-style: 23-bit signed long branch in a 32-bit instruction."""
    spec = spec_pc_relative(
        size_bits=32, opcode=0xC0000000, opcode_mask=0xFF800000,
        field_lo=0, field_hi=22,
        scale_bits=0,
    )
    cluster = make_cluster(spec, n_samples=64, seed=202, pc_base=0x10000)
    result = recover(cluster, stage=3)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    assert result.primary.r is True


# ---------------------------------------------------------------------------
# Regression: stages 1+2 still pass at stage 3


def test_regression_identity_at_stage3():
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB00, opcode_mask=0xFF00,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=64, seed=210)
    result = recover(cluster, stage=3)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    assert_full_coverage(cluster, result.primary)
    assert result.primary.r is False


def test_regression_biased_at_stage3():
    spec = spec_biased(
        size_bits=16, opcode=0xC000, opcode_mask=0xFFE0,
        field_lo=0, field_hi=4,
        c=1,
    )
    cluster = make_cluster(spec, n_samples=32, seed=211)
    result = recover(cluster, stage=3)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


def test_pc_relative_without_pc_falls_back():
    """If samples don't have pc set, the r=1 branch must be skipped gracefully."""
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB00, opcode_mask=0xFF00,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=32, seed=212)
    # Don't pass pc_base, so all samples have pc=None
    result = recover(cluster, stage=3)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    assert result.primary.r is False
