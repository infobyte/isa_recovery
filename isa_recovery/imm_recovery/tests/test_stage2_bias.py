"""Stage 2: integer additive bias c.

Covers `+K` encodings (G21, G23, G31, G69) and the algebraically-
reducible signed-via-XOR-mask forms (G30, G43, G53).

Stage 2 must not regress Stage 1 cases.
"""

from __future__ import annotations

import pytest

from imm_recovery.solver import recover
from imm_recovery.tests.conftest import assert_full_coverage, assert_solution_round_trip
from imm_recovery.tests.fixtures.synthetic import (
    EncodingSpec,
    make_cluster,
    spec_biased,
    spec_identity_contiguous,
    spec_sign_ext_contiguous,
)


# ---------------------------------------------------------------------------
# New Stage 2 capability: integer biases


def test_bias_plus_4096():
    """G31-style: imm1627 + 4096 (12-bit field, +4096 bias).

    Note: for a 12-bit field +4096, the +4096 is equivalent to setting
    bit 12 via XOR (no carry possible). The solver may pick either
    representation — both are valid. Test verifies round-trip, not the
    specific (c vs k) representation.
    """
    spec = spec_biased(
        size_bits=32, opcode=0x80000000, opcode_mask=0xFFFFF000,
        field_lo=0, field_hi=11,
        c=4096,
    )
    cluster = make_cluster(spec, n_samples=128, seed=100)
    result = recover(cluster, stage=2)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


def test_bias_plus_1():
    """G23-style: 5-bit field + 1 (rep count).

    +1 on a 5-bit field genuinely needs carry — when low bit of input is 1,
    adding 1 produces a carry that propagates. Not expressible as XOR.
    """
    spec = spec_biased(
        size_bits=16, opcode=0xC000, opcode_mask=0xFFE0,
        field_lo=0, field_hi=4,
        c=1,
    )
    cluster = make_cluster(spec, n_samples=32, seed=101)
    result = recover(cluster, stage=2)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


def test_bias_plus_2():
    """G21-style: (field << 1) + 2.

    +2 after << 1 hits bit 1, which is always 0 after the shift, so this
    is actually expressible as XOR too. Verify round-trip.
    """
    E = [0] + [1 << b for b in range(0, 5)]   # field [0..4] shifted left by 1
    spec = EncodingSpec(
        size_bits=16, fixed_mask=0xFFE0, fixed_value=0xD000,
        E=tuple(E), c=2, imm_width=6,
    )
    cluster = make_cluster(spec, n_samples=32, seed=102)
    result = recover(cluster, stage=2)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


def test_bias_negative():
    """G30-style algebraic reduction: extract N bits, then subtract 2^N.

    14-bit field, output = field - 16384. Round-trip is what matters;
    the solver may represent this in multiple equivalent ways.
    """
    spec = spec_biased(
        size_bits=32, opcode=0x60000000, opcode_mask=0xFFFFC000,
        field_lo=0, field_hi=13,
        c=-16384,
    )
    cluster = make_cluster(spec, n_samples=128, seed=103)
    result = recover(cluster, stage=2)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)


def test_bias_with_real_carry_required():
    """Verify the integer-bias path is actually exercised when carry happens.

    A +3 bias on a small field where many samples will trigger carry into
    higher bits — not expressible as XOR alone.
    """
    # 4-bit field at bits [0..3], add 3 (LSB always varies, carry possible)
    spec = spec_biased(
        size_bits=16, opcode=0x1000, opcode_mask=0xFFF0,
        field_lo=0, field_hi=3,
        c=3,
    )
    cluster = make_cluster(spec, n_samples=16, seed=104)
    result = recover(cluster, stage=2)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    # For +3, XOR-only solution does NOT exist for all inputs.
    # Verify by checking that stage=1 (no c) would fail.
    result_no_c = recover(cluster, stage=1)
    if result_no_c.primary is not None:
        # If stage=1 found a solution, it must not have full coverage
        assert result_no_c.primary.coverage_ratio < 1.0


# ---------------------------------------------------------------------------
# Regression: Stage 1 cases must still pass with stage=2


def test_regression_identity_at_stage2():
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB00, opcode_mask=0xFF00,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=64, seed=110)
    result = recover(cluster, stage=2)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    assert_full_coverage(cluster, result.primary)
    # c should be 0 (no bias)
    assert result.primary.c == 0


def test_regression_sign_ext_at_stage2():
    """Sign-ext at stage 2 may be represented either as
       (a) full sign-ext rows + c=0, or
       (b) just-enough-bits + c=-2^N (equivalent, often lower DL).
    Either is valid; test only requires round-trip."""
    spec = spec_sign_ext_contiguous(
        size_bits=32, opcode=0x00, opcode_mask=0xFFFFF000,
        field_lo=0, field_hi=11,
    )
    cluster = make_cluster(spec, n_samples=128, seed=111)
    result = recover(cluster, stage=2)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    assert_full_coverage(cluster, result.primary)
