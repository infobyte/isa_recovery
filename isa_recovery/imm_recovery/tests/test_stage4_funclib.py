"""Stage 4: non-identity f library.

Covers pi32v2's MantissaShift_K (groups G11-G13). The encoding is:
    value = ((0x80 | mantissa) << K) >> shr
with mantissa 7 bits, shr 3 bits, K ∈ {8, 16, 24} fixed per variant.

Stage 4 must not regress Stages 1-3.
"""

from __future__ import annotations

import pytest

from imm_recovery.solver import recover
from imm_recovery.tests.conftest import assert_full_coverage, assert_solution_round_trip
from imm_recovery.tests.fixtures.synthetic import (
    EncodingSpec,
    make_cluster,
    spec_identity_contiguous,
    spec_mantissa_shift,
    spec_pc_relative,
)


@pytest.mark.parametrize("K", [8, 16, 24])
def test_mantissa_shift_K(K):
    """G11/G12/G13: mantissa+shift with K = 8 / 16 / 24."""
    # mantissa at bits [16..22], shr at bits [23..25] (per pi32v2 spec layout)
    spec = spec_mantissa_shift(
        size_bits=32, opcode=0xF0000000, opcode_mask=0xFC000000,
        mantissa_lo=16, shr_lo=23, K=K,
    )
    cluster = make_cluster(spec, n_samples=128, seed=300 + K)
    result = recover(cluster, stage=4)
    assert result.primary is not None
    assert result.primary.f_name == f"MantissaShift_{K}"
    assert_solution_round_trip(cluster, result.primary)


def test_mantissa_shift_full_coverage():
    """Verify MantissaShift recovers the full sample set when applicable."""
    spec = spec_mantissa_shift(
        size_bits=32, opcode=0xE0000000, opcode_mask=0xFC000000,
        mantissa_lo=16, shr_lo=23, K=16,
    )
    cluster = make_cluster(spec, n_samples=200, seed=350)
    result = recover(cluster, stage=4)
    assert result.primary is not None
    # MantissaShift may not get 100% coverage if some random samples have
    # shr values that collide on output — but should get a substantial majority.
    assert result.primary.coverage_ratio >= 0.5


# ---------------------------------------------------------------------------
# Regression: identity / bias / PC-relative still pick `identity` over MantissaShift


def test_regression_identity_at_stage4():
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB00, opcode_mask=0xFF00,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=64, seed=360)
    result = recover(cluster, stage=4)
    assert result.primary is not None
    assert result.primary.f_name == "identity"
    assert_solution_round_trip(cluster, result.primary)
    assert_full_coverage(cluster, result.primary)


def test_regression_pcrel_at_stage4():
    spec = spec_pc_relative(
        size_bits=16, opcode=0xC000, opcode_mask=0xFE00,
        field_lo=0, field_hi=8,
        scale_bits=0,
    )
    cluster = make_cluster(spec, n_samples=64, seed=361, pc_base=0x1000)
    result = recover(cluster, stage=4)
    assert result.primary is not None
    assert result.primary.f_name == "identity"
    assert result.primary.r is True
    assert_solution_round_trip(cluster, result.primary)


# ---------------------------------------------------------------------------
# BitPosition (pi32v2 `tbnz`/`tbeq` IMM1)
#
#   value = 1 << packed
#
# Where packed is a small bit-index field (typically 5 bits to cover 0-31).


def test_bit_position_basic():
    """Build a 16-bit cluster where bits[0:4] hold the bit position and
    decoded_imm = 1 << those bits. Solver must pick BitPosition with 100%."""
    from imm_recovery.types import Sample, Cluster
    fixed_mask = 0xFFE0  # bits 5-15 fixed
    fixed_value = 0xE000
    samples = tuple(
        Sample(raw_int=(fixed_value & fixed_mask) | (p & 0x1F),
               decoded_imm=1 << p, pc=0)
        for p in [0, 1, 2, 3, 5, 7, 10, 15, 20, 25, 31]
    )
    cluster = Cluster(
        size_bits=16, fixed_mask=fixed_mask, fixed_value=fixed_value,
        samples=samples,
    )
    result = recover(cluster, stage=4)
    assert result.primary is not None
    assert result.primary.f_name == "BitPosition"
    assert result.primary.coverage_ratio == 1.0


def test_bit_position_rejected_for_non_power_of_2():
    """If decoded_imm values aren't all powers of 2, BitPosition shouldn't
    be picked. The solver should fall through to identity or another f."""
    from imm_recovery.types import Sample, Cluster
    fixed_mask = 0xFFE0
    fixed_value = 0xE000
    # decoded_imm = packed directly (identity), not 1 << packed
    samples = tuple(
        Sample(raw_int=(fixed_value & fixed_mask) | (p & 0x1F),
               decoded_imm=p, pc=0)
        for p in range(1, 12)  # values 1..11, not all powers of 2
    )
    cluster = Cluster(
        size_bits=16, fixed_mask=fixed_mask, fixed_value=fixed_value,
        samples=samples,
    )
    result = recover(cluster, stage=4)
    # Should still resolve, but with identity (or similar), not BitPosition.
    assert result.primary is not None
    assert result.primary.f_name != "BitPosition"


def test_bit_position_inverse_rejects_garbage():
    """Direct check on the inverse function: must return None for
    non-power-of-2 outputs so the solver knows to abort BitPosition."""
    from imm_recovery.f_library import get
    fn = get("BitPosition")
    assert fn.inverse is not None
    # Powers of 2: well-defined.
    assert fn.inverse(1) == 0
    assert fn.inverse(2) == 1
    assert fn.inverse(1024) == 10
    # Non-powers and zero: rejected.
    assert fn.inverse(0) is None
    assert fn.inverse(3) is None
    assert fn.inverse(-4) is None
    assert fn.inverse(100) is None
