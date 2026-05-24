"""Stage 5: selector discovery.

When one cluster actually hosts multiple encoding variants distinguished
by a selector field (e.g. pi32v2 packedimm12 imm2627 selecting between
A/B/C/D variants), the recovery should:
  - Produce partial solutions that each cover a disjoint subset.
  - Identify the selector bit(s) that partition the samples.

Stage 5 must not regress earlier stages.
"""

from __future__ import annotations

import random

import pytest

from imm_recovery.solver import recover
from imm_recovery.types import Cluster, Sample
from imm_recovery.tests.conftest import assert_solution_round_trip
from imm_recovery.tests.fixtures.synthetic import (
    EncodingSpec,
    make_cluster,
    spec_identity_contiguous,
    spec_xor_with_mask,
)


def _merge_clusters_with_selector(
    spec_a: EncodingSpec,
    spec_b: EncodingSpec,
    selector_bit: int,
    selector_value_for_a: int,
    n_per_variant: int,
    seed: int,
) -> Cluster:
    """Build a single cluster where samples belong to one of two encoding variants,
    distinguished by `selector_bit` of the instruction.

    Pre-requisite: both specs share size_bits and fixed_mask. selector_bit must
    be in the variable_mask of both. selector_value_for_a is 0 or 1.
    """
    assert spec_a.size_bits == spec_b.size_bits
    assert spec_a.fixed_mask == spec_b.fixed_mask
    assert spec_a.fixed_value == spec_b.fixed_value

    from imm_recovery.tests.fixtures.synthetic import encode

    samples = []
    rng = random.Random(seed)
    full = (1 << spec_a.size_bits) - 1
    variable_mask = full & ~spec_a.fixed_mask

    for i in range(n_per_variant):
        var = rng.randrange(0, variable_mask + 1) & variable_mask
        # Force selector bit to A's value
        var = (var & ~(1 << selector_bit)) | (selector_value_for_a << selector_bit)
        raw = spec_a.fixed_value | var
        imm = encode(spec_a, raw, None)
        samples.append(Sample(raw_int=raw, decoded_imm=imm))

    for i in range(n_per_variant):
        var = rng.randrange(0, variable_mask + 1) & variable_mask
        # Force selector bit to B's value
        var = (var & ~(1 << selector_bit)) | ((1 - selector_value_for_a) << selector_bit)
        raw = spec_b.fixed_value | var
        imm = encode(spec_b, raw, None)
        samples.append(Sample(raw_int=raw, decoded_imm=imm))

    return Cluster(
        size_bits=spec_a.size_bits,
        fixed_mask=spec_a.fixed_mask,
        fixed_value=spec_a.fixed_value,
        samples=tuple(samples),
        mnemonic_hint="multi-variant",
    )


def test_selector_discovery_two_variants():
    """Two encoding variants in one cluster, distinguished by bit 12.

    Variant A: 8-bit identity at bits [0..7]
    Variant B: same 8-bit field but XOR-with-mask (complemented)
    Bit 12 selects A (0) or B (1).
    """
    spec_a = spec_identity_contiguous(
        size_bits=16, opcode=0x8000, opcode_mask=0xE000,
        field_lo=0, field_hi=7,
    )
    spec_b = spec_xor_with_mask(
        size_bits=16, opcode=0x8000, opcode_mask=0xE000,
        field_lo=0, field_hi=7,
    )
    cluster = _merge_clusters_with_selector(
        spec_a, spec_b,
        selector_bit=12, selector_value_for_a=0,
        n_per_variant=64, seed=500,
    )
    result = recover(cluster, stage=5)
    # Primary may explain one variant; expect partials for the other.
    n = len(cluster.samples)
    # Either primary covers ~half and one partial covers the other half,
    # OR the selector hypothesis surfaces bit 12.
    coverages = [result.primary.coverage] if result.primary else []
    coverages.extend(p.coverage for p in result.partials)
    # The two best solutions should together cover most samples.
    top_two = sorted(coverages, reverse=True)[:2]
    assert sum(top_two) >= 0.7 * n, (
        f"top two coverages = {top_two}; need at least 70% combined.\n"
        f"{result.summary()}"
    )
    # Selector hypothesis should surface bit 12 (or some discriminating bit)
    if result.selector_hypothesis is not None:
        assert 12 in result.selector_hypothesis or any(
            b == 12 for b in result.selector_hypothesis
        )


def test_selector_probing_two_variants_stage4_fails():
    """Stage 4 fails on a true 2-variant MUX (not GF(2)-linear); Stage 5 recovers it.

    Variant A: imm is at instruction bits [0..7]   — 8 bits
    Variant B: imm is at instruction bits [4..11]  — 8 bits at different position
    Selector at bit 12. This is a MUX (output bit 0 picks from instr bit 0 OR
    instr bit 4 depending on selector) — not linear over GF(2), so the weight-2
    XOR search can't unify them. Stage 5 probing must split by bit 12.
    """
    spec_a = spec_identity_contiguous(
        size_bits=16, opcode=0x8000, opcode_mask=0xE000,
        field_lo=0, field_hi=7,
    )
    spec_b = spec_identity_contiguous(
        size_bits=16, opcode=0x8000, opcode_mask=0xE000,
        field_lo=4, field_hi=11,
    )
    cluster = _merge_clusters_with_selector(
        spec_a, spec_b,
        selector_bit=12, selector_value_for_a=0,
        n_per_variant=64, seed=602,
    )

    # Stage 4 should not produce a full-coverage primary (no GF(2)-linear unification)
    r4 = recover(cluster, stage=4)
    assert r4.primary is None or r4.primary.coverage_ratio < 0.99, (
        f"Stage 4 unexpectedly solved this — test fixture not pathological enough.\n"
        f"{r4.summary() if r4.primary else 'no primary'}"
    )

    # Stage 5 with probing should produce two partials covering disjoint halves
    r5 = recover(cluster, stage=5)
    n = len(cluster.samples)
    all_sols = [r5.primary] if r5.primary else []
    all_sols.extend(r5.partials)
    all_sols = [s for s in all_sols if s is not None]
    coverages = [s.coverage for s in all_sols]
    assert len(coverages) >= 2, f"expected ≥2 solutions; got {len(coverages)}\n{r5.summary()}"
    top_two = sorted(coverages, reverse=True)[:2]
    assert sum(top_two) >= 0.9 * n, (
        f"top two coverages = {top_two}; expected near-total combined coverage.\n{r5.summary()}"
    )
    # Selector hypothesis should surface bit 12 in pipeline (MSB-first) convention.
    # For 16-bit instruction, LSB-first bit 12 → MSB-first bit (15 - 12) = 3
    assert r5.selector_hypothesis is not None, f"no selector hypothesis\n{r5.summary()}"
    assert 3 in r5.selector_hypothesis, (
        f"expected MSB-first bit 3 (LSB-first 12) in selector hypothesis, "
        f"got {r5.selector_hypothesis}"
    )


# ---------------------------------------------------------------------------
# Regression: earlier stage behaviors at stage 5


def test_regression_identity_at_stage5():
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB00, opcode_mask=0xFF00,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=64, seed=510)
    result = recover(cluster, stage=5)
    assert result.primary is not None
    assert_solution_round_trip(cluster, result.primary)
    assert result.primary.coverage_ratio == 1.0
