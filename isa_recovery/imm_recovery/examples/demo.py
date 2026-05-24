"""End-to-end demo.

Builds three synthetic clusters that mirror real pi32v2 encoding
patterns, runs `recover` on each, and prints the result. This is the
smoke test for a quick local sanity check.

Run from the repo root:

    PYTHONPATH=isa_recovery python -m imm_recovery.examples.demo
"""

from __future__ import annotations

from imm_recovery import recover
from imm_recovery.tests.fixtures.synthetic import (
    make_cluster,
    spec_identity_contiguous,
    spec_sign_ext_contiguous,
    spec_biased,
    spec_pc_relative,
    spec_mantissa_shift,
)


def banner(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def demo_identity():
    banner("Demo 1: identity 8-bit field (pi32v2 G08-style)")
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB00, opcode_mask=0xFF00,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=128, seed=1)
    result = recover(cluster, stage=4)
    print(result.summary())


def demo_sign_extension():
    banner("Demo 2: 12-bit signed add immediate (pi32v2 G29-style)")
    spec = spec_sign_ext_contiguous(
        size_bits=32, opcode=0x00, opcode_mask=0xFFFFF000,
        field_lo=0, field_hi=11,
    )
    cluster = make_cluster(spec, n_samples=128, seed=2)
    result = recover(cluster, stage=4)
    print(result.summary())


def demo_integer_bias():
    banner("Demo 3: 5-bit field + 1 (pi32v2 G23-style: rep count)")
    spec = spec_biased(
        size_bits=16, opcode=0xC000, opcode_mask=0xFFE0,
        field_lo=0, field_hi=4,
        c=1,
    )
    cluster = make_cluster(spec, n_samples=32, seed=3)
    result = recover(cluster, stage=4)
    print(result.summary())


def demo_pc_relative():
    banner("Demo 4: 9-bit signed PC-relative branch (pi32v2 G01-style)")
    spec = spec_pc_relative(
        size_bits=16, opcode=0xC000, opcode_mask=0xFE00,
        field_lo=0, field_hi=8,
        scale_bits=0,
    )
    cluster = make_cluster(spec, n_samples=64, seed=4, pc_base=0x1000)
    result = recover(cluster, stage=4)
    print(result.summary())


def demo_mantissa_shift():
    banner("Demo 5: mantissa+shift (pi32v2 G12-style: packedimm12 K=16)")
    spec = spec_mantissa_shift(
        size_bits=32, opcode=0xE0000000, opcode_mask=0xFC000000,
        mantissa_lo=16, shr_lo=23, K=16,
    )
    cluster = make_cluster(spec, n_samples=128, seed=5)
    result = recover(cluster, stage=4)
    print(result.summary())


if __name__ == "__main__":
    demo_identity()
    demo_sign_extension()
    demo_integer_bias()
    demo_pc_relative()
    demo_mantissa_shift()
    print()
    print("=" * 70)
    print("Demo complete. Run `pytest tests/` for the full test suite.")
    print("=" * 70)
