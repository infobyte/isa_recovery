"""Synthetic cluster generators.

Given a target encoding specification, generate a cluster of samples
whose ground-truth immediate values match the spec. The solver should
recover the same spec back. This is the test methodology: round-trip
through the equation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Sequence

from imm_recovery.types import Cluster, Sample, parity


@dataclass
class EncodingSpec:
    """Ground-truth specification used by the synthetic generator.

    Parameters mirror the framework equation:
      imm = f(E . i XOR k) + c + r * pc_next
    """
    size_bits: int
    fixed_mask: int
    fixed_value: int
    reg_field_masks: tuple[int, ...] = ()
    # Primary E: a tuple of bitmask-ints
    E: tuple[int, ...] = ()
    k: int = 0
    c: int = 0
    r: bool = False
    f_name: str = "identity"
    # For multi-arity f, extra E inputs by name
    E_extra: dict[str, tuple[int, ...]] | None = None
    # imm_width is the natural output width; used to detect signed wraparound
    imm_width: int = 32


def encode(spec: EncodingSpec, instr_raw: int, pc: int | None) -> int:
    """Apply the spec equation to one instruction to get its decoded imm."""
    from imm_recovery.f_library import apply_f
    from imm_recovery.types import Sample

    value = 0
    for k_idx, row in enumerate(spec.E):
        bit = parity(row & instr_raw) ^ ((spec.k >> k_idx) & 1)
        value |= bit << k_idx

    if spec.f_name == "identity":
        out = value
    else:
        # Build a temporary Sample for the f-library call signature.
        s = Sample(raw_int=instr_raw, decoded_imm=0)
        out = apply_f(spec.f_name, value, s, spec.E_extra or {}, spec.size_bits)

    out += spec.c
    if spec.r and pc is not None:
        out += pc + (spec.size_bits // 8)
    return out


def make_cluster(
    spec: EncodingSpec,
    n_samples: int = 64,
    seed: int = 0,
    pc_base: int | None = None,
) -> Cluster:
    """Generate a cluster of `n_samples` random instructions consistent with `spec`."""
    rng = random.Random(seed)
    samples: list[Sample] = []
    full = (1 << spec.size_bits) - 1
    variable_mask = full & ~spec.fixed_mask

    for i in range(n_samples):
        # Random fill for variable bits.
        var_bits = rng.randrange(0, variable_mask + 1) & variable_mask
        raw = (spec.fixed_value & spec.fixed_mask) | (var_bits & variable_mask)
        pc = (pc_base + i * (spec.size_bits // 8)) if (spec.r and pc_base is not None) else (pc_base + i if pc_base is not None else None)
        imm = encode(spec, raw, pc)
        samples.append(Sample(raw_int=raw, decoded_imm=imm, pc=pc))

    return Cluster(
        size_bits=spec.size_bits,
        fixed_mask=spec.fixed_mask,
        fixed_value=spec.fixed_value,
        reg_field_masks=spec.reg_field_masks,
        samples=tuple(samples),
        mnemonic_hint="synth",
    )


# ---------------------------------------------------------------------------
# Pre-built spec constructors that map onto pi32v2 / classic ISA patterns


def spec_identity_contiguous(
    size_bits: int, opcode: int, opcode_mask: int,
    field_lo: int, field_hi: int,
) -> EncodingSpec:
    """Identity: contiguous N-bit immediate at instruction bits [lo..hi]."""
    E = tuple(1 << b for b in range(field_lo, field_hi + 1))
    return EncodingSpec(
        size_bits=size_bits,
        fixed_mask=opcode_mask,
        fixed_value=opcode,
        E=E,
        imm_width=field_hi - field_lo + 1,
    )


def spec_sign_ext_contiguous(
    size_bits: int, opcode: int, opcode_mask: int,
    field_lo: int, field_hi: int,
    out_width: int = 32,
) -> EncodingSpec:
    """Sign-extended contiguous N-bit immediate."""
    field_width = field_hi - field_lo + 1
    E = list(1 << b for b in range(field_lo, field_hi + 1))
    # Sign-ext: replicate the top instruction bit (field_hi) for all output bits above field_width-1
    sign_row = 1 << field_hi
    while len(E) < out_width:
        E.append(sign_row)
    return EncodingSpec(
        size_bits=size_bits,
        fixed_mask=opcode_mask,
        fixed_value=opcode,
        E=tuple(E),
        imm_width=out_width,
    )


def spec_scaled_contiguous(
    size_bits: int, opcode: int, opcode_mask: int,
    field_lo: int, field_hi: int,
    scale_bits: int = 2,
) -> EncodingSpec:
    """Pre-shifted (<< scale_bits) contiguous immediate. Low scale_bits of output = 0."""
    E = [0] * scale_bits + [1 << b for b in range(field_lo, field_hi + 1)]
    return EncodingSpec(
        size_bits=size_bits,
        fixed_mask=opcode_mask,
        fixed_value=opcode,
        E=tuple(E),
        imm_width=scale_bits + (field_hi - field_lo + 1),
    )


def spec_xor_with_mask(
    size_bits: int, opcode: int, opcode_mask: int,
    field_lo: int, field_hi: int,
) -> EncodingSpec:
    """notpackedimm12-style: complement of a contiguous field."""
    field_width = field_hi - field_lo + 1
    E = tuple(1 << b for b in range(field_lo, field_hi + 1))
    k = (1 << field_width) - 1   # all-ones mask of field_width
    return EncodingSpec(
        size_bits=size_bits,
        fixed_mask=opcode_mask,
        fixed_value=opcode,
        E=E,
        k=k,
        imm_width=field_width,
    )


def spec_multi_piece(
    size_bits: int, opcode: int, opcode_mask: int,
    pieces: Sequence[tuple[int, int, int]],
) -> EncodingSpec:
    """Multi-piece immediate.

    pieces: list of (instr_bit_lo, instr_bit_hi, out_bit_lo). Each piece
    is placed contiguously starting at out_bit_lo.
    """
    out_width = max(o + (b_hi - b_lo + 1) for b_lo, b_hi, o in pieces)
    rows = [0] * out_width
    for b_lo, b_hi, out_lo in pieces:
        for offset, b in enumerate(range(b_lo, b_hi + 1)):
            rows[out_lo + offset] = 1 << b
    return EncodingSpec(
        size_bits=size_bits,
        fixed_mask=opcode_mask,
        fixed_value=opcode,
        E=tuple(rows),
        imm_width=out_width,
    )


def spec_biased(
    size_bits: int, opcode: int, opcode_mask: int,
    field_lo: int, field_hi: int,
    c: int,
) -> EncodingSpec:
    """Identity + integer constant bias."""
    return EncodingSpec(
        size_bits=size_bits,
        fixed_mask=opcode_mask,
        fixed_value=opcode,
        E=tuple(1 << b for b in range(field_lo, field_hi + 1)),
        c=c,
        imm_width=field_hi - field_lo + 1,
    )


def spec_pc_relative(
    size_bits: int, opcode: int, opcode_mask: int,
    field_lo: int, field_hi: int,
    scale_bits: int = 1,
) -> EncodingSpec:
    """Sign-extended PC-relative offset."""
    field_width = field_hi - field_lo + 1
    E = [0] * scale_bits + [1 << b for b in range(field_lo, field_hi + 1)]
    # Sign-ext to 32 bits
    sign_row = 1 << field_hi
    while len(E) < 32:
        E.append(sign_row)
    return EncodingSpec(
        size_bits=size_bits,
        fixed_mask=opcode_mask,
        fixed_value=opcode,
        E=tuple(E),
        r=True,
        imm_width=32,
    )


def spec_mantissa_shift(
    size_bits: int, opcode: int, opcode_mask: int,
    mantissa_lo: int, shr_lo: int, K: int,
) -> EncodingSpec:
    """packedimm12 D/E/F: ((0x80 | mant) << K) >> shr."""
    E_primary = tuple(1 << b for b in range(mantissa_lo, mantissa_lo + 7))
    E_shr = tuple(1 << b for b in range(shr_lo, shr_lo + 3))
    return EncodingSpec(
        size_bits=size_bits,
        fixed_mask=opcode_mask,
        fixed_value=opcode,
        E=E_primary,
        f_name=f"MantissaShift_{K}",
        E_extra={"shr": E_shr},
        imm_width=32,
    )
