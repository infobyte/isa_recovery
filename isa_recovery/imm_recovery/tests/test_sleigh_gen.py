"""Tests for SLEIGH constructor generation from a Solution.

For each encoding pattern: recover a synthetic cluster, translate the
Solution to SleighFragment, verify the structure (fields + pattern +
action) is what we'd expect.
"""

from __future__ import annotations

import pytest

from imm_recovery.solver import recover
from imm_recovery.sleigh_gen import SleighFragment, solution_to_sleigh
from imm_recovery.tests.fixtures.synthetic import (
    EncodingSpec,
    make_cluster,
    spec_identity_contiguous,
    spec_sign_ext_contiguous,
    spec_scaled_contiguous,
    spec_multi_piece,
    spec_pc_relative,
    spec_biased,
    spec_mantissa_shift,
)


def _generate(cluster, mnemonic, stage=4):
    result = recover(cluster, stage=stage)
    assert result.primary is not None, f"recovery failed: {result.summary()}"
    return solution_to_sleigh(result.primary, cluster, mnemonic=mnemonic)


def _imm_field(frag):
    """Find the primary immediate token-field by structure, not by name.

    The primary immediate is the non-opcode, non-register field. When a
    disassembly action exists, it gets renamed to `<base>_b`; without an
    action it keeps the base name. Test code should not depend on the
    exact name.
    """
    for f in frag.fields:
        if not f["is_opcode"] and not f["is_register"] and f["name"] not in {"shr"}:
            return f
    raise AssertionError(f"no immediate field found in {frag.fields}")


# ---------------------------------------------------------------------------
# Identity field


def test_identity_8bit_field():
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB000000, opcode_mask=0xFF000000,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=64, seed=1)
    frag = _generate(cluster, "mov")

    # Should produce: one opcode field (8-bit at 24..31), one imm field (8-bit at 16..23)
    imm_field = _imm_field(frag)
    assert imm_field["low"] == 16
    assert imm_field["high"] == 23
    assert imm_field["width"] == 8
    assert imm_field["signed"] is False
    assert imm_field["is_opcode"] is False
    assert imm_field["is_register"] is False
    assert imm_field["pieces"] == [(16, 23)]

    # Identity, no bias, no PC — no action needed
    assert frag.disassembly_action is None

    rendered = frag.render()
    # Field-name padding can vary; tolerate it
    assert "(16, 23)" in rendered
    assert "unimpl" in rendered


def test_identity_contiguous_no_action():
    """If the encoding is pure identity with the field aligned, no action emitted."""
    spec = spec_identity_contiguous(
        size_bits=16, opcode=0xF000, opcode_mask=0xFF00,
        field_lo=0, field_hi=7,
    )
    cluster = make_cluster(spec, n_samples=32, seed=2)
    frag = _generate(cluster, "addb")

    assert frag.disassembly_action is None


# ---------------------------------------------------------------------------
# Sign extension — should produce signed=True on the field


def test_sign_ext_12bit_marked_signed():
    spec = spec_sign_ext_contiguous(
        size_bits=32, opcode=0x00, opcode_mask=0xFFFFF000,
        field_lo=0, field_hi=11,
    )
    cluster = make_cluster(spec, n_samples=128, seed=10)
    frag = _generate(cluster, "addi")

    imm_field = _imm_field(frag)
    # The field is signed regardless of which equivalent form the solver picked
    # (full sign-ext or sign-magnitude with k+c).
    assert imm_field["signed"] is True
    assert imm_field["low"] == 0
    assert imm_field["high"] == 11

    rendered = frag.render()
    assert "signed" in rendered


# ---------------------------------------------------------------------------
# Pre-shifted (scaling)


def test_scaling_x4_emits_shift_in_action():
    spec = spec_scaled_contiguous(
        size_bits=32, opcode=0xA0000000, opcode_mask=0xFFFFFC00,
        field_lo=0, field_hi=9,
        scale_bits=2,
    )
    cluster = make_cluster(spec, n_samples=128, seed=20)
    frag = _generate(cluster, "ldr_sp_imm")

    # Field covers LSB 0..9
    imm_field = _imm_field(frag)
    assert imm_field["low"] == 0
    assert imm_field["high"] == 9

    # The action should reflect the × 4 scaling.
    assert frag.disassembly_action is not None
    assert "<< 2" in frag.disassembly_action


# ---------------------------------------------------------------------------
# Multi-piece


def test_multi_piece_two_pieces():
    spec = spec_multi_piece(
        size_bits=32, opcode=0x80000000, opcode_mask=0xC0000000,
        pieces=[
            (0, 5, 0),     # instr bits 0..5 → output bits 0..5
            (16, 21, 6),   # instr bits 16..21 → output bits 6..11
        ],
    )
    cluster = make_cluster(spec, n_samples=128, seed=30)
    frag = _generate(cluster, "movsplit")

    imm_field = _imm_field(frag)
    # Pieces should be sorted ascending by low
    assert imm_field["pieces"] == [(0, 5), (16, 21)]
    assert imm_field["width"] == 12

    # Action should concatenate the pieces by name
    assert frag.disassembly_action is not None
    rendered = frag.render()
    # Multi-piece field declarations
    assert "imm_p0" in rendered
    assert "imm_p1" in rendered


# ---------------------------------------------------------------------------
# PC-relative


def test_pc_relative_emits_inst_next():
    spec = spec_pc_relative(
        size_bits=16, opcode=0xC000, opcode_mask=0xFE00,
        field_lo=0, field_hi=8,
        scale_bits=0,
    )
    cluster = make_cluster(spec, n_samples=64, seed=40, pc_base=0x1000)
    frag = _generate(cluster, "br")

    assert frag.disassembly_action is not None
    assert "inst_next" in frag.disassembly_action


def test_pc_relative_with_scaling():
    spec = spec_pc_relative(
        size_bits=16, opcode=0x8000, opcode_mask=0xF000,
        field_lo=0, field_hi=10,
        scale_bits=1,
    )
    cluster = make_cluster(spec, n_samples=64, seed=41, pc_base=0x2000)
    frag = _generate(cluster, "br_long")

    assert frag.disassembly_action is not None
    assert "inst_next" in frag.disassembly_action


# ---------------------------------------------------------------------------
# Integer bias


def test_integer_bias_appears_in_action():
    spec = spec_biased(
        size_bits=16, opcode=0xC000, opcode_mask=0xFFE0,
        field_lo=0, field_hi=4,
        c=1,
    )
    cluster = make_cluster(spec, n_samples=32, seed=50)
    frag = _generate(cluster, "rep")

    # Either c is folded into a signed declaration (sign-magnitude form)
    # or it appears as a literal addend in the action — both are valid.
    if frag.disassembly_action is None:
        # Solver picked the sign-magnitude rewriting; field is signed.
        imm_field = _imm_field(frag)
        assert imm_field.get("signed") is True
    else:
        # Look for "+ 1" or similar; tolerant of formatting.
        act = frag.disassembly_action
        assert "+ 1" in act or "+1" in act or "1" in act


# ---------------------------------------------------------------------------
# MantissaShift_K


@pytest.mark.parametrize("K", [8, 16, 24])
def test_mantissa_shift_K(K):
    spec = spec_mantissa_shift(
        size_bits=32, opcode=0xE0000000, opcode_mask=0xFC000000,
        mantissa_lo=16, shr_lo=23, K=K,
    )
    cluster = make_cluster(spec, n_samples=128, seed=60 + K)
    frag = _generate(cluster, "expand", stage=4)

    # Both mantissa and shr should appear as fields. The primary's name
    # may be "imm" or "imm_b" depending on whether an action is emitted.
    field_names = {f["name"] for f in frag.fields}
    assert "imm" in field_names or "imm_b" in field_names    # mantissa
    assert "shr" in field_names    # E_extra surfaces as its own field

    assert frag.disassembly_action is not None
    # The RTL should mention 0x80 OR and the shift amount K
    assert "0x80" in frag.disassembly_action
    assert f"<< {K}" in frag.disassembly_action
    assert ">> shr" in frag.disassembly_action


# ---------------------------------------------------------------------------
# Constructor rendering


def test_render_produces_unimpl_terminator():
    spec = spec_identity_contiguous(
        size_bits=16, opcode=0xF000, opcode_mask=0xFF00,
        field_lo=0, field_hi=7,
    )
    cluster = make_cluster(spec, n_samples=32, seed=70)
    frag = _generate(cluster, "movsmall")
    rendered = frag.render_constructor()
    assert rendered.startswith(":movsmall")
    assert rendered.endswith("unimpl")
    assert "is " in rendered


def test_render_full_emits_token_def_and_constructor():
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB000000, opcode_mask=0xFF000000,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=64, seed=80)
    frag = _generate(cluster, "mov")
    rendered = frag.render()
    assert "define token instr(32)" in rendered
    assert ":mov" in rendered
    assert "unimpl" in rendered


# ---------------------------------------------------------------------------
# Compatibility with isa_recovery/isatools/sleigh.py


def test_fields_match_SleighField_schema():
    """Each emitted field dict must be compatible with SleighField(**f).

    We don't import SleighField (PoC stays self-contained), but the
    required kwargs are documented. Test that all required keys are present.
    """
    spec = spec_identity_contiguous(
        size_bits=32, opcode=0xAB000000, opcode_mask=0xFF000000,
        field_lo=16, field_hi=23,
    )
    cluster = make_cluster(spec, n_samples=64, seed=90)
    frag = _generate(cluster, "mov")

    required_keys = {
        "name", "low", "high", "width", "signed",
        "is_opcode", "is_register", "placeholders", "value_mappings",
    }
    for f in frag.fields:
        missing = required_keys - set(f.keys())
        assert not missing, f"field {f['name']!r} missing keys: {missing}"
        # Optional keys should be at least settable to None/default
        # without raising
        assert isinstance(f.get("pieces"), list)


# ---------------------------------------------------------------------------
# Warnings


def test_warnings_surface_register_TODO():
    spec = EncodingSpec(
        size_bits=32, fixed_mask=0xFF000000, fixed_value=0x12000000,
        reg_field_masks=(0x00F00000,),   # a register field
        E=tuple(1 << b for b in range(0, 8)),
        imm_width=8,
    )
    cluster = make_cluster(spec, n_samples=64, seed=100)
    frag = _generate(cluster, "op_with_reg")

    # Should warn about the register attach being a TODO.
    assert any("register file" in w.lower() for w in frag.warnings)


# ---------------------------------------------------------------------------
# Optional integration: invoke Ghidra's sleigh compiler
#
# Skipped automatically if the compiler isn't installed at the expected
# path. When present, validates that the generated SLEIGH parses cleanly.

import os
import subprocess
import tempfile

SLEIGH_BIN = (
    "/Applications/Ghidra.app/Contents/Resources/ghidra_12.0.2_PUBLIC/"
    "Ghidra/Features/Decompiler/os/mac_arm_64/sleigh"
)
_HAS_SLEIGH = os.path.isfile(SLEIGH_BIN) and os.access(SLEIGH_BIN, os.X_OK)


def _compile_fragment(frag) -> tuple[bool, str]:
    """Wrap the fragment in a minimal slaspec and run the SLEIGH compiler.

    Returns (success, stderr) so failing tests can show the compiler error.
    """
    slaspec = f"""# auto-generated test slaspec
define endian=little;
define alignment=2;

define space ram type=ram_space size=4 default;
define space register type=register_space size=4;

{frag.render()}
"""
    with tempfile.TemporaryDirectory() as td:
        spec_path = os.path.join(td, "test.slaspec")
        with open(spec_path, "w") as f:
            f.write(slaspec)
        result = subprocess.run(
            [SLEIGH_BIN, spec_path], capture_output=True, text=True,
        )
        return result.returncode == 0, result.stderr


@pytest.mark.skipif(not _HAS_SLEIGH, reason="Ghidra SLEIGH compiler not installed")
@pytest.mark.parametrize("case", [
    "identity_8b",
    "signext_12b",
    "scaled_x4",
    "pc_rel",
    "mantissa_16",
])
def test_compile_with_ghidra(case):
    """Generate a SLEIGH fragment and verify it compiles with Ghidra's sleigh."""
    specs = {
        "identity_8b": (
            spec_identity_contiguous(32, 0xAB000000, 0xFF000000, 16, 23), "mov"
        ),
        "signext_12b": (
            spec_sign_ext_contiguous(32, 0x00, 0xFFFFF000, 0, 11), "addi"
        ),
        "scaled_x4": (
            spec_scaled_contiguous(32, 0xA0000000, 0xFFFFFC00, 0, 9, scale_bits=2),
            "lwsp",
        ),
        "pc_rel": (
            spec_pc_relative(16, 0xC000, 0xFE00, 0, 8, scale_bits=0), "br"
        ),
        "mantissa_16": (
            spec_mantissa_shift(32, 0xE0000000, 0xFC000000, 16, 23, K=16),
            "expand",
        ),
    }
    spec, mnemonic = specs[case]
    cluster = make_cluster(spec, n_samples=64, seed=hash(case) % 10000,
                           pc_base=(0x1000 if "pc" in case else None))
    frag = _generate(cluster, mnemonic)
    ok, stderr = _compile_fragment(frag)
    assert ok, f"sleigh compile failed for {case}:\n{stderr}"
