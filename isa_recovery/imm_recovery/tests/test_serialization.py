"""Tests for imm_recovery.serialization — Solution & SleighFragment round-trip,
and backward compatibility for partial dicts.
"""

from __future__ import annotations

import pytest

from imm_recovery import (
    Solution,
    SleighFragment,
    solution_to_dict,
    solution_from_dict,
    solutions_equal_equation,
    sleigh_fragment_to_dict,
    sleigh_fragment_from_dict,
)


# ── Solution round-trip ─────────────────────────────────────────────────────


def _minimal_solution() -> Solution:
    """Identity-form solution: imm = bits[0..7], no f, no transforms."""
    return Solution(
        f_name="identity",
        E=tuple(1 << i for i in range(8)),
        k=0,
        c=0,
        r=False,
        coverage=100,
        coverage_ratio=1.0,
        description_length=8,
        confidence=0.99,
        composite_score=1.0,
    )


def _signed_solution() -> Solution:
    """Sign-extended 8-bit field at instruction bits 16..23."""
    rows = list(1 << (16 + i) for i in range(8))
    # Sign-ext: replicate top row through bits 8..31
    for _ in range(24):
        rows.append(1 << 23)
    return Solution(
        f_name="identity",
        E=tuple(rows),
        k=0,
        c=0,
        r=False,
        coverage=500,
        coverage_ratio=1.0,
    )


def _pc_relative_solution() -> Solution:
    """PC-relative with shift_2 and bias."""
    return Solution(
        f_name="identity",
        E=(0, 0, 1 << 5, 1 << 6, 1 << 7),  # leading zeros = scale 4
        k=0,
        c=-4,
        r=True,
        coverage=200,
        coverage_ratio=0.95,
    )


def _mantissa_shift_solution() -> Solution:
    """MantissaShift_16 with separate shr field via E_extra."""
    return Solution(
        f_name="MantissaShift_16",
        E=tuple(1 << (16 + i) for i in range(7)),  # 7-bit mantissa at 16..22
        k=0,
        c=0,
        r=False,
        E_extra={"shr": tuple(1 << (23 + i) for i in range(3))},  # 3-bit shift at 23..25
        coverage=738,
        coverage_ratio=1.0,
        confidence=0.999,
    )


@pytest.mark.parametrize(
    "factory",
    [
        _minimal_solution,
        _signed_solution,
        _pc_relative_solution,
        _mantissa_shift_solution,
    ],
    ids=["identity", "signed", "pc_relative", "mantissa_shift"],
)
def test_solution_round_trip(factory):
    """Solution → dict → Solution preserves equation parameters and coverage stats."""
    original = factory()
    d = solution_to_dict(original)

    # Result must be JSON-friendly (no non-primitive values).
    import json
    blob = json.dumps(d)
    assert json.loads(blob) == d

    restored = solution_from_dict(d)
    assert solutions_equal_equation(original, restored)


def test_solution_omits_cluster_scoped_diagnostics():
    """`covered` and `residuals` are cluster-sample-scoped and must NOT
    survive serialization — sample indices are invalid across re-bootstrap.
    """
    sol = Solution(
        f_name="identity",
        E=(1, 2, 4),
        k=0,
        covered=frozenset({0, 1, 2, 5, 7}),
        residuals={3: 1, 4: -1, 6: 2},
        coverage=5,
        coverage_ratio=0.71,
    )
    d = solution_to_dict(sol)
    assert "covered" not in d
    assert "residuals" not in d

    restored = solution_from_dict(d)
    # Defaults after round-trip: covered=frozenset(), residuals={}
    assert restored.covered == frozenset()
    assert restored.residuals == {}
    # Equation params and coverage stats DO survive.
    assert restored.E == sol.E
    assert restored.coverage == sol.coverage


def test_solution_from_dict_tolerates_missing_optional_fields():
    """Forward-compat: load a minimal Solution dict produced by an older
    serializer that lacked optional keys.
    """
    minimal = {"f_name": "identity", "E": [1, 2, 4], "k": 0}
    sol = solution_from_dict(minimal)
    assert sol.f_name == "identity"
    assert sol.E == (1, 2, 4)
    assert sol.k == 0
    # Defaults filled in.
    assert sol.c == 0
    assert sol.r is False
    assert sol.E_extra == {}
    assert sol.coverage == 0
    assert sol.coverage_ratio == 0.0


def test_solutions_equal_equation_ignores_diagnostics():
    """The custom equality helper ignores `covered`/`residuals`."""
    a = Solution(
        f_name="identity", E=(1, 2), k=0,
        covered=frozenset({0, 1}), residuals={2: 1},
    )
    b = Solution(
        f_name="identity", E=(1, 2), k=0,
        covered=frozenset(),       residuals={},
    )
    assert solutions_equal_equation(a, b)
    # But default __eq__ disagrees:
    assert a != b


def test_solutions_equal_equation_detects_real_differences():
    """The helper still catches actual equation differences."""
    a = Solution(f_name="identity", E=(1, 2), k=0)
    b = Solution(f_name="identity", E=(1, 4), k=0)  # different E
    assert not solutions_equal_equation(a, b)

    c = Solution(f_name="identity", E=(1, 2), k=1)  # different k
    assert not solutions_equal_equation(a, c)

    d = Solution(f_name="MantissaShift_8", E=(1, 2), k=0)  # different f
    assert not solutions_equal_equation(a, d)


# ── SleighFragment round-trip ───────────────────────────────────────────────


def _example_fragment() -> SleighFragment:
    """A realistic MIPS-addiu-shaped fragment."""
    return SleighFragment(
        fields=[
            {"name": "op6", "low": 26, "high": 31, "width": 6,
             "signed": False, "is_opcode": True, "is_register": False,
             "placeholders": [], "value_mappings": [],
             "bank": None, "pieces": [(26, 31)], "piece_role": None},
            {"name": "imm", "low": 0, "high": 15, "width": 16,
             "signed": True, "is_opcode": False, "is_register": False,
             "placeholders": ["IMM1"], "value_mappings": [],
             "bank": None, "pieces": [(0, 15)], "piece_role": None},
        ],
        pattern="op6=0x09 & imm",
        disassembly_action=None,
        display="addiu imm",
        warnings=["register file unknown — attach is a TODO"],
        instr_size_bits=32,
    )


def test_sleigh_fragment_round_trip():
    """SleighFragment → dict → SleighFragment preserves all values.

    Pieces declared as tuples in the source fragment become lists after
    serialization (JSON has no tuple type, and `_normalize_field_tuples`
    flattens them up front). The restored fragment is *semantically*
    equal; its `fields[*].pieces` are lists, not tuples.
    """
    original = _example_fragment()
    d = sleigh_fragment_to_dict(original)

    # The dict must JSON-round-trip byte-exact — i.e. the normalization
    # in `sleigh_fragment_to_dict` made it stable.
    import json
    assert json.loads(json.dumps(d)) == d

    # Restored fragment re-serializes to the same dict (idempotent).
    restored = sleigh_fragment_from_dict(d)
    assert sleigh_fragment_to_dict(restored) == d

    # Headline fields preserved.
    assert restored.pattern == original.pattern
    assert restored.display == original.display
    assert restored.warnings == original.warnings
    assert restored.instr_size_bits == original.instr_size_bits
    assert len(restored.fields) == len(original.fields)


def test_sleigh_fragment_from_dict_tolerates_missing_optional_fields():
    """Minimal dict (no warnings, default instr_size_bits) still loads."""
    minimal = {
        "fields": [],
        "pattern": "op6=0x09",
        "disassembly_action": None,
        "display": "test",
    }
    f = sleigh_fragment_from_dict(minimal)
    assert f.fields == []
    assert f.warnings == []
    assert f.instr_size_bits == 32


# ── End-to-end: solver → dict → save → load ─────────────────────────────────


def test_solution_from_recover_round_trips():
    """Real Solution from the solver round-trips through serialization."""
    from imm_recovery import Cluster, Sample, recover

    samples = tuple(
        Sample(raw_int=(i << 16) | 0x09000000, decoded_imm=i, pc=None)
        for i in range(8)
    )
    cluster = Cluster(
        size_bits=32,
        fixed_mask=0xff000000,
        fixed_value=0x09000000,
        reg_field_masks=(),
        samples=samples,
        mnemonic_hint="testop",
    )
    result = recover(cluster, stage=1)
    assert result.primary is not None

    d = solution_to_dict(result.primary)
    restored = solution_from_dict(d)
    assert solutions_equal_equation(result.primary, restored)

    # And the restored Solution still produces the same predictions.
    for s in cluster.samples:
        assert restored.reconstruct(s, cluster.size_bits) == s.decoded_imm
