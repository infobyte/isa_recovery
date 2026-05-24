"""JSON serialization for `Solution` and `SleighFragment`.

These objects live in pipeline checkpoints alongside `InstructionEntry`
data. Serialization preserves the equation parameters and coverage
stats, but drops the per-sample diagnostics (`Solution.covered`,
`Solution.residuals`) since sample indices are cluster-scoped and
become invalid after a re-bootstrap.

On resume, call `Solution.reconstruct` against fresh samples to
recompute coverage / residuals from scratch.
"""

from __future__ import annotations

from typing import Any

from imm_recovery.sleigh_gen import SleighFragment
from imm_recovery.types import Solution


# ── Solution ────────────────────────────────────────────────────────────────


def solution_to_dict(sol: Solution) -> dict:
    """Convert a Solution to a JSON-serializable dict.

    Excludes `covered` and `residuals` — those are cluster-sample-scoped
    and not portable across re-bootstraps. Consumers that need them
    should call `Solution.reconstruct` on the live sample set.
    """
    return {
        "f_name": sol.f_name,
        "E": list(sol.E),
        "k": sol.k,
        "c": sol.c,
        "r": sol.r,
        "E_extra": {name: list(rows) for name, rows in sol.E_extra.items()},
        "coverage": sol.coverage,
        "coverage_ratio": sol.coverage_ratio,
        "description_length": sol.description_length,
        "confidence": sol.confidence,
        "composite_score": sol.composite_score,
    }


def solution_from_dict(d: dict) -> Solution:
    """Reconstruct a Solution from `solution_to_dict` output.

    Missing optional keys default to the Solution dataclass defaults,
    preserving forward/backward compatibility as new fields land.
    """
    return Solution(
        f_name=d["f_name"],
        E=tuple(d["E"]),
        k=d["k"],
        c=d.get("c", 0),
        r=d.get("r", False),
        E_extra={name: tuple(rows) for name, rows in d.get("E_extra", {}).items()},
        coverage=d.get("coverage", 0),
        coverage_ratio=d.get("coverage_ratio", 0.0),
        description_length=d.get("description_length", 0),
        confidence=d.get("confidence", 0.0),
        composite_score=d.get("composite_score", 0.0),
    )


def solutions_equal_equation(a: Solution, b: Solution) -> bool:
    """Equality check that ignores cluster-scoped diagnostics.

    `Solution`'s default `__eq__` compares every field including
    `covered` and `residuals` — which are dropped during serialization,
    so direct `==` fails after a round-trip even when the equation
    parameters match. Use this helper in tests and load-time checks.
    """
    return (
        a.f_name == b.f_name
        and a.E == b.E
        and a.k == b.k
        and a.c == b.c
        and a.r == b.r
        and a.E_extra == b.E_extra
        and a.coverage == b.coverage
        and a.coverage_ratio == b.coverage_ratio
        and a.description_length == b.description_length
        and a.confidence == b.confidence
        and a.composite_score == b.composite_score
    )


# ── SleighFragment ──────────────────────────────────────────────────────────


def _normalize_field_tuples(f: dict) -> dict:
    """Coerce tuple values (e.g. `pieces`, `piece_role`) to lists so the
    field dict is JSON-equal-to-itself after `json.loads(json.dumps(d))`.

    SLEIGH field dicts produced by `sleigh_gen` use tuples for `pieces`
    and `piece_role`; json.dumps converts those to arrays, and the
    round-tripped form has lists. Normalizing up front keeps the dict
    stable across save/load cycles.
    """
    out = dict(f)
    pieces = out.get("pieces")
    if pieces is not None:
        out["pieces"] = [list(p) if isinstance(p, tuple) else p for p in pieces]
    piece_role = out.get("piece_role")
    if isinstance(piece_role, tuple):
        out["piece_role"] = list(piece_role)
    return out


def sleigh_fragment_to_dict(fragment: SleighFragment) -> dict:
    """Convert a SleighFragment to a JSON-serializable dict.

    Fragment.fields entries are already dicts (matching
    `isatools/sleigh.py:SleighField` keyword args), but they may carry
    tuple values for `pieces` / `piece_role`. Normalize those to lists
    so the dict round-trips through JSON byte-for-byte.
    """
    return {
        "fields": [_normalize_field_tuples(f) for f in fragment.fields],
        "pattern": fragment.pattern,
        "disassembly_action": fragment.disassembly_action,
        "display": fragment.display,
        "warnings": list(fragment.warnings),
        "instr_size_bits": fragment.instr_size_bits,
    }


def sleigh_fragment_from_dict(d: dict) -> SleighFragment:
    """Reconstruct a SleighFragment from `sleigh_fragment_to_dict` output."""
    return SleighFragment(
        fields=list(d["fields"]),
        pattern=d["pattern"],
        disassembly_action=d.get("disassembly_action"),
        display=d["display"],
        warnings=list(d.get("warnings", [])),
        instr_size_bits=d.get("instr_size_bits", 32),
    )
