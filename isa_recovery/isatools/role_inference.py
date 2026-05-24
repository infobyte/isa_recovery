"""Register-role inference — pre-SLEIGH pass.

Fills gaps in `RegisterEntry.role` using a minimalist ISA-agnostic
name table, then rebuilds `register_file.special_roles` so the
downstream cspec/pspec emitters can find the stack pointer, program
counter, and link register.

Why this pass exists:
  - The LLM-driven Knowledge Manager *can* set roles via `update_entry`,
    but in practice often leaves them as None (observed: MIPS busybox
    14_4 — 66 RegisterEntries, all role=None).
  - A pipeline run can be fully deterministic with no LLM at all.
  - In both cases the cspec emitter needs `special_roles["sp"]` to
    write a `<stackpointer>` element; without it the Ghidra decompiler
    throws NPE on every function (see BUG_CSPEC_MISSING_STACKPOINTER.md).

Idempotent — repeated invocations produce the same output. Runs after
`load_kb_from_knowledge` and before `apply_bank_partition` (which reads
`register_file.special_roles` and propagates it to the primary bank).

The fallback only fires for registers whose `name` exactly matches a
conventional symbolic name (`sp`, `pc`, `lr`, `ra`, `zero`, `zr`, `fp`,
`gp`, plus the x86 family `esp`/`rsp`/`eip`/`rip`/`ebp`/`rbp`). Numeric
register names (`r29`, `x30`, `t9`) are intentionally NOT inferred —
they are ABI-dependent and a wrong inference would be worse than no
inference. The LLM path or supervisor is expected to handle those.

Conflict resolution (two registers claim the same special role):
  - Winner = highest confidence. Tie-break = lowest encoding.
  - Losers are *actively demoted* to `role="gpr"` so the invariant
    "exactly one register holds each special role" holds end-to-end —
    not just at the special_roles map level. Demoting to "gpr"
    (instead of None) ensures the name fallback does not re-fire on
    the loser in a subsequent run, keeping the resolution stable.
  - Conflicts are recorded on `kb["role_conflicts"]` for downstream
    inspection (e.g. supervisor escalation in a future pass).
"""

from __future__ import annotations

from collections import defaultdict

from agents.models import RegisterEntry
from isatools.sleigh import RegisterFile


# ---------------------------------------------------------------------------
# Name → role table
# ---------------------------------------------------------------------------


# Conventional symbolic register names that map unambiguously to a role
# regardless of ISA. Keys are the *normalized* form (lowercase, no
# $/% sigils). If a corpus uses unconventional names the LLM/supervisor
# path is expected to set roles directly.
_ROLE_FROM_NAME: dict[str, str] = {
    # Stack pointer
    "sp":   "sp",
    "esp":  "sp",  # x86-32
    "rsp":  "sp",  # x86-64
    # Program counter
    "pc":   "pc",
    "eip":  "pc",  # x86-32
    "rip":  "pc",  # x86-64
    # Link register / return address
    "lr":   "lr",
    "ra":   "lr",  # MIPS / RISC-V alias
    # Zero register
    "zero": "zero",
    "zr":   "zero",  # ARM64 alias
    # Frame pointer
    "fp":   "fp",
    "ebp":  "fp",  # x86-32
    "rbp":  "fp",  # x86-64
    # Global pointer
    "gp":   "gp",
}


def _normalize_reg_name(name: str) -> str:
    """Strip leading $/% sigils and lowercase, for role-name matching."""
    return name.strip().lstrip("$%").lower()


# ---------------------------------------------------------------------------
# Inference passes
# ---------------------------------------------------------------------------


def _apply_name_fallback(registers: list[RegisterEntry]) -> list[tuple[str, str, str]]:
    """Fill `RegisterEntry.role` from `RegisterEntry.name` when role is None.

    Returns a list of (register_id, register_name, assigned_role) tuples
    for the entries we mutated — caller may surface these for review.
    Entries that already have a role (set by the LLM, or carried in
    from a checkpoint) are not touched.
    """
    inferences: list[tuple[str, str, str]] = []
    for r in registers:
        if r.role:
            continue
        role = _ROLE_FROM_NAME.get(_normalize_reg_name(r.name))
        if role is None:
            continue
        r.role = role
        inferences.append((r.id, r.name, role))
    return inferences


def _rebuild_special_roles(
    registers: list[RegisterEntry],
) -> tuple[dict[str, str], list[dict]]:
    """Aggregate role -> register_id from `RegisterEntry.role` values.

    Winner per role = highest confidence; tie-break = lowest encoding.
    Losers are demoted to `role="gpr"` so the invariant "exactly one
    register holds each special role" is enforced on the entries
    themselves, not just on the returned map. "gpr" is excluded
    (default, not a special role).

    Returns (special_roles_map, conflict_records). Mutates the
    `RegisterEntry` objects of any losers in place.
    """
    by_role: dict[str, list[RegisterEntry]] = defaultdict(list)
    for r in registers:
        if r.role and r.role != "gpr":
            by_role[r.role].append(r)

    special_roles: dict[str, str] = {}
    conflicts: list[dict] = []
    for role, candidates in by_role.items():
        # Highest confidence wins; tie-break by lowest encoding for
        # determinism. Negate confidence so a sort puts the largest
        # confidence first.
        candidates.sort(key=lambda r: (-r.confidence, r.encoding))
        winner = candidates[0]
        special_roles[role] = winner.id
        if len(candidates) > 1:
            losers = candidates[1:]
            # Demote: collapse role to "gpr" so only the winner holds
            # this special role. Done before recording the conflict so
            # the loser snapshot reflects pre-demotion state.
            conflict_record = {
                "role": role,
                "winner": winner.id,
                "winner_confidence": winner.confidence,
                "winner_encoding": winner.encoding,
                "losers": [
                    {"id": r.id, "name": r.name,
                     "confidence": r.confidence, "encoding": r.encoding}
                    for r in losers
                ],
            }
            for loser in losers:
                loser.role = "gpr"
            conflicts.append(conflict_record)
    return special_roles, conflicts


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def apply_role_inference(kb: dict) -> dict:
    """Pre-SLEIGH pass: name-based role fallback + conflict detection.

    Mutates (and returns) `kb`:
      - Sets `r.role` on `RegisterEntry` objects whose role was None
        and whose name matches a conventional symbolic register name.
      - Replaces `register_file.special_roles` with a freshly-rebuilt
        map (so the primary bank receives the right `<stackpointer>`,
        etc., when `apply_bank_partition` runs next).
      - Records what changed on `kb["role_inferences"]` (list of
        (id, name, role)) and `kb["role_conflicts"]` (list of dicts).

    Idempotent. Safe to call when `register_file` is None or when no
    registers are present.
    """
    registers: list[RegisterEntry] = kb.get("registers", [])
    register_file: RegisterFile | None = kb.get("register_file")

    inferences = _apply_name_fallback(registers)
    special_roles, conflicts = _rebuild_special_roles(registers)

    if register_file is not None:
        register_file.special_roles = special_roles

    kb["role_inferences"] = inferences
    kb["role_conflicts"] = conflicts
    return kb
