"""Register-bank partition via co-occurrence graph.

Pre-SLEIGH pass that derives register banks structurally from
`FieldMapping.value_mapping` dicts. A single hardware placeholder cannot
be filled from two banks, so the names co-occurring in one mapping all
belong to the same bank. Turn that into an undirected graph:

  - Nodes: register names observed in any value_mapping.
  - Edges: clique contribution between every pair of names co-occurring
    in the same (instruction, placeholder) context.
  - Connected components: candidate banks.

This pass attaches a `bank` label to every FieldMapping and rewrites
`kb["registers"]` so `r.file` reflects its bank. It also splits the
single `kb["register_file"]` into `kb["register_files"]` — one entry
per bank — and picks a primary (the bank carrying special_roles like
PC/SP/LR). The original `kb["register_file"]` is re-bound to the
primary so existing single-bank call sites still work.

Idempotent: repeat calls produce the same output.

See wiki/docs/future-work.md §"Register-bank partition via
co-occurrence graph" for the full design and the PoC that validated
this on the MIPS checkpoint (3 clean components: GPR, FPU, MSA; zero
heuristics).
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from agents.models import FieldMapping, InstructionEntry, RegisterEntry
from isatools.sleigh import RegisterFile


# ---------------------------------------------------------------------------
# Union-find
# ---------------------------------------------------------------------------


class _UnionFind:
    """Stdlib union-find with path compression + union by rank."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


# ---------------------------------------------------------------------------
# Graph build → components
# ---------------------------------------------------------------------------


def _build_components(
    instructions: list[InstructionEntry],
) -> dict[str, str]:
    """Run the co-occurrence graph.

    Returns a `name → component-label` dict. The component label is the
    lexicographically smallest name in the component (stable, deterministic).
    """
    uf = _UnionFind()

    for instr in instructions:
        for fm in instr.fields:
            vm = fm.value_mapping
            if not isinstance(vm, dict) or not vm:
                continue
            names = list(vm.keys())
            for n in names:
                uf.add(n)
            for a, b in combinations(names, 2):
                uf.union(a, b)

    groups: dict[str, list[str]] = defaultdict(list)
    for name in uf.parent:
        groups[uf.find(name)].append(name)

    name_to_label: dict[str, str] = {}
    for members in groups.values():
        members.sort()
        label = members[0]
        for n in members:
            name_to_label[n] = label
    return name_to_label


# ---------------------------------------------------------------------------
# Bank RegisterFile construction
# ---------------------------------------------------------------------------


# Role tiers for same-encoding dedup. A special role (sp/pc/lr/...) always
# beats "gpr" which always beats None — losing a role to a higher-confidence
# role-less entry is worse than losing an alias. Same-tier ties fall back to
# confidence; same-tier collisions of *different* special roles (e.g. one
# cluster says enc=31 is `lr`, another says `sp`) are rare KB inconsistencies
# and resolve by confidence here, same as today.
_SPECIAL_ROLES = frozenset({"sp", "pc", "lr", "zero", "fp", "flags"})


def _role_tier(role: str | None) -> int:
    if role in _SPECIAL_ROLES:
        return 2
    if role == "gpr":
        return 1
    return 0


def _build_bank_register_file(
    bank_regs: list[RegisterEntry],
    observed_widths: set[int],
    data_width: int | None,
    special_roles: dict[str, str],
) -> RegisterFile:
    """Build a RegisterFile for a single bank from its RegisterEntry members.

    encoding_width is derived from the data: the max of (a) the widest
    observed FieldMapping targeting this bank, and (b) ceil(log2(max_enc+1)).
    The KM's register_file.encoding_width is NOT trusted — on contaminated
    KBs (e.g. pre-partition MIPS) it can be arbitrarily small because the
    `default` file's effective width is whatever last happened to win.

    Same-encoding dedup uses (role_tier, confidence): a role-bearing entry
    never loses to a role-less one regardless of confidence. See _role_tier.
    """
    by_encoding: dict[int, RegisterEntry] = {}
    for r in bank_regs:
        cur = by_encoding.get(r.encoding)
        if cur is None or (_role_tier(r.role), r.confidence) > (_role_tier(cur.role), cur.confidence):
            by_encoding[r.encoding] = r

    max_enc = max(by_encoding.keys(), default=0)
    # Width needed to represent max_enc (0 → 0, 1 → 1, 31 → 5, 32 → 6).
    enc_width_from_max = max_enc.bit_length() if max_enc > 0 else 0
    enc_width_from_fields = max(observed_widths) if observed_widths else 0
    encoding_width = max(enc_width_from_max, enc_width_from_fields, 1)
    pad_to = 2 ** encoding_width

    reg_names = []
    for i in range(pad_to):
        r = by_encoding.get(i)
        reg_names.append(r.name if r else f"_r{i}")

    return RegisterFile(
        register_count=len(by_encoding),
        encoding_width=encoding_width,
        data_width=data_width,
        registers=reg_names,
        max_encoding=max_enc,
        special_roles=special_roles,
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def apply_bank_partition(kb: dict) -> dict:
    """Partition observed registers into banks via co-occurrence graph.

    Mutates (and returns) `kb`:
      - Sets `fm.bank` on each FieldMapping (bank label, or None if single-bank).
      - Sets `r.file` on each RegisterEntry to its bank label.
      - Adds `kb["register_files"]`: dict[label, RegisterFile], one per bank.
      - Adds `kb["register_file_primary"]`: label of the primary bank.
      - Re-binds `kb["register_file"]` to the primary bank for back-compat.

    Single-bank ISAs collapse to {"default": original_file} with no bank
    suffixes on FieldMappings — byte-identical SLEIGH output.
    """
    instructions: list[InstructionEntry] = kb.get("instructions", [])
    registers: list[RegisterEntry] = kb.get("registers", [])
    register_file: RegisterFile | None = kb.get("register_file")

    name_to_label = _build_components(instructions)

    # No value_mappings observed at all — nothing to partition.
    if not name_to_label:
        if register_file is not None:
            kb["register_files"] = {"default": register_file}
            kb["register_file_primary"] = "default"
        for instr in instructions:
            for fm in instr.fields:
                fm.bank = None
        for r in registers:
            r.file = "default"
        return kb

    # Attach bank labels to FieldMappings. Fields without value_mapping
    # (pure IMMs, opcode fragments) stay bank=None.
    for instr in instructions:
        for fm in instr.fields:
            vm = fm.value_mapping
            if isinstance(vm, dict) and vm:
                sample = next(iter(vm.keys()))
                fm.bank = name_to_label.get(sample)
            else:
                fm.bank = None

    # Group RegisterEntry by bank. Names not in name_to_label (e.g. PC
    # that never appears in any value_mapping) are "unassigned" and will
    # ride with the primary bank.
    by_bank: dict[str, list[RegisterEntry]] = defaultdict(list)
    unassigned: list[RegisterEntry] = []
    for r in registers:
        label = name_to_label.get(r.name)
        if label is None:
            unassigned.append(r)
        else:
            r.file = label
            by_bank[label].append(r)

    # Collect the widths of FieldMappings that target each bank. This is
    # the authoritative source for encoding_width — taller than the old
    # KM-computed register_file.encoding_width, which on contaminated KBs
    # can be arbitrarily small.
    bank_widths: dict[str, set[int]] = defaultdict(set)
    for instr in instructions:
        for fm in instr.fields:
            if fm.bank is not None and fm.width > 0:
                bank_widths[fm.bank].add(fm.width)

    # Build a RegisterFile per bank that has concrete RegisterEntry members.
    # Components with only synthetic names (e.g. condition codes —
    # value_mapping keys with no RegisterEntry) get NO register block;
    # they're handled via `attach names` which doesn't need varnodes.
    data_width = register_file.data_width if register_file else None
    orig_special_roles = register_file.special_roles if register_file else {}

    files: dict[str, RegisterFile] = {
        label: _build_bank_register_file(regs, bank_widths.get(label, set()), data_width, {})
        for label, regs in by_bank.items()
        if regs
    }

    # Single-bank collapse: preserve byte-identical output for ISAs with
    # exactly one register bank (LegV8, classic ARM w/o NEON, ...).
    if len(files) <= 1:
        for instr in instructions:
            for fm in instr.fields:
                fm.bank = None
        for r in registers:
            r.file = "default"
        if register_file is not None:
            kb["register_files"] = {"default": register_file}
            kb["register_file_primary"] = "default"
        return kb

    # Multi-bank: pick primary = largest bank, tie-break lex-smallest label.
    primary = sorted(
        files.keys(),
        key=lambda l: (-files[l].register_count, l),
    )[0]

    # Re-attach special_roles on the primary only. PC/SP/LR are ISA-wide,
    # not per-bank — they conventionally live in the GPR-equivalent bank.
    files[primary] = RegisterFile(
        register_count=files[primary].register_count,
        encoding_width=files[primary].encoding_width,
        data_width=files[primary].data_width,
        registers=files[primary].registers,
        max_encoding=files[primary].max_encoding,
        special_roles=dict(orig_special_roles),
    )

    # Park unassigned registers (e.g. PC never seen in a value_mapping)
    # under the primary bank. They don't affect the encoding list but
    # keep `r.file` consistent for downstream filters.
    for r in unassigned:
        r.file = primary

    kb["register_files"] = files
    kb["register_file_primary"] = primary
    kb["register_file"] = files[primary]
    return kb
