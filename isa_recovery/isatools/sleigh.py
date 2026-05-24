"""SLEIGH specification generation library.

Pure deterministic functions for generating Ghidra SLEIGH processor
specifications from the pipeline's Knowledge Base. No LLM calls.

Two generation modes:
  - Skeleton: all constructors use `unimpl` (instant, zero cost)
  - Enhanced: adds flag macros, branch subtables, instruction IDs
    (still deterministic, but ready for p-code injection)
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from functools import reduce
from math import gcd
from pathlib import Path

from agents.models import (
    AddressingModeEntry,
    FieldMapping,
    InstructionEntry,
    KnowledgeCategory,
    RegisterEntry,
    TraitEntry,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class RegisterFile:
    """Minimal register file from checkpoint."""
    register_count: int
    encoding_width: int
    data_width: int | None
    registers: list[str]
    max_encoding: int
    special_roles: dict[str, str]


@dataclass
class FlagModel:
    """Minimal flag model from checkpoint."""
    flags: list[str]
    producers: list[str]
    consumers: list[str]


@dataclass
class SleighField:
    """A field in the SLEIGH token definition.

    Most fields occupy a single contiguous bit range — represented by the
    ``low``, ``high`` pair (SLEIGH bit numbering, LSB=0). For backward
    compatibility this is the primary representation.

    Some logical operands span multiple non-contiguous bit ranges within
    the same token (e.g. an immediate split around an opcode bit). These
    multi-piece fields are represented by the optional ``pieces`` list,
    each entry a (low, high) tuple. ``low`` / ``high`` then describe the
    first piece for backward compat; consumers that need to handle the
    full extent must check ``is_multi_piece()`` and iterate ``pieces``.
    """
    name: str
    low: int        # LSB convention; for multi-piece, this is the first piece's low
    high: int       # LSB convention; for multi-piece, this is the first piece's high
    width: int
    signed: bool
    is_opcode: bool
    is_register: bool
    placeholders: list[str]
    value_mappings: list[dict]
    bank: str | None = None
    # Register bank this field targets. None for single-bank ISAs and
    # for non-register fields. Populated from FieldMapping.bank during
    # analyze_fields; used to key attach statements per bank.
    pieces: list[tuple[int, int]] | None = None
    # Multiple bit ranges (LSB-first low, high) when the logical field
    # spans non-contiguous bits within a single token. Auto-populated to
    # [(low, high)] for single-piece fields. When len(pieces) > 1 the
    # field is multi-piece; downstream emitters (token definition,
    # constructor patterns) handle each piece separately.
    piece_role: tuple[int, int] | None = None
    # For per-word tokens: when this field is one piece of a logical
    # operand that spans multiple words, piece_role = (piece_idx,
    # total_pieces). The constructor builder uses this to re-associate
    # pieces across words and emit the disassembly action that
    # reconstructs the logical operand. None for single-word fields.

    def __post_init__(self) -> None:
        if self.pieces is None:
            self.pieces = [(self.low, self.high)]
        else:
            # Validate the canonical first piece matches low/high.
            if not self.pieces:
                raise ValueError(f"SleighField {self.name!r} has empty pieces")
            first_low, first_high = self.pieces[0]
            if (first_low, first_high) != (self.low, self.high):
                raise ValueError(
                    f"SleighField {self.name!r}: low/high {(self.low, self.high)} "
                    f"must match pieces[0] {self.pieces[0]}"
                )
            # Validate width matches sum of piece widths.
            total_width = sum(h - l + 1 for l, h in self.pieces)
            if total_width != self.width:
                raise ValueError(
                    f"SleighField {self.name!r}: width {self.width} != "
                    f"sum of piece widths {total_width}"
                )

    def is_multi_piece(self) -> bool:
        return self.pieces is not None and len(self.pieces) > 1


# ---------------------------------------------------------------------------
# KB loading
# ---------------------------------------------------------------------------


def load_kb(checkpoint_path: str) -> dict:
    """Load checkpoint file and reconstruct typed KB objects.

    Returns dict with: instructions, registers, register_file,
    flag_model, traits, addressing_modes, endianness, project_name.
    """
    with open(checkpoint_path) as f:
        cp = json.load(f)
    return load_kb_from_knowledge(cp.get("knowledge", {}))


def load_kb_from_knowledge(raw_kb: dict) -> dict:
    """Build typed KB objects from a raw knowledge dict (pipeline state).

    Accepts the knowledge dict directly — no checkpoint file needed.
    """
    instructions: list[InstructionEntry] = []
    registers: list[RegisterEntry] = []
    traits: dict[str, dict] = {}
    addressing_modes: list[AddressingModeEntry] = []
    register_file: RegisterFile | None = None
    flag_model: FlagModel | None = None

    for key, d in raw_kb.items():
        cat = d.get("category", "")

        if cat == "instruction" and d.get("status") != "rejected":
            d2 = dict(d)
            d2["category"] = KnowledgeCategory.INSTRUCTION
            if "fields" in d2:
                d2["fields"] = [FieldMapping(**f) for f in d2["fields"]]
            instructions.append(InstructionEntry(**d2))

        elif cat == "register" and d.get("status") != "rejected":
            d2 = dict(d)
            d2["category"] = KnowledgeCategory.REGISTER
            registers.append(RegisterEntry(**d2))

        elif cat == "trait" and d.get("status") != "rejected":
            traits[d.get("trait_type", key)] = d.get("value", {})

        elif cat == "addressing_mode" and d.get("status") != "rejected":
            d2 = dict(d)
            d2["category"] = KnowledgeCategory.ADDRESSING_MODE
            addressing_modes.append(AddressingModeEntry(**d2))

        elif cat == "register_file":
            register_file = RegisterFile(
                register_count=d.get("register_count", 0),
                encoding_width=d.get("encoding_width", 0),
                data_width=d.get("data_width"),
                registers=d.get("registers", []),
                max_encoding=d.get("max_encoding", 0),
                special_roles=d.get("special_roles", {}),
            )

        elif cat == "flag_model":
            flag_model = FlagModel(
                flags=d.get("flags", []),
                producers=d.get("producers", []),
                consumers=d.get("consumers", []),
            )

    endianness = traits.get("endianness", {}).get("endianness", "little")

    return {
        "instructions": sorted(instructions, key=lambda e: e.id),
        "registers": sorted(registers, key=lambda r: r.encoding),
        "register_file": register_file,
        "flag_model": flag_model,
        "traits": traits,
        "addressing_modes": addressing_modes,
        "endianness": endianness,
        "project_name": "recovered",
    }


# ---------------------------------------------------------------------------
# Bit position conversion
# ---------------------------------------------------------------------------


def _msb_to_lsb(pos_start: int, pos_end: int, total_bits: int) -> tuple[int, int]:
    """Convert MSB-first positions to SLEIGH LSB-first (low, high)."""
    sleigh_low = (total_bits - 1) - pos_end
    sleigh_high = (total_bits - 1) - pos_start
    return sleigh_low, sleigh_high


def _msb_to_word_pieces(
    pos_start: int,
    pos_end: int,
    instr_size_bits: int,
    word_size_bits: int,
) -> list[tuple[int, int, int]]:
    """Distribute a contiguous MSB-first field across per-word pieces.

    Given a field at MSB-first positions ``[pos_start, pos_end]`` (inclusive)
    in an instruction of ``instr_size_bits`` total bits, split into one or
    more per-word pieces. Each piece is ``(word_offset, lsb_low_in_word,
    lsb_high_in_word)`` — the bits within that word's local LSB-first
    numbering.

    Pieces are returned in LSB-first order across the field — the LSB-most
    piece (smallest LSB position in the instruction) comes first. This
    ordering matches SleighField.pieces convention from Commit X: piece 0
    is the LSB-most, the disassembly-action concatenation shifts later
    pieces up by the cumulative width of earlier pieces.

    Examples (word_size_bits = 16):
        pos_start=25, pos_end=25, instr_size_bits=32  →  [(0, 6, 6)]
        pos_start=0,  pos_end=15, instr_size_bits=32  →  [(1, 0, 15)]
        pos_start=0,  pos_end=31, instr_size_bits=48  →  [(1, 0, 15), (2, 0, 15)]

    Validation: pos_start ≤ pos_end, both in [0, instr_size_bits-1].
    instr_size_bits must be a multiple of word_size_bits.
    """
    if pos_start > pos_end:
        raise ValueError(
            f"pos_start ({pos_start}) must be <= pos_end ({pos_end})"
        )
    if pos_start < 0 or pos_end >= instr_size_bits:
        raise ValueError(
            f"field [{pos_start}, {pos_end}] out of range for "
            f"instr_size_bits={instr_size_bits}"
        )
    if instr_size_bits % word_size_bits != 0:
        raise ValueError(
            f"instr_size_bits ({instr_size_bits}) is not a multiple of "
            f"word_size_bits ({word_size_bits})"
        )

    # Convert MSB-first positions to instruction-wide LSB-first
    lsb_low = (instr_size_bits - 1) - pos_end
    lsb_high = (instr_size_bits - 1) - pos_start

    word_low = lsb_low // word_size_bits
    word_high = lsb_high // word_size_bits

    pieces: list[tuple[int, int, int]] = []
    for word in range(word_low, word_high + 1):
        word_lsb_start = word * word_size_bits
        word_lsb_end = word_lsb_start + word_size_bits - 1
        piece_low = max(lsb_low, word_lsb_start) - word_lsb_start
        piece_high = min(lsb_high, word_lsb_end) - word_lsb_start
        pieces.append((word, piece_low, piece_high))
    return pieces


def _flatten_to_per_word_pieces(
    fm,
    instr_size_bits: int,
    word_size_bits: int,
) -> list[tuple[int, int, int]]:
    """Convert a FieldMapping to per-word pieces in LSB-first operand order.

    For single-piece FieldMappings (``fm.pieces`` is None or has one
    entry), this is exactly ``_msb_to_word_pieces(pos_start, pos_end, ...)``
    and behavior is identical to pre-multi-piece-FieldMapping callers.

    For multi-architectural-piece FieldMappings (BI's cross-word IMM
    discovery), each architectural piece is split per-word individually
    and the results are concatenated in the architectural LSB-first
    order (``fm.pieces[0]`` first — that's the LSB chunk of the operand
    value). Each architectural piece's own per-word pieces are already
    LSB-first by ``_msb_to_word_pieces``'s contract, so the flattened
    list is overall LSB-first in the operand value.

    Returns a list of ``(word_offset, lsb_low_in_word, lsb_high_in_word)``.
    """
    arch_pieces = fm.pieces if (fm.pieces and len(fm.pieces) > 1) else [(fm.pos_start, fm.pos_end)]
    out: list[tuple[int, int, int]] = []
    for ap_start, ap_end in arch_pieces:
        out.extend(
            _msb_to_word_pieces(ap_start, ap_end, instr_size_bits, word_size_bits)
        )
    return out


def _instr_word_count(instr_size_bytes: int, word_size_bytes: int) -> int:
    """Number of words this instruction occupies."""
    if instr_size_bytes % word_size_bytes != 0:
        raise ValueError(
            f"instr_size ({instr_size_bytes}) not a multiple of "
            f"word_size ({word_size_bytes})"
        )
    return instr_size_bytes // word_size_bytes


def _word_size_bits_from_kb(kb: dict, instructions: list[InstructionEntry]) -> int:
    """Determine the architecture's word size (in bits) for token decomposition.

    Prefers the trait:length_encoding produced by bootstrap; falls back to
    a sample-weighted GCD of observed instruction sizes when the trait
    isn't available (older checkpoints, synthetic test KBs). Singleton
    sizes (count == 1) are treated as parser artifacts and dropped from
    the GCD — they otherwise destroy the word-size signal (e.g. a single
    5-byte parse error in a 4-byte MIPS run yields GCD(4,5) = 1).
    """
    traits = kb.get("traits") or {}
    le = traits.get("length_encoding")
    if le and "word_size" in le:
        return le["word_size"] * 8

    counts: dict[int, int] = {}
    for i in instructions:
        counts[i.size] = counts.get(i.size, 0) + 1
    if not counts:
        return 8
    significant = sorted(s for s, n in counts.items() if n > 1)
    if not significant:
        significant = sorted(counts)
    word_bytes = reduce(gcd, significant) if len(significant) > 1 else significant[0]
    return word_bytes * 8


# ---------------------------------------------------------------------------
# Token and field analysis
# ---------------------------------------------------------------------------


def analyze_fields(instructions: list[InstructionEntry], token_width: int) -> list[SleighField]:
    """Build unique SLEIGH fields from all instructions of a given token width.

    Fields are keyed on (low, high, bank): the same bit range in
    different banks (e.g. `rd` at bits 11..15 as GPR vs FPU) produces
    distinct SleighFields so each can get its own `attach variables`.
    """
    entries = [e for e in instructions if e.size * 8 == token_width]

    range_info: dict[tuple[int, int, str | None], dict] = {}

    for entry in entries:
        for fm in entry.fields:
            sl, sh = _msb_to_lsb(fm.pos_start, fm.pos_end, token_width)
            bank = getattr(fm, "bank", None)
            key = (sl, sh, bank)
            if key not in range_info:
                range_info[key] = {
                    "placeholders": [],
                    "placeholder_counts": defaultdict(int),
                    "value_mappings": [],
                    "is_signed": False,
                }
            info = range_info[key]
            info["placeholder_counts"][fm.name] += 1
            if fm.name not in info["placeholders"]:
                info["placeholders"].append(fm.name)
            if fm.value_mapping and fm.value_mapping not in info["value_mappings"]:
                info["value_mappings"].append(fm.value_mapping)
            # Match "twos_complement" plus composable suffixes like
            # "pc_relative_start_twos_complement" or
            # "pc_relative_next_shift_2_twos_complement" emitted by the
            # bit_interpreter's _compose_mode.
            if (fm.encoding_type or "").endswith("twos_complement"):
                info["is_signed"] = True
            if fm.name.upper().startswith("SIMM"):
                info["is_signed"] = True

        for key in range_info:
            counts = range_info[key]["placeholder_counts"]
            range_info[key]["placeholders"] = sorted(
                range_info[key]["placeholders"],
                key=lambda p: -counts[p],
            )

    # Precompute how many distinct banks share each (sl, sh) range — used
    # to disambiguate field names when multiple banks land at identical bits.
    banks_per_range: dict[tuple[int, int], set[str | None]] = defaultdict(set)
    for (sl, sh, bank) in range_info:
        banks_per_range[(sl, sh)].add(bank)

    fields: list[SleighField] = []
    used_names: set[str] = set()
    for (sl, sh, bank), info in sorted(
        range_info.items(),
        key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or ""),
    ):
        has_regs = bool(info["value_mappings"])
        name = _pick_field_name(info["placeholders"], sl, sh, has_regs)
        # Multi-bank collision at the same (sl, sh): suffix with bank label.
        if bank is not None and len(banks_per_range[(sl, sh)]) > 1:
            name = f"{name}_{bank}"
        if name in used_names:
            name = f"{name}{sl:02d}{sh:02d}"
        used_names.add(name)
        fields.append(SleighField(
            name=name, low=sl, high=sh,
            width=sh - sl + 1,
            signed=info["is_signed"],
            is_opcode=False,
            is_register=has_regs,
            placeholders=info["placeholders"],
            value_mappings=info["value_mappings"],
            bank=bank,
        ))

    # Collect opcode fields not covered by FieldMappings
    existing_ranges = {(f.low, f.high) for f in fields}
    opcode_fields: dict[tuple[int, int], str] = {}

    for entry in entries:
        mask = entry.opcode_mask
        field_positions = set()
        for fm in entry.fields:
            for pos in range(fm.pos_start, fm.pos_end + 1):
                field_positions.add(pos)

        i = 0
        while i < len(mask):
            if mask[i] != "x" and i not in field_positions:
                start = i
                while i < len(mask) and mask[i] != "x" and i not in field_positions:
                    i += 1
                end = i - 1
                sl, sh = _msb_to_lsb(start, end, token_width)
                if (sl, sh) not in existing_ranges and (sl, sh) not in opcode_fields:
                    opcode_fields[(sl, sh)] = f"op{sl:02d}{sh:02d}"
            else:
                i += 1

    for (sl, sh), name in sorted(opcode_fields.items()):
        fields.append(SleighField(
            name=name, low=sl, high=sh,
            width=sh - sl + 1,
            signed=False, is_opcode=True, is_register=False,
            placeholders=[], value_mappings=[],
        ))

    fields.sort(key=lambda f: (f.low, f.high))
    return fields


def analyze_fields_per_word(
    instructions: list[InstructionEntry],
    word_offset: int,
    word_size_bits: int,
) -> list[SleighField]:
    """Build SleighFields for the per-word token at ``word_offset``.

    Iterates all instructions of all sizes; for each FieldMapping, uses
    ``_msb_to_word_pieces`` to determine which word(s) the field's bits
    live in. Pieces in the target word are accumulated into per-word
    SleighFields with deduplication by (lsb_in_word_low, lsb_in_word_high,
    bank, piece_role).

    For multi-piece fields (cross-word in the architectural sense), the
    piece in this word gets a ``_p<idx>`` suffix where idx is the
    field-relative piece index. Single-word fields keep their name as-is.

    Also collects opcode-only bits (fixed by opcode_mask but not covered
    by FieldMappings) and emits them as ``op<low><high>`` fields.
    """
    range_info: dict[tuple[int, int, str | None, tuple | None], dict] = {}

    for entry in instructions:
        instr_size_bits = entry.size * 8
        # Skip instructions whose size doesn't reach this word.
        if (word_offset + 1) * word_size_bits > instr_size_bits:
            continue

        for fm in entry.fields:
            try:
                pieces = _flatten_to_per_word_pieces(
                    fm, instr_size_bits, word_size_bits,
                )
            except ValueError:
                continue
            # Find this field's piece(s) in the target word. A field may
            # contribute more than one piece to the same word when the
            # operand has an intra-word gap (pi32v2-style 2-byte IMMs
            # whose mantissa is split around a sign/discriminator bit).
            in_word = [
                (idx, lo, hi)
                for idx, (w, lo, hi) in enumerate(pieces)
                if w == word_offset
            ]
            if not in_word:
                continue

            bank = getattr(fm, "bank", None)
            is_multi = len(pieces) > 1
            for target_idx, sl, sh in in_word:
                piece_role = (target_idx, len(pieces)) if is_multi else None
                key = (sl, sh, bank, piece_role)
                if key not in range_info:
                    range_info[key] = {
                        "placeholders": [],
                        "placeholder_counts": defaultdict(int),
                        "value_mappings": [],
                        "is_signed": False,
                        "piece_role": piece_role,
                    }
                info = range_info[key]
                info["placeholder_counts"][fm.name] += 1
                if fm.name not in info["placeholders"]:
                    info["placeholders"].append(fm.name)
                if fm.value_mapping and fm.value_mapping not in info["value_mappings"]:
                    info["value_mappings"].append(fm.value_mapping)
                if (fm.encoding_type or "").endswith("twos_complement"):
                    info["is_signed"] = True
                if fm.name.upper().startswith("SIMM"):
                    info["is_signed"] = True

    for key in range_info:
        counts = range_info[key]["placeholder_counts"]
        range_info[key]["placeholders"] = sorted(
            range_info[key]["placeholders"],
            key=lambda p: -counts[p],
        )

    # Banks-per-range used for name disambiguation when multiple banks
    # share the same (sl, sh) within this word.
    banks_per_range: dict[tuple[int, int], set[str | None]] = defaultdict(set)
    for (sl, sh, bank, _) in range_info:
        banks_per_range[(sl, sh)].add(bank)

    fields: list[SleighField] = []
    used_names: set[str] = set()
    for (sl, sh, bank, piece_role), info in sorted(
        range_info.items(),
        key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or "", kv[0][3] or ()),
    ):
        has_regs = bool(info["value_mappings"])
        if piece_role is None:
            # Single-piece: positional naming as in analyze_fields.
            name = _pick_field_name(info["placeholders"], sl, sh, has_regs)
        else:
            # Multi-piece: derive a stable base independent of (sl, sh) so
            # all pieces of the same logical operand share a base, and the
            # constructor can reconstruct `<base> = (<base>_p1 << w0) | <base>_p0`.
            name = _pick_stable_base(info["placeholders"], has_regs)
        if bank is not None and len(banks_per_range[(sl, sh)]) > 1:
            name = f"{name}_{bank}"
        if piece_role is not None:
            name = f"{name}_p{piece_role[0]}"
        if name in used_names:
            name = f"{name}{sl:02d}{sh:02d}"
        used_names.add(name)
        fields.append(SleighField(
            name=name, low=sl, high=sh,
            width=sh - sl + 1,
            signed=info["is_signed"],
            is_opcode=False,
            is_register=has_regs,
            placeholders=info["placeholders"],
            value_mappings=info["value_mappings"],
            bank=bank,
            piece_role=piece_role,
        ))

    # Opcode-only fields: bits fixed by opcode_mask but NOT covered by any
    # FieldMapping. Collected per-word so per-word tokens can declare the
    # opcode constants their constructors will reference.
    existing_ranges = {(f.low, f.high) for f in fields}
    opcode_fields: dict[tuple[int, int], str] = {}

    for entry in instructions:
        instr_size_bits = entry.size * 8
        if (word_offset + 1) * word_size_bits > instr_size_bits:
            continue
        mask = entry.opcode_mask
        field_positions: set[int] = set()
        for fm in entry.fields:
            for pos in range(fm.pos_start, fm.pos_end + 1):
                field_positions.add(pos)
        i = 0
        while i < len(mask):
            if mask[i] != "x" and i not in field_positions:
                start = i
                while i < len(mask) and mask[i] != "x" and i not in field_positions:
                    i += 1
                end = i - 1
                try:
                    op_pieces = _msb_to_word_pieces(
                        start, end, instr_size_bits, word_size_bits,
                    )
                except ValueError:
                    continue
                for w, op_low, op_high in op_pieces:
                    if w != word_offset:
                        continue
                    if (op_low, op_high) not in existing_ranges and \
                            (op_low, op_high) not in opcode_fields:
                        opcode_fields[(op_low, op_high)] = f"op{op_low:02d}{op_high:02d}"
            else:
                i += 1

    for (sl, sh), name in sorted(opcode_fields.items()):
        fields.append(SleighField(
            name=name, low=sl, high=sh,
            width=sh - sl + 1,
            signed=False, is_opcode=True, is_register=False,
            placeholders=[], value_mappings=[],
        ))

    fields.sort(key=lambda f: (f.low, f.high))
    return fields


def _pick_stable_base(placeholders: list[str], has_regs: bool) -> str:
    """Position-independent name for multi-piece field reassembly.

    Returns a base that's identical across all pieces of the same logical
    operand, so the constructor can pair `<base>_p0`, `<base>_p1`, ... and
    emit a disassembly action that reconstructs `<base>`.

    Falls back to a generic identifier when there's no usable placeholder.
    """
    if not placeholders:
        return "reg" if has_regs else "imm"
    first = placeholders[0].upper()
    if has_regs or first.startswith("REG"):
        if first in ("REG1", "RD"):
            return "rd"
        if first in ("REG2", "RS", "RN"):
            return "rs"
        if first in ("REG3", "RT", "RM"):
            return "rt"
        return first.lower()
    if first.startswith("SIMM"):
        return first.lower()
    if first.startswith("IMM") or first.startswith("NUM"):
        return first.lower()
    if first.startswith("ADDR") or first.startswith("LABEL"):
        return first.lower()
    return first.lower()


def _pick_field_name(placeholders: list[str], sl: int, sh: int, has_regs: bool) -> str:
    """Choose a SLEIGH field name from placeholder names."""
    if not placeholders:
        return f"op{sl:02d}{sh:02d}" if not has_regs else f"reg{sl:02d}{sh:02d}"

    first = placeholders[0].upper()

    if has_regs or first.startswith("REG"):
        if first in ("REG1", "RD"):
            return "rd"
        if first in ("REG2", "RS", "RN"):
            return "rs"
        if first in ("REG3", "RT", "RM"):
            return "rt"
        if first.startswith("COND"):
            return f"cond{sl:02d}{sh:02d}"
        return f"reg{sl:02d}{sh:02d}"

    if first.startswith("SIMM"):
        return f"simm{sl:02d}{sh:02d}"
    if first.startswith("IMM") or first.startswith("NUM"):
        return f"imm{sl:02d}{sh:02d}"
    if first.startswith("ADDR") or first.startswith("LABEL"):
        return f"addr{sl:02d}{sh:02d}"

    return f"f{sl:02d}{sh:02d}"


def _deduplicate_field_names(all_fields_by_word: dict[int, list[SleighField]]) -> None:
    """Ensure field names are globally unique across all per-word tokens."""
    if len(all_fields_by_word) <= 1:
        return

    name_locations: dict[str, list[tuple[int, SleighField]]] = {}
    for wo, fields in all_fields_by_word.items():
        for f in fields:
            name_locations.setdefault(f.name, []).append((wo, f))

    for name, locations in name_locations.items():
        if len(locations) <= 1:
            continue
        for wo, f in locations:
            f.name = f"{name}_w{wo}"


def _infer_addr_size(
    register_file: RegisterFile | None,
    instructions: list[InstructionEntry],
) -> int:
    """Infer address space size in bytes from KB data."""
    if register_file and register_file.data_width:
        return register_file.data_width // 8

    max_instr_size = max((i.size for i in instructions), default=4)
    if register_file and register_file.encoding_width:
        if register_file.encoding_width <= 5 and max_instr_size <= 6:
            return 4
    if max_instr_size <= 4:
        return 4
    return 8


def _role_name_overrides(
    registers: list[RegisterEntry],
    register_file: RegisterFile | None,
) -> dict[str, str]:
    """Build `{canonical_reg_name: role_name}` for non-PC special roles.

    Used by `_build_register_list` to substitute the role name in place
    of the canonical register name when emitting the primary register
    list — e.g. `r13` becomes `sp` everywhere it appears as a SLEIGH
    symbol (token attaches, p-code references, displays). Matches the
    convention used by stock Ghidra specs (ARM, MIPS, etc.) where the
    register is named by its role in the .slaspec, not by an alias.

    SLEIGH rejects overlapping `(offset, size)` varnode declarations,
    so we can't emit `r13` AND `sp` as separate registers — must pick
    one. The role name wins because LLM-authored p-code uses role
    names (per the semantic hints we feed it).

    PC is excluded: it has its own emission path and traditionally
    keeps its canonical name regardless.

    Two sources, unioned (role-from-register-file wins on dups):
    `register_file.special_roles` and individual `RegisterEntry.role`.
    """
    out: dict[str, str] = {}
    sources: list[tuple[str, str]] = []  # (role, canonical_reg_name)

    if register_file and register_file.special_roles:
        for role, reg_id in register_file.special_roles.items():
            if role.lower() == "pc":
                continue
            reg_name = reg_id.split(":")[-1] if ":" in reg_id else reg_id
            sources.append((role, reg_name))

    for r in registers:
        if not r.role or r.role.lower() in ("gpr", "pc"):
            continue
        sources.append((r.role, r.name))

    seen_roles: set[str] = set()
    for role, reg_name in sources:
        if role in seen_roles:
            continue
        seen_roles.add(role)
        # First binding wins for a given canonical name — defensive
        # against a register having multiple conflicting roles.
        out.setdefault(reg_name, role)
    return out


def _build_register_list(
    registers: list[RegisterEntry],
    register_file: RegisterFile | None,
) -> tuple[list[str], int, str | None]:
    """Build deduplicated register name list, pad size, and PC register name.

    Special non-PC roles (sp, lr, fp, zero, ...) override the canonical
    register name in the emitted list. SLEIGH rejects overlapping
    `(offset, size)` varnode declarations, so we cannot emit both `r13`
    and `sp` as separate registers — must pick one. We pick the role
    name, matching stock Ghidra spec convention (ARM, MIPS, …). The KB
    keeps the canonical name unchanged; only the SLEIGH emission swaps.
    """
    by_encoding: dict[int, RegisterEntry] = {}
    for r in registers:
        existing = by_encoding.get(r.encoding)
        if existing is None or r.confidence > existing.confidence:
            by_encoding[r.encoding] = r

    if register_file:
        pad_to = 2 ** register_file.encoding_width
    else:
        max_enc = max((r.encoding for r in registers), default=0)
        pad_to = max(16, max_enc + 2)

    role_overrides = _role_name_overrides(registers, register_file)

    reg_names = []
    for i in range(pad_to):
        r = by_encoding.get(i)
        # Synthetic name for unmapped encodings — "_" in SLEIGH means
        # "skip", which makes any instruction using that encoding invalid.
        if r is None:
            reg_names.append(f"_r{i}")
        else:
            reg_names.append(role_overrides.get(r.name, r.name))

    pc_reg_name = None
    if register_file and register_file.special_roles:
        for role, reg_id in register_file.special_roles.items():
            if role.lower() == "pc":
                pc_reg_name = reg_id.split(":")[-1] if ":" in reg_id else reg_id
                break

    if not pc_reg_name:
        for r in registers:
            if r.role == "pc":
                pc_reg_name = r.name
                break

    return reg_names, pad_to, pc_reg_name


# ---------------------------------------------------------------------------
# Attach statement generation
# ---------------------------------------------------------------------------


def build_attaches(
    fields: list[SleighField],
    registers: list[RegisterEntry],
) -> list[str]:
    """Generate attach statements from field value_mappings.

    Groups by (width, bank) so each register bank gets its own attach
    statement referencing bank-local varnodes. Single-bank ISAs have
    bank=None for every field and collapse to the original by-width grouping.
    """
    # Apply role-name overrides so that attaches reference the same
    # varnode names emitted by `_build_register_list` (e.g. `sp`, not
    # `r13`). SLEIGH rejects attaches that reference undeclared
    # varnodes — without this remap, swapping `r13`→`sp` in the primary
    # list breaks attach resolution.
    role_overrides = _role_name_overrides(registers, None)
    # The register_file is not threaded in here; KB-side roles on
    # individual RegisterEntry are sufficient — _role_name_overrides
    # unions both sources and we keep parity with how
    # `_build_register_list` constructs the names.

    groups: dict[tuple[int, str | None], dict] = {}

    for f in fields:
        if not f.is_register or not f.value_mappings:
            continue
        key = (f.width, f.bank)
        if key not in groups:
            groups[key] = {"field_names": set(), "merged": {}}
        group = groups[key]
        group["field_names"].add(f.name)
        for vm in f.value_mappings:
            for reg_name, encoding in vm.items():
                if isinstance(encoding, int) and encoding not in group["merged"]:
                    # Substitute canonical→role name to match the
                    # primary register list.
                    group["merged"][encoding] = role_overrides.get(reg_name, reg_name)

    lines = []
    for (width, bank), group in sorted(
        groups.items(),
        key=lambda kv: (kv[0][0], kv[0][1] or ""),
    ):
        merged = group["merged"]
        field_names = sorted(group["field_names"])
        if not merged:
            continue

        pad_size = 2 ** width
        pad_prefix = f"_{bank}_r" if bank else "_r"
        values: list[str] = []
        is_pad: list[bool] = []
        for i in range(pad_size):
            if i in merged:
                values.append(merged[i])
                is_pad.append(False)
            else:
                values.append(f"{pad_prefix}{i}")
                is_pad.append(True)

        non_placeholder = [v for v, p in zip(values, is_pad) if not p]
        if not non_placeholder:
            continue

        field_str = " ".join(field_names)

        all_numeric = all(
            isinstance(v, (int, float)) or (isinstance(v, str) and v.replace("-", "").isdigit())
            for v in non_placeholder
        )

        if all_numeric:
            val_str = " ".join(str(v) for v in values)
            lines.append(f"attach values [ {field_str} ]")
            lines.append(f"    [ {val_str} ];")
        else:
            has_digit = any(c.isdigit() for v in non_placeholder for c in v)
            if has_digit:
                val_str = " ".join(str(v) for v in values)
                lines.append(f"attach variables [ {field_str} ]")
                lines.append(f"    [ {val_str} ];")
            else:
                quoted = [
                    f'"{v}"' if not pad else "_"
                    for v, pad in zip(values, is_pad)
                ]
                val_str = " ".join(quoted)
                lines.append(f"attach names [ {field_str} ]")
                lines.append(f"    [ {val_str} ];")
        lines.append("")

    return lines


def _collect_attach_placeholders(
    fields_by_width: dict[int, list["SleighField"]],
) -> dict[str | None, set[str]]:
    """Collect placeholder varnode names that build_attaches() will emit.

    Mirrors the pad-name logic in build_attaches: for each (field_width,
    bank) group with value_mappings, pad to 2**width and name unobserved
    slots `_{bank}_rN` (or `_rN` in single-bank mode).

    Register declarations elsewhere pad to 2**bank.encoding_width, which
    can be *wider* than an individual field's width — e.g. a 3-bit
    sub-field sharing a 5-bit GPR bank. In that case the attach's slot
    names (e.g. `_a0_r4`) do not appear in the bank's declaration list
    (which holds real register names at those encodings), and SLEIGH
    rejects the spec with "is not a varnode symbol". Returning this map
    lets the declaration emitter fold missing names into the bank's
    `define register` list.

    Key `None` is used for single-bank ISAs (matches SleighField.bank).
    """
    groups: dict[tuple[int, str | None], dict[int, str]] = {}
    for fields in fields_by_width.values():
        for f in fields:
            if not f.is_register or not f.value_mappings:
                continue
            key = (f.width, f.bank)
            merged = groups.setdefault(key, {})
            for vm in f.value_mappings:
                for reg_name, encoding in vm.items():
                    if isinstance(encoding, int) and encoding not in merged:
                        merged[encoding] = reg_name

    placeholders: dict[str | None, set[str]] = defaultdict(set)
    for (width, bank), merged in groups.items():
        pad_size = 2 ** width
        prefix = f"_{bank}_r" if bank else "_r"
        for i in range(pad_size):
            if i not in merged:
                placeholders[bank].add(f"{prefix}{i}")
    return placeholders


# ---------------------------------------------------------------------------
# Constructor building
# ---------------------------------------------------------------------------


def _build_field_map_per_word(
    instr: InstructionEntry,
    fields_by_word: dict[int, list[SleighField]],
    word_size_bits: int,
) -> tuple[dict[str, str], dict[str, list[tuple[int, str, int]]]]:
    """Map each FieldMapping placeholder to its SLEIGH field name (per-word).

    Returns (placeholder_to_name, multi_piece_info):
      - placeholder_to_name: FieldMapping.name → display name (logical operand
        name for multi-piece, raw SleighField name for single-piece).
      - multi_piece_info: logical_name → list of (word_offset, piece_name,
        piece_width) tuples in LSB-first order, for each multi-piece field.
        Used by build_constructor to emit the disassembly action.
    """
    instr_size_bits = instr.size * 8
    result: dict[str, str] = {}
    multi_piece_info: dict[str, list[tuple[int, str, int]]] = {}

    for fm in instr.fields:
        try:
            pieces = _flatten_to_per_word_pieces(
                fm, instr_size_bits, word_size_bits,
            )
        except ValueError:
            result[fm.name] = fm.name.lower()
            continue
        bank = getattr(fm, "bank", None)
        is_multi = len(pieces) > 1

        if not is_multi:
            wo, sl, sh = pieces[0]
            fields = fields_by_word.get(wo, [])
            matched = None
            for f in fields:
                if f.low == sl and f.high == sh and f.bank == bank:
                    matched = f
                    break
            if matched is None:
                for f in fields:
                    if f.low == sl and f.high == sh:
                        matched = f
                        break
            result[fm.name] = matched.name if matched else fm.name.lower()
            continue

        # Multi-piece: locate one SleighField per piece using piece_role
        # metadata (idx, total_pieces). The logical name is derived from
        # the placeholder consistently across pieces (we use the
        # FieldMapping's name lowercased as the action-block-local
        # symbol — it doesn't need to match any global SLEIGH symbol).
        piece_records: list[tuple[int, str, int]] = []
        all_resolved = True
        n_pieces = len(pieces)
        for idx, (wo, sl, sh) in enumerate(pieces):
            fields = fields_by_word.get(wo, [])
            target_role = (idx, n_pieces)
            matched = None
            for f in fields:
                if (f.low == sl and f.high == sh and f.bank == bank
                        and f.piece_role == target_role):
                    matched = f
                    break
            if matched is None:
                for f in fields:
                    if (f.low == sl and f.high == sh
                            and f.piece_role == target_role):
                        matched = f
                        break
            if matched is None:
                all_resolved = False
                break
            piece_records.append((wo, matched.name, matched.width))

        if not all_resolved:
            result[fm.name] = fm.name.lower()
            continue

        # Action-block-local logical name: lowercased placeholder. Must
        # be unique across the constructor (different pieces of the same
        # logical operand get the same logical name; different operands
        # get different names by virtue of having different placeholders).
        logical_name = fm.name.lower()
        result[fm.name] = logical_name
        if logical_name not in multi_piece_info:
            multi_piece_info[logical_name] = piece_records

    return result, multi_piece_info


def _build_constraints_per_word(
    instr: InstructionEntry,
    fields_by_word: dict[int, list[SleighField]],
    word_size_bits: int,
) -> dict[int, list[tuple[str, int]]]:
    """Extract fixed-bit constraints, grouped per word.

    Each contiguous opcode bit-run is split into per-word pieces; each
    piece becomes a (field_name, value) constraint in its word.
    """
    instr_size_bits = instr.size * 8
    n_words = _instr_word_count(instr.size, word_size_bits // 8)
    mask = instr.opcode_mask
    value_str = instr.opcode_value

    field_positions: set[int] = set()
    for fm in instr.fields:
        for pos in range(fm.pos_start, fm.pos_end + 1):
            field_positions.add(pos)

    word_constraints: dict[int, list[tuple[str, int]]] = {
        w: [] for w in range(n_words)
    }

    i = 0
    while i < len(mask):
        if mask[i] != "x" and i not in field_positions:
            start = i
            while i < len(mask) and mask[i] != "x" and i not in field_positions:
                i += 1
            end = i - 1
            try:
                op_pieces = _msb_to_word_pieces(
                    start, end, instr_size_bits, word_size_bits,
                )
            except ValueError:
                continue
            for wo, sl, sh in op_pieces:
                # Convert per-word LSB range back to instr-MSB range to
                # slice the matching value bits. Mirror _msb_to_word_pieces:
                # word W spans LSB-in-instr [W*word_size, W*word_size+word_size-1].
                lsb_instr_low = wo * word_size_bits + sl
                lsb_instr_high = wo * word_size_bits + sh
                instr_msb_low = (instr_size_bits - 1) - lsb_instr_high
                instr_msb_high = (instr_size_bits - 1) - lsb_instr_low
                bits_str = value_str[instr_msb_low:instr_msb_high + 1].replace("x", "0")
                if not bits_str:
                    continue
                value = int(bits_str, 2)

                fname = f"op{sl:02d}{sh:02d}"
                for f in fields_by_word.get(wo, []):
                    if f.low == sl and f.high == sh:
                        fname = f.name
                        break
                word_constraints[wo].append((fname, value))
        else:
            i += 1

    return word_constraints


def _build_field_map(
    instr: InstructionEntry, fields: list[SleighField], token_width: int,
) -> dict[str, str]:
    """Map each FieldMapping placeholder to its SLEIGH field name.

    Single-token (per-instruction-width) variant kept for the
    sleigh_generator agent's prompt-building code, which constructs a
    flat field list per instruction. New per-word callers should use
    ``_build_field_map_per_word``.
    """
    result = {}
    for fm in instr.fields:
        sl, sh = _msb_to_lsb(fm.pos_start, fm.pos_end, token_width)
        bank = getattr(fm, "bank", None)
        matched = None
        for f in fields:
            if f.low == sl and f.high == sh and f.bank == bank:
                matched = f
                break
        if matched is None:
            for f in fields:
                if f.low == sl and f.high == sh:
                    matched = f
                    break
        if matched is not None:
            result[fm.name] = matched.name
        else:
            result[fm.name] = fm.name.lower()
    return result


_SLEIGH_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _safe_mnemonic(mnemonic: str | None, text_pattern: str, instr_id: str | None) -> str:
    """Resolve a SLEIGH-legal mnemonic identifier for a constructor.

    Priority:
      1. The KM-provided `mnemonic` if it parses as a SLEIGH identifier.
      2. The first whitespace-delimited token of `text_pattern`, *if* it's
         a clean identifier (i.e. no `{}` placeholders, no `[]`, no
         operators). This catches the common case where the KM left
         `mnemonic` unset but the disassembly text starts with the
         literal mnemonic (e.g. `"add r0, r1, r2"`).
      3. `unk_<sanitized_id>` derived from the instruction id — keeps
         the constructor in the spec so the opcode pattern is still
         recognized by the disassembler, but with a generated mnemonic
         that won't collide with any real one. SLEIGH compiles it
         cleanly.

    Returns a string that always passes ``_SLEIGH_IDENT_RE``.
    """
    if mnemonic and _SLEIGH_IDENT_RE.match(mnemonic):
        return mnemonic
    if text_pattern:
        first = text_pattern.split()[0]
        # `.strip("{}")` only chips outer braces — won't rescue strings
        # like `[{REG1}+{IMM1}]`. The identifier check below rejects
        # those anyway.
        first_clean = first.strip("{}")
        if _SLEIGH_IDENT_RE.match(first_clean):
            return first_clean
    if instr_id:
        # Sanitize: keep [A-Za-z0-9_], replace anything else with `_`.
        safe = re.sub(r"[^A-Za-z0-9_]", "_", instr_id)
        # Ensure leading char is a letter (SLEIGH identifier rule).
        if not safe or not safe[0].isalpha():
            safe = f"i_{safe}"
        return f"unk_{safe}"
    return "unk"


def _build_display(
    mnemonic: str | None,
    text_pattern: str,
    field_map: dict[str, str],
    fields: list[SleighField],
    subtable_names: set[str] | None = None,
    instr_id: str | None = None,
) -> str:
    """Build SLEIGH display section from mnemonic + placeholder order."""
    mnem = _safe_mnemonic(mnemonic, text_pattern, instr_id)

    placeholders_in_order = re.findall(r'\{(\w+)\}', text_pattern)

    field_is_reg = {f.name: f.is_register for f in fields}
    if subtable_names:
        for name in subtable_names:
            field_is_reg[name] = True

    operands = []
    seen = set()
    for ph in placeholders_in_order:
        sleigh_name = field_map.get(ph)
        if not sleigh_name or sleigh_name in seen:
            continue
        seen.add(sleigh_name)

        is_reg = field_is_reg.get(sleigh_name, False)
        if is_reg:
            operands.append(sleigh_name)
        else:
            operands.append(f"#{sleigh_name}")

    if operands:
        return f"{mnem} {', '.join(operands)}"
    return mnem


def _zero_fold_field_names(
    fields: list[SleighField],
    registers: list[RegisterEntry],
    register_file: RegisterFile | None,
) -> tuple[list[str], int | None]:
    """Identify register-fields that should get a zero-fold sub-constructor.

    Returns (ordered list of qualifying field names, zero register encoding)
    or ([], None) when no zero role is identified or no fields qualify.

    A field qualifies when:
      - role="zero" is set on some register in special_roles, AND
      - the field's bank matches that register's bank (or both are None for
        single-bank ISAs), AND
      - the field's value_mappings reference the zero register's name at
        its encoding.

    Order: (low, high, bank, name) — matches build_attaches for stable diffs.
    """
    if register_file is None or not register_file.special_roles:
        return [], None
    zero_id = register_file.special_roles.get("zero")
    if not zero_id:
        return [], None
    zero_reg = next((r for r in registers if r.id == zero_id), None)
    if zero_reg is None:
        return [], None

    qualifying: list[str] = []
    seen: set[str] = set()
    for f in sorted(
        (g for g in fields if g.is_register and g.value_mappings),
        key=lambda g: (g.low, g.high, g.bank or "", g.name),
    ):
        if f.bank is not None and f.bank != zero_reg.file:
            continue
        if not any(
            vm.get(zero_reg.name) == zero_reg.encoding for vm in f.value_mappings
        ):
            continue
        if f.name in seen:
            continue
        seen.add(f.name)
        qualifying.append(f.name)
    return qualifying, zero_reg.encoding


def build_zero_fold_subconstructors(
    fields: list[SleighField],
    registers: list[RegisterEntry],
    register_file: RegisterFile | None,
    reg_size: int,
) -> list[str]:
    """Emit `<field>_src` sub-constructors that fold the zero register to literal 0.

    Mirrors the stock SLEIGH idiom (e.g. mips.sinc's RSsrc/RTsrc/RDsrc):
    a two-case sub-constructor where the more-constrained pattern wins
    when the field decodes to the zero register's encoding, exporting a
    literal 0 instead of the varnode. Constructor bodies that read from
    these fields then see a constant in the p-code stream, and the
    decompiler's standard arithmetic simplifier folds it away — no
    register-tracking needed.

    Emits nothing when:
      - no register has role="zero" in special_roles, or
      - the zero register has no qualifying register-fields (none of the
        field value_mappings reference its name + encoding).

    Returns one or more SLEIGH definition lines per qualifying field, plus
    blank-line separators. Empty list means "no folding applicable" — caller
    should not emit the section header.
    """
    qualifying, zero_enc = _zero_fold_field_names(fields, registers, register_file)
    if not qualifying or zero_enc is None:
        return []

    lines: list[str] = []
    for fname in qualifying:
        sub = f"{fname}_src"
        lines.append(f"{sub}: {fname} is {fname} {{ export {fname}; }}")
        lines.append(
            f"{sub}: {fname} is {fname} & {fname}={zero_enc} "
            f"{{ export 0:{reg_size}; }}"
        )
        lines.append("")
    return lines


def _action_from_fragment(instr: InstructionEntry) -> str | None:
    """Phase 6 v2: emit a SLEIGH disassembly-action expression that
    reconstructs the immediate from the legacy `IMM*` field, using the
    information encoded in the recovered Solution attached via
    `instr.sleigh_fragment`.

    Returns a `local var = expr; ... result = expr;` string suitable
    for splicing into a constructor's `[ ... ]` block, or None when
    the fragment's f-function is identity (no action needed) or any
    other shape this helper doesn't yet handle.

    Currently supports: `MantissaShift_K` (the pi32v2 modified-imm
    encoding). Other non-linear shapes return None — the v1 comment
    block still surfaces them for inspection.
    """
    frag = getattr(instr, "sleigh_fragment", None)
    if not frag:
        return None
    # Find the IMM FieldMapping that carries the Solution; that's the
    # one we'll reconstruct against.
    imm_field = next(
        (f for f in instr.fields
         if f.name.startswith("IMM") and f.solution is not None),
        None,
    )
    if imm_field is None:
        return None
    sol = imm_field.solution
    f_name = sol.get("f_name", "")
    if not f_name.startswith("MantissaShift_"):
        return None
    try:
        K = int(f_name.split("_", 1)[1])
    except (ValueError, IndexError):
        return None

    # Mantissa bits (LSB-first instruction positions) come from
    # solution.E weight-1 rows; shr bits from solution.E_extra["shr"].
    def _bits_used(rows: list[int]) -> list[int]:
        out: list[int] = []
        for row in rows:
            if row > 0:
                # Single-set-bit row → that bit's position.
                out.append((row & -row).bit_length() - 1)
        return sorted(out)

    mantissa_bits = _bits_used(sol.get("E", []))
    shr_bits = _bits_used(sol.get("E_extra", {}).get("shr", []))
    if not mantissa_bits or not shr_bits:
        return None

    # Translate instruction-LSB positions into offsets within the
    # legacy IMM field. The field covers MSB positions
    # [pos_start..pos_end]; LSB-first low = instr_size_bits-1-pos_end.
    instr_size_bits = instr.size * 8
    lsb_lo = instr_size_bits - 1 - imm_field.pos_end

    m_offsets = [b - lsb_lo for b in mantissa_bits]
    s_offsets = [b - lsb_lo for b in shr_bits]
    if any(o < 0 for o in m_offsets + s_offsets):
        return None

    # Require contiguous offsets (the dominant case; non-contiguous
    # would need bit-by-bit reconstruction — TODO).
    if m_offsets != list(range(m_offsets[0], m_offsets[0] + len(m_offsets))):
        return None
    if s_offsets != list(range(s_offsets[0], s_offsets[0] + len(s_offsets))):
        return None

    m_lo, m_width = m_offsets[0], len(m_offsets)
    s_lo, s_width = s_offsets[0], len(s_offsets)
    m_mask = (1 << m_width) - 1
    s_mask = (1 << s_width) - 1

    field = imm_field.name
    parts = []
    if m_lo == 0:
        mantissa_expr = f"({field} & 0x{m_mask:x})"
    else:
        mantissa_expr = f"(({field} >> {m_lo}) & 0x{m_mask:x})"
    if s_lo == 0:
        shr_expr = f"({field} & 0x{s_mask:x})"
    else:
        shr_expr = f"(({field} >> {s_lo}) & 0x{s_mask:x})"
    return f"imm_val = ((0x80 | {mantissa_expr}) << {K}) >> {shr_expr};"


def _splice_action_into_constructor(line: str, action: str) -> str:
    """Insert `action` into a constructor `line`, immediately before
    the terminating `unimpl`.

    Handles two shapes:
      - `:disp is pat unimpl`            → `:disp is pat [ action ] unimpl`
      - `:disp is pat [ existing ] unimpl` → `:disp is pat [ existing  action ] unimpl`

    Returns the modified line. If the line doesn't end with `unimpl`
    (unexpected shape), returns the original — caller can log a warning.
    """
    stripped = line.rstrip()
    if not stripped.endswith("unimpl"):
        return line
    head = stripped[: -len("unimpl")].rstrip()
    if head.endswith("]"):
        # Existing `[ ... ]` block — append the new action inside.
        bracket_idx = head.rfind("[")
        if bracket_idx == -1:
            return line  # malformed; bail
        inner = head[bracket_idx + 1 : -1].strip().rstrip(";").strip()
        new_inner = f"{inner}; {action}" if inner else action
        return f"{head[:bracket_idx]}[ {new_inner} ] unimpl"
    return f"{head} [ {action} ] unimpl"


def build_constructor(
    instr: InstructionEntry,
    fields_by_word: dict[int, list[SleighField]],
    word_size_bits: int,
    subtable_repl: dict[str, str] | None = None,
    zero_fold_fields: set[str] | None = None,
) -> str:
    """Build a single SLEIGH constructor line with `unimpl` (per-word).

    For multi-word instructions, the pattern is emitted as a chain of
    per-word groups separated by `;` so the SLEIGH decoder fetches one
    word at a time. Within each word, opcode constraints come first
    (in MSB order) followed by field bindings.

    For multi-piece fields (a logical operand whose bits straddle two or
    more words), each piece is bound by its `_p<idx>` SleighField name in
    its respective word, and a disassembly action reconstructs the
    logical operand by concatenation:
        ``[ logical = (logical_p1 << w0) | logical_p0; ]``

    When `zero_fold_fields` is provided, fields in the set get an additional
    `<field>_src` operand bound in the constructor's `is` clause alongside
    the raw field. SLEIGH binds both as two views of the same encoded bits.
    """
    instr_size_bits = instr.size * 8
    n_words = _instr_word_count(instr.size, word_size_bits // 8)

    field_map, multi_piece_info = _build_field_map_per_word(
        instr, fields_by_word, word_size_bits,
    )
    word_constraints = _build_constraints_per_word(
        instr, fields_by_word, word_size_bits,
    )

    replaced_fields: set[str] = set()
    if subtable_repl:
        for ph, sn in list(field_map.items()):
            if sn in subtable_repl:
                field_map[ph] = subtable_repl[sn]
                replaced_fields.add(sn)

    subtable_names = set(subtable_repl.values()) if subtable_repl else None
    all_fields_flat: list[SleighField] = []
    for w in range(n_words):
        all_fields_flat.extend(fields_by_word.get(w, []))
    display = _build_display(
        instr.mnemonic, instr.text_pattern, field_map,
        all_fields_flat, subtable_names,
        instr_id=instr.cluster_id or instr.id,
    )

    # Per-word pattern parts. Track bound sleigh names per-word so the
    # same field doesn't bind twice (e.g. a placeholder repeated in the
    # display).
    word_pattern_parts: dict[int, list[str]] = {w: [] for w in range(n_words)}
    bound_per_word: dict[int, set[str]] = {w: set() for w in range(n_words)}

    # Constraints first, in MSB order within each word.
    for w in range(n_words):
        for fname, val in word_constraints[w]:
            if fname in replaced_fields:
                continue
            word_pattern_parts[w].append(f"{fname}=0x{val:x}")

    # Now bind fields. Iterate FieldMappings in declaration order to
    # preserve a stable per-word ordering.
    multi_piece_actions: list[str] = []
    multi_piece_emitted: set[str] = set()

    for fm in instr.fields:
        sn = field_map.get(fm.name)
        if sn is None:
            continue
        # Subtable replacements are bound at the word that originally hosted
        # the field. Determine that word via the field's flattened
        # per-word piece list — the LSB-most piece is in pieces[0].
        try:
            pieces = _flatten_to_per_word_pieces(
                fm, instr_size_bits, word_size_bits,
            )
        except ValueError:
            continue

        if sn in subtable_names if subtable_names else False:
            # Subtable target binds in the word that hosted the original field.
            wo = pieces[0][0]
            if sn not in bound_per_word[wo]:
                word_pattern_parts[wo].append(sn)
                bound_per_word[wo].add(sn)
            continue

        if sn in multi_piece_info:
            if sn in multi_piece_emitted:
                continue
            piece_records = multi_piece_info[sn]
            # Bind each piece in its word.
            for wo, pname, _w in piece_records:
                if pname not in bound_per_word[wo]:
                    word_pattern_parts[wo].append(pname)
                    bound_per_word[wo].add(pname)
            # Disassembly action: high-to-low display, e.g.
            # `name = (name_p1 << w0) | name_p0;`.
            terms: list[str] = []
            shift = 0
            for _wo, pname, pwidth in piece_records:
                term = pname if shift == 0 else f"({pname} << {shift})"
                terms.append(term)
                shift += pwidth
            multi_piece_actions.append(
                f"{sn} = " + " | ".join(reversed(terms)) + ";"
            )
            multi_piece_emitted.add(sn)
        else:
            wo = pieces[0][0]
            if sn in bound_per_word[wo]:
                continue
            word_pattern_parts[wo].append(sn)
            bound_per_word[wo].add(sn)
            if zero_fold_fields and sn in zero_fold_fields:
                word_pattern_parts[wo].append(f"{sn}_src")

    # Join per-word patterns with `;`. Skip empty words (instructions whose
    # encoding doesn't constrain a particular word at all — rare, but
    # don't emit an empty pattern segment).
    word_strs: list[str] = []
    for w in range(n_words):
        parts = word_pattern_parts[w]
        if not parts:
            # If there's truly nothing to bind, skip — but this only
            # happens for fixed-width 1-word patterns when the instr has
            # no fields/constraints (degenerate). Leave the segment empty
            # to keep word indexing aligned for downstream tools.
            continue
        word_strs.append(" & ".join(parts))
    pattern = " ; ".join(word_strs)

    if multi_piece_actions:
        action_block = " [ " + " ".join(multi_piece_actions) + " ]"
        return f":{display} is {pattern}{action_block} unimpl"
    return f":{display} is {pattern} unimpl"


def detect_and_resolve_conflicts(
    constructors: list[tuple[InstructionEntry, str]],
) -> list[tuple[InstructionEntry, str]]:
    """Remove constructors whose opcode is a strict subset of another."""
    by_size: dict[int, list[tuple[InstructionEntry, str]]] = defaultdict(list)
    for instr, line in constructors:
        by_size[instr.size].append((instr, line))

    result = []
    removed = []

    for size, group in by_size.items():
        to_remove = set()
        for i in range(len(group)):
            for j in range(len(group)):
                if i == j or i in to_remove or j in to_remove:
                    continue
                a_instr, _ = group[i]
                b_instr, _ = group[j]

                mask_a, mask_b = a_instr.opcode_mask, b_instr.opcode_mask
                val_a, val_b = a_instr.opcode_value, b_instr.opcode_value

                if len(mask_a) != len(mask_b):
                    continue

                a_subset_of_b = True
                for pos in range(len(mask_a)):
                    if mask_a[pos] != "x":
                        if mask_b[pos] == "x" or val_a[pos] != val_b[pos]:
                            a_subset_of_b = False
                            break

                if a_subset_of_b:
                    if mask_a == mask_b and val_a == val_b:
                        a_samples = a_instr.sample_count or 0
                        b_samples = b_instr.sample_count or 0
                        to_remove.add(j if a_samples >= b_samples else i)
                    else:
                        a_fields = len(a_instr.fields)
                        b_fields = len(b_instr.fields)
                        if a_fields < b_fields:
                            to_remove.add(i)
                        elif b_fields < a_fields:
                            to_remove.add(j)
                        else:
                            a_fixed = sum(1 for c in mask_a if c != "x")
                            b_fixed = sum(1 for c in mask_b if c != "x")
                            to_remove.add(i if a_fixed > b_fixed else j)

        for idx, (instr, line) in enumerate(group):
            if idx in to_remove:
                removed.append(instr)
            else:
                result.append((instr, line))

    if removed:
        print(f"\n  Removed {len(removed)} conflicting constructors:")
        for r in removed:
            print(f"    {r.id}: {r.text_pattern} (subset of another)")

    return result


# ---------------------------------------------------------------------------
# Flag macros
# ---------------------------------------------------------------------------


def _find_flag(flag_names: list[str], candidates: list[str]) -> str | None:
    upper_candidates = {c.upper() for c in candidates}
    for f in flag_names:
        if f.upper() in upper_candidates:
            return f
    return None


def build_flag_macros(flag_names: list[str]) -> str:
    """Generate SLEIGH flag computation macros."""
    if not flag_names:
        return ""

    z = _find_flag(flag_names, ["Z", "ZF", "ZR"])
    n = _find_flag(flag_names, ["N", "NF", "NG"])
    c = _find_flag(flag_names, ["C", "CF", "CY"])
    v = _find_flag(flag_names, ["V", "VF", "OV"])

    lines = []
    if z or n:
        lines.append("macro resultflags(result) {")
        if z:
            lines.append(f"    {z} = (result == 0);")
        if n:
            lines.append(f"    {n} = (result s< 0);")
        lines.append("}")
        lines.append("")

    if c or v:
        lines.append("macro addflags(a, b) {")
        if c:
            lines.append(f"    {c} = carry(a, b);")
        if v:
            lines.append(f"    {v} = scarry(a, b);")
        lines.append("}")
        lines.append("")

        lines.append("macro subflags(a, b) {")
        if c:
            lines.append(f"    {c} = (b <= a);")
        if v:
            lines.append(f"    {v} = sborrow(a, b);")
        lines.append("}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Branch subtables
# ---------------------------------------------------------------------------


_IMPLICIT_PREFIX_RE = re.compile(r"_implicit_(\d+)$")


def build_implicit_prefix_subtables(
    instructions: list[InstructionEntry],
    all_fields_by_word: dict[int, list[SleighField]],
    word_size_bits: int,
    reg_size: int,
    existing_subtable_map: dict[str, dict[str, str]] | None = None,
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Generate sub-constructors for fields with implicit-prefix encoding.

    A FieldMapping with ``encoding_type`` ending in ``_implicit_N`` (e.g.,
    ``twos_complement_implicit_1``) represents an operand stored as W bits
    with N implicit '1' MSBs supplied by opcode context. The architecturally
    correct decoder is ``operand = field − 2^W``.

    SLEIGH's built-in `signed` keyword would give sext_W(field), which only
    matches the operand for values fitting in W-bit signed (range
    ``[-2^(W-1), 2^(W-1)-1]``). The implicit-prefix case maps the full W-bit
    field to operand range ``[-2^W, -1]`` — half of which (``[-2^W,
    -2^(W-1)-1]``) is OUTSIDE W-bit signed. So we emit a sub-constructor
    that explicitly computes ``imm = sleigh_name - 2^W`` via a SLEIGH
    disassembly action::

        ImmSigned_<sleigh_name>: imm is <sleigh_name>
            [ imm = <sleigh_name> - <2^W>; ]
            { export *:<reg_size> imm; }

    Then maps the field's ``sleigh_name`` to the sub-constructor name in
    ``subtable_map`` so ``build_constructor`` substitutes the sub-constructor
    name into the instruction's pattern in place of the raw field.

    Only single-piece fields are supported (multi-piece implicit-prefix is
    plausible but vanishingly rare in real ISAs; treat as future work).

    Returns:
        subtable_defs: list of definition strings
        subtable_map: {instr_id: {sleigh_name: subtable_name}}
    """
    subtable_defs: list[str] = []
    subtable_map: dict[str, dict[str, str]] = {}
    existing = existing_subtable_map or {}
    seen: dict[tuple, str] = {}

    for instr in instructions:
        instr_existing = existing.get(instr.id, {})
        instr_size_bits = instr.size * 8
        for fm in instr.fields:
            et = fm.encoding_type or ""
            m = _IMPLICIT_PREFIX_RE.search(et)
            if not m:
                continue
            # Multi-piece implicit-prefix not currently supported. The
            # decoder shape is plausible (anchor a known prefix on the
            # MSB-most piece) but we haven't observed it; skip with a
            # quiet pass.
            instr_size_bits = instr.size * 8
            try:
                pieces = _flatten_to_per_word_pieces(
                    fm, instr_size_bits, word_size_bits,
                )
            except ValueError:
                continue
            if len(pieces) != 1:
                continue
            wo, sl, sh = pieces[0]
            sleigh_name = None
            for f in all_fields_by_word.get(wo, []):
                if f.low == sl and f.high == sh:
                    sleigh_name = f.name
                    break
            if not sleigh_name:
                continue
            # If a branch subtable already replaced this field, skip — a
            # field can't be both a branch target and an implicit-prefix
            # immediate in any architecture we know of.
            if sleigh_name in instr_existing:
                continue

            W = fm.width
            bias = 1 << W

            key = (sleigh_name, W)
            if key not in seen:
                sub_name = f"ImmSigned_{sleigh_name}"
                sub_def = (
                    f"{sub_name}: imm is {sleigh_name} "
                    f"[ imm = {sleigh_name} - {bias}; ] "
                    f"{{ export *:{reg_size} imm; }}"
                )
                subtable_defs.append(sub_def)
                seen[key] = sub_name

            subtable_map.setdefault(instr.id, {})[sleigh_name] = seen[key]

    return subtable_defs, subtable_map


def build_branch_subtables(
    instructions: list[InstructionEntry],
    all_fields_by_word: dict[int, list[SleighField]],
    addr_size: int,
    word_size_bits: int,
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Generate branch target subtables from branch_info (per-word).

    Branch fields are required to fit in a single word — multi-word
    branch targets are not currently supported (would need a multi-piece
    subtable expression).

    Returns:
        subtable_defs: list of definition strings
        subtable_map: {instr_id: {sleigh_field_name: subtable_name}}
    """
    subtable_defs = []
    subtable_map: dict[str, dict[str, str]] = {}
    seen: dict[tuple, str] = {}

    for instr in instructions:
        bi = instr.branch_info
        if not bi:
            continue

        field_ph = bi.get("field", "")
        if not field_ph or field_ph.upper().startswith("REG"):
            continue

        instr_size_bits = instr.size * 8
        # Either single SleighField name OR a list of (word, piece_name,
        # piece_width) for multi-piece. Plus a logical operand name and
        # an optional reconstruction-action string.
        sleigh_name: str | None = None
        piece_records: list[tuple[int, str, int]] = []
        recon_action: str | None = None
        for fm in instr.fields:
            if fm.name != field_ph:
                continue
            try:
                pieces = _flatten_to_per_word_pieces(
                    fm, instr_size_bits, word_size_bits,
                )
            except ValueError:
                break
            if len(pieces) == 1:
                wo, sl, sh = pieces[0]
                fields = all_fields_by_word.get(wo, [])
                for f in fields:
                    if f.low == sl and f.high == sh:
                        sleigh_name = f.name
                        break
            else:
                # Multi-piece branch target: resolve every piece's
                # SleighField via piece_role, then emit a subtable that
                # reconstructs the logical operand in a local before
                # computing reloc.
                resolved: list[tuple[int, str, int]] = []
                n_pieces = len(pieces)
                for idx, (wo, sl, sh) in enumerate(pieces):
                    target_role = (idx, n_pieces)
                    matched = None
                    for f in all_fields_by_word.get(wo, []):
                        if (f.low == sl and f.high == sh
                                and f.piece_role == target_role):
                            matched = f
                            break
                    if matched is None:
                        break
                    resolved.append((wo, matched.name, matched.width))
                if len(resolved) == n_pieces:
                    piece_records = resolved
                    sleigh_name = fm.name.lower()
                    # Build an INLINE reconstruction expression — subtable
                    # disassembly actions don't accept arbitrary locals
                    # (`reloc` is the only lvalue), so we splice the
                    # piece-or-ing directly into the reloc calculation.
                    # `recon_expr` is e.g. `((imm2_p1 << 5) | imm2_p0)`,
                    # used in place of `sleigh_name` in `calc` below.
                    terms: list[str] = []
                    shift = 0
                    for _wo, pname, pwidth in piece_records:
                        term = pname if shift == 0 else f"({pname} << {shift})"
                        terms.append(term)
                        shift += pwidth
                    recon_action = "(" + " | ".join(reversed(terms)) + ")"
            break

        if not sleigh_name:
            continue

        scale = bi.get("scale", 1)
        relative_to = bi.get("relative_to", "inst_start")
        if relative_to in ("inst_addr", "inst_current", "pc"):
            relative_to = "inst_start"

        # Subtable's `is` pattern: piece names joined by `&` within a word
        # and `;` between words. Single-piece collapses to just the name.
        if piece_records:
            by_word: dict[int, list[str]] = defaultdict(list)
            for wo, pname, _w in piece_records:
                by_word[wo].append(pname)
            pattern_refs = " ; ".join(
                " & ".join(by_word[w]) for w in sorted(by_word)
            )
        else:
            pattern_refs = sleigh_name

        key = (sleigh_name, scale, relative_to, tuple(piece_records))
        if key not in seen:
            sub_name = f"Rel_{sleigh_name}"
            existing_names = set(seen.values())
            if sub_name in existing_names:
                suffix = {"inst_start": "s", "inst_next": "n",
                          "absolute": "a"}.get(relative_to, "x")
                sub_name = f"Rel_{sleigh_name}_{suffix}"

            # For multi-piece, splice the reconstruction expression
            # in place of the bare field reference.
            calc_target = recon_action if recon_action else sleigh_name
            if relative_to == "absolute":
                # No PC base — the bit field directly encodes the target.
                # SLEIGH requires the reloc body to be an arithmetic
                # expression, not a bare field reference, so we always emit
                # a `* scale` multiplication. The `* 1` case is mathematically
                # an identity but the multiplication keeps the slaspec
                # syntactically valid.
                calc = f"{calc_target} * {scale}"
            elif scale == 1:
                calc = f"{relative_to} + {calc_target}"
            else:
                calc = f"{relative_to} + {calc_target} * {scale}"

            sub_def = (
                f"{sub_name}: reloc is {pattern_refs} "
                f"[ reloc = {calc}; ] "
                f"{{ export *:{addr_size} reloc; }}"
            )
            subtable_defs.append(sub_def)
            seen[key] = sub_name

        subtable_map.setdefault(instr.id, {})[sleigh_name] = seen[key]

    return subtable_defs, subtable_map


# ---------------------------------------------------------------------------
# Full skeleton generation
# ---------------------------------------------------------------------------


def generate_skeleton(kb: dict) -> str:
    """Generate a SLEIGH .slaspec skeleton (all constructors use unimpl)."""
    spec, _, _ = _generate_spec(kb, enhanced=False)
    return spec


def generate_enhanced_skeleton(kb: dict) -> tuple[str, list[tuple[InstructionEntry, str]], dict]:
    """Generate SLEIGH spec with flag macros, branch subtables, and instruction IDs.

    Returns (spec_text, constructors_list, metadata_dict).
    """
    return _generate_spec(kb, enhanced=True)


def _generate_spec(kb: dict, enhanced: bool):
    """Internal: build the full SLEIGH spec."""
    instructions = kb["instructions"]
    registers = kb["registers"]
    register_file = kb["register_file"]
    flag_model = kb["flag_model"]
    endianness = kb["endianness"]

    lines: list[str] = []

    # ── Header ──
    lines.append(f"define endian={endianness};")
    sizes = set(i.size for i in instructions)
    alignment = reduce(gcd, sizes) if len(sizes) > 1 else sizes.pop()
    lines.append(f"define alignment={alignment};")
    lines.append("")

    # ── Address spaces ──
    addr_size = _infer_addr_size(register_file, instructions)
    lines.append(f"define space ram type=ram_space size={addr_size} default;")
    lines.append(f"define space register type=register_space size={addr_size};")
    lines.append("")

    # ── Registers ──
    reg_size = addr_size
    register_files: dict[str, RegisterFile] = (
        kb.get("register_files") or {"default": register_file}
    )
    primary_label: str = kb.get("register_file_primary") or "default"
    multi_bank = len(register_files) > 1

    # Primary first, then the rest in lex order — deterministic, primary
    # gets offset=0x00 so single-bank ISAs stay byte-identical.
    ordered_labels = [primary_label] + sorted(
        l for l in register_files if l != primary_label
    )

    # Tokens and fields are computed here (earlier than they're emitted)
    # so we can discover every placeholder name build_attaches() will
    # reference, and fold missing ones into the per-bank register
    # declarations below — otherwise a narrow sub-field on a wide bank
    # (e.g. 3-bit rd2123 on a 5-bit GPR bank) produces attach slot names
    # like `_a0_r4` that the bank's 2**encoding_width declaration doesn't
    # include, and SLEIGH rejects the spec with "is not a varnode symbol".
    word_size_bits = _word_size_bits_from_kb(kb, instructions)
    word_size_bytes = word_size_bits // 8
    # Filter instructions whose size isn't a multiple of the word size —
    # those are parse artifacts (single-sample outliers that escaped the
    # weighted-GCD filter) and can't be split into per-word tokens.
    skipped_outliers = [i for i in instructions if i.size % word_size_bytes != 0]
    if skipped_outliers:
        logger = logging.getLogger(__name__)
        logger.warning(
            "Skipping %d instructions with size not divisible by word_size=%d: %s",
            len(skipped_outliers), word_size_bytes,
            sorted({i.size for i in skipped_outliers}),
        )
    instructions = [i for i in instructions if i.size % word_size_bytes == 0]
    max_instr_bits = max((i.size * 8 for i in instructions), default=word_size_bits)
    word_offsets = list(range(max_instr_bits // word_size_bits))
    all_fields_by_word: dict[int, list[SleighField]] = {}
    for wo in word_offsets:
        all_fields_by_word[wo] = analyze_fields_per_word(
            instructions, wo, word_size_bits,
        )
    _deduplicate_field_names(all_fields_by_word)
    attach_placeholders = _collect_attach_placeholders(all_fields_by_word)

    offset = 0x00
    primary_reg_names: list[str] = []
    primary_pad_to = 0
    pc_reg_name: str | None = None
    for label in ordered_labels:
        rf = register_files.get(label)
        if rf is None:
            continue
        bank_regs = [r for r in registers if r.file == label] if multi_bank else registers
        names_here, pad_to_here, pc_here = _build_register_list(bank_regs, rf)
        if multi_bank:
            # Prefix synthetic padding so `_rN` from different banks don't
            # collide as duplicate varnode declarations.
            names_here = [
                f"_{label}_r{i}" if n.startswith("_r") else n
                for i, n in enumerate(names_here)
            ]
        # Fold in any attach placeholders this bank needs beyond the base
        # pad. Deterministic order: numeric suffix ascending.
        attach_key = label if multi_bank else None
        extras = sorted(
            (n for n in attach_placeholders.get(attach_key, set())
             if n not in names_here),
            key=lambda s: int(s.rsplit("_r", 1)[-1]),
        )
        if extras:
            names_here = list(names_here) + extras
            pad_to_here += len(extras)
        lines.append(
            f"define register offset=0x{offset:02x} size={reg_size} "
            f"[{' '.join(names_here)}];"
        )
        if label == primary_label:
            primary_reg_names = names_here
            primary_pad_to = pad_to_here
            pc_reg_name = pc_here
        offset += pad_to_here * reg_size

    if register_file and register_file.special_roles:
        roles_str = ", ".join(
            f"{r}={rid.split(':')[-1]}" for r, rid in register_file.special_roles.items()
        )
        lines.append(f"# Roles: {roles_str}")

    if pc_reg_name and pc_reg_name in primary_reg_names:
        pass
    elif pc_reg_name:
        lines.append(
            f"define register offset=0x{offset:x} size={reg_size} [{pc_reg_name}];"
        )
        offset += reg_size
    else:
        pc_reg_name = "pc"
        lines.append(f"define register offset=0x{offset:x} size={reg_size} [pc];")
        offset += reg_size

    flag_names = []
    if flag_model and flag_model.flags:
        flag_names = flag_model.flags
        # Preserve the exact single-bank offset formula to keep byte-identical
        # output; multi-bank appends after whatever offset we've reached.
        if multi_bank:
            flag_offset = offset + 0x100
        else:
            flag_offset = (primary_pad_to + 2) * reg_size + 0x100
        lines.append(
            f"define register offset=0x{flag_offset:x} size=1 "
            f"[{' '.join(flag_names)}];"
        )
    lines.append("")

    # ── Tokens ──
    # all_fields_by_word was precomputed above (before the register
    # declarations, so that attach-placeholder names could be folded into
    # each bank's `define register` list).
    #
    # One token per architectural word: `instr_w<K>(word_size_bits)`. A
    # multi-byte instruction's constructor will fetch one token at a time
    # via the `;` chain in its pattern. Cross-word fields are split per
    # word in analyze_fields_per_word, named `<base>_p<idx>`, and combined
    # back into the logical operand by the constructor's disassembly
    # action.
    for wo in word_offsets:
        lines.append(f"define token instr_w{wo}({word_size_bits})")
        for f in all_fields_by_word[wo]:
            s = " signed" if f.signed else ""
            lines.append(f"    {f.name} = ({f.low},{f.high}){s}")
        lines.append(";")
        lines.append("")

    # ── Attaches ──
    for wo in word_offsets:
        attach_lines = build_attaches(all_fields_by_word[wo], registers)
        if attach_lines:
            lines.extend(attach_lines)

    # ── Zero-register fold sub-constructors ──
    # When a register has role="zero", emit `<field>_src` sub-constructors
    # for every register-field whose attach-variables map references it.
    # Constructor bodies (filled later in Phase 2) can use `<field>_src`
    # for read positions to get compile-time substitution of the zero
    # encoding to a literal 0:N. See build_zero_fold_subconstructors.
    zero_fold_lines: list[str] = []
    zero_fold_fields: set[str] = set()
    for wo in word_offsets:
        zero_fold_lines.extend(
            build_zero_fold_subconstructors(
                all_fields_by_word[wo], registers, register_file, reg_size,
            )
        )
        names, _ = _zero_fold_field_names(
            all_fields_by_word[wo], registers, register_file,
        )
        zero_fold_fields.update(names)
    if zero_fold_lines:
        lines.append("# ── Zero-register fold sub-constructors ──")
        lines.append("")
        lines.extend(zero_fold_lines)

    # ── Enhanced features (flag macros + subtables) ──
    subtable_map: dict[str, dict[str, str]] = {}
    if enhanced:
        if flag_names:
            macros = build_flag_macros(flag_names)
            if macros:
                lines.append("# ── Flag Macros ──")
                lines.append("")
                lines.append(macros)

        subtable_defs, subtable_map = build_branch_subtables(
            instructions, all_fields_by_word, addr_size, word_size_bits,
        )
        if subtable_defs:
            lines.append("# ── Branch Target Subtables ──")
            lines.append("")
            for sd in subtable_defs:
                lines.append(sd)
                lines.append("")

        # Sub-constructors for implicit-prefix-encoded IMM fields (e.g.,
        # pi32v2 `movs` where imm0812 is stored as W=5 bits but the operand
        # is sign-extended via opcode context = 'field − 2^W' decoding).
        impl_defs, impl_map = build_implicit_prefix_subtables(
            instructions, all_fields_by_word, word_size_bits, reg_size,
            existing_subtable_map=subtable_map,
        )
        if impl_defs:
            lines.append("# ── Implicit-Prefix Immediate Subtables ──")
            lines.append("")
            for sd in impl_defs:
                lines.append(sd)
                lines.append("")
        # Merge implicit-prefix map into the branch subtable map so
        # build_constructor's single subtable_repl handles both.
        for instr_id, field_map in impl_map.items():
            subtable_map.setdefault(instr_id, {}).update(field_map)

    # ── Constructors ──
    constructors: list[tuple[InstructionEntry, str]] = []
    for instr in instructions:
        if not instr.mnemonic and not instr.fields:
            continue
        sub_repl = subtable_map.get(instr.id, {})
        line = build_constructor(
            instr, all_fields_by_word, word_size_bits,
            sub_repl if enhanced else None,
            zero_fold_fields=zero_fold_fields,
        )
        # Phase 6 v2: when the entry carries a recovered SleighFragment,
        # splice the Solution-derived disassembly action into the
        # constructor's `[ ... ]` block. The action uses bit-extraction
        # on the legacy IMM* field name, so it composes with the
        # existing token defs without introducing new field names.
        # Currently only MantissaShift_K is supported; other shapes
        # return None from the helper and stay comment-only (v1 behavior).
        action = _action_from_fragment(instr)
        if action is not None:
            line = _splice_action_into_constructor(line, action)
        constructors.append((instr, line))

    constructors = detect_and_resolve_conflicts(constructors)

    lines.append("# ── Instruction Constructors ──")
    lines.append("")
    for instr, line in constructors:
        cat = instr.instr_category or ""
        mnem = instr.mnemonic or ""
        if enhanced:
            comment = f"  # {instr.id} | {cat}: {mnem}"
        else:
            comment = f"  # {instr.id} | {cat}: {mnem}" if cat else f"  # {instr.id}"
        # When the entry carries a recovered SleighFragment (Phase 6),
        # surface the fragment's pattern + disassembly action as a
        # comment block above the legacy constructor line. The fragment
        # captures the full equation reconstructed by imm_recovery — useful
        # for inspection and as the source-of-truth for future SLEIGH
        # emission that splices the fragment's action into the constructor
        # body. v1 keeps the legacy line unchanged to avoid spec-breakage.
        if getattr(instr, "sleigh_fragment", None):
            frag = instr.sleigh_fragment
            lines.append(f"  # ── imm_recovery fragment for {instr.id} ──")
            lines.append(f"  #    display: :{frag.get('display', '')}")
            lines.append(f"  #    pattern: {frag.get('pattern', '')}")
            if frag.get("disassembly_action"):
                lines.append(f"  #    action:  {frag['disassembly_action']}")
            for warn in frag.get("warnings") or []:
                lines.append(f"  #    warning: {warn}")
        lines.append(f"{line}{comment}")
    lines.append("")

    # ── Metadata ──
    lr_name = None
    if register_file and register_file.special_roles:
        lr_id = register_file.special_roles.get("lr", "")
        if lr_id:
            lr_name = lr_id.split(":")[-1]

    meta = {
        "addr_size": addr_size,
        "reg_size": reg_size,
        "flag_names": flag_names,
        "lr_name": lr_name,
        "pc_name": pc_reg_name,
        "special_roles": register_file.special_roles if register_file else {},
        "subtable_map": subtable_map,
        "all_fields_by_word": all_fields_by_word,
        "word_size_bits": word_size_bits,
        # Field names that have a zero-fold sub-constructor (`<field>_src`)
        # available. Phase 2 LLM should use `<field>_src` for read positions
        # so the decompiler folds zero-register reads to literal 0.
        "zero_fold_fields": zero_fold_fields,
    }

    return "\n".join(lines), constructors, meta


# ---------------------------------------------------------------------------
# Support file generation
# ---------------------------------------------------------------------------


def generate_pspec(kb: dict, proc_name: str) -> str:
    """Generate processor spec XML."""
    register_file = kb["register_file"]
    registers = kb["registers"]

    pc_name = "pc"
    if register_file and register_file.special_roles:
        for role, reg_id in register_file.special_roles.items():
            if role.lower() == "pc":
                pc_name = reg_id.split(":")[-1] if ":" in reg_id else reg_id
                break
    if pc_name == "pc":
        for r in registers:
            if r.role == "pc":
                pc_name = r.name
                break

    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<processor_spec>',
        f'  <programcounter register="{pc_name}"/>',
        '</processor_spec>',
    ])


def generate_cspec(kb: dict, proc_name: str) -> str:
    """Generate compiler spec XML."""
    register_file = kb["register_file"]
    registers = kb["registers"]

    reg_names, _, _ = _build_register_list(registers, register_file)
    reg_name_set = set(reg_names)

    sp_reg = None
    if register_file and register_file.special_roles:
        for role, reg_id in register_file.special_roles.items():
            if role.lower() == "sp":
                candidate = reg_id.split(":")[-1] if ":" in reg_id else reg_id
                if candidate in reg_name_set:
                    sp_reg = candidate
                else:
                    for r in registers:
                        if r.name == candidate:
                            for r2 in registers:
                                if r2.encoding == r.encoding and r2.name in reg_name_set:
                                    sp_reg = r2.name
                                    break
                            break
                break

    addr_size = _infer_addr_size(register_file, kb["instructions"])

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<compiler_spec>',
        '  <data_organization>',
        '    <absolute_max_alignment value="0"/>',
        '    <machine_alignment value="4"/>',
        '    <default_alignment value="1"/>',
        f'    <default_pointer_alignment value="{addr_size}"/>',
        f'    <pointer_size value="{addr_size}"/>',
        '  </data_organization>',
        '',
        '  <global>',
        '    <range space="ram"/>',
        '  </global>',
        '',
    ]
    if sp_reg:
        lines.append(f'  <stackpointer register="{sp_reg}" space="ram"/>')
        lines.append('')

    lines.extend([
        '  <default_proto>',
        '    <prototype name="__cdecl" extrapop="0" stackshift="0">',
        '      <input>',
    ])
    param_regs = [r.name for r in registers[:8]]
    for reg in param_regs:
        lines.append(f'        <pentry minsize="1" maxsize="{addr_size}">')
        lines.append(f'          <register name="{reg}"/>')
        lines.append('        </pentry>')
    lines.extend([
        '      </input>',
        '      <output>',
        f'        <pentry minsize="1" maxsize="{addr_size}">',
        f'          <register name="{registers[0].name}"/>',
        '        </pentry>',
        '      </output>',
        '    </prototype>',
        '  </default_proto>',
        '</compiler_spec>',
    ])
    return "\n".join(lines)


def generate_ldefs(kb: dict, proc_name: str) -> str:
    """Generate language definition XML."""
    endianness = kb["endianness"]
    instr_endian = "LE" if endianness == "little" else "BE"

    addr_size_bytes = _infer_addr_size(kb["register_file"], kb["instructions"])
    addr_size_bits = addr_size_bytes * 8

    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<language_definitions>',
        f'  <language processor="{proc_name}"',
        f'           endian="{endianness}"',
        f'           size="{addr_size_bits}"',
        f'           variant="default"',
        f'           version="1.0"',
        f'           slafile="{proc_name}.sla"',
        f'           processorspec="{proc_name}.pspec"',
        f'           id="{proc_name}:{instr_endian}:{addr_size_bits}:default">',
        f'    <description>{proc_name} (recovered)</description>',
        f'    <compiler name="default" spec="{proc_name}.cspec" id="default"/>',
        '  </language>',
        '</language_definitions>',
    ])


# ---------------------------------------------------------------------------
# Spec manipulation (for semantics injection)
# ---------------------------------------------------------------------------


def replace_unimpl(spec_text: str, constructor_line: str, pcode_body: str, comment: str = "") -> str:
    """Replace an unimpl constructor line with a p-code block."""
    base = constructor_line.split("unimpl")[0].rstrip()

    out_lines = []
    replaced = False
    for line in spec_text.splitlines():
        if not replaced and "unimpl" in line and line.lstrip().startswith(":"):
            line_base = line.split("unimpl")[0].rstrip()
            if line_base != base:
                out_lines.append(line)
                continue

            line_comment = ""
            idx = line.rfind("# instruction:")
            if idx >= 0:
                line_comment = line[idx:]
            elif comment:
                line_comment = comment

            out_lines.append(f"{base} {{  {line_comment}".rstrip())
            for stmt in pcode_body.strip().splitlines():
                stmt = stmt.strip()
                if stmt:
                    out_lines.append(f"    {stmt}")
            out_lines.append("}")
            replaced = True
        else:
            out_lines.append(line)

    return "\n".join(out_lines)


def compile_spec(spec_text: str, sleigh_bin: str, work_dir: str) -> tuple[bool, str]:
    """Write spec to temp file and compile. Returns (success, error_output).

    Success signal: the SLEIGH compiler wrote the `.sla` artefact. That's
    more reliable than scanning stdout/stderr for the word "ERROR" — Ghidra
    plugins routinely emit `... error on line ...` warnings on startup, and
    the loose substring check would flag every compile as failed. Stale
    `.sla` files from prior runs are removed before invocation so an
    earlier success doesn't mask a current failure.
    """
    spec_path = Path(work_dir) / "test.slaspec"
    spec_path.write_text(spec_text)
    sla_path = spec_path.with_suffix(".sla")
    if sla_path.exists():
        sla_path.unlink()

    try:
        result = subprocess.run(
            [sleigh_bin, str(spec_path)],
            capture_output=True, text=True, timeout=30,
        )
    except FileNotFoundError:
        return False, f"SLEIGH compiler not found: {sleigh_bin}"
    except subprocess.TimeoutExpired:
        return False, "Compilation timed out (30s)"

    output = (result.stdout + "\n" + result.stderr).strip()
    success = result.returncode == 0 and sla_path.exists()
    return success, output
