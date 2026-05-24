"""Adapter — pipeline `Cluster` + `TextAnalysis` → `imm_recovery.Cluster`.

The pipeline's `agents.models.Cluster` carries bytes, bits, and disassembly
text. The imm_recovery solver wants `Sample(raw_int, decoded_imm, pc)`
tuples plus an opcode mask and the bitmask of every register field.

This module bridges the two formats for ONE IMM placeholder at a time.
The recovered Solution describes that single immediate's encoding —
which is the unit `imm_recovery.recover()` operates on.

Convention:
- Pipeline `bits` strings are MSB-first: `bits[0]` = bit (size_bits-1)
  of the instruction, `bits[size_bits-1]` = bit 0 (LSB). The conversion
  `raw_int = int(bits, 2)` gives a Python int where bit `i` corresponds
  to the LSB-first bit `i` — which is exactly what imm_recovery expects.
- Same convention applies to the cluster's `bit_mask`.
"""

from __future__ import annotations

import re
from typing import Optional

from agents.models import Cluster as PipelineCluster, FieldMapping, TextAnalysis
from imm_recovery import Cluster as RecoveryCluster, Sample


# Reuses the same regex as agents.bit_interpreter._NUM_RE:
#   - matches signed hex (0x..., -0x...) and decimal (42, -8)
#   - excludes numbers immediately preceded by a letter (avoids
#     swallowing the digit in `r10` as a literal)
_NUM_RE = re.compile(r"(?<![a-zA-Z])(-?0x[0-9a-fA-F]+|-?\d+)")


def msb_string_to_lsb_mask(s: str) -> int:
    """Convert an MSB-first bit-string mask (with '0'/'1' or 'x' wildcards)
    into an LSB-first integer mask.

    Example: '0010' → bits {1} set (LSB-first), value = 0b0010 = 2.
    'x' characters are treated as 0 in the mask (i.e. variable, not fixed).
    """
    # Replace 'x' with '0' for mask purposes (fixed bits only).
    flat = "".join("0" if c == "x" else c for c in s)
    return int(flat, 2) if flat else 0


def fixed_mask_value(bit_mask: str) -> tuple[int, int]:
    """Compute (fixed_mask, fixed_value) from an MSB-first bit_mask.

    fixed_mask has a 1 where the cluster pins the bit; fixed_value
    gives that bit's pinned value (matches the corresponding mask bit).
    """
    mask = 0
    value = 0
    n = len(bit_mask)
    for i, c in enumerate(bit_mask):
        if c in ("0", "1"):
            lsb_idx = n - 1 - i
            mask |= 1 << lsb_idx
            if c == "1":
                value |= 1 << lsb_idx
    return mask, value


def field_to_lsb_mask(field: FieldMapping, instr_size_bits: int) -> int:
    """Convert a pipeline FieldMapping's bit positions to an LSB-first
    bitmask covering every input bit the field consumes.

    Honors multi-piece fields. A field's `pos_start`..`pos_end` (MSB-first)
    becomes a contiguous run of set bits in the LSB-first int; multi-piece
    fields produce the union of all pieces' bits.
    """
    pieces = field.pieces or [(field.pos_start, field.pos_end)]
    mask = 0
    for ps, pe in pieces:
        for msb_pos in range(ps, pe + 1):
            lsb_pos = instr_size_bits - 1 - msb_pos
            mask |= 1 << lsb_pos
    return mask


def extract_decoded_imm(
    text: str,
    pattern: str,
    placeholder: str,
    fallback_col: int,
    tokens: list[str],
) -> Optional[int]:
    """Parse the integer value of `placeholder` from a member's text.

    Two strategies:
    1. Regex-build the pattern, extract the named group, parse as int.
    2. If (1) fails or returns 'NUM', fall back to the n-th number in the
       text where n = count of preceding NUM tokens (same convention as
       `agents.bit_interpreter._extract_num_from_text`).
    """
    # Strategy 1: pattern-derived regex.
    placeholder_re = re.compile(r"\{(\w+)\}")
    parts = placeholder_re.split(pattern)
    regex_parts: list[str] = []
    group_names: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            escaped = re.escape(part)
            escaped = re.sub(r"\\\s+", r"\\s*", escaped)
            regex_parts.append(escaped)
        else:
            regex_parts.append(f"(?P<{part}>\\S+)")
            group_names.append(part)
    m = re.fullmatch("".join(regex_parts), text)
    tok: Optional[str] = None
    if m and placeholder in group_names:
        tok = m.group(placeholder).lstrip("#$")
        if tok == "NUM":
            tok = None

    # Strategy 2: ordinal NUM lookup.
    if tok is None:
        numbers = _NUM_RE.findall(text)
        num_index = sum(1 for t in tokens[:fallback_col] if t == "NUM")
        if num_index < len(numbers):
            tok = numbers[num_index]

    if not tok:
        return None
    try:
        return int(tok, 0)
    except (ValueError, TypeError):
        return None


def build_recovery_cluster(
    cluster: PipelineCluster,
    text_analysis: TextAnalysis,
    imm_placeholder: str,
    resolved_fields: list[FieldMapping],
) -> Optional[RecoveryCluster]:
    """Build an imm_recovery Cluster for one IMM placeholder.

    Args:
      cluster: pipeline cluster (carries members + bit_mask).
      text_analysis: pipeline text analysis for the same cluster.
      imm_placeholder: name of the IMM placeholder ("IMM1", "IMM2", ...).
      resolved_fields: already-resolved FieldMappings (REGs from Phase 1
        and any IMMs from earlier Phases). Their bits get reported as
        `reg_field_masks` so imm_recovery's solver excludes them.

    Returns:
      An imm_recovery.Cluster, or None if the placeholder can't be
      parsed from text (e.g. all-NUM tokens that don't match anything).
    """
    col = text_analysis.placeholders.get(imm_placeholder)
    if col is None:
        return None

    instr_size_bits = len(cluster.bit_mask)
    fixed_mask, fixed_value = fixed_mask_value(cluster.bit_mask)

    # Every already-resolved field's bits become a "register field mask"
    # from imm_recovery's perspective — bits we want excluded from the
    # IMM search space.
    reg_field_masks: list[int] = []
    for f in resolved_fields:
        if f.name == imm_placeholder:
            continue
        m = field_to_lsb_mask(f, instr_size_bits)
        if m:
            reg_field_masks.append(m)

    samples: list[Sample] = []
    for member in cluster.members:
        decoded = extract_decoded_imm(
            member.text, text_analysis.pattern, imm_placeholder, col, member.tokens,
        )
        if decoded is None:
            # Can't recover this placeholder for this sample — drop it.
            continue
        raw_int = int(member.bits, 2)
        samples.append(Sample(
            raw_int=raw_int,
            decoded_imm=decoded,
            pc=member.address,
        ))

    if len(samples) < 2:
        return None

    return RecoveryCluster(
        size_bits=instr_size_bits,
        fixed_mask=fixed_mask,
        fixed_value=fixed_value,
        reg_field_masks=tuple(reg_field_masks),
        samples=tuple(samples),
        mnemonic_hint=text_analysis.pattern,
    )
