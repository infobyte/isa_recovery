"""Bit Interpreter agent — maps text structure to bit fields per cluster."""

from __future__ import annotations

import itertools
import logging
import re
from collections import defaultdict

from agents.base import (
    make_log_entry,
)
from agents.config import PipelineConfig
from agents.models import (
    BitMapping,
    Cluster,
    ClusterStatus,
    FieldMapping,
    InstructionEntry,
    KnowledgeEntryV4,
    RegisterEntry,
    TextAnalysis,
)
from agents.events import (
    AgentEndEvent,
    AgentStartEvent,
    LLMResponseEvent,
    current_agent_iteration,
    current_agent_name,
    emit_event,
)
from imm_recovery import recover as imm_recover
from imm_recovery import solution_to_dict, solution_to_sleigh
from imm_recovery.integration import build_recovery_cluster
from imm_recovery.serialization import sleigh_fragment_to_dict
from agents.state import PipelineState
from isatools.bit_analysis import detect_split_fields, extract_bit_range, field_correlator, identify_fixed_bits
from isatools.exceptions import InsufficientDataError

logger = logging.getLogger(__name__)


def split_cluster_by_bit(cluster: Cluster, bit_position: int) -> tuple[Cluster, Cluster]:
    """Split a cluster into two sub-clusters based on a bit value at a position.

    Returns (cluster_0, cluster_1) where cluster_0 has bit=0 and cluster_1 has bit=1
    at the given string position.
    """
    group_0 = [m for m in cluster.members if m.bits[bit_position] == "0"]
    group_1 = [m for m in cluster.members if m.bits[bit_position] == "1"]

    def _make_sub(members: list[ClusterMember], bit_val: int) -> Cluster:
        sub_id = f"{cluster.id}_b{bit_position}v{bit_val}"
        bits_list = [m.bits for m in members]
        return Cluster(
            id=sub_id,
            size=cluster.size,
            type_pattern=cluster.type_pattern,
            bit_mask=identify_fixed_bits(bits_list) if len(bits_list) >= 2 else bits_list[0] if bits_list else "",
            member_count=len(members),
            members=members,
            status=ClusterStatus.PENDING,
        )

    return _make_sub(group_0, 0), _make_sub(group_1, 1)


def _split_cluster_by_field(
    cluster: Cluster,
    field_name: str,
    pos_start: int,
    pos_end: int,
    value_mapping: dict[str, int],
) -> list[Cluster]:
    """Split a cluster into per-variant sub-clusters by a discriminator field.

    For each (token_value, encoded_bits) entry in the field's value_mapping,
    filter members whose bits at [pos_start:pos_end+1] equal encoded_bits
    (in MSB-first binary). Each variant becomes its own sub-cluster with a
    tightened bit_mask (the discriminator bits become fixed in the variant).

    Sub-cluster id convention: ``<parent_id>_<FIELD>v<encoded_value>``,
    mirroring ``split_cluster_by_bit``'s ``_b<bit>v<val>``. Variants with
    zero matching members are dropped.
    """
    width = pos_end - pos_start + 1
    sub_clusters: list[Cluster] = []
    # Sort by encoded value for deterministic ordering.
    for token_value, encoded_value in sorted(value_mapping.items(), key=lambda kv: kv[1]):
        encoded_bits = format(encoded_value, f"0{width}b")
        members = [
            m for m in cluster.members
            if m.bits[pos_start:pos_end + 1] == encoded_bits
        ]
        if not members:
            continue
        sub_id = f"{cluster.id}_{field_name}v{encoded_value}"
        bits_list = [m.bits for m in members]
        sub_clusters.append(Cluster(
            id=sub_id,
            size=cluster.size,
            type_pattern=cluster.type_pattern,
            bit_mask=identify_fixed_bits(bits_list) if len(bits_list) >= 2 else bits_list[0],
            member_count=len(members),
            members=members,
            status=ClusterStatus.PENDING,
        ))
    return sub_clusters


def _compute_placeholder_masks(
    cluster: Cluster,
    text_analysis: TextAnalysis,
) -> dict[str, dict[str, dict]]:
    """Pre-compute per-placeholder bit masks by grouping samples by token value.

    For each placeholder, groups cluster members by their token value at that
    column, then computes identify_fixed_bits() per group. Reports which bits
    become resolved (were variable in cluster mask, became fixed in group mask).

    Returns: {placeholder_name: {token_value: {"count": N, "mask": str, "resolved": [int]}}}
    """
    result: dict[str, dict[str, dict]] = {}
    cluster_mask = cluster.bit_mask

    for name, col_index in text_analysis.placeholders.items():
        groups: dict[str, list[str]] = defaultdict(list)
        for m in cluster.members:
            if col_index < len(m.tokens):
                tok = m.tokens[col_index]
                groups[tok].append(m.bits)

        group_info: dict[str, dict] = {}
        for tok, bits_list in sorted(groups.items()):
            if len(bits_list) >= 2:
                mask = identify_fixed_bits(bits_list)
            else:
                mask = bits_list[0]

            # Find resolved bits: variable in cluster mask, fixed in group mask
            # String positions (0=MSB)
            resolved = []
            for i, (cm, gm) in enumerate(zip(cluster_mask, mask)):
                if cm == "x" and gm != "x":
                    resolved.append(i)

            group_info[tok] = {
                "count": len(bits_list),
                "mask": mask,
                "resolved": resolved,
            }
        result[name] = group_info

    return result


def _find_contiguous_ranges(bits: list[int]) -> list[tuple[int, int]]:
    """Convert a list of bit positions into contiguous (start, end) ranges."""
    if not bits:
        return []
    bits = sorted(bits)
    ranges = []
    start = bits[0]
    prev = bits[0]
    for b in bits[1:]:
        if b == prev + 1:
            prev = b
        else:
            ranges.append((start, prev))
            start = b
            prev = b
    ranges.append((start, prev))
    return ranges


def _resolve_fields_from_masks(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    placeholder_masks: dict[str, dict[str, dict]],
) -> dict:
    """Resolve field bit ranges from placeholder masks using resolved-bit intersection.

    For each placeholder, intersects resolved bits across all multi-sample groups
    to find consistently correlated bit positions, then extracts the largest
    contiguous range and derives the value mapping.

    When all groups are singletons (each value appears once), falls back to
    scanning candidate bit ranges and checking if each value maps to a unique
    integer — a consistent 1:1 mapping proves the field location.

    Returns a dict with:
        resolved: {name: {"range": (start, end), "width": int, "rate": float,
                          "value_mapping": {tok: int}, "mode": "resolved"}}
        unresolved: [name, ...]  — placeholders with no consistent resolved range
        mapped_positions: set of bit positions assigned to resolved fields
    """
    resolved: dict[str, dict] = {}
    unresolved: list[str] = []
    split_candidates: list[dict] = []
    mapped_positions: set[int] = set()
    bit_width = len(cluster.bit_mask)
    variable_positions = sorted(i for i in range(bit_width) if cluster.bit_mask[i] == "x")

    available_positions = set(variable_positions)

    # IMM-like placeholder names: the slice value extracted from the
    # candidate range should EQUAL the operand integer parsed from the
    # token. If not (e.g., the candidate engulfs constant opcode bits
    # that shift the slice value above the IMM), reject it and try the
    # next candidate. REGs are NOT validated this way — their tokens
    # are register names, not parseable integers.
    _IMM_PREFIXES = ("IMM", "SIMM", "NUM", "ADDR", "LABEL")

    def _is_imm_placeholder(pname: str) -> bool:
        u = pname.upper()
        return any(u.startswith(p) for p in _IMM_PREFIXES)

    for name, groups in placeholder_masks.items():
        multi = {tok: info for tok, info in groups.items() if info["count"] >= 2}

        # Default: no implicit prefix; multi-sample path may override to 1.
        biggest_implicit_prefix = 0

        if multi:
            # Standard path: intersect resolved bits across multi-sample groups
            common = set.intersection(*(set(info["resolved"]) for info in multi.values()))
            # Only consider positions not yet claimed
            common &= available_positions
            # Build candidates: natural contiguous runs PLUS maximal merges
            # that bridge across (small) opcode-fixed gaps in the cluster
            # mask — see `_build_imm_candidates` for the gap-width cap.
            common_sorted = sorted(common)
            natural = _find_contiguous_ranges(common_sorted)
            merged = _build_imm_candidates(common_sorted, cluster.bit_mask)
            cand_ranges = sorted(
                {*natural, *merged}, key=lambda r: r[1] - r[0], reverse=True,
            )
            # Pick the widest candidate that yields a 1:1 token→int
            # mapping. For IMM-like placeholders, ALSO require that the
            # extracted slice integer decodes to the operand integer
            # under SOME consistent signed encoding (direct W-bit two's
            # complement OR W-bit with one implicit '1' sign bit) — at
            # ≥0.9 of multi-sample tokens. Rejects pathological "huge
            # IMM" candidates that span opcode bits without breaking
            # 1:1 consistency. The implicit-prefix path catches biased
            # encodings like pi32v2's `movs` (operand = field − 2^W).
            biggest = None
            biggest_implicit_prefix = 0
            n_unique = len(groups)
            is_imm = _is_imm_placeholder(name)
            for cand in cand_ranges:
                width = cand[1] - cand[0] + 1
                if (1 << width) < n_unique:
                    continue
                vmap: dict[str, int] = {}
                ok = True
                for tok, info in groups.items():
                    fb = info["mask"][cand[0]:cand[1] + 1]
                    if "x" in fb:
                        ok = False
                        break
                    vmap[tok] = int(fb, 2)
                if not ok:
                    continue
                if len(set(vmap.values())) != len(vmap):
                    continue

                # IMM-only: validate slice integer decodes to operand.
                # Direct encoding only — shifted/PC-relative variants are
                # left to Phase 2's IMM correlator (which has the full
                # transform/shift search). The implicit-prefix path is
                # cluster-wide: it only applies when ALL operands are
                # negative (positive operands can't be represented with
                # an always-set implicit '1' sign bit).
                cand_implicit_prefix = 0
                if is_imm:
                    matched_direct = 0
                    matched_implicit_only = 0
                    checked = 0
                    has_pos = False
                    for tok, info in multi.items():
                        try:
                            imm_val = int(tok.lstrip("#$"), 0)
                        except (ValueError, TypeError):
                            continue
                        checked += 1
                        if imm_val >= 0:
                            has_pos = True
                        extracted_val = vmap.get(tok)
                        if extracted_val is None:
                            continue
                        if _check_signed_encoding(
                            imm_val, extracted_val, width, 0,
                        ):
                            matched_direct += 1
                        elif imm_val < 0 and _check_signed_encoding(
                            imm_val, extracted_val, width, 1,
                        ):
                            matched_implicit_only += 1
                    if checked == 0:
                        continue
                    direct_rate = matched_direct / checked
                    if direct_rate >= 0.9:
                        cand_implicit_prefix = 0
                    elif not has_pos:
                        # All-negative cluster — implicit-1 mode is valid.
                        implicit_rate = (
                            (matched_direct + matched_implicit_only) / checked
                        )
                        if implicit_rate >= 0.9:
                            cand_implicit_prefix = 1
                        else:
                            continue
                    else:
                        continue

                biggest = cand
                biggest_implicit_prefix = cand_implicit_prefix
                break
        elif len(groups) >= 2:
            # Singleton fallback: every group has count=1, so every variable bit
            # "resolves" in every group. Instead, scan candidate ranges within
            # available (unclaimed) positions and check if values form a consistent
            # 1:1 mapping (each token → unique integer).
            biggest = None
            best_score = 0
            var_ranges = _find_contiguous_ranges(sorted(available_positions))
            for r_start, r_end in var_ranges:
                rw = r_end - r_start + 1
                # Scan narrowest first — prefer the tightest field that gives 1:1
                for width in range(1, min(rw, 8) + 1):
                    for offset in range(rw - width + 1):
                        start = r_start + offset
                        end = start + width - 1
                        if not all(p in available_positions for p in range(start, end + 1)):
                            continue
                        vals: dict[str, int] = {}
                        valid = True
                        for tok, info in groups.items():
                            field_bits = info["mask"][start:end + 1]
                            if "x" in field_bits:
                                valid = False
                                break
                            vals[tok] = int(field_bits, 2)
                        if not valid:
                            continue
                        # Check: all integers are unique (1:1 mapping)
                        if len(set(vals.values())) == len(vals):
                            score = len(vals)
                            if score > best_score or (score == best_score and biggest and width < biggest[1] - biggest[0] + 1):
                                biggest = (start, end)
                                best_score = score
                    if biggest and best_score == len(groups):
                        break
                if biggest and best_score == len(groups):
                    break
        else:
            biggest = None

        if not biggest:
            unresolved.append(name)
            continue

        # Extract value mapping from group masks at the resolved range
        value_mapping: dict[str, int] = {}
        for tok, info in groups.items():
            field_bits = info["mask"][biggest[0]:biggest[1] + 1]
            if "x" not in field_bits:
                value_mapping[tok] = int(field_bits, 2)

        # Width sanity check for REG and IMM fields:
        # if 2^width < unique_values, the field is too narrow to encode all
        # observed values — reject it and push to unresolved.
        # MOD and OP fields are exempt (1-bit MOD with 2 values is valid).
        field_width = biggest[1] - biggest[0] + 1
        n_unique = len(groups)
        prefix = name.rstrip("0123456789")
        if prefix in ("REG", "IMM") and (1 << field_width) < n_unique:
            logger.info(
                "Rejecting %s at [%d:%d] w=%d: field too narrow for %d unique values "
                "(need at least %d bits)",
                name, biggest[0], biggest[1], field_width, n_unique,
                n_unique.bit_length(),
            )
            # Check if this is a format selector: a narrow field (1-2 bits)
            # that splits the cluster into exactly 2 non-empty groups.
            if field_width <= 2:
                bit_values = set(value_mapping.values())
                if len(bit_values) == 2:
                    # Map each token to its bit value at this range
                    group_sizes = {}
                    for tok, bv in value_mapping.items():
                        group_sizes.setdefault(bv, 0)
                        group_sizes[bv] += groups[tok]["count"]
                    if all(s > 0 for s in group_sizes.values()):
                        # Use the first bit of the range as the split position
                        split_candidates.append({
                            "bit_position": biggest[0],
                            "placeholder": name,
                            "groups": {str(bv): sz for bv, sz in group_sizes.items()},
                            "reason": (
                                f"bit {biggest[0]} splits {name} into "
                                + " vs ".join(
                                    f"{sz} members (bit={bv})"
                                    for bv, sz in sorted(group_sizes.items())
                                )
                            ),
                        })
                        logger.info(
                            "Format selector candidate: bit %d splits %s into %s",
                            biggest[0], name, group_sizes,
                        )
            unresolved.append(name)
            continue

        new_positions = set(range(biggest[0], biggest[1] + 1))
        resolved[name] = {
            "range": biggest,
            "width": biggest[1] - biggest[0] + 1,
            "rate": 1.0,
            "value_mapping": value_mapping,
            "mode": "resolved",
            "implicit_prefix": biggest_implicit_prefix,
        }
        mapped_positions.update(new_positions)
        available_positions -= new_positions

    return {
        "resolved": resolved,
        "unresolved": unresolved,
        "mapped_positions": mapped_positions,
        "split_candidates": split_candidates,
    }


_MAX_BRIDGE_GAP = 3
# Maximum width (in bits) of an all-fixed gap that `_build_imm_candidates`
# will bridge across. The merge logic exists to absorb a small number of
# "happenstance fixed" bits — bits that ARE part of the architectural
# field but happen to be uniformly the same value across the training
# set (e.g., a sign bit that's always 0 because the firmware never used
# negative immediates). Such gaps are typically 1–3 bits wide.
#
# Opcode-discriminator bits are typically wider (6+ bits), so a cap at 3
# distinguishes legitimate happenstance bridges from pathological merges
# that would engulf opcode bits and produce spurious "huge IMM" fields.
# When a legitimate field genuinely spans a wider fixed gap, Phase 2's
# multi-piece IMM scan recovers it through the natural-run pieces path.


def _build_imm_candidates(
    unassigned_bits: list[int],
    bit_mask: str,
) -> list[tuple[int, int]]:
    """Build candidate ranges for IMM field search.

    Returns natural unassigned ranges plus maximal merged ranges formed
    by chaining consecutive ranges across gaps that contain only fixed
    bits (no variable 'x' bits in the gap), capped at ``_MAX_BRIDGE_GAP``
    bits per gap. See the constant's docstring for rationale.
    """
    natural = _find_contiguous_ranges(unassigned_bits)
    if len(natural) <= 1:
        return natural

    merged: list[tuple[int, int]] = []
    i = 0
    while i < len(natural):
        merged_start = natural[i][0]
        merged_end = natural[i][1]
        j = i + 1
        while j < len(natural):
            gap_start = merged_end + 1
            gap_end = natural[j][0] - 1
            if gap_start > gap_end:
                # Adjacent, no gap
                merged_end = natural[j][1]
                j += 1
                continue
            gap_width = gap_end - gap_start + 1
            # Bridge only when (a) the gap is entirely fixed bits AND
            # (b) it's narrow enough to plausibly be happenstance-fixed
            # bits inside an architectural field, not opcode discriminator
            # bits between two distinct fields.
            all_fixed = all(bit_mask[b] != "x" for b in range(gap_start, gap_end + 1))
            if all_fixed and gap_width <= _MAX_BRIDGE_GAP:
                merged_end = natural[j][1]
                j += 1
            else:
                break
        merged.append((merged_start, merged_end))
        i = j

    return merged


def _trailing_zeros(v: int) -> int:
    """Count trailing zero bits in an integer."""
    if v == 0:
        return 0
    count = 0
    while v & 1 == 0:
        count += 1
        v >>= 1
    return count


def _check_signed_encoding(
    val: int, extracted: int, width: int, implicit_prefix: int,
) -> bool:
    """Check whether the W-bit `extracted` value encodes operand `val` as
    signed two's complement under the specified `implicit_prefix` mode.

    Two modes are supported:

    - ``implicit_prefix == 0``: standard W-bit two's complement.
      Positive ``val`` must equal ``extracted``. Negative ``val`` must
      fit in W-bit signed range ``[-2^(W-1), -1]`` and satisfy
      ``extracted == (1 << W) + val``.

    - ``implicit_prefix == 1``: W-bit field stored with one implicit
      '1' sign bit prepended at the MSB side — the architecturally true
      encoding has width W+1, but the top bit is hardwired to 1 by the
      opcode context and isn't physically stored. Only valid for
      negative ``val`` in ``[-2^W, -1]``. The decoder verifies
      round-trip: prepend an implicit '1' to ``extracted`` to form a
      (W+1)-bit value, sign-extend that, compare to ``val``.

    Example (pi32v2 ``movs``, W=5, implicit_prefix=1):
        val = -24, extracted = 8 (binary 01000)
        encoded = (1 << 5) | 8 = 40 (binary 101000)
        decoded = 40 - 64 = -24
        → matches.

    The decoder formula is equivalent to ``decoded = extracted - 2^W``
    for negative-only clusters. The "two paths" exist for *detection*;
    for downstream consumption a single arithmetic expression handles
    both negative ranges uniformly.

    Returns True iff ``extracted`` decodes to ``val`` under the chosen mode.
    """
    if implicit_prefix == 0:
        if val >= 0:
            return extracted == val
        # Negative: must fit W-bit signed range.
        sign_bit = 1 << (width - 1)
        if val < -sign_bit:
            return False
        return extracted == ((1 << width) + val)
    if implicit_prefix == 1:
        # Implicit '1' sign bit. Positive operands can't be represented
        # under this mode — the prepended '1' forces a negative decode.
        if val >= 0:
            return False
        if width < 1 or val < -(1 << width):
            return False
        encoded = (1 << width) | extracted
        decoded = encoded - (1 << (width + 1))
        return decoded == val
    return False


def _compose_mode(
    transform: str,
    shift: int,
    has_neg: bool,
    implicit_prefix: int = 0,
) -> str:
    """Compose an encoding_type tag from (transform, shift, has_neg, implicit_prefix).

    Direct-encoding labels are preserved exactly as before so downstream
    consumers (sleigh.py signed check, sleigh_generator.py label) are not
    accidentally changed for non-PC-relative instructions:

      transform=direct, shift=0, has_neg=False, implicit_prefix=0 → "direct"
      transform=direct, shift=0, has_neg=True,  implicit_prefix=0 → "twos_complement"
      transform=direct, shift=0, has_neg=True,  implicit_prefix=N>0
                                                → "twos_complement_implicit_N"
      transform=direct, shift=N>0, any          → "shift_right_N"
                                                   (existing behavior: sign bit
                                                   ignored in the label)

    PC-relative tags are composable so the sleigh generator can recover all
    three dimensions (base transform, scale, signedness):

      "pc_relative_start[_shift_N][_twos_complement[_implicit_M]]"
      "pc_relative_next[_shift_N][_twos_complement[_implicit_M]]"
    """
    if transform == "direct":
        if shift > 0:
            return f"shift_right_{shift}"
        if has_neg:
            if implicit_prefix > 0:
                return f"twos_complement_implicit_{implicit_prefix}"
            return "twos_complement"
        return "direct"
    parts = [transform]
    if shift > 0:
        parts.append(f"shift_{shift}")
    if has_neg:
        parts.append("twos_complement")
        if implicit_prefix > 0:
            parts.append(f"implicit_{implicit_prefix}")
    return "_".join(parts)


def _scan_for_match(
    *,
    encodings_int: list[int],
    bit_width: int,
    valid: list[tuple[int, int]],
    candidates: list[tuple[int, int]],
    transform: str,
    min_rate: float = 0.9,
) -> dict | None:
    """Scan bit positions × field widths × shifts for a match of `valid` values.

    `valid` is a list of (sample_idx, transformed_value) — the caller has
    already applied whichever value transform it wants to test (direct,
    operand − PC, operand − (PC+instr_size)). This helper is transform-agnostic.

    Returns the best match dict for this transform, or None if no position
    reaches the ``min_rate`` match-rate threshold (default 0.9 for the
    standard acceptance behavior; lower for diagnostic / partial-match use).
    """
    if len(valid) < 2 or len(set(v for _, v in valid)) < 2:
        return None

    nonzero = [(i, v) for i, v in valid if v != 0]
    if not nonzero:
        return None

    # Global minimum trailing zeros → max shift to try.
    # Shift is a property of the instruction encoding (constant within a
    # cluster), so the tightest constraint across all values bounds it.
    min_tz = min(_trailing_zeros(abs(v)) for _, v in nonzero)

    best: dict | None = None

    for shift in range(min_tz + 1):
        shifted = [(i, v >> shift) for i, v in valid]
        shifted_nonzero = [(i, v) for i, v in shifted if v != 0]
        if not shifted_nonzero:
            continue
        max_abs = max(abs(v) for _, v in shifted_nonzero)
        min_field_width = max_abs.bit_length()

        # When every operand is strictly negative, the implicit-prefix
        # mode (decoder = `field − 2^W`) can resolve at one bit less
        # than direct W-bit two's complement would need. Lower the floor
        # so the scanner tries that narrower width; the per-sample helper
        # decides which mode each sample is matched under.
        has_pos_or_zero = any(v >= 0 for _, v in shifted)
        if not has_pos_or_zero and min_field_width > 1:
            min_field_width -= 1

        for field_width in range(min_field_width, min(min_field_width + 10, bit_width + 1)):
            field_mask = (1 << field_width) - 1

            for cand_start, cand_end in candidates:
                cand_width = cand_end - cand_start + 1
                if field_width > cand_width:
                    continue

                for offset in range(cand_width - field_width + 1):
                    str_start = cand_start + offset
                    str_end = str_start + field_width - 1
                    bit_pos = bit_width - 1 - str_end

                    matches_direct = 0
                    matches_implicit_only = 0
                    has_pos_in_loop = False
                    for idx, val in shifted:
                        extracted = (encodings_int[idx] >> bit_pos) & field_mask
                        if val >= 0:
                            has_pos_in_loop = True
                            if _check_signed_encoding(
                                val, extracted, field_width, 0,
                            ):
                                matches_direct += 1
                        else:
                            if _check_signed_encoding(
                                val, extracted, field_width, 0,
                            ):
                                matches_direct += 1
                            elif _check_signed_encoding(
                                val, extracted, field_width, 1,
                            ):
                                matches_implicit_only += 1

                    total = len(shifted)
                    direct_rate = matches_direct / total

                    # Cluster commits to ONE mode. Try direct first;
                    # fall back to implicit-prefix only when (a) direct
                    # doesn't meet threshold AND (b) the cluster has no
                    # positive operands (implicit-1 invalidates them).
                    if direct_rate >= min_rate:
                        rate = direct_rate
                        matches = matches_direct
                        implicit_prefix = 0
                    elif not has_pos_in_loop:
                        implicit_rate = (
                            (matches_direct + matches_implicit_only) / total
                        )
                        if implicit_rate >= min_rate:
                            rate = implicit_rate
                            matches = matches_direct + matches_implicit_only
                            implicit_prefix = 1
                        else:
                            continue
                    else:
                        continue

                    has_neg = any(v < 0 for _, v in shifted)
                    mode = _compose_mode(
                        transform, shift, has_neg, implicit_prefix,
                    )

                    if (best is None
                            or rate > best["rate"]
                            or (rate == best["rate"] and field_width > best["width"])):
                        best = {
                            "range": (str_start, str_end),
                            "width": field_width,
                            "rate": rate,
                            "matches": matches,
                            "total": total,
                            "mode": mode,
                            "shift": shift,
                            "transform": transform,
                            "implicit_prefix": implicit_prefix,
                        }

    return best


_PARTIAL_MATCH_MAX_SHIFT = 3
# Diagnostic pass tries shifts 0..MAX regardless of the cluster's
# global min_trailing_zeros — `_scan_for_match`'s min_tz cap is right
# for acceptance (a single shift must explain ALL samples) but wrong
# for diagnostics, where we want to know what each shift would
# explain on its own. A conditional-encoding cluster has shift=0
# matching half and shift=1 matching the other half; min_tz across
# the whole set is 0 (odd direct values exist) so without this
# decoupling shift=1 is never tried.


def _scan_partial_matches_per_shift(
    *,
    encodings_int: list[int],
    bit_width: int,
    valid: list[tuple[int, int]],
    candidates: list[tuple[int, int]],
    transform: str,
    min_rate: float,
) -> list[dict]:
    """Like _scan_for_match but returns the best result PER shift value.

    Used by the diagnostic pass that surfaces partial matches: a
    cluster with conditional encoding will have multiple shifts each
    matching ~50% of samples — we want to see all of them, not just
    the top one. Iterates shifts 0..``_PARTIAL_MATCH_MAX_SHIFT``
    independently of the dataset's min trailing zeros.
    """
    if len(valid) < 2 or len(set(v for _, v in valid)) < 2:
        return []
    nonzero = [(i, v) for i, v in valid if v != 0]
    if not nonzero:
        return []

    out: list[dict] = []

    def _evaluate(shifted_pairs, has_neg, str_start_, str_end_, field_width_, shift_):
        field_mask = (1 << field_width_) - 1
        bit_pos = bit_width - 1 - str_end_
        matches_direct = 0
        matches_implicit_only = 0
        has_pos_in_loop = False
        for idx, val in shifted_pairs:
            extracted = (encodings_int[idx] >> bit_pos) & field_mask
            if val >= 0:
                has_pos_in_loop = True
                if _check_signed_encoding(val, extracted, field_width_, 0):
                    matches_direct += 1
            else:
                if _check_signed_encoding(val, extracted, field_width_, 0):
                    matches_direct += 1
                elif _check_signed_encoding(val, extracted, field_width_, 1):
                    matches_implicit_only += 1

        total = len(shifted_pairs)
        # For diagnostic: pick the higher-rate mode. Implicit-prefix
        # only applies when there are no positive operands (it
        # invalidates them).
        if (not has_pos_in_loop) and matches_implicit_only > 0:
            implicit_matches = matches_direct + matches_implicit_only
            matches = implicit_matches
            implicit_prefix = 1
        else:
            matches = matches_direct
            implicit_prefix = 0
        return {
            "range": (str_start_, str_end_),
            "width": field_width_,
            "rate": matches / total,
            "matches": matches,
            "total": total,
            "mode": _compose_mode(transform, shift_, has_neg, implicit_prefix),
            "shift": shift_,
            "transform": transform,
        }

    for shift in range(_PARTIAL_MATCH_MAX_SHIFT + 1):
        shifted = [(i, v >> shift) for i, v in valid]
        shifted_nonzero = [(i, v) for i, v in shifted if v != 0]
        if not shifted_nonzero:
            continue
        has_neg = any(v < 0 for _, v in shifted)

        # Per (shift, candidate): emit two entries when they differ —
        #   1. The result at the candidate's FULL architectural width
        #      (offset 0). This is the apples-to-apples row that lets
        #      the LLM compare shifts at the same field size.
        #   2. The best result at any (width, offset) within the
        #      candidate, when its rate strictly beats (1).
        # Dedupe identical entries so a single (shift, candidate)
        # produces 1 row in the common case and 2 only when there's a
        # narrower-but-higher-rate fit worth surfacing.
        for cand_start, cand_end in candidates:
            cand_width = cand_end - cand_start + 1

            # (1) Full-width entry at the candidate's natural extent.
            full_entry = _evaluate(
                shifted, has_neg, cand_start, cand_end, cand_width, shift,
            )

            # (2) Best (width, offset) within the candidate.
            best_inner: dict | None = None
            for fw in range(1, cand_width + 1):
                for off in range(cand_width - fw + 1):
                    s = cand_start + off
                    e = s + fw - 1
                    r = _evaluate(shifted, has_neg, s, e, fw, shift)
                    if r["rate"] < min_rate:
                        continue
                    if (best_inner is None
                            or r["rate"] > best_inner["rate"]
                            or (r["rate"] == best_inner["rate"]
                                and r["width"] > best_inner["width"])):
                        best_inner = r

            # Emit the full-width entry if it qualifies on its own.
            if full_entry["rate"] >= min_rate:
                out.append(full_entry)
            # Also emit the best inner result when it's a STRICTLY
            # higher-rate fit at a different position/width than the
            # full-width entry. Same-position-and-width = duplicate;
            # equal-rate = no extra info; lower-rate = already covered.
            if (best_inner is not None
                    and (best_inner["range"], best_inner["width"]) !=
                        (full_entry["range"], full_entry["width"])
                    and best_inner["rate"] > full_entry["rate"]):
                out.append(best_inner)
    return out


def _extract_multi_piece(
    encoding_int: int,
    ordering: tuple[tuple[int, int], ...],
    bit_width: int,
    value_offsets: tuple[int, ...] | None = None,
) -> int:
    """Extract bits from each piece and place them in the operand value.

    ``ordering[0]`` is treated as the LSB chunk of the reconstructed
    operand value. By default the pieces are tight-packed: piece ``i``
    lands at value-bit ``sum(width[0..i-1])``. When ``value_offsets``
    is provided, each piece is placed at the explicit per-piece value
    offset — used by Family E to model gapped reconstructions like
    pi32v2's `imm24 = (p0<<16) | (p1<<8) | (p2<<2)` where the offsets
    leave 4-bit zero gaps at value bits 4..7 and 12..15.

    Each piece is given as (msb_start, msb_end) in MSB-first instruction
    coordinates (matches FieldMapping.pos_start/pos_end convention).
    """
    val = 0
    cumulative_shift = 0
    for idx, (msb_start, msb_end) in enumerate(ordering):
        piece_width = msb_end - msb_start + 1
        # MSB position to integer bit shift: the LSB-end of the piece
        # is at integer bit position `bit_width - 1 - msb_end`.
        bit_pos = bit_width - 1 - msb_end
        mask = (1 << piece_width) - 1
        piece_val = (encoding_int >> bit_pos) & mask
        if value_offsets is None:
            offset = cumulative_shift
            cumulative_shift += piece_width
        else:
            offset = value_offsets[idx]
        val |= piece_val << offset
    return val


def _enumerate_value_offsets(
    piece_widths: tuple[int, ...],
    max_span: int,
) -> list[tuple[int, ...]]:
    """Enumerate monotonic non-overlapping per-piece offset tuples.

    Yields the tight-pack tuple first, then progressively-gapped
    configurations up to a total span of ``max_span`` bits. Each tuple
    satisfies:
      offset[i+1] >= offset[i] + piece_widths[i]   (non-overlapping)
      offset[-1] + piece_widths[-1] <= max_span    (total span bound)

    The tight-pack config corresponds to:
      offset[i] = sum(piece_widths[0..i-1])
    """
    n = len(piece_widths)
    results: list[tuple[int, ...]] = []

    def recurse(idx: int, min_offset: int, prefix: tuple[int, ...]) -> None:
        if idx == n:
            results.append(prefix)
            return
        max_start = max_span - piece_widths[idx]
        if max_start < min_offset:
            return
        for off in range(min_offset, max_start + 1):
            recurse(idx + 1, off + piece_widths[idx], prefix + (off,))

    recurse(0, 0, ())
    # Move tight-pack to the front so it's tried first (Occam preference).
    tight = tuple(sum(piece_widths[:i]) for i in range(n))
    if tight in results:
        results.remove(tight)
        results.insert(0, tight)
    return results


# Gate for the legacy Phase-2 multi-piece scanner
# (`_scan_for_multi_piece_match`). Default OFF — empirically the GF(2)
# solver in `_try_imm_recovery` (Phase 2.5) covers every Family E
# pattern observed in pi32v2 (7/7 clusters at 100% coverage) at lower
# cost than the multi-piece scan's amplified inner loop. Flip to True
# (via test monkey-patch or by hand) if a new ISA surfaces a gapped
# value-offset pattern P2.5 can't reach.
_USE_MULTI_PIECE_SCAN = False


# Caps on the multi-piece search space. K bounds the maximum number of
# pieces per IMM field (real ISAs don't exceed 3, K=4 leaves margin).
# N bounds the natural-run count we'll consider — if there are more
# than this many unmapped variable runs in the cluster, the cluster is
# almost certainly upstream-noisy (a missed REG/flag/mode field) rather
# than holding a genuine 6+-piece IMM, so we skip multi-piece entirely
# and log a warning.
_MULTI_PIECE_K_MAX = 4
_MULTI_PIECE_N_MAX = 5
# Maximum operand-value span considered by the gapped-offset enumeration.
# Bounds the per-piece offset search space; without it, clusters with
# wide operand values (e.g. 32-bit branch targets) trigger an O(n^k)
# offset explosion that dominates the BI's runtime on full-corpus
# scans. 24 covers all known pi32v2 Family E patterns; larger
# real-ISA gapped imms haven't been observed.
_MULTI_PIECE_OFFSET_MAX = 24


_RUN_FRAGMENT_MAX_WIDTH = 8
# Cap on the natural-run width that triggers sub-range fragmentation.
# Wider runs (e.g. the 14-bit operand block of a 16-bit `add r,#imm8s`
# cluster) produce O(width²) sub-ranges, which combined with Family E's
# per-piece offset enumeration drives the BI's multi-piece scan into
# the ten-million-op regime per cluster. Empirically real ISAs don't
# split a natural run wider than ~8 bits into multiple pieces — the
# fragmentation is meant to catch a misclassified single bit at the
# edge of an IMM block, not to enumerate arbitrary 14-bit splits.


def _enumerate_run_fragments(
    natural_run: tuple[int, int],
    k: int,
) -> list[tuple[int, int]]:
    """Yield candidate sub-ranges of a natural run for multi-piece scanning.

    Sub-range enumeration handles the case where a natural variable run
    contains a non-IMM bit (a control/format bit that ended up adjacent to
    the IMM's bits). The scanner needs to consider sub-ranges of the run,
    not just the whole, to find the correct piece boundary.

    Sub-ranges are only enumerated for **2-piece** configurations AND
    only for natural runs up to ``_RUN_FRAGMENT_MAX_WIDTH`` wide. Real
    ISAs essentially never use 3+ piece IMMs, and the combinatorial blow-up
    for k≥3 (fragment_count^k per natural-run combination) makes sub-range
    enumeration prohibitive for higher k. For k≥3 (or runs above the
    width cap) we fall back to whole-run only.
    """
    if k != 2:
        return [natural_run]
    lo, hi = natural_run
    if hi - lo + 1 > _RUN_FRAGMENT_MAX_WIDTH:
        return [natural_run]
    return [(a, b) for a in range(lo, hi + 1) for b in range(a, hi + 1)]


def _scan_for_multi_piece_match(
    *,
    encodings_int: list[int],
    bit_width: int,
    valid: list[tuple[int, int]],
    natural_runs: list[tuple[int, int]],
    transform: str,
    min_rate: float = 0.9,
) -> dict | None:
    """Scan multi-piece configurations for a match against operand values.

    Reading A enumeration: every k-subset (2 ≤ k ≤ min(N, K_MAX)) of
    natural_runs, every permutation of the subset. Each permutation
    treats ``ordering[0]`` as the LSB chunk of the operand value.

    For each (subset, ordering, shift), extracts each piece's bits,
    concatenates LSB-first, applies the inverse shift transform, and
    compares to the operand value per sample. Returns the
    highest-rate config (≥``min_rate`` threshold), or None.

    The result mirrors ``_scan_for_match``'s shape, with extra:
        ``pieces``: list of (msb_start, msb_end) ordered LSB-first
        ``multi_piece``: True
    The canonical ``range`` is set to ``pieces[0]`` so callers building
    a single-piece FieldMapping field see the LSB chunk as the
    ``(pos_start, pos_end)`` for back-compat.
    """
    n = len(natural_runs)
    if n < 2:
        return None
    if n > _MULTI_PIECE_N_MAX:
        logger.warning(
            "Skipping multi-piece IMM scan: %d natural runs > %d (likely "
            "upstream noise)", n, _MULTI_PIECE_N_MAX,
        )
        return None

    if len(valid) < 2 or len(set(v for _, v in valid)) < 2:
        return None
    nonzero = [(i, v) for i, v in valid if v != 0]
    if not nonzero:
        return None

    min_tz = min(_trailing_zeros(abs(v)) for _, v in nonzero)

    best: dict | None = None
    k_upper = min(n, _MULTI_PIECE_K_MAX)

    for k in range(2, k_upper + 1):
        for run_subset in itertools.combinations(natural_runs, k):
            # Enumerate sub-range fragments per run. For k=2 this yields all
            # sub-ranges of each natural run; for k>=3 it yields only the
            # whole run (see _enumerate_run_fragments for rationale).
            fragment_lists = [
                _enumerate_run_fragments(run, k) for run in run_subset
            ]
            for piece_subset in itertools.product(*fragment_lists):
                # Skip configs where two fragments overlap. Can't happen
                # across natural runs (they're disjoint by construction)
                # but documented here for the future case where we relax
                # the "one fragment per natural run" invariant.
                total_width = sum(p[1] - p[0] + 1 for p in piece_subset)

                for ordering in itertools.permutations(piece_subset):
                    piece_widths = tuple(p[1] - p[0] + 1 for p in ordering)
                    for shift in range(min_tz + 1):
                        # Family E early-termination: once we've seen a
                        # rate=1.0 result at this (ordering, shift) level,
                        # no further offset configuration can win (rate
                        # already saturated, width is fixed by piece
                        # widths). Skip ahead to the next (ordering,
                        # shift).
                        if (best is not None and best["rate"] >= 1.0
                                and best["width"] >= total_width):
                            break  # break shift loop → move to next ordering
                        shifted = [(i, v >> shift) for i, v in valid]
                        shifted_nonzero = [(i, v) for i, v in shifted if v != 0]
                        if not shifted_nonzero:
                            continue
                        max_abs = max(abs(v) for _, v in shifted_nonzero)
                        # Allow `total_width - 1` when all operands are
                        # strictly negative — implicit-prefix mode covers
                        # the extra range with one fewer storage bit.
                        # Otherwise require the bit_length to fit directly.
                        has_pos_or_zero = any(v >= 0 for _, v in shifted)
                        min_total = (
                            max_abs.bit_length() - 1
                            if not has_pos_or_zero
                            else max_abs.bit_length()
                        )
                        # Family E: enumerate per-piece value-bit offsets.
                        # ``max_span`` bounds the operand value's bit width;
                        # any piece beyond this carries no information.
                        # +1 slack accommodates implicit-prefix mode where
                        # the effective high bit is one above the data bits.
                        #
                        # Hard-cap at _MULTI_PIECE_OFFSET_MAX to keep the
                        # offset enumeration tractable. For k=3 with
                        # max_span=32 the search space is ~10⁴, which
                        # becomes the bottleneck on the full corpus.
                        # Empirical caps that cover all known real-ISA
                        # gapped patterns (pi32v2 24-bit imm24, MIPS,
                        # AArch64 modified-imm, etc.) sit well under 32.
                        max_span = min(
                            max(min_total + 1, total_width),
                            _MULTI_PIECE_OFFSET_MAX,
                        )
                        for value_offsets in _enumerate_value_offsets(
                            piece_widths, max_span,
                        ):
                            # Inner early-termination on rate=1.0.
                            if (best is not None and best["rate"] >= 1.0
                                    and best["width"] >= total_width):
                                break
                            effective_width = value_offsets[-1] + piece_widths[-1]
                            if min_total > effective_width:
                                continue

                            matches_direct = 0
                            matches_implicit_only = 0
                            has_pos_in_loop = False
                            has_neg = False
                            for idx, val in shifted:
                                extracted = _extract_multi_piece(
                                    encodings_int[idx], ordering, bit_width,
                                    value_offsets=value_offsets,
                                )
                                if val >= 0:
                                    has_pos_in_loop = True
                                    if _check_signed_encoding(
                                        val, extracted, effective_width, 0,
                                    ):
                                        matches_direct += 1
                                else:
                                    has_neg = True
                                    if _check_signed_encoding(
                                        val, extracted, effective_width, 0,
                                    ):
                                        matches_direct += 1
                                    elif _check_signed_encoding(
                                        val, extracted, effective_width, 1,
                                    ):
                                        matches_implicit_only += 1

                            total = len(shifted)
                            direct_rate = matches_direct / total

                            # Pick mode: direct first; implicit-prefix only
                            # when (a) direct misses threshold AND (b) no
                            # positive operands present.
                            if direct_rate >= min_rate:
                                rate = direct_rate
                                matches = matches_direct
                                implicit_prefix = 0
                            elif not has_pos_in_loop:
                                implicit_rate = (
                                    (matches_direct + matches_implicit_only) / total
                                )
                                if implicit_rate >= min_rate:
                                    rate = implicit_rate
                                    matches = matches_direct + matches_implicit_only
                                    implicit_prefix = 1
                                else:
                                    continue
                            else:
                                continue

                            mode = _compose_mode(
                                transform, shift, has_neg, implicit_prefix,
                            )

                            if (best is None
                                    or rate > best["rate"]
                                    or (rate == best["rate"]
                                        and total_width > best["width"])):
                                best = {
                                    "range": ordering[0],
                                    "width": total_width,
                                    "rate": rate,
                                    "matches": matches,
                                    "total": total,
                                    "mode": mode,
                                    "shift": shift,
                                    "transform": transform,
                                    "pieces": list(ordering),
                                    "multi_piece": True,
                                    "implicit_prefix": implicit_prefix,
                                    "value_offsets": value_offsets,
                                }

    return best


def _pick_best(results: list[dict | None]) -> dict | None:
    """Pick the best result across transforms.

    Tiebreak order: highest rate → widest field → prefer "direct" transform.
    The direct-preference is a tiebreak guard: if two transforms tie on rate
    AND width the direct one is architecturally simpler and less likely to be
    a coincidence, so we keep it.
    """
    candidates = [r for r in results if r is not None]
    if not candidates:
        return None

    def key(r: dict) -> tuple:
        transform_priority = 0 if r["transform"] == "direct" else 1
        return (-r["rate"], -r["width"], transform_priority)

    candidates.sort(key=key)
    return candidates[0]


def _try_byte_replicate_4(vals: list[tuple[int, int]]) -> list[tuple[int, int]] | None:
    """If every value in ``vals`` is a 32-bit byte-replicate ``b * 0x01010101``,
    return the underlying byte sequence as ``[(idx, b), ...]``. Else None.

    Used by Family C: pi32v2 packedimm12 var B (imm2427=3), ARM modified
    immediates with the ``0x01010101`` rotation slot, and similar
    splat-once patterns.
    """
    if not vals:
        return None
    out = []
    nonzero_count = 0
    for i, v in vals:
        if not (0 <= v <= 0xFFFFFFFF):
            return None
        b = v & 0xFF
        if ((v >> 8) & 0xFF) != b: return None
        if ((v >> 16) & 0xFF) != b: return None
        if ((v >> 24) & 0xFF) != b: return None
        out.append((i, b))
        if b != 0:
            nonzero_count += 1
    # All-zero clusters trivially match — reject so they don't compete
    # with the direct-zero fit (which is the architecturally meaningful one).
    if nonzero_count == 0:
        return None
    return out


def _try_halfword_replicate_lanes_31(
    vals: list[tuple[int, int]],
) -> list[tuple[int, int]] | None:
    """If every value is ``(b << 24) | (b << 8)`` (bytes in lanes 3 and 1,
    lanes 2 and 0 zero), return the underlying byte sequence. Else None.

    Used by Family C: pi32v2 packedimm12 var C (imm2427=1).
    """
    if not vals:
        return None
    out = []
    nonzero_count = 0
    for i, v in vals:
        if not (0 <= v <= 0xFFFFFFFF):
            return None
        b0 = v & 0xFF
        b1 = (v >> 8) & 0xFF
        b2 = (v >> 16) & 0xFF
        b3 = (v >> 24) & 0xFF
        if b0 != 0 or b2 != 0: return None
        if b1 != b3: return None
        out.append((i, b1))
        if b1 != 0:
            nonzero_count += 1
    if nonzero_count == 0:
        return None
    return out


def _try_mantissa_shift_decompose(
    vals: list[tuple[int, int]],
    k0: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]] | None:
    """Decompose each operand value V into (mantissa, shift) given K_0.

    For each (i, V) pair, finds m ∈ [0,127], s ∈ [0,7] such that
    ``V = ((0x80 | m) << K_0) >> s``. Returns ``(mantissa_pairs,
    shift_pairs)`` if every sample decomposes; else None.

    This is the ARM "modified immediate" pattern used by pi32v2's
    packedimm12 mantissa-shift sub-variants (selector imm2627 ∈ {1,2,3}
    yields K_0 ∈ {24, 16, 8}).

    The recovery is *unambiguous* per sample: V's MSB position pins
    the shift (`s = K_0 + 7 - msb(V)`), and the 7 bits below the MSB
    are the mantissa. We re-multiply to verify the decomposition is
    consistent — values with set bits below the mantissa region (e.g.
    splatted-byte forms) won't reconstruct cleanly and are rejected.
    """
    mantissas: list[tuple[int, int]] = []
    shifts: list[tuple[int, int]] = []
    seen_shifts: set[int] = set()
    seen_mantissas: set[int] = set()
    for i, v in vals:
        if not (0 <= v <= 0xFFFFFFFF) or v == 0:
            return None
        msb = v.bit_length() - 1
        s = k0 + 7 - msb
        if not (0 <= s <= 7):
            return None
        if msb < 7:
            return None
        m = (v >> (msb - 7)) & 0x7F
        # Verify the (m, s) pair reconstructs V exactly. Rejects any
        # value with stray bits outside the 8-bit mantissa region.
        if ((0x80 | m) << k0) >> s != v:
            return None
        mantissas.append((i, m))
        shifts.append((i, s))
        seen_mantissas.add(m)
        seen_shifts.add(s)
    # Require at least one of the two fields to actually vary across
    # samples; otherwise the encoding degenerates to a constant and
    # the simpler direct path should win.
    if len(seen_mantissas) < 2 and len(seen_shifts) < 2:
        return None
    return mantissas, shifts


def _try_imm_correlation(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    unassigned_bits: list[int],
    imm_name: str,
) -> dict | None:
    """Try matching an IMM placeholder's values to unassigned bit ranges.

    Explores three value transforms in parallel:
      - direct:             field_value = operand
      - pc_relative_start:  field_value = operand - inst_pc       (AArch64, RISC-V)
      - pc_relative_next:   field_value = operand - (inst_pc + sz) (MIPS, x86)

    Each transform is scanned across shift amounts, bit ranges, and
    signedness. `_pick_best` selects the winner; all three attempts are
    returned so the LLM-fallback path can see what was tried.

    Returns None if the operand values couldn't be extracted at all;
    otherwise returns {"best": dict | None, "attempts": [dict, ...]}.
    """
    if not unassigned_bits:
        return None

    # REG* placeholders must resolve via value_mapping in Phase 1
    # (`_resolve_fields_from_masks`). They should never reach this
    # numeric-correlation path: register fields don't have a meaningful
    # int(name) interpretation, and the fallback `_extract_num_from_text`
    # below would harvest *some* number from each sample's text (often an
    # IMM operand's value), producing a high-coverage fake correlation
    # that mislabels the IMM bits as a "REG" field. Skip cleanly.
    if imm_name.upper().startswith("REG"):
        return None

    col = text_analysis.placeholders.get(imm_name)
    if col is None:
        return None

    # Extract integer values
    int_vals: list[int | None] = []
    for m in cluster.members:
        ops = _extract_operands_from_text(text_analysis.pattern, m.text)
        if not ops:
            # The pattern regex did NOT match this member — the member is
            # from a different instruction shape that the bootstrap
            # accidentally grouped into this cluster (pollution).
            # Falling back to extracting a number from the raw text would
            # pull in values belonging to a different placeholder's
            # position (observed on c_4b_207, where store-pattern
            # pollution leaked store offsets into REG1's
            # correlation). Exclude the sample.
            int_vals.append(None)
            continue
        tok = ops.get(imm_name, "").lstrip("#$")
        if not tok or tok == "NUM":
            tok = _extract_num_from_text(m.text, m.tokens, col)
        try:
            int_vals.append(int(tok, 0))
        except (ValueError, TypeError):
            int_vals.append(None)

    valid = [(i, v) for i, v in enumerate(int_vals) if v is not None]
    if len(valid) < 2 or len(set(v for _, v in valid)) < 2:
        return None

    bit_mask = cluster.bit_mask
    bit_width = len(bit_mask)
    encodings_int = [int(m.bits, 2) for m in cluster.members]

    candidates = _build_imm_candidates(unassigned_bits, bit_mask)
    if not candidates:
        return None

    instr_size = cluster.size
    direct_vals = valid
    pcrel_start_vals = [
        (i, v - cluster.members[i].address) for i, v in valid
    ]
    pcrel_next_vals = [
        (i, v - (cluster.members[i].address + instr_size)) for i, v in valid
    ]

    attempts: list[dict] = []
    for tname, tvals in (
        ("direct", direct_vals),
        ("pc_relative_start", pcrel_start_vals),
        ("pc_relative_next", pcrel_next_vals),
    ):
        result = _scan_for_match(
            encodings_int=encodings_int,
            bit_width=bit_width,
            valid=tvals,
            candidates=candidates,
            transform=tname,
        )
        attempts.append({"transform": tname, "best": result})

    # Fast-path: if direct/PC-relative already nailed it at rate=1.0,
    # skip the Family A/B/C/D probes. Each of those involves additional
    # `_scan_for_match` calls that scale O(positions × widths × shifts ×
    # samples); on large clusters (1k+ members) running all of them
    # blindly adds minutes per cluster. They're useful when direct
    # fails; when direct already wins, skip the work.
    _early_best = _pick_best([a["best"] for a in attempts])
    _skip_family_probes = (
        _early_best is not None and _early_best["rate"] >= 1.0
    )

    # Family B — XOR-with-0xFFFFFFFF transform. Architectures that
    # encode "clear these bits" as `~field` (pi32v2 notpackedimm12, MIPS
    # branch-likely conditions, ARM BIC immediates) produce text values
    # near 0xFFFFFFFF that BI's direct/signed transforms can't fit. By
    # XOR-inverting the operand values up-front and rerunning the
    # standard scan, the relationship surfaces as a direct (or
    # shifted) fit on the inverted values.
    #
    # Gate: every parsed value has its top bit set. Without the gate
    # we'd double scan cost on every cluster; with the gate we only
    # pay it for clusters that look like complement-masks.
    if not _skip_family_probes and valid and all(v >= 0 and (v >> 31) & 1 for _, v in valid):
        xor_inv32_vals = [(i, v ^ 0xFFFFFFFF) for i, v in direct_vals]
        xor_result = _scan_for_match(
            encodings_int=encodings_int,
            bit_width=bit_width,
            valid=xor_inv32_vals,
            candidates=candidates,
            transform="direct",
        )
        if xor_result is not None:
            # Suffix the mode tag. Downstream (`imm_decoding`,
            # SLEIGH generator) recognises `_xor_inv32` and emits the
            # bitwise-not in the disassembly action.
            xor_result["mode"] = xor_result["mode"] + "_xor_inv32"
        attempts.append({"transform": "direct_xor_inv32", "best": xor_result})

    # Family A — Biased / +K transform. Architectures that encode
    # `operand = (bits << shift) + K` for some constant offset K
    # (pi32v2 `imm12p4096`, `rep` count biases, ARM thumb scaled
    # immediates with a non-zero base) cannot be fit by the direct or
    # PC-relative paths. By subtracting K from every operand and
    # rerunning the scan, the underlying linear relationship surfaces.
    #
    # K is discovered as `min(values)` — the natural assumption is
    # that bits=0 produces the smallest observed operand. Gated on
    # min > 0 (otherwise K=0 = no-op direct retry). _pick_best's
    # wider-field-wins tiebreak protects against false positives:
    # for genuinely small-range values, direct will fit at a wider
    # field width than biased and win the tiebreak.
    min_v = min(v for _, v in direct_vals) if direct_vals else 0
    if not _skip_family_probes and min_v > 0:
        biased_vals = [(i, v - min_v) for i, v in direct_vals]
        biased_result = _scan_for_match(
            encodings_int=encodings_int,
            bit_width=bit_width,
            valid=biased_vals,
            candidates=candidates,
            transform="direct",
        )
        if biased_result is not None:
            biased_result["mode"] = biased_result["mode"] + f"_biased_{min_v}"
        attempts.append({"transform": f"direct_biased_{min_v}", "best": biased_result})

    # Family C — Byte/halfword replication transforms. Architectures
    # that splat a small mantissa across the 32-bit immediate (ARM
    # modified immediate, pi32v2 packedimm12 byte/halfword variants)
    # can't be fit by linear transforms — the relationship is
    # multiplicative. We pre-filter cluster values with a cheap
    # bit-pattern check; only when ALL samples pass do we run the
    # expensive scan on the de-replicated mantissas.
    #
    # Two patterns are detected:
    #   * byte_replicate_4: value = byte * 0x01010101 (all 4 bytes equal)
    #   * halfword_replicate_2: value = (byte << 24) | (byte << 8)
    #                                  (lanes 3 & 1 hold a byte, 2 & 0 are 0)
    #
    # Both patterns also run on the XOR-complemented values to catch
    # the notpackedimm12 variants (G15, G16): a value whose XOR with
    # 0xFFFFFFFF is byte- or halfword-replicated.
    family_cd_iter = () if _skip_family_probes else (
        ("byte_replicate_4", _try_byte_replicate_4, direct_vals),
        ("halfword_replicate_2", _try_halfword_replicate_lanes_31, direct_vals),
        ("byte_replicate_4_xor_inv32", _try_byte_replicate_4,
         [(i, v ^ 0xFFFFFFFF) for i, v in direct_vals] if direct_vals else []),
        ("halfword_replicate_2_xor_inv32", _try_halfword_replicate_lanes_31,
         [(i, v ^ 0xFFFFFFFF) for i, v in direct_vals] if direct_vals else []),
    )
    for tag, derep_fn, val_src in family_cd_iter:
        derep_vals = derep_fn(val_src)
        if derep_vals is None:
            continue
        rep_result = _scan_for_match(
            encodings_int=encodings_int,
            bit_width=bit_width,
            valid=derep_vals,
            candidates=candidates,
            transform="direct",
        )
        if rep_result is not None:
            rep_result["mode"] = rep_result["mode"] + f"_{tag}"
        attempts.append({"transform": f"direct_{tag}", "best": rep_result})

    # Family D — Mantissa-with-implicit-MSB + embedded shift count.
    # The ARM "modified immediate" pattern: each operand V decomposes
    # into (mantissa, shift) such that V = ((0x80 | mantissa) << K_0) >> shift.
    # Both fields live in the instruction; we find them by:
    #   1. Decomposing every operand value given a candidate K_0.
    #   2. Scanning for the mantissa field's bit positions.
    #   3. Scanning for the shift field's bit positions in the
    #      remaining (unclaimed-by-mantissa) candidates.
    # Both scans must hit rate >= 0.9 at non-overlapping ranges.
    #
    # pi32v2's packedimm12 mantissa-shift sub-variants use K_0
    # ∈ {8, 16, 24} (one per imm2627 selector). XOR-composition
    # picks up the notpackedimm12 mantissa-shift sub-variants (G17/18/19).
    md_val_sources = (
        [] if _skip_family_probes
        else [("direct_mantissa_shift", direct_vals)]
    )
    if not _skip_family_probes and direct_vals:
        md_val_sources.append(
            ("direct_mantissa_shift_xor_inv32",
             [(i, v ^ 0xFFFFFFFF) for i, v in direct_vals])
        )
    for tag_prefix, src_vals in md_val_sources:
        for k0 in (8, 16, 24):
            decomp = _try_mantissa_shift_decompose(src_vals, k0)
            if decomp is None:
                continue
            mantissa_vals, shift_vals = decomp
            m_result = _scan_for_match(
                encodings_int=encodings_int,
                bit_width=bit_width,
                valid=mantissa_vals,
                candidates=candidates,
                transform="direct",
            )
            if m_result is None or m_result["rate"] < 1.0:
                continue
            # Exclude the mantissa range from the shift's candidates so
            # the two fields land on non-overlapping bits.
            m_start, m_end = m_result["range"]
            remaining = [
                b for b in unassigned_bits
                if not (m_start <= b <= m_end)
            ]
            shift_cands = _build_imm_candidates(remaining, bit_mask)
            if not shift_cands:
                continue
            s_result = _scan_for_match(
                encodings_int=encodings_int,
                bit_width=bit_width,
                valid=shift_vals,
                candidates=shift_cands,
                transform="direct",
            )
            if s_result is None or s_result["rate"] < 1.0:
                continue
            composite = {
                "range": m_result["range"],
                "width": m_result["width"] + s_result["width"],
                "rate": 1.0,
                "matches": len(src_vals),
                "total": len(src_vals),
                "mode": f"direct_{tag_prefix}_{k0}".replace(
                    "direct_direct_", "direct_",
                ),
                "shift": 0,
                "transform": "direct",
                "implicit_prefix": 0,
                "composite_fields": [
                    (m_result["range"][0], m_result["range"][1]),
                    (s_result["range"][0], s_result["range"][1]),
                ],
            }
            # Build mode tag inline to ensure consistent format:
            # "direct_mantissa_shift_{K_0}" or
            # "direct_mantissa_shift_xor_inv32_{K_0}".
            composite["mode"] = (
                f"direct_{tag_prefix[len('direct_'):]}_{k0}"
                if tag_prefix.startswith("direct_") else
                f"direct_{tag_prefix}_{k0}"
            )
            attempts.append({
                "transform": f"direct_{tag_prefix}_{k0}",
                "best": composite,
            })

    best = _pick_best([a["best"] for a in attempts])

    # Multi-piece path: only run when single-piece is incomplete AND
    # there are ≥2 natural variable runs that multi-piece could span.
    # The "<1.0" gate is principled: when single-piece reaches 100%, any
    # bits a multi-piece config might add are necessarily uniform across
    # the training set (otherwise single-piece couldn't have achieved
    # 100%) — and uniform bits don't appear as variable runs anyway, so
    # multi-piece couldn't propose them. See SLEIGH_FOLLOWUPS analysis.
    natural_runs = _find_contiguous_ranges(unassigned_bits)
    needs_multi_piece = (
        _USE_MULTI_PIECE_SCAN  # gated off by default — imm_recovery covers this
        and (best is None or best["rate"] < 1.0)
        and len(natural_runs) >= 2
    )
    if needs_multi_piece:
        for tname, tvals in (
            ("direct", direct_vals),
            ("pc_relative_start", pcrel_start_vals),
            ("pc_relative_next", pcrel_next_vals),
        ):
            mp_result = _scan_for_multi_piece_match(
                encodings_int=encodings_int,
                bit_width=bit_width,
                valid=tvals,
                natural_runs=natural_runs,
                transform=tname,
            )
            attempts.append({"transform": tname, "best": mp_result, "multi_piece": True})

        multi_best = _pick_best(
            [a["best"] for a in attempts if a.get("multi_piece")]
        )
        # Tie-break: multi-piece wins only on STRICTLY higher rate
        # (Occam — prefer fewer pieces on equal evidence).
        if multi_best is not None and (best is None or multi_best["rate"] > best["rate"]):
            best = multi_best

    # Diagnostic pass: collect partial matches (≥0.2 rate, below
    # acceptance) so the BI LLM has concrete evidence about how each
    # transform/shift performed instead of just "no match found".
    # We collect best-per-shift per transform so a conditional-encoding
    # cluster's two competing shifts both surface (e.g. shift=0 and
    # shift=1 each ~50% on a byte/halfword mix).
    partial_matches: list[dict] = []
    if best is None:
        for tname, tvals in (
            ("direct", direct_vals),
            ("pc_relative_start", pcrel_start_vals),
            ("pc_relative_next", pcrel_next_vals),
        ):
            for sp in _scan_partial_matches_per_shift(
                encodings_int=encodings_int,
                bit_width=bit_width,
                valid=tvals,
                candidates=candidates,
                transform=tname,
                min_rate=_PARTIAL_MATCH_MIN_RATE,
            ):
                if sp["rate"] < 0.9:
                    partial_matches.append({**sp, "kind": "single"})
        if (
            _USE_MULTI_PIECE_SCAN  # gated off — same rationale as above
            and natural_runs
            and len(natural_runs) >= 2
        ):
            for tname, tvals in (
                ("direct", direct_vals),
                ("pc_relative_start", pcrel_start_vals),
                ("pc_relative_next", pcrel_next_vals),
            ):
                mp = _scan_for_multi_piece_match(
                    encodings_int=encodings_int,
                    bit_width=bit_width,
                    valid=tvals,
                    natural_runs=natural_runs,
                    transform=tname,
                    min_rate=_PARTIAL_MATCH_MIN_RATE,
                )
                if mp is not None and mp["rate"] < 0.9:
                    partial_matches.append({**mp, "kind": "multi-piece"})
        # Sort by width descending (wider candidates carry more
        # architectural information), then by rate descending. A 2-bit
        # field will mechanically match a higher fraction of samples
        # than a 5-bit field — but the 5-bit candidate is what the
        # architecture is actually using. Width-first sort surfaces
        # the architecturally meaningful candidates before the
        # incidentally-narrow fits.
        partial_matches.sort(key=lambda d: (-d["width"], -d["rate"]))
        partial_matches = partial_matches[:_PARTIAL_MATCH_TOP_N]

    return {"best": best, "attempts": attempts, "partial_matches": partial_matches}


# Threshold below which a partial match isn't worth surfacing — too
# weak to be a useful signal. Above 0.9 lives the acceptance band, so
# anything in [0.2, 0.9) is the "interesting partial" zone.
_PARTIAL_MATCH_MIN_RATE = 0.2

# Cap on partial matches per IMM passed to the LLM context. Each line
# costs tokens; this keeps the section bounded even when many shifts /
# transforms have moderate matches.
_PARTIAL_MATCH_TOP_N = 6

# Minimum cluster member count before we surface partial matches at
# all. Tiny clusters produce noisy match-rates that aren't useful.
_PARTIAL_MATCH_MIN_MEMBERS = 10


# Phase 3 (bit-split scan) caps. A cluster needs ≥ _BIT_SPLIT_MIN_PARENT
# members for the scan to even start (smaller clusters can't be split into
# two viable sub-clusters). Each candidate sub-cluster must have at least
# _BIT_SPLIT_MIN_SUB members (anything smaller is statistically too thin
# to deterministically resolve, and would yield false-positive splits).
# A bit is only accepted when the sub-clusters that newly resolve a
# parent-unresolved placeholder collectively cover at least
# _BIT_SPLIT_MIN_BENEFIT_RATIO of the parent's members — prevents accepting
# a split where only a tiny tail of members benefits.
_BIT_SPLIT_MIN_PARENT = 16
_BIT_SPLIT_MIN_SUB = 8
_BIT_SPLIT_MIN_BENEFIT_RATIO = 0.3


def _scan_for_bit_split(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    parent_fields: list[FieldMapping],
    parent_unresolved: list[str],
) -> dict | None:
    """Phase 3 deterministic split: scan every variable bit position and find
    one where splitting the cluster makes a parent-unresolved placeholder
    deterministically resolvable in at least one sub-cluster.

    Returns a Form A ``split_request`` dict if such a bit exists, else None.

    This handles the case where a cluster contains two (or more) instructions
    sharing the same text shape but using different bit layouts — neither
    single-piece nor multi-piece scans on the merged cluster can find a
    coherent encoding, but the sub-clusters individually can. The discriminator
    is invisible from the text side (e.g., a hidden opcode bit), so the BI
    LLM's text-driven split heuristics won't propose it.

    Caps keep cost bounded: at most one Phase 1+2 evaluation per (variable
    bit × 2 sub-clusters), and Phase 3 only runs when Phase 2 leaves
    placeholders unresolved.
    """
    if not parent_unresolved:
        return None
    if cluster.member_count < _BIT_SPLIT_MIN_PARENT:
        return None

    # Bits already mapped to resolved fields aren't candidates — splitting on
    # them would break a field that already works.
    mapped: set[int] = set()
    for f in parent_fields:
        if f.pieces:
            for ps, pe in f.pieces:
                mapped.update(range(ps, pe + 1))
        else:
            mapped.update(range(f.pos_start, f.pos_end + 1))

    bit_width = len(cluster.bit_mask)
    candidates = [
        b for b in range(bit_width)
        if cluster.bit_mask[b] == "x" and b not in mapped
    ]
    if not candidates:
        return None

    parent_unresolved_set = set(parent_unresolved)
    best_score = 0
    best_bit: int | None = None
    best_reason = ""

    for b in candidates:
        c0, c1 = split_cluster_by_bit(cluster, b)
        if c0.member_count < _BIT_SPLIT_MIN_SUB or c1.member_count < _BIT_SPLIT_MIN_SUB:
            continue
        # Run Phase 1+2 on each sub-cluster (no recursive Phase 3 — that's
        # the parent's job in the next iteration after the split lands).
        # `_inner_eval=True` also skips Phase 2.5/2.7/3.5: per-candidate
        # scoring only needs Phase 1's placeholder-mask resolution and
        # Phase 2's single-piece scan to decide if the split is useful.
        try:
            det0 = _resolve_fields_deterministic(
                c0, text_analysis,
                _skip_split_scan=True, _inner_eval=True,
            )
            det1 = _resolve_fields_deterministic(
                c1, text_analysis,
                _skip_split_scan=True, _inner_eval=True,
            )
        except Exception:
            continue

        newly_in_0 = parent_unresolved_set - set(det0["unresolved"])
        newly_in_1 = parent_unresolved_set - set(det1["unresolved"])
        # Score: sum of sub-cluster sizes where a parent-unresolved
        # placeholder newly resolves. Higher = more members benefit.
        score = 0
        if newly_in_0:
            score += c0.member_count
        if newly_in_1:
            score += c1.member_count
        if score == 0:
            continue

        if score > best_score:
            best_score = score
            best_bit = b
            parts = []
            if newly_in_0:
                parts.append(
                    f"bit{b}=0 ({c0.member_count}m) → resolves "
                    f"{sorted(newly_in_0)}"
                )
            if newly_in_1:
                parts.append(
                    f"bit{b}=1 ({c1.member_count}m) → resolves "
                    f"{sorted(newly_in_1)}"
                )
            best_reason = "; ".join(parts)

    if best_bit is None:
        return None
    if best_score < _BIT_SPLIT_MIN_BENEFIT_RATIO * cluster.member_count:
        return None

    return {
        "bit_position": best_bit,
        "reason": f"deterministic Phase-3 split: {best_reason}",
    }


# Coverage threshold a recovered Solution must reach before we treat
# the IMM placeholder as resolved by imm_recovery. Matches the 0.95
# gate set by Phase 0 validation; consistent with the rest of the
# pipeline's "match rate" expectations.
_IMM_RECOVERY_COVERAGE_THRESHOLD = 0.95


def _try_imm_recovery(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    imm_name: str,
    resolved_fields: list[FieldMapping],
    _result_cache: dict | None = None,
) -> FieldMapping | None:
    """Run imm_recovery.recover on a single IMM placeholder.

    Returns a FieldMapping with the recovered Solution attached (in
    `field.solution` + `field.poc_coverage`) if recovery reached the
    coverage threshold; otherwise None.

    The FieldMapping's `pos_start`/`pos_end`/`width` mirror the
    instruction-bit footprint of the recovered equation (in the
    pipeline's MSB-first numbering), so downstream consumers that
    only look at the legacy fields still see a coherent mapping.
    `encoding_type` is set from `Solution.pipeline_summary()`.

    When ``_result_cache`` is provided, the underlying RecoveryResult
    is stashed there under ``imm_name`` so Phase 3.5 can reuse it
    without re-running the GF(2) solver.
    """
    rec_cluster = build_recovery_cluster(
        cluster, text_analysis, imm_name, resolved_fields,
    )
    if rec_cluster is None:
        return None

    try:
        result = imm_recover(rec_cluster, stage=4)
    except Exception as e:
        logger.warning(
            "imm_recovery.recover raised on %s/%s: %s",
            cluster.id, imm_name, e,
        )
        return None

    if _result_cache is not None:
        _result_cache[imm_name] = result

    primary = result.primary
    if primary is None or primary.coverage_ratio < _IMM_RECOVERY_COVERAGE_THRESHOLD:
        return None

    # Translate the Solution into pipeline FieldMapping vocabulary.
    summary = primary.pipeline_summary(rec_cluster.size_bits)
    pos_start = summary.get("pos_start")
    pos_end = summary.get("pos_end")
    if pos_start is None or pos_end is None:
        return None

    pieces_raw = summary.get("pieces")
    pieces: list[tuple[int, int]] | None = None
    if pieces_raw:
        pieces = [tuple(p) for p in pieces_raw]

    value_offsets = summary.get("value_offsets")
    vo_tuple: tuple[int, ...] | None = (
        tuple(value_offsets) if value_offsets is not None else None
    )

    return FieldMapping(
        name=imm_name,
        pos_start=pos_start,
        pos_end=pos_end,
        width=summary["width"],
        match_rate=primary.coverage_ratio,
        value_mapping=None,
        encoding_type=summary["encoding_type"],
        pieces=pieces,
        value_offsets=vo_tuple,
        solution=solution_to_dict(primary),
        poc_coverage=primary.coverage_ratio,
    )


def _try_field_discriminator_split(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    fields: list[FieldMapping],
    unresolved: list[str],
) -> dict | None:
    """Phase 2.7 — try splitting on every resolved field with a
    ``value_mapping`` (REG / MOD-style tokens) and see if any of them
    cleanly resolves the leftover IMM placeholders.

    Rationale: when Phase 1 finds a placeholder like ``MOD1`` with a
    2-value token set (e.g. ``{'b': 0, 'h': 1}``), and an IMM whose
    encoding depends on that MOD value remains unresolved, the natural
    split is "by MOD's value". This costs N × (Phase 1+2+2.5) where N
    is the number of distinct token values — typically 2-4, vastly
    cheaper than Phase 3's per-bit exhaustive scan.

    Returns a ``{"field": <name>, "reason": ..., "split_bits": [low, high]}``
    dict when a discriminator field cleanly partitions the cluster into
    sub-clusters that each resolve every unresolved IMM. Returns None
    otherwise — caller falls through to Phase 3.
    """
    # Eligible discriminator fields: must have a value_mapping with ≥2
    # distinct token values, and be narrow enough that splitting is
    # tractable (a REG field with 16 values would produce 16 tiny
    # sub-clusters; cap at 8).
    candidates = [
        f for f in fields
        if f.value_mapping and len(f.value_mapping) >= 2
        and len(f.value_mapping) <= 8
    ]
    if not candidates:
        return None

    # Focus on unresolved IMM placeholders — Phase 2.7's job is to
    # find a discriminator that makes IMM encodings deterministic in
    # each sub-cluster. Unresolved REG/MOD placeholders aren't its
    # business (those are usually unresolvable for unrelated reasons
    # like single-valued data).
    unresolved_imms = {n for n in unresolved if n.startswith("IMM")}
    if not unresolved_imms:
        return None

    for f in candidates:
        try:
            subs = _split_cluster_by_field(
                cluster, f.name, f.pos_start, f.pos_end, f.value_mapping,
            )
        except Exception:
            continue
        if len(subs) < 2:
            continue  # all members fell into one bucket — not a real split

        # For each non-empty sub-cluster, run a shallow deterministic
        # pass (no recursion into Phase 3/3.5, no Phase 2.5/2.7 — those
        # are too expensive for per-candidate scoring) and check whether
        # every unresolved IMM placeholder gets resolved.
        all_resolve = True
        for sub in subs:
            sub_det = _resolve_fields_deterministic(
                sub, text_analysis,
                _skip_split_scan=True, _inner_eval=True,
            )
            sub_unresolved = {
                n for n in sub_det.get("unresolved", []) if n.startswith("IMM")
            }
            if unresolved_imms & sub_unresolved:
                all_resolve = False
                break

        if all_resolve:
            return {
                "field": f.name,
                "reason": (
                    f"deterministic Phase-2.7 split: each {f.name} value "
                    f"yields a sub-cluster where {sorted(unresolved_imms)} "
                    f"resolves cleanly"
                ),
                "split_bits": [f.pos_start, f.pos_end],
            }
    return None


def _try_imm_recovery_split_hint(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    imm_name: str,
    resolved_fields: list[FieldMapping],
    _result_cache: dict | None = None,
) -> dict | None:
    """When imm_recovery can't fit a single equation but identifies a
    `selector_hypothesis` (bits whose value partitions the samples into
    sub-formats), return a `split_request` dict pointing at the
    most-promising selector bit.

    Output shape: ``{"bit_position": int (MSB-first), "reason": str}``,
    same as `_scan_for_bit_split` and Phase 1 split_candidates — so the
    BI's existing split path consumes it without changes.

    Returns None when recovery failed entirely or when no usable
    selector hypothesis is available.

    When ``_result_cache`` contains a prior RecoveryResult for
    ``imm_name`` (e.g. populated by `_try_imm_recovery` in Phase 2.5),
    the cached result is reused — avoiding a second `recover()` call,
    which is the dominant cost of `_resolve_fields_deterministic` for
    clusters with many members.
    """
    # Cache hit?
    cached = _result_cache.get(imm_name) if _result_cache is not None else None
    if cached is not None:
        result = cached
        # We still need a recovery cluster for sample count below.
        rec_cluster = cached.cluster
    else:
        rec_cluster = build_recovery_cluster(
            cluster, text_analysis, imm_name, resolved_fields,
        )
        if rec_cluster is None:
            return None
        try:
            result = imm_recover(rec_cluster, stage=4)
        except Exception as e:
            logger.warning(
                "imm_recovery.recover raised on %s/%s during split-hint: %s",
                cluster.id, imm_name, e,
            )
            return None
        if _result_cache is not None:
            _result_cache[imm_name] = result

    # Only emit a hint when the primary didn't already resolve the field
    # at the coverage threshold (otherwise `_try_imm_recovery` already
    # handled it as a successful recovery).
    if (result.primary is not None
            and result.primary.coverage_ratio >= _IMM_RECOVERY_COVERAGE_THRESHOLD):
        return None

    selector = result.selector_hypothesis
    if not selector:
        return None

    # Pick the first selector bit — imm_recovery returns them in
    # priority order. Translate LSB-first → MSB-first for the
    # pipeline's split machinery.
    lsb_bit = selector[0]
    instr_size_bits = cluster.size * 8
    msb_bit = instr_size_bits - 1 - lsb_bit

    primary_cov = (
        result.primary.coverage_ratio if result.primary is not None else 0.0
    )
    return {
        "bit_position": msb_bit,
        "reason": (
            f"imm_recovery selector_hypothesis on {imm_name}: bit "
            f"(LSB-first={lsb_bit}, MSB-first={msb_bit}) partitions samples "
            f"into distinct sub-formats. Primary coverage was "
            f"{primary_cov:.3f} with {len(result.partials)} partial "
            f"solution(s) over {len(rec_cluster.samples)} samples."
        ),
    }


def _resolve_fields_deterministic(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    _skip_split_scan: bool = False,
    _inner_eval: bool = False,
) -> dict:
    """Full deterministic field resolution: resolved-bit analysis + IMM correlation.

    The ``_skip_split_scan`` flag suppresses the Phase 3 bit-split scan; it's
    used by Phase 3 itself when evaluating candidate sub-clusters, to prevent
    unbounded recursion. Top-level callers should leave it at the default.

    The ``_inner_eval`` flag turns this into a *shallow* sub-cluster scoring
    pass: Phase 2.5 (imm_recovery solver), Phase 2.7 (field-discriminator
    scan), and Phase 3.5 (imm_recovery selector hint) are all skipped. Used
    by the recursive scoring inside `_scan_for_bit_split` and
    `_try_field_discriminator_split` to keep per-candidate evaluation cheap.
    Phase 1 + Phase 2 single-piece is enough to assess whether a candidate
    split produces cleanly-resolvable sub-clusters in practice (structural
    splits become evident from placeholder-mask correlation alone).

    Returns:
        {
            "fields": [FieldMapping, ...],    — all deterministically resolved fields
            "unresolved": [name, ...],         — placeholders not resolved
            "unassigned_bits": [int, ...],     — variable bits not mapped to any field
            "imm_details": {name: {...}},      — details of IMM correlation attempts
            "all_resolved": bool,              — True if 0 unresolved AND 0 unassigned variable bits
            "split_request": dict | None,      — format selector detected deterministically
        }
    """
    if cluster.member_count < 2:
        return {
            "fields": [],
            "unresolved": list(text_analysis.placeholders.keys()),
            "unassigned_bits": [i for i, c in enumerate(cluster.bit_mask) if c == "x"],
            "imm_details": {},
            "all_resolved": False,
        }

    # Phase 1: Resolve fields from placeholder masks
    masks = _compute_placeholder_masks(cluster, text_analysis)
    mask_results = _resolve_fields_from_masks(cluster, text_analysis, masks)

    bit_width = len(cluster.bit_mask)
    variable_positions = {i for i in range(bit_width) if cluster.bit_mask[i] == "x"}
    unassigned = sorted(variable_positions - mask_results["mapped_positions"])

    # Build FieldMappings from resolved fields
    fields: list[FieldMapping] = []
    for name, info in mask_results["resolved"].items():
        implicit_prefix = info.get("implicit_prefix", 0)
        # If Phase 1 accepted this placeholder via the implicit-prefix
        # path (only fires for IMM-like placeholders with all-negative
        # operands), tag the encoding_type so downstream SLEIGH gen
        # emits the appropriate decoder (`field − 2^W`).
        if implicit_prefix > 0:
            field_encoding_type = f"twos_complement_implicit_{implicit_prefix}"
        else:
            field_encoding_type = "direct"
        fields.append(FieldMapping(
            name=name,
            pos_start=info["range"][0],
            pos_end=info["range"][1],
            width=info["width"],
            match_rate=info["rate"],
            value_mapping=info["value_mapping"] or None,
            encoding_type=field_encoding_type,
        ))

    # Phase 2: Try IMM correlation on unassigned bits
    imm_details: dict[str, dict] = {}
    for name in list(mask_results["unresolved"]):
        corr = _try_imm_correlation(cluster, text_analysis, unassigned, name)
        if corr is None:
            imm_details[name] = {"status": "unresolved"}
            continue
        result = corr["best"]
        attempts = corr["attempts"]
        partial_matches = corr.get("partial_matches", [])
        if result is not None:
            pieces = result.get("pieces")
            if pieces:
                # Multi-piece: pieces ordered LSB-first in operand value.
                # Canonical pos_start/pos_end = pieces[0] (LSB chunk) for
                # back-compat with consumers that only read pos_*.
                first_piece = pieces[0]
                # `value_offsets` is populated by Family E when the
                # reconstruction is gapped in operand-value space.
                # Omit (= None on the FieldMapping) when offsets are
                # tight-packed, so existing consumers behave identically.
                raw_offsets = result.get("value_offsets")
                piece_widths = tuple(p[1] - p[0] + 1 for p in pieces)
                tight = tuple(sum(piece_widths[:i]) for i in range(len(pieces)))
                vo = (
                    tuple(raw_offsets)
                    if raw_offsets is not None and tuple(raw_offsets) != tight
                    else None
                )
                fields.append(FieldMapping(
                    name=name,
                    pos_start=first_piece[0],
                    pos_end=first_piece[1],
                    width=result["width"],
                    match_rate=result["rate"],
                    value_mapping=None,
                    encoding_type=result.get("mode", "direct"),
                    pieces=[tuple(p) for p in pieces],
                    value_offsets=vo,
                ))
                matched = set()
                for ps, pe in pieces:
                    matched.update(range(ps, pe + 1))
                logger.info(
                    "IMM field %s resolved deterministically (multi-piece): "
                    "%s w=%d mode=%s rate=%.3f",
                    name,
                    " | ".join(f"[{ps}:{pe}]" for ps, pe in pieces),
                    result["width"], result["mode"], result["rate"],
                )
            else:
                composite_fields = result.get("composite_fields")
                fields.append(FieldMapping(
                    name=name,
                    pos_start=result["range"][0],
                    pos_end=result["range"][1],
                    width=result["width"],
                    match_rate=result["rate"],
                    value_mapping=None,
                    encoding_type=result.get("mode", "direct"),
                    composite_fields=(
                        [tuple(cf) for cf in composite_fields]
                        if composite_fields
                        else None
                    ),
                ))
                matched = set(range(result["range"][0], result["range"][1] + 1))
                logger.info(
                    "IMM field %s resolved deterministically: bits [%d:%d] w=%d mode=%s rate=%.3f",
                    name, result["range"][0], result["range"][1],
                    result["width"], result["mode"], result["rate"],
                )
            unassigned = [b for b in unassigned if b not in matched]
            mask_results["unresolved"].remove(name)
            imm_details[name] = {
                **result,
                "status": "resolved",
                "attempts": attempts,
            }
        else:
            imm_details[name] = {
                "status": "unresolved",
                "attempts": attempts,
                "partial_matches": partial_matches,
            }

    # Phase 2.5 — imm_recovery on placeholders Phase 2 left unresolved.
    # The GF(2) solver handles non-linear shapes (modified-immediate,
    # mantissa-shift, multi-piece XOR) that the linear scanner in Phase 2
    # can't express. Solutions reaching ≥0.95 coverage attach to the
    # FieldMapping via `field.solution`. Results are memoized so Phase
    # 3.5 (`_try_imm_recovery_split_hint`) can reuse them — `recover()`
    # is by far the dominant cost on large clusters.
    #
    # Skipped under `_inner_eval`: shallow sub-cluster scoring inside
    # Phase 3 / Phase 2.7 doesn't benefit from running the GF(2) solver
    # on every candidate sub. Phase 1 + Phase 2-single is sufficient to
    # detect "this split makes the placeholders resolvable."
    imm_recovery_results: dict = {}
    if not _inner_eval:
        for name in list(mask_results["unresolved"]):
            recovered = _try_imm_recovery(
                cluster, text_analysis, name, fields,
                _result_cache=imm_recovery_results,
            )
            if recovered is None:
                continue
            fields.append(recovered)
            # Mark every input bit the recovery touches as assigned.
            matched: set[int] = set()
            pieces = recovered.pieces or [(recovered.pos_start, recovered.pos_end)]
            for ps, pe in pieces:
                matched.update(range(ps, pe + 1))
            unassigned = [b for b in unassigned if b not in matched]
            mask_results["unresolved"].remove(name)
            imm_details[name] = {
                "status": "resolved_by_imm_recovery",
                "coverage_ratio": recovered.poc_coverage,
                "encoding_type": recovered.encoding_type,
            }
            logger.info(
                "imm_recovery resolved %s for %s: [%d:%d] w=%d enc=%s cov=%.3f",
                name, cluster.id, recovered.pos_start, recovered.pos_end,
                recovered.width, recovered.encoding_type, recovered.poc_coverage,
            )

    # Check for deterministic split candidates from Phase 1
    split_request = None
    split_candidates = mask_results.get("split_candidates", [])
    if split_candidates and mask_results["unresolved"]:
        # Pick the candidate that splits the cluster most evenly
        best_candidate = min(
            split_candidates,
            key=lambda c: abs(
                list(c["groups"].values())[0] - list(c["groups"].values())[1]
            ),
        )
        split_request = {
            "bit_position": best_candidate["bit_position"],
            "reason": best_candidate["reason"],
        }
        logger.info(
            "Deterministic split request: %s", split_request["reason"],
        )

    # Phase 2.7 — field-discriminator split scan. Triggers when Phases
    # 1+2+2.5 left an IMM unresolved AND we have a resolved REG/MOD-style
    # field with a value_mapping that could be the discriminator. Targeted
    # and cheap (N × Phase 1+2+2.5 per candidate field), vastly cheaper than
    # Phase 3's exhaustive bit-scan. Catches the c_2b_032/c_2b_059-style
    # MOD-discriminator splits that used to come from the LLM phase 4.
    if (
        not _skip_split_scan
        and not _inner_eval
        and split_request is None
        and mask_results["unresolved"]
    ):
        field_split = _try_field_discriminator_split(
            cluster, text_analysis, fields, mask_results["unresolved"],
        )
        if field_split is not None:
            split_request = field_split
            logger.info(
                "Phase 2.7 field-discriminator split for %s: %s",
                cluster.id, field_split["reason"],
            )

    # Phase 3 — bit-split scan. Triggers only when Phase 1+2 left at least
    # one placeholder unresolved AND Phase 1 didn't already propose a split.
    # The scan looks for a single variable bit whose value cleanly
    # partitions the cluster into sub-clusters where the unresolved
    # placeholder becomes deterministically resolvable in at least one sub.
    if (
        not _skip_split_scan
        and split_request is None
        and mask_results["unresolved"]
    ):
        phase3 = _scan_for_bit_split(
            cluster, text_analysis, fields, mask_results["unresolved"],
        )
        if phase3 is not None:
            split_request = phase3
            logger.info(
                "Phase 3 deterministic split for %s: %s",
                cluster.id, phase3["reason"],
            )

    # Phase 3.5 — imm_recovery selector-hypothesis fallback. When the
    # GF(2) solver can't fit one equation but identifies a set of bits
    # that look like a sub-format selector (multi-variant encoding),
    # treat the most-promising selector bit as a split request. This is
    # how the pi32v2 modified-immediate clusters (c_4b_361 et al.) get
    # split deterministically instead of being escalated to humans.
    if (
        not _skip_split_scan
        and not _inner_eval
        and split_request is None
        and mask_results["unresolved"]
    ):
        for name in list(mask_results["unresolved"]):
            if not name.startswith("IMM"):
                continue
            hint = _try_imm_recovery_split_hint(
                cluster, text_analysis, name, fields,
                _result_cache=imm_recovery_results,
            )
            if hint is not None:
                split_request = hint
                logger.info(
                    "Phase 3.5 imm_recovery split for %s: %s",
                    cluster.id, hint["reason"],
                )
                break

    return {
        "fields": fields,
        "unresolved": mask_results["unresolved"],
        "unassigned_bits": unassigned,
        "imm_details": imm_details,
        "all_resolved": len(mask_results["unresolved"]) == 0 and len(unassigned) == 0,
        "split_request": split_request,
        "placeholder_masks": masks,
    }


def _format_deterministic_context(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    det_results: dict,
    correction_feedback: str | None = None,
    known_field_widths: dict[str, int] | None = None,
) -> str:
    """Format deterministic analysis results as clear LLM context."""
    lines = [
        f"## Cluster: {cluster.id}",
        f"- Byte size: {cluster.size}",
        f"- Members: {cluster.member_count}",
        f"- Bit width: {len(cluster.bit_mask)}",
        f"- Bit mask: {cluster.bit_mask}",
        "",
        f"## Text Analysis",
        f"- Pattern: {text_analysis.pattern}",
        f"- Placeholders: {text_analysis.placeholders}",
        f"- Description: {text_analysis.description}",
        "",
        "## Sample Instructions (first 20)",
        "",
    ]
    for i, m in enumerate(cluster.members[:20]):
        lines.append(f"  {i:3d}. [@0x{m.address:08x}] {m.text}")
        lines.append(f"       bits: {m.bits}")
        lines.append(f"       tokens: {m.tokens}")
    if cluster.member_count > 20:
        lines.append(f"  ... ({cluster.member_count - 20} more members)")
    lines.append("")
    lines.append(
        "Note: `[@0x...]` is each sample's instruction PC. PC-relative"
        " branches encode `target - inst_pc` (AArch64/RISC-V) or"
        " `target - (inst_pc + instr_size)` (MIPS/x86), usually shifted."
    )
    lines.append("")

    # Resolved fields
    resolved_fields = [f for f in det_results["fields"]]
    if resolved_fields:
        lines.append("## Deterministically Resolved Fields")
        lines.append("")
        for f in resolved_fields:
            ftype = "register" if f.value_mapping else "immediate"
            line = f"- **{f.name}**: bits [{f.pos_start}:{f.pos_end}], width={f.width}, rate={f.match_rate:.3f}, type={ftype}"
            lines.append(line)
            if f.value_mapping:
                sorted_vm = sorted(f.value_mapping.items(), key=lambda x: x[1])
                mapping_str = ", ".join(f"{k}→{v}" for k, v in sorted_vm[:15])
                if len(sorted_vm) > 15:
                    mapping_str += f", ... ({len(sorted_vm) - 15} more)"
                lines.append(f"  Mapping: {{{mapping_str}}}")
            # Show IMM mode if available
            imm_info = det_results["imm_details"].get(f.name)
            if imm_info and isinstance(imm_info, dict) and "mode" in imm_info:
                lines.append(f"  Encoding: {imm_info['mode']}")
        lines.append("")
        lines.append("→ These fields were resolved algorithmically. Override only with strong evidence.")
        lines.append("")

    # Unresolved fields
    if det_results["unresolved"]:
        lines.append("## Unresolved Fields (your task)")
        lines.append("")
        for name in det_results["unresolved"]:
            col = text_analysis.placeholders.get(name, "?")
            imm_info = det_results["imm_details"].get(name, {})
            lines.append(f"- **{name}** (column {col})")
            if imm_info.get("status") == "unresolved":
                attempts = imm_info.get("attempts", [])
                if attempts:
                    lines.append(
                        f"  Deterministic attempts (all transforms × shifts × ranges,"
                        f" threshold rate ≥ 0.9):"
                    )
                    for a in attempts:
                        b = a.get("best")
                        if b is None:
                            lines.append(
                                f"    {a['transform']:<20s}: no position/width/shift reached the threshold"
                            )
                        else:
                            lines.append(
                                f"    {a['transform']:<20s}: best bits[{b['range'][0]}:{b['range'][1]}]"
                                f" w={b['width']} rate={b['rate']:.2f} mode={b['mode']}"
                            )
                else:
                    lines.append(
                        f"  Tried direct, two's complement, shifted, and PC-relative"
                        f" on unassigned bits — no match found."
                    )
                lines.append(
                    f"  May be split across non-contiguous ranges or use a non-standard encoding."
                )
                # Partial matches: highest-rate (transform, shift, range)
                # configurations that fell below the 0.9 acceptance threshold.
                # Surfaced so the LLM has concrete evidence about how each
                # transform performed instead of just "no match." Suppressed
                # on tiny clusters where the rates would be noisy.
                partial = imm_info.get("partial_matches") or []
                if partial and cluster.member_count >= _PARTIAL_MATCH_MIN_MEMBERS:
                    lines.append(
                        f"  Partial matches (rate ≥ {_PARTIAL_MATCH_MIN_RATE},"
                        f" below 0.9 acceptance):"
                    )
                    for p in partial:
                        kind = p.get("kind", "single")
                        if kind == "multi-piece":
                            pcs = p.get("pieces", [])
                            range_str = " | ".join(f"[{a}:{b}]" for a, b in pcs)
                        else:
                            r = p["range"]
                            range_str = f"[{r[0]}:{r[1]}]"
                        matches = p.get("matches", "?")
                        total = p.get("total", "?")
                        lines.append(
                            f"    {p['transform']} shift={p['shift']} {kind}"
                            f" {range_str} w={p['width']} →"
                            f" matched {p['rate']*100:.1f}% ({matches}/{total} samples)"
                        )
        lines.append("")

    # Column value statistics for unresolved placeholders
    placeholder_masks = det_results.get("placeholder_masks", {})
    unresolved_with_masks = [
        name for name in det_results["unresolved"]
        if name in placeholder_masks
    ]
    if unresolved_with_masks:
        lines.append("## Column Value Statistics (unresolved fields)")
        lines.append("")
        for name in unresolved_with_masks:
            col = text_analysis.placeholders.get(name, "?")
            groups = placeholder_masks[name]
            lines.append(f"### {name} (column {col}) — {len(groups)} unique values")
            # Show top values by count, limit to 20
            sorted_groups = sorted(groups.items(), key=lambda x: -x[1]["count"])
            for tok, info in sorted_groups[:20]:
                resolved_str = ",".join(str(r) for r in info["resolved"]) if info["resolved"] else "none"
                lines.append(
                    f"  {tok:>10s} ({info['count']:>4d} samples): "
                    f"mask={info['mask']}  resolved=[{resolved_str}]"
                )
            if len(groups) > 20:
                lines.append(f"  ... and {len(groups) - 20} more values")
            lines.append("")

    # Unassigned bits
    unassigned = det_results["unassigned_bits"]
    if unassigned:
        ua_ranges = _find_contiguous_ranges(unassigned)
        ranges_str = ", ".join(f"[{s}:{e}] (w={e - s + 1})" for s, e in ua_ranges)
        lines.append(f"## Unassigned Variable Bits")
        lines.append(f"")
        lines.append(f"Positions: {unassigned}")
        lines.append(f"Ranges: {ranges_str}")
        lines.append(f"Total: {len(unassigned)} bits")
        lines.append(f"")
        lines.append(f"→ These bits vary across samples but are not mapped to any field.")
        lines.append(f"  They likely encode the unresolved fields listed above.")
        lines.append("")

    # Known field widths from KB
    if known_field_widths:
        lines.append("## Known Field Widths from KB")
        for field_type, width in known_field_widths.items():
            lines.append(
                f"- {field_type.capitalize()} fields: {width} bits "
                f"(confirmed across multiple instructions with match_rate >= 0.9)"
            )
        lines.append("  → Prefer this width for register placeholders unless evidence strongly contradicts it.")
        lines.append("")

    # Correction feedback
    if correction_feedback:
        lines.extend([
            "## Supervisor Feedback (correction requested)",
            "**Reminder:** All positions are string positions (0=MSB, left-to-right).",
            correction_feedback,
        ])

    return "\n".join(lines)


def _infer_field_widths(knowledge: dict[str, KnowledgeEntryV4]) -> dict[str, int]:
    """Scan confirmed instruction entries for consistent register field widths.

    Returns e.g. {"register": 3} if 2+ entries agree on the same width
    for register fields with match_rate >= 0.9.
    """
    width_counts: dict[str, dict[int, int]] = {}  # field_type -> {width: count}
    for entry in knowledge.values():
        if not isinstance(entry, InstructionEntry):
            continue
        for f in entry.fields:
            if f.match_rate < 0.9 or f.value_mapping is None:
                continue
            # Fields with value_mapping are register fields
            bucket = "register"
            counts = width_counts.setdefault(bucket, {})
            counts[f.width] = counts.get(f.width, 0) + 1

    result: dict[str, int] = {}
    for field_type, counts in width_counts.items():
        best_width = max(counts, key=counts.get)
        if counts[best_width] >= 2:
            result[field_type] = best_width
    return result


def _extract_operands_from_text(
    pattern: str,
    text: str,
) -> dict[str, str]:
    """Extract operand values from instruction text using the text analysis pattern.

    Converts e.g. "addi {REG1}, {REG2}, #{IMM1}" into a regex and matches
    against "addi r5, r5, #33" → {"REG1": "r5", "REG2": "r5", "IMM1": "33"}.

    Whitespace around punctuation (, ( ) # $) is treated as optional so that
    patterns with spaces ("lw {R1} , {I1} ( {R2} )") match text without them
    ("lw a0,-32744(gp)").
    """
    placeholder_re = re.compile(r"\{(\w+)\}")
    parts = placeholder_re.split(pattern)
    regex_parts: list[str] = []
    group_names: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            # Make whitespace around punctuation optional
            escaped = re.escape(part)
            escaped = re.sub(r"\\\s+", r"\\s*", escaped)
            regex_parts.append(escaped)
        else:
            regex_parts.append(f"(?P<{part}>\\S+)")
            group_names.append(part)
    m = re.fullmatch("".join(regex_parts), text)
    if m:
        return {name: m.group(name) for name in group_names}
    return {}


# Matches hex (0x1f, 0xFF), decimal (42, -8), and bare hex without prefix
_NUM_RE = re.compile(r"(?<![a-zA-Z])(-?0x[0-9a-fA-F]+|-?\d+)")


def _extract_num_from_text(text: str, tokens: list[str], col: int) -> str:
    """Extract numeric value for a NUM token at col from raw instruction text.

    Handles both decimal and hex (0x...) literals. Returns the n-th number
    matching the n-th NUM column position.
    """
    numbers = _NUM_RE.findall(text)
    num_index = sum(1 for t in tokens[:col] if t == "NUM")
    if num_index < len(numbers):
        return numbers[num_index]
    return "NUM"


def _run_field_correlator(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    knowledge: dict[str, KnowledgeEntryV4],
) -> tuple[list[FieldMapping], list[str], dict]:
    """Run deterministic field correlation before LLM analysis.

    Returns (mapped_fields, unmapped_placeholder_names, analysis_hints).
    analysis_hints contains:
      - imm_min_bits: {name: min_bits_needed} for immediate fields
      - unassigned_bits: list of unassigned variable bit positions (standard numbering)
    Skipped when cluster has < 2 members (no variation to correlate).
    Match rates are scaled by sample confidence: min(1.0, n_samples / 5).
    """
    placeholders = text_analysis.placeholders

    # Auto-promote NUM-only columns not in placeholders to synthetic IMM placeholders
    placeholders = dict(text_analysis.placeholders)  # mutable copy
    placeholder_cols = set(placeholders.values())
    max_cols = max((len(m.tokens) for m in cluster.members), default=0)
    imm_idx = max(
        (int(n[3:]) for n in placeholders if re.fullmatch(r"IMM\d+", n)),
        default=0,
    )
    for col in range(max_cols):
        if col in placeholder_cols:
            continue
        col_tokens = {m.tokens[col] for m in cluster.members if col < len(m.tokens)}
        if col_tokens != {"NUM"}:
            continue
        imm_idx += 1
        name = f"IMM{imm_idx}"
        placeholders[name] = col
        logger.info("Auto-promoted NUM column %d as placeholder %s", col, name)

    if cluster.member_count < 2:
        return [], list(placeholders.keys()), {}

    encodings = [m.bits for m in cluster.members]

    # Build per-member operand values, stripping immediate prefixes.
    # When tokenizer replaced a value with "NUM", extract from member.text.
    operand_values: list[dict[str, str]] = []
    for m in cluster.members:
        ops: dict[str, str] = {}
        text_ops: dict[str, str] | None = None  # lazy extraction
        for name, col in placeholders.items():
            if col < len(m.tokens):
                tok = m.tokens[col].lstrip("#$")
                if tok == "NUM":
                    if text_ops is None:
                        text_ops = _extract_operands_from_text(
                            text_analysis.pattern, m.text,
                        )
                    tok = text_ops.get(name, "").lstrip("#$")
                    if not tok or tok == "NUM":
                        tok = _extract_num_from_text(m.text, m.tokens, col)
                ops[name] = tok
        operand_values.append(ops)

    # Build register hypotheses from KB or token patterns
    register_hypotheses: dict[str, int] = {}
    for entry in knowledge.values():
        if isinstance(entry, RegisterEntry):
            register_hypotheses[entry.name] = entry.encoding

    if not register_hypotheses:
        seen: set[str] = set()
        for ops in operand_values:
            seen.update(ops.values())
        for tok in seen:
            reg_match = re.fullmatch(r"r(\d+)", tok)
            if reg_match:
                register_hypotheses[tok] = int(reg_match.group(1))

    try:
        results = field_correlator(
            encodings, operand_values, register_hypotheses or None,
        )
    except (InsufficientDataError, ValueError):
        return [], list(placeholders.keys()), {}

    # Convert correlator results → FieldMapping (string positions, 0=MSB)
    # Correlator returns string positions directly — no conversion needed.
    # Scale match_rate by sample confidence so small clusters don't auto-skip LLM.
    bit_width = len(encodings[0])
    sample_confidence = min(1.0, cluster.member_count / 5)
    mapped: list[FieldMapping] = []
    mapped_names: set[str] = set()
    for r in results:
        pos_end, pos_start = r["bit_range"]  # correlator returns (end, start)
        # Invert value_mapping: correlator → {int: str}, FieldMapping → {str: int}
        vm: dict[str, int] | None = None
        if r["mapping_type"] == "register":
            vm = {v: k for k, v in r["value_mapping"].items()}
        mapped.append(FieldMapping(
            name=r["operand"],
            pos_start=pos_start,
            pos_end=pos_end,
            width=pos_end - pos_start + 1,
            match_rate=r["correlation"] * sample_confidence,
            value_mapping=vm,
        ))
        mapped_names.add(r["operand"])

    # Post-correlator IMM validation: check if max observed value fits the
    # field width. If not, try extending into adjacent unassigned variable bits.
    bit_mask = cluster.bit_mask
    variable_positions = {i for i, c in enumerate(bit_mask) if c == "x"}
    assigned_str_positions: set[int] = set()
    for r in results:
        str_end, str_start = r["bit_range"]
        assigned_str_positions.update(range(str_start, str_end + 1))
    unassigned = variable_positions - assigned_str_positions

    validated: list[FieldMapping] = []
    for fm in mapped:
        if fm.value_mapping is not None:
            # Register field — no width validation needed
            validated.append(fm)
            continue

        # Get max observed absolute value for this IMM field
        max_abs = 0
        has_negative = False
        for ops in operand_values:
            tok = ops.get(fm.name, "")
            try:
                v = int(tok, 0)
                max_abs = max(max_abs, abs(v))
                if v < 0:
                    has_negative = True
            except ValueError:
                pass

        needed_bits = max_abs.bit_length() + (1 if has_negative else 0)
        needs_width_fix = max_abs > 0 and needed_bits > fm.width
        # Check for adjacent fixed bits that are likely part of the field:
        # fixed-one → sign extension (negative values), fixed-zero → zero extension.
        has_adjacent_ones = has_negative and (
            (fm.pos_start - 1 >= 0 and bit_mask[fm.pos_start - 1] == "1")
            or (fm.pos_end + 1 < len(bit_mask) and bit_mask[fm.pos_end + 1] == "1")
        )
        has_adjacent_zeros = (
            (fm.pos_start - 1 >= 0 and bit_mask[fm.pos_start - 1] == "0")
            or (fm.pos_end + 1 < len(bit_mask) and bit_mask[fm.pos_end + 1] == "0")
        )
        if max_abs == 0 or (not needs_width_fix and not has_adjacent_ones and not has_adjacent_zeros):
            validated.append(fm)
            continue

        # Extend IMM fields into adjacent bits:
        # 1. Unassigned variable bits (always)
        # 2. Fixed-one bits when negative (sign extension)
        # 3. Fixed-zero bits (zero extension / upper bits of wider field)
        # Stages are validated independently — zero extension only if sign
        # extension alone isn't sufficient.
        ext_start, ext_end = fm.pos_start, fm.pos_end
        while ext_start - 1 in unassigned:
            ext_start -= 1
        while ext_end + 1 in unassigned:
            ext_end += 1
        if has_negative:
            # Sign extension: absorb all adjacent fixed-one bits
            while ext_start - 1 >= 0 and bit_mask[ext_start - 1] == "1" and ext_start - 1 not in assigned_str_positions:
                ext_start -= 1
            while ext_end + 1 < len(bit_mask) and bit_mask[ext_end + 1] == "1" and ext_end + 1 not in assigned_str_positions:
                ext_end += 1
        # Snapshot after sign extension — zero extension is additive
        sign_ext_start, sign_ext_end = ext_start, ext_end
        # Zero extension: absorb all adjacent fixed-zero bits
        while ext_start - 1 >= 0 and bit_mask[ext_start - 1] == "0" and ext_start - 1 not in assigned_str_positions:
            ext_start -= 1
        while ext_end + 1 < len(bit_mask) and bit_mask[ext_end + 1] == "0" and ext_end + 1 not in assigned_str_positions:
            ext_end += 1

        # Check if extended range matches all values
        extended_vals = extract_bit_range(encodings, ext_end, ext_start)
        int_vals = []
        for ops in operand_values:
            tok = ops.get(fm.name, "")
            try:
                int_vals.append(int(tok, 0))
            except ValueError:
                int_vals.append(-1)

        def _validate_range(rs: int, re: int) -> float:
            vals = extract_bit_range(encodings, re, rs)
            w = re - rs + 1
            ok = 0
            for ev, iv in zip(vals, int_vals):
                if ev == iv:
                    ok += 1
                elif iv < 0:
                    tc = (1 << w) + iv
                    if 0 <= tc and ev == tc:
                        ok += 1
            return ok / len(encodings)

        ext_rate = _validate_range(ext_start, ext_end)

        # If full extension (sign + zero) fails, fall back to sign-only
        if ext_rate < 0.9 and (sign_ext_start, sign_ext_end) != (ext_start, ext_end):
            sign_rate = _validate_range(sign_ext_start, sign_ext_end)
            if sign_rate >= 0.9:
                ext_start, ext_end, ext_rate = sign_ext_start, sign_ext_end, sign_rate

        if ext_rate >= 0.9 and (ext_start, ext_end) != (fm.pos_start, fm.pos_end):
            reason = "sign extension" if has_adjacent_ones else "zero extension"
            logger.info(
                "Extended IMM field %s from [%d:%d] to [%d:%d] (%s, max_abs=%d needed %d bits)",
                fm.name, fm.pos_start, fm.pos_end, ext_start, ext_end,
                reason, max_abs, needed_bits,
            )
            validated.append(FieldMapping(
                name=fm.name,
                pos_start=ext_start,
                pos_end=ext_end,
                width=ext_end - ext_start + 1,
                match_rate=ext_rate * sample_confidence,
                value_mapping=None,
            ))
            # Update assigned positions
            assigned_str_positions.update(range(ext_start, ext_end + 1))
            unassigned = variable_positions - assigned_str_positions
        elif needs_width_fix:
            logger.warning(
                "IMM field %s too narrow (%d bits for max_abs=%d) "
                "and extension to [%d:%d] failed (rate=%.2f), demoting",
                fm.name, fm.width, max_abs,
                ext_start, ext_end, ext_rate,
            )
            # Demote: remove from mapped so LLM handles it
            mapped_names.discard(fm.name)
        else:
            # Extension attempt failed — keep original field as-is
            validated.append(fm)

    mapped = validated
    unmapped = [n for n in placeholders if n not in mapped_names]

    # For unmapped immediates, try split field detection
    for name in list(unmapped):
        col = placeholders[name]
        int_vals: list[int] = []
        parseable = True
        for member in cluster.members:
            if col >= len(member.tokens):
                parseable = False
                break
            tok = member.tokens[col].lstrip("#$")
            if tok == "NUM":
                text_ops = _extract_operands_from_text(
                    text_analysis.pattern, member.text,
                )
                tok = text_ops.get(name, tok).lstrip("#$")
            try:
                int_vals.append(int(tok, 0))
            except ValueError:
                parseable = False
                break
        if not parseable or len(int_vals) < 2:
            continue
        try:
            split = detect_split_fields(encodings, int_vals)
        except InsufficientDataError:
            continue
        if split is not None:
            logger.info(
                "Split field detected for %s: %s",
                name,
                [(p["bit_range"], p["position"]) for p in split],
            )

    # Build analysis hints for LLM context
    imm_min_bits: dict[str, int] = {}
    for name in placeholders:
        max_abs = 0
        has_neg = False
        for ops in operand_values:
            tok = ops.get(name, "")
            try:
                v = int(tok, 0)
                max_abs = max(max_abs, abs(v))
                if v < 0:
                    has_neg = True
            except ValueError:
                pass
        if max_abs > 0:
            imm_min_bits[name] = max_abs.bit_length() + (1 if has_neg else 0)

    # Unassigned variable bits — already string positions
    unassigned_std = sorted(unassigned)

    # Detect fixed-zero bits adjacent to IMM fields that could be
    # upper bits that never got set because sample values are too small.
    fixed_zero_positions = {i for i, c in enumerate(bit_mask) if c == "0"}
    suspect_zeros: dict[str, list[int]] = {}
    for fm in mapped:
        if fm.value_mapping is not None:
            continue  # register, skip
        min_bits = imm_min_bits.get(fm.name, 0)
        if min_bits == 0:
            continue
        # Walk outward from the IMM field looking for fixed-zero neighbors
        zeros: list[int] = []
        pos = fm.pos_start - 1
        while pos >= 0 and pos in fixed_zero_positions:
            zeros.append(pos)
            pos -= 1
        pos = fm.pos_end + 1
        while pos < bit_width and pos in fixed_zero_positions:
            zeros.append(pos)
            pos += 1
        if zeros:
            suspect_zeros[fm.name] = sorted(zeros)

    # Detect fixed-one bits adjacent to IMM fields that could be
    # sign-extension bits for negative values.
    fixed_one_positions = {i for i, c in enumerate(bit_mask) if c == "1"}
    suspect_ones: dict[str, list[int]] = {}
    for fm in mapped:
        if fm.value_mapping is not None:
            continue  # register, skip
        # Walk outward from the IMM field looking for fixed-one neighbors
        ones: list[int] = []
        pos = fm.pos_start - 1
        while pos >= 0 and pos in fixed_one_positions:
            ones.append(pos)
            pos -= 1
        pos = fm.pos_end + 1
        while pos < bit_width and pos in fixed_one_positions:
            ones.append(pos)
            pos += 1
        if ones:
            suspect_ones[fm.name] = sorted(ones)

    # Detect sign tokens: columns that are exclusively "+" or "-"
    # preceding a placeholder or NUM column.
    sign_tokens: dict[str, str] = {}
    for name, col in placeholders.items():
        if col > 0:
            left_values = set()
            for m in cluster.members:
                if col - 1 < len(m.tokens):
                    left_values.add(m.tokens[col - 1])
            if left_values == {"+"}:
                sign_tokens[name] = "+"
            elif left_values == {"-"}:
                sign_tokens[name] = "-"

    # Also detect NUM columns not in placeholders (e.g. when NUM token
    # is the raw value, not a named placeholder).
    all_cols = max((len(m.tokens) for m in cluster.members), default=0)
    placeholder_cols = set(placeholders.values())
    for col in range(all_cols):
        col_tokens = {m.tokens[col] for m in cluster.members if col < len(m.tokens)}
        if col_tokens != {"NUM"}:
            continue
        if col in placeholder_cols:
            continue
        if col > 0:
            left_values = {m.tokens[col - 1] for m in cluster.members if col - 1 < len(m.tokens)}
            if left_values == {"-"}:
                sign_tokens[f"_col{col}"] = "-"
            elif left_values == {"+"}:
                sign_tokens[f"_col{col}"] = "+"

    analysis_hints = {
        "imm_min_bits": imm_min_bits,
        "unassigned_bits": unassigned_std,
        "suspect_fixed_zeros": suspect_zeros,
        "suspect_fixed_ones": suspect_ones,
        "sign_tokens": sign_tokens,
    }

    return mapped, unmapped, analysis_hints


def _merge_with_correlator(
    llm_fields: list[FieldMapping],
    correlator_fields: list[FieldMapping],
    bit_mask: str | None = None,
) -> list[FieldMapping]:
    """Merge LLM fields with correlator results, preferring correlator for conflicts.

    Exception: for immediate (non-register) fields, prefer the LLM when:
      - the correlator's width is ≤ 2 and the LLM found width ≥ 4, or
      - the correlator's bit range falls entirely within fixed opcode bits.
    """
    corr_by_name = {f.name: f for f in correlator_fields}
    merged: list[FieldMapping] = []
    seen_names: set[str] = set()

    for lf in llm_fields:
        if lf.name in corr_by_name:
            cf = corr_by_name[lf.name]
            if (lf.pos_start, lf.pos_end) != (cf.pos_start, cf.pos_end):
                is_imm = cf.value_mapping is None
                corr_in_fixed = False
                if bit_mask and is_imm:
                    corr_bits = set(range(cf.pos_start, cf.pos_end + 1))
                    variable_bits = {i for i, c in enumerate(bit_mask) if c == "x"}
                    corr_in_fixed = len(corr_bits & variable_bits) == 0

                prefer_llm = is_imm and (
                    (cf.width <= 2 and lf.width >= 4) or corr_in_fixed
                )
                if prefer_llm:
                    logger.info(
                        "LLM overrides correlator on %s: "
                        "LLM=[%d:%d] w=%d vs correlator=[%d:%d] w=%d "
                        "(correlator IMM too narrow or in fixed bits)",
                        lf.name, lf.pos_start, lf.pos_end, lf.width,
                        cf.pos_start, cf.pos_end, cf.width,
                    )
                    merged.append(FieldMapping(
                        name=lf.name,
                        pos_start=lf.pos_start,
                        pos_end=lf.pos_end,
                        width=lf.width,
                        match_rate=min(lf.match_rate, 0.8),
                        value_mapping=lf.value_mapping,
                    ))
                else:
                    logger.warning(
                        "LLM disagrees with correlator on %s: "
                        "LLM=[%d:%d] vs correlator=[%d:%d], preferring correlator",
                        lf.name, lf.pos_start, lf.pos_end, cf.pos_start, cf.pos_end,
                    )
                    merged.append(cf)
            else:
                merged.append(cf)
        else:
            # LLM-only field — cap match_rate at 0.8
            merged.append(FieldMapping(
                name=lf.name,
                pos_start=lf.pos_start,
                pos_end=lf.pos_end,
                width=lf.width,
                match_rate=min(lf.match_rate, 0.8),
                value_mapping=lf.value_mapping,
            ))
        seen_names.add(lf.name)

    # Add correlator fields the LLM didn't produce
    for cf in correlator_fields:
        if cf.name not in seen_names:
            merged.append(cf)

    return merged


def _build_context(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    placeholder_masks: dict[str, dict[str, dict]],
    correction_feedback: str | None = None,
    known_field_widths: dict[str, int] | None = None,
    correlator_fields: list[FieldMapping] | None = None,
    analysis_hints: dict | None = None,
) -> str:
    """Build the context message for the bit interpreter."""
    lines = [
        f"## Cluster: {cluster.id}",
        f"- Byte size: {cluster.size}",
        f"- Members: {cluster.member_count}",
        f"- Bit width: {len(cluster.bit_mask)}",
        f"- Bit mask: {cluster.bit_mask}",
        "",
        f"## Text Analysis",
        f"- Pattern: {text_analysis.pattern}",
        f"- Placeholders: {text_analysis.placeholders}",
        f"- Description: {text_analysis.description}",
        "",
        "## Pre-computed Placeholder Masks",
        "",
    ]

    if correlator_fields:
        lines.append("## Pre-Computed Field Correlations (deterministic)")
        high_confidence = all(cf.match_rate >= 0.95 for cf in correlator_fields)
        if not high_confidence:
            lines.append(f"Note: confidence scaled by sample size ({cluster.member_count} members). Verify these results.")
        for cf in correlator_fields:
            ftype = "register" if cf.value_mapping else "immediate"
            desc = f"- {cf.name}: bits [{cf.pos_start}:{cf.pos_end}], width={cf.width}, confidence={cf.match_rate:.2f}, type={ftype}"
            if cf.value_mapping:
                mapping_str = ", ".join(f"{k}:{v}" for k, v in sorted(cf.value_mapping.items()))
                desc += f", mapping={{{mapping_str}}}"
            lines.append(desc)
        if high_confidence:
            lines.append("→ These are algorithmically verified. Override only with strong evidence.")
        else:
            lines.append("→ Use these as starting hypotheses. Verify with samples, especially for wider fields.")
        lines.append("")

    if analysis_hints:
        imm_min = analysis_hints.get("imm_min_bits", {})
        unassigned = analysis_hints.get("unassigned_bits", [])
        suspect = analysis_hints.get("suspect_fixed_zeros", {})
        suspect_ones = analysis_hints.get("suspect_fixed_ones", {})
        sign_info = analysis_hints.get("sign_tokens", {})
        if imm_min or unassigned or suspect or suspect_ones or sign_info:
            lines.append("## Bit Budget Analysis")
            for name, min_bits in imm_min.items():
                lines.append(f"- {name}: max observed value needs at least {min_bits} bits")
            if unassigned:
                bits_str = ", ".join(str(b) for b in unassigned)
                lines.append(f"- Unassigned variable bits (string position, 0=MSB): [{bits_str}]")
                lines.append("  → These bits vary across samples but are not yet mapped to any field.")
            for name, zeros in suspect.items():
                bits_str = ", ".join(str(b) for b in zeros)
                lines.append(
                    f"- {name}: adjacent fixed-zero bits [{bits_str}] "
                    f"may be upper bits that are always 0 because sample values are small."
                )
                lines.append(
                    f"  → Check if {name} field should be wider by including these bits."
                )
            for name, ones in suspect_ones.items():
                bits_str = ", ".join(str(b) for b in ones)
                lines.append(
                    f"- {name}: adjacent fixed-one bits [{bits_str}] "
                    f"may be sign-extension bits if this field encodes negative values."
                )
                lines.append(
                    f"  → If values are signed/negative, the actual field may be wider (include these bits)."
                )
            for name, sign in sign_info.items():
                desc = "negative" if sign == "-" else "positive"
                lines.append(
                    f"- {name}: preceded by '{sign}' sign token → values are {desc}."
                )
                if sign == "-":
                    lines.append(
                        f"  → Expect two's complement encoding. Adjacent fixed-one bits are likely sign extension."
                    )
            lines.append("")

    for name, groups in placeholder_masks.items():
        col = text_analysis.placeholders.get(name, "?")
        lines.append(f"### {name} (column {col})")
        for tok, info in groups.items():
            resolved_str = ",".join(str(r) for r in info["resolved"]) if info["resolved"] else "none"
            lines.append(f"  {tok:10s} ({info['count']:3d} samples): mask {info['mask']}  resolved bits: [{resolved_str}]")
        lines.append("")

    if known_field_widths:
        lines.append("## Known Field Widths from KB")
        for field_type, width in known_field_widths.items():
            lines.append(
                f"- {field_type.capitalize()} fields: {width} bits "
                f"(confirmed across multiple instructions with match_rate >= 0.9)"
            )
        lines.append("  → Prefer this width for register placeholders unless evidence strongly contradicts it.")
        lines.append("")

    if correction_feedback:
        lines.extend([
            "## Supervisor Feedback (correction requested)",
            "**Reminder:** All positions in this context are string positions (0=MSB, left-to-right).",
            correction_feedback,
        ])

    return "\n".join(lines)


def bit_interpreter_node(state: PipelineState, config: PipelineConfig) -> dict:
    """Bit interpreter node — produces BitMapping for the current cluster."""
    cluster_id = state["current_cluster"]
    cluster = state["clusters"][cluster_id]
    iteration = state.get("iteration", 0)

    # Get the text analysis for this cluster
    ta_id = f"ta_{cluster_id}"
    text_analysis = state["text_analyses"][ta_id]

    # Check for correction feedback
    correction_feedback = None
    if state.get("correction_target") == "bit_interpreter":
        correction_feedback = state.get("correction_feedback")

    # Infer known field widths from KB for consistency signal
    knowledge = state.get("knowledge", {})
    known_field_widths = _infer_field_widths(knowledge)

    # Run new deterministic analysis (resolved bits + IMM correlation)
    det_results = _resolve_fields_deterministic(cluster, text_analysis)

    # Check for deterministic split request — handle before LLM decision
    det_split = det_results.get("split_request")
    if det_split and not correction_feedback:
        split_request = det_split
    else:
        split_request = None

    all_resolved = det_results["all_resolved"] and not correction_feedback and not det_split

    if all_resolved:
        # Skip LLM — everything resolved deterministically
        current_agent_name.set("bit_interpreter")
        current_agent_iteration.set(iteration)
        emit_event(AgentStartEvent(agent="bit_interpreter", iteration=iteration))
        field_summary = ", ".join(
            f"{f.name}=[{f.pos_start}:{f.pos_end}] rate={f.match_rate:.2f}"
            for f in det_results["fields"]
        )
        emit_event(LLMResponseEvent(
            text_preview=f"All fields resolved deterministically: {field_summary}",
            tool_call_count=0,
            is_final=True,
        ))
        emit_event(AgentEndEvent(agent="bit_interpreter", iteration=iteration))
        logger.info(
            "All fields resolved deterministically for %s (0 unassigned bits), skipping LLM",
            cluster_id,
        )
        fields = det_results["fields"]
        tool_log: list = []
        unmapped_placeholders: list[str] = []
        unmapped_bit_ranges: list[tuple[int, int]] = []
        notes = ["All fields resolved deterministically (resolved-bit analysis + IMM correlation)"]
        split_request = None
    elif det_split:
        # Deterministic split detected — skip LLM, just request the split
        current_agent_name.set("bit_interpreter")
        current_agent_iteration.set(iteration)
        emit_event(AgentStartEvent(agent="bit_interpreter", iteration=iteration))
        emit_event(LLMResponseEvent(
            text_preview=f"Format selector detected: {det_split['reason']}",
            tool_call_count=0,
            is_final=True,
        ))
        emit_event(AgentEndEvent(agent="bit_interpreter", iteration=iteration))
        logger.info(
            "Deterministic split for %s: %s",
            cluster_id, det_split["reason"],
        )
        fields = det_results["fields"]
        tool_log = []
        unmapped_placeholders = det_results["unresolved"]
        unmapped_bit_ranges = []
        notes = [f"Format selector detected: {det_split['reason']}"]
    else:
        # No LLM fallback. After Phases 1+2+2.5 (imm_recovery) and the
        # Phase 3 split scan, anything still unresolved is surfaced as
        # `unmapped_placeholders` for the supervisor to act on. The
        # previous LLM-driven IMM analysis produced low-confidence
        # guesses (capped at match_rate=0.8) that frequently turned
        # into silent wrong-encoding entries (e.g. c_4b_361 "12-bit
        # bit-clear mask" hallucination). imm_recovery's GF(2) solver
        # supersedes it for the immediate-recovery work; structural
        # issues that survive deterministic analysis are now genuine
        # escalation signals, not opportunities for further guessing.
        current_agent_name.set("bit_interpreter")
        current_agent_iteration.set(iteration)
        emit_event(AgentStartEvent(agent="bit_interpreter", iteration=iteration))
        emit_event(LLMResponseEvent(
            text_preview=(
                f"Deterministic analysis incomplete: "
                f"{len(det_results['unresolved'])} unresolved, "
                f"{len(det_results['unassigned_bits'])} unassigned bits"
            ),
            tool_call_count=0,
            is_final=True,
        ))
        emit_event(AgentEndEvent(agent="bit_interpreter", iteration=iteration))
        logger.info(
            "Deterministic analysis incomplete for %s: unresolved=%s, "
            "unassigned_bits=%d. Surfacing unmapped_placeholders for "
            "supervisor decision (no LLM fallback).",
            cluster_id,
            det_results["unresolved"],
            len(det_results["unassigned_bits"]),
        )
        fields = det_results["fields"]
        tool_log = []
        unmapped_placeholders = list(det_results["unresolved"])
        unmapped_bit_ranges = []
        notes = [
            "Deterministic analysis (Phase 1 + 2 + imm_recovery) did not "
            "resolve all placeholders. Supervisor decides next step."
        ]
        split_request = None

    bm_id = f"bm_{cluster_id}"
    bit_mapping = BitMapping(
        id=bm_id,
        cluster_id=cluster_id,
        iteration=iteration,
        fields=fields,
        unmapped_placeholders=unmapped_placeholders,
        unmapped_bit_ranges=unmapped_bit_ranges,
        notes=notes,
        split_request=split_request,
    )

    # Handle split request: create sub-clusters and mark original as SPLIT.
    # Two forms supported:
    #   {"bit_position": N, "reason": "..."}  — split into two sub-clusters
    #     by the value of a single bit. Used when the cluster mixes two
    #     encoding formats discriminated by a format-selector bit.
    #   {"field": "<name>", "reason": "..."}  — split into N sub-clusters
    #     by the value of an already-resolved discriminator field that
    #     controls how another field is encoded (e.g., MOD1='b' vs 'h'
    #     determining whether IMM1 is direct or shift_right_1). Each
    #     sub-cluster gets the discriminator's value pinned and re-flows
    #     through the pipeline, where each variant's encoding becomes
    #     unambiguous.
    result_clusters: dict[str, Cluster] = {}
    if split_request and isinstance(split_request, dict) and "bit_position" in split_request:
        bit_pos = split_request["bit_position"]
        reason = split_request.get("reason", "")
        logger.info(
            "Split requested for %s at bit %d: %s",
            cluster_id, bit_pos, reason,
        )
        c0, c1 = split_cluster_by_bit(cluster, bit_pos)
        if c0.member_count > 0 and c1.member_count > 0:
            result_clusters[cluster_id] = Cluster(
                id=cluster.id,
                size=cluster.size,
                type_pattern=cluster.type_pattern,
                bit_mask=cluster.bit_mask,
                member_count=cluster.member_count,
                members=cluster.members,
                status=ClusterStatus.SPLIT,
            )
            result_clusters[c0.id] = c0
            result_clusters[c1.id] = c1
            logger.info(
                "Split %s → %s (%d members) + %s (%d members)",
                cluster_id, c0.id, c0.member_count, c1.id, c1.member_count,
            )
        else:
            logger.warning(
                "Split at bit %d produced empty sub-cluster, keeping original",
                bit_pos,
            )
            result_clusters[cluster_id] = Cluster(
                id=cluster.id,
                size=cluster.size,
                type_pattern=cluster.type_pattern,
                bit_mask=cluster.bit_mask,
                member_count=cluster.member_count,
                members=cluster.members,
                status=ClusterStatus.BITS_DONE,
            )
    elif split_request and isinstance(split_request, dict) and "field" in split_request:
        field_name = split_request["field"]
        reason = split_request.get("reason", "")
        logger.info(
            "Field-based split requested for %s on %s: %s",
            cluster_id, field_name, reason,
        )
        # Find the resolved field with value_mapping. The LLM must have
        # mapped this field in the same response (we look in the local
        # `fields` list, not bit_mapping.fields, because we want the
        # mapping it just produced).
        target_field = next(
            (f for f in fields
             if f.name == field_name and f.value_mapping),
            None,
        )
        if target_field is None:
            logger.warning(
                "Field-based split on %s ignored: field not resolved or has no value_mapping",
                field_name,
            )
            result_clusters[cluster_id] = Cluster(
                id=cluster.id,
                size=cluster.size,
                type_pattern=cluster.type_pattern,
                bit_mask=cluster.bit_mask,
                member_count=cluster.member_count,
                members=cluster.members,
                status=ClusterStatus.BITS_DONE,
            )
        else:
            sub_clusters = _split_cluster_by_field(
                cluster,
                field_name,
                target_field.pos_start,
                target_field.pos_end,
                target_field.value_mapping,
            )
            if len(sub_clusters) >= 2:
                result_clusters[cluster_id] = Cluster(
                    id=cluster.id,
                    size=cluster.size,
                    type_pattern=cluster.type_pattern,
                    bit_mask=cluster.bit_mask,
                    member_count=cluster.member_count,
                    members=cluster.members,
                    status=ClusterStatus.SPLIT,
                )
                for sc in sub_clusters:
                    result_clusters[sc.id] = sc
                logger.info(
                    "Split %s on field %s → %d sub-clusters: %s",
                    cluster_id, field_name, len(sub_clusters),
                    ", ".join(f"{sc.id} ({sc.member_count})" for sc in sub_clusters),
                )
            else:
                logger.warning(
                    "Field-based split on %s produced fewer than 2 non-empty "
                    "sub-clusters; keeping original",
                    field_name,
                )
                result_clusters[cluster_id] = Cluster(
                    id=cluster.id,
                    size=cluster.size,
                    type_pattern=cluster.type_pattern,
                    bit_mask=cluster.bit_mask,
                    member_count=cluster.member_count,
                    members=cluster.members,
                    status=ClusterStatus.BITS_DONE,
                )
    else:
        result_clusters[cluster_id] = Cluster(
            id=cluster.id,
            size=cluster.size,
            type_pattern=cluster.type_pattern,
            bit_mask=cluster.bit_mask,
            member_count=cluster.member_count,
            members=cluster.members,
            status=ClusterStatus.BITS_DONE,
        )

    if split_request and isinstance(split_request, dict):
        if "bit_position" in split_request:
            split_summary = f", split requested at bit {split_request['bit_position']}"
        elif "field" in split_request:
            split_summary = f", split requested on field {split_request['field']}"
        else:
            split_summary = ""
    else:
        split_summary = ""

    log_entry = make_log_entry(
        agent="bit_interpreter",
        iteration=iteration,
        tools_called=tool_log,
        reasoning=f"Mapped {len(fields)} fields{split_summary}",
        knowledge_changes=[],
        output_summary=f"Fields: {[f.name for f in fields]}",
    )

    return {
        "bit_mappings": {bm_id: bit_mapping},
        "clusters": result_clusters,
        "agent_logs": [log_entry],
    }
