"""Knowledge Manager agent — integrates per-cluster evidence into architecture KB."""

from __future__ import annotations

import json
import logging
import re

from agents.base import (
    invoke_with_retries,
    load_prompt,
    make_log_entry,
    parse_json_from_response,
)
from agents.config import PipelineConfig
import math

from agents.models import (
    AddressingModeEntry,
    BitMapping,
    Cluster,
    ClusterStatus,
    FieldMapping,
    FlagModelEntry,
    InstructionEntry,
    KnowledgeCategory,
    KnowledgeEntryV4,
    RegisterEntry,
    RegisterFileEntry,
    TextAnalysis,
    TraitEntry,
)

# Fields that update_entry can set per category (beyond base confidence/status/evidence)
_INSTRUCTION_FIELDS = ("cluster_id", "size", "opcode_mask", "opcode_value",
                       "text_pattern", "description", "sample_count",
                       "mnemonic", "instr_category", "affects_flags",
                       "branch_info", "semantic")
_REGISTER_FIELDS = ("name", "encoding", "width", "role", "file")
_ADDRESSING_MODE_FIELDS = ("pattern", "components", "seen_in_instructions",
                           "calculation", "access_size")
_TRAIT_FIELDS = ("trait_type", "value")
_REGISTER_FILE_FIELDS = ("file_name", "register_count", "encoding_width",
                         "data_width", "registers", "max_encoding",
                         "special_roles")
_FLAG_MODEL_FIELDS = ("flags", "producers", "consumers")
from agents.logging_config import log_kb_change
from agents.state import PipelineState
from agents.tools import make_knowledge_manager_tools

logger = logging.getLogger(__name__)


def _compute_opcode_mask(bit_mask: str, fields: list[FieldMapping]) -> str:
    """Derive opcode mask by marking field bit positions as 'x' in the cluster mask."""
    chars = list(bit_mask)
    for f in fields:
        for pos in range(f.pos_start, f.pos_end + 1):
            if pos < len(chars):
                chars[pos] = "x"
    return "".join(chars)


# Aliases LLMs use for match_rate
_MATCH_RATE_ALIASES = {"match_confidence", "confidence", "correlation"}


def _normalize_field_dict(f: dict) -> dict:
    """Normalize an LLM-produced field dict into FieldMapping-compatible form.

    Handles common deviations:
    - "bits": "[5:7]" → pos_start=5, pos_end=7
    - LLM's "bit_high"/"bit_low" → pos_start/pos_end (fallback aliases)
    - "match_confidence"/"confidence"/"correlation" → match_rate
    - Auto-computes width from pos_end - pos_start + 1 if missing
    """
    out = dict(f)

    # Parse "[start:end]" shorthand from "bits" key
    bits = out.pop("bits", None)
    if bits and isinstance(bits, str):
        cleaned = bits.strip("[] ")
        parts = cleaned.split(":")
        if len(parts) == 2:
            try:
                a, b = int(parts[0]), int(parts[1])
                if a > b:
                    a, b = b, a
                out.setdefault("pos_start", a)
                out.setdefault("pos_end", b)
            except ValueError:
                pass

    # Remap LLM's old bit_high/bit_low as fallback aliases
    if "bit_high" in out and "pos_start" not in out:
        out["pos_start"] = out.pop("bit_high")
    else:
        out.pop("bit_high", None)
    if "bit_low" in out and "pos_end" not in out:
        out["pos_end"] = out.pop("bit_low")
    else:
        out.pop("bit_low", None)

    # Coerce numeric fields to int/float (LLM may return strings)
    for int_key in ("pos_start", "pos_end", "width"):
        if int_key in out:
            try:
                out[int_key] = int(out[int_key])
            except (TypeError, ValueError):
                pass
    for float_key in ("match_rate",):
        if float_key in out:
            try:
                out[float_key] = float(out[float_key])
            except (TypeError, ValueError):
                pass

    # Ensure pos_start <= pos_end
    if "pos_start" in out and "pos_end" in out:
        if out["pos_start"] > out["pos_end"]:
            out["pos_start"], out["pos_end"] = out["pos_end"], out["pos_start"]

    # Normalize match_rate aliases
    for alias in _MATCH_RATE_ALIASES:
        if alias in out and "match_rate" not in out:
            out["match_rate"] = out.pop(alias)
            break
        elif alias in out and alias != "match_rate":
            out.pop(alias)

    # Auto-compute width
    if "pos_start" in out and "pos_end" in out:
        out.setdefault("width", out["pos_end"] - out["pos_start"] + 1)

    return out


def _classify_value_mapped_fields(
    bit_mapping: BitMapping,
    knowledge: dict[str, KnowledgeEntryV4],
) -> tuple[list[FieldMapping], list[FieldMapping]]:
    """Classify fields with value_mapping as register or ambiguous.

    Returns (register_fields, ambiguous_fields).
    A field is register if ANY of its value_mapping keys exists as register:{key} in KB.
    Otherwise it's ambiguous (could be mnemonic/condition code/etc).
    """
    register_fields: list[FieldMapping] = []
    ambiguous_fields: list[FieldMapping] = []
    for field in bit_mapping.fields:
        if field.value_mapping is None:
            continue
        is_register = any(
            f"register:{key}" in knowledge for key in field.value_mapping
        )
        if is_register:
            register_fields.append(field)
        else:
            ambiguous_fields.append(field)
    return register_fields, ambiguous_fields


def _auto_register_registers(
    bit_mapping: BitMapping,
    cluster_id: str,
    iteration: int,
    knowledge: dict[str, KnowledgeEntryV4],
) -> list[str]:
    """Deterministically create/update RegisterEntry objects from REG fields.

    For each field whose placeholder name starts with 'REG' and has a
    value_mapping, create a RegisterEntry for each (name, encoding) pair.
    If the register already exists, add evidence and boost confidence.

    Returns list of knowledge change log strings.
    """
    changes: list[str] = []
    for fm in bit_mapping.fields:
        if fm.value_mapping is None:
            continue
        if not fm.name.upper().startswith("REG"):
            continue
        for reg_name, encoding in fm.value_mapping.items():
            entry_id = f"register:{reg_name}"
            existing = knowledge.get(entry_id)
            if isinstance(existing, RegisterEntry):
                # Corroborate: add evidence, boost confidence
                if cluster_id not in existing.evidence:
                    existing.evidence.append(cluster_id)
                    existing.confidence = min(
                        1.0, existing.confidence + 0.1 * (1.0 - existing.confidence),
                    )
                    existing.last_updated = iteration
                    changes.append(f"[AUTO-CORROBORATE] {entry_id}")
            else:
                # New register
                entry = RegisterEntry(
                    id=entry_id,
                    category=KnowledgeCategory.REGISTER,
                    status="hypothesis",
                    confidence=fm.match_rate,
                    evidence=[cluster_id],
                    created_iteration=iteration,
                    last_updated=iteration,
                    name=reg_name,
                    encoding=encoding,
                )
                knowledge[entry_id] = entry
                changes.append(f"[AUTO-REG] {entry_id}")
                log_kb_change(
                    action="AUTO-REG",
                    entry_id=entry_id,
                    agent="knowledge_manager",
                    iteration=iteration,
                    category="register",
                    confidence=fm.match_rate,
                )
    return changes


def _auto_promote(
    knowledge: dict[str, KnowledgeEntryV4],
    config: PipelineConfig,
) -> list[str]:
    """Promote hypothesis entries to confirmed when evidence thresholds are met.

    For InstructionEntry promotions, applies the **D2 overfit gate**:
    refuse to confirm when ``sample_count < 2 × variable_bits``. The
    motivation: a cluster with few samples and many variable bits has
    plenty of room for an equation (or LLM guess) to fit the training
    data by accident. Holding such entries in `hypothesis` until more
    samples accumulate prevents silent-bad encodings from reaching
    SLEIGH gen.

    Returns list of knowledge change log strings.
    """
    threshold = config.knowledge.confirmation_threshold
    min_evidence = 3  # minimum independent clusters
    changes: list[str] = []
    for entry in knowledge.values():
        if entry.status != "hypothesis":
            continue
        if isinstance(entry, RegisterEntry):
            if entry.confidence >= threshold and len(entry.evidence) >= min_evidence:
                entry.status = "confirmed"
                changes.append(f"[AUTO-CONFIRM] {entry.id}")
        elif isinstance(entry, InstructionEntry):
            min_samples = config.knowledge.min_samples_to_confirm
            if entry.confidence < threshold or entry.sample_count < min_samples:
                continue
            # D2 overfit gate: variable_bits = count of 'x' in opcode_mask.
            variable_bits = entry.opcode_mask.count("x") if entry.opcode_mask else 0
            if variable_bits > 0 and entry.sample_count < 2 * variable_bits:
                # Not enough samples to rule out overfit. Don't confirm yet.
                continue
            entry.status = "confirmed"
            changes.append(f"[AUTO-CONFIRM] {entry.id}")
    return changes


def _build_register_file(
    knowledge: dict[str, KnowledgeEntryV4],
    iteration: int,
) -> list[str]:
    """Build/update RegisterFileEntry from all RegisterEntry objects.

    Groups registers by encoding width (from the field width that produced them),
    creates a unified register file view.

    Returns list of knowledge change log strings.
    """
    # Collect all register entries grouped by their file
    by_file: dict[str, list[RegisterEntry]] = {}
    for entry in knowledge.values():
        if isinstance(entry, RegisterEntry) and entry.status != "rejected":
            by_file.setdefault(entry.file, []).append(entry)

    changes: list[str] = []
    for file_name, registers in by_file.items():
        entry_id = f"register_file:{file_name}"
        max_enc = max(r.encoding for r in registers) if registers else 0
        encoding_width = max(1, math.ceil(math.log2(max_enc + 1))) if max_enc > 0 else 0

        # Sort registers by encoding for ordered list
        sorted_regs = sorted(registers, key=lambda r: r.encoding)
        reg_ids = [r.id for r in sorted_regs]

        # Collect special roles
        special_roles: dict[str, str] = {}
        for r in registers:
            if r.role and r.role not in ("gpr",):
                special_roles[r.role] = r.id

        # Confidence = minimum of member confidences
        min_conf = min(r.confidence for r in registers) if registers else 0.0
        # Bonus for completeness: how much of the encoding space is discovered
        possible_count = 2 ** encoding_width if encoding_width > 0 else 1
        completeness = len(registers) / possible_count
        confidence = round(min_conf * (0.5 + 0.5 * completeness), 3)

        existing = knowledge.get(entry_id)
        if isinstance(existing, RegisterFileEntry):
            existing.register_count = len(registers)
            existing.encoding_width = encoding_width
            existing.registers = reg_ids
            existing.max_encoding = max_enc
            existing.special_roles = special_roles
            existing.confidence = confidence
            existing.last_updated = iteration
            changes.append(f"[AUTO-UPDATE] {entry_id}")
        else:
            rf_entry = RegisterFileEntry(
                id=entry_id,
                category=KnowledgeCategory.REGISTER_FILE,
                status="hypothesis",
                confidence=confidence,
                evidence=["aggregated"],
                created_iteration=iteration,
                last_updated=iteration,
                file_name=file_name,
                register_count=len(registers),
                encoding_width=encoding_width,
                registers=reg_ids,
                max_encoding=max_enc,
                special_roles=special_roles,
            )
            knowledge[entry_id] = rf_entry
            changes.append(f"[AUTO-REGFILE] {entry_id}")

    return changes


def _infer_branch_info_from_fields(fields: list[FieldMapping]) -> dict | None:
    """Derive branch_info from a field's encoding_type tag, if any.

    Scans `fields` for the first one whose encoding_type strongly implies
    a branch/jump target, and returns the branch_info dict expected by the
    SLEIGH generator's `build_branch_subtables`:

        {"field": "IMM1", "relative_to": "inst_start"|"inst_next"|"absolute",
         "scale": int, "signed": bool}

    Auto-fires for tag families that almost-always indicate a branch target:
      * ``pc_relative_start[_shift_N][_twos_complement]`` — ARM-ish PC-rel
      * ``pc_relative_next[_shift_N][_twos_complement]``  — MIPS/x86 PC-rel
      * ``shift_right_N``  — absolute jump with implicit N-bit alignment
        (the BI's tag implies pc_relative_* was tested and rejected, and
        a plain shifted unsigned encoding is overwhelmingly diagnostic of
        absolute jumps in real ISAs — see imm_decoding module docs)

    Skips ambiguous tags where the LLM should make the call:
      * ``direct``           — usually a non-branch immediate operand
      * ``twos_complement``  — usually a small signed immediate
      * ``None``             — symbolic field (REG / MOD); no encoding fact
      * unrecognised tags    — defensive

    The encoding facts (relative_to, scale, signed) are computed by the
    single-source-of-truth decoder in `isatools.imm_decoding` so the
    auto-build path and the pre-SLEIGH safety-net pass cannot disagree.
    """
    from isatools.imm_decoding import decode_encoding_type

    for f in fields:
        et = f.encoding_type or ""
        if not (et.startswith("pc_relative_") or et.startswith("shift_right_")):
            continue
        decoded = decode_encoding_type(et)
        if decoded is None:
            continue  # unrecognised — leave to LLM
        return {"field": f.name, **decoded}
    return None


# Numeric literals in objdump output: hex (0x...) or decimal, optionally signed.
# Must not start after a letter (would match inside a register name).
# Numeric literal in disassembly text. The lookbehind excludes preceding
# word chars — including digits — so register operands like "r10" don't
# spuriously contribute their digits as separate numbers. Without the
# digit in the exclusion, "r10" would match the trailing "0" (preceded by
# the digit "1", which the older `(?<![a-zA-Z_])` lookbehind didn't
# exclude), shifting `num_index` for samples with multi-digit register
# names and breaking `_verify_branch_info` for those samples.
_BRANCH_NUM_RE = re.compile(r"(?<![a-zA-Z_0-9])(-?0x[0-9a-fA-F]+|-?\d+)")


_POC_COVERAGE_THRESHOLD = 0.95


def _downgrade_on_low_poc_coverage(
    entry: "InstructionEntry", iteration: int,
) -> str | None:
    """Downgrade an `InstructionEntry` to hypothesis when any IMM
    placeholder is unresolved or poorly resolved. Two failure modes:

    1. **Low poc_coverage**: an IMM field has a recovered Solution but
       `poc_coverage < 0.95` — equation fits training samples
       approximately, not exactly.
    2. **Unmapped IMM**: an IMM placeholder appears in `text_pattern`
       but has no `FieldMapping` in `entry.fields` — bit interpreter
       could not resolve it at all (e.g. pi32v2's modified-immediate-
       with-NOT encoding, outside the current f-library).

    Either mode means the immediate's encoding is not trustworthy
    enough for SLEIGH gen. Records the failure in evidence and caps
    confidence at 0.5 so downstream gates can re-escalate the cluster.

    Returns a knowledge-change log string when a downgrade happens,
    otherwise None. Idempotent for hypothesis entries (returns None).
    """
    if entry.status == "hypothesis":
        return None
    low_cov_fields = [
        f for f in entry.fields
        if f.name.startswith("IMM")
        and f.poc_coverage is not None
        and f.poc_coverage < _POC_COVERAGE_THRESHOLD
    ]
    # Unmapped IMM placeholders: in the text pattern but absent from
    # the resolved fields list. `_auto_build_instruction_entry`
    # replaces `entry.fields` and `entry.text_pattern` together on
    # each update, so the two are consistent w.r.t. the latest
    # contributing cluster.
    pattern_placeholders = set(re.findall(r"\{(\w+)\}", entry.text_pattern))
    imm_in_pattern = {p for p in pattern_placeholders if p.startswith("IMM")}
    imm_in_fields = {f.name for f in entry.fields if f.name.startswith("IMM")}
    unmapped_imms = sorted(imm_in_pattern - imm_in_fields)

    if not low_cov_fields and not unmapped_imms:
        return None
    entry.status = "hypothesis"
    entry.confidence = min(entry.confidence, 0.5)
    for f in low_cov_fields:
        entry.evidence.append(
            f"poc_coverage_low: {f.name} coverage="
            f"{f.poc_coverage:.3f} < {_POC_COVERAGE_THRESHOLD}"
        )
    for p in unmapped_imms:
        entry.evidence.append(f"unmapped_imm: {p}")
    entry.last_updated = iteration
    logger.warning(
        "%s downgraded to hypothesis: %d low-coverage IMM(s)=%s "
        "%d unmapped IMM(s)=%s",
        entry.id, len(low_cov_fields),
        [(f.name, f.poc_coverage) for f in low_cov_fields],
        len(unmapped_imms), unmapped_imms,
    )
    reasons = []
    if low_cov_fields:
        reasons.append(
            f"{len(low_cov_fields)} IMM field(s) below "
            f"{_POC_COVERAGE_THRESHOLD} coverage"
        )
    if unmapped_imms:
        reasons.append(f"{len(unmapped_imms)} unmapped IMM placeholder(s)")
    return (
        f"[IMM-RESOLUTION-FAILED] {entry.id}: "
        f"{' + '.join(reasons)} — downgraded to hypothesis"
    )


def _verify_branch_info_via_solution(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    field_mapping,  # FieldMapping
    col_index: int,
) -> tuple[int, int, list[str], bool]:
    """Solution-aware branch_info verification.

    Reconstructs the branch target for each member via
    ``Solution.reconstruct(sample, size_bits)`` — the recovered
    equation handles non-linear shapes the legacy `(relative_to,
    scale, signed)` triple can't express. Compares the reconstructed
    value against the objdump label parsed from text.

    Returns the same shape as `_verify_branch_info`: ``(matches,
    total, sample_failures, isa_switch)``.
    """
    from imm_recovery import Sample, solution_from_dict

    sol = solution_from_dict(field_mapping.solution)
    size_bits = cluster.size * 8
    mask32 = 0xFFFFFFFF
    sign_bit = 1 << (cluster.size * 8 - 1)

    matches = 0
    total = 0
    isa_matches = 0
    hard_failures = 0
    failures: list[str] = []

    for member in cluster.members:
        if col_index >= len(member.tokens):
            continue

        # Parse the objdump label (same convention as the legacy path).
        numbers = _BRANCH_NUM_RE.findall(member.text)
        num_index = sum(1 for t in member.tokens[:col_index] if t == "NUM")
        if num_index >= len(numbers):
            continue
        tok = numbers[num_index].lower()
        try:
            if tok.startswith(("0x", "-0x", "+0x")):
                target = int(tok, 16)
            else:
                target = int(tok, 10)
        except ValueError:
            continue

        # Reconstruct via the Solution.
        try:
            raw_int = int(member.bits, 2)
        except ValueError:
            continue
        sample = Sample(raw_int=raw_int, decoded_imm=0, pc=member.address)
        try:
            predicted = sol.reconstruct(sample, size_bits)
        except Exception:
            # Solution.reconstruct can raise on malformed E_extra etc.;
            # treat as a hard failure rather than crashing verification.
            hard_failures += 1
            total += 1
            continue

        total += 1
        pred32 = predicted & mask32
        target32 = target & mask32
        if pred32 == target32:
            matches += 1
        elif (target32 & 1) and pred32 == (target32 & ~1):
            isa_matches += 1
        else:
            hard_failures += 1
            if len(failures) < 3:
                failures.append(
                    f"addr=0x{member.address:x} label=0x{target32:x} "
                    f"predicted=0x{pred32:x} (via Solution)"
                )

    isa_switch = total > 0 and hard_failures == 0 and isa_matches > 0
    return matches, total, failures, isa_switch


def _verify_branch_info(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    bit_mapping: BitMapping,
    branch_info: dict,
) -> tuple[int, int, list[str], bool]:
    """Check that branch_info reproduces the objdump target on cluster samples.

    For each member:
      * Extract the raw bit value at the field's positions.
      * Apply ``signed``, ``scale``, and ``relative_to`` to compute the
        predicted target address.
      * Extract the label target from the raw text (n-th numeric literal,
        where n matches the placeholder's NUM-column index).
      * Compare predicted vs label as 32-bit addresses.

    Returns ``(matches, total, sample_failures, isa_switch)``. ``total`` is
    the number of members where both sides could be parsed.
    ``sample_failures`` holds up to three human-readable mismatches for
    logging/evidence. ``total == 0`` means we could not verify anything —
    caller should treat that as "no evidence either way" rather than failure.

    ``isa_switch`` is True iff every non-exact member satisfies
    ``label == predicted | 1`` (i.e. the disassembler encodes an ISA-mode
    bit in the label LSB — MIPS jalx, ARM bx/blx style) AND at least one
    such case exists. In that case the arithmetic formula is still correct
    and the caller should annotate the entry rather than downgrade it.

    Solution-aware path: when the field carries a recovered
    `Solution` (`field.solution` is set), reconstruct the target via
    `Solution.reconstruct(sample)` instead of the legacy linear formula.
    The Solution is strictly more expressive — handles non-linear shapes
    (mantissa-shift, non-contiguous E, etc.) that the legacy three-fact
    `(relative_to, scale, signed)` formula can't represent.
    """
    field_name = branch_info.get("field")
    if not field_name:
        return 0, 0, [], False

    field_mapping = next(
        (f for f in bit_mapping.fields if f.name == field_name), None,
    )
    if field_mapping is None:
        return 0, 0, [], False

    col_index = text_analysis.placeholders.get(field_name)
    if col_index is None:
        return 0, 0, [], False

    # Solution-aware dispatch: if the field carries a recovered Solution,
    # delegate to the Solution-based verifier and skip the legacy path.
    if field_mapping.solution is not None:
        return _verify_branch_info_via_solution(
            cluster, text_analysis, field_mapping, col_index,
        )

    relative_to = branch_info.get("relative_to", "inst_start")
    try:
        scale = int(branch_info.get("scale", 1) or 1)
    except (TypeError, ValueError):
        scale = 1
    signed = bool(branch_info.get("signed", False))
    width = field_mapping.width
    sign_bit = 1 << (width - 1) if width > 0 else 0
    mod = 1 << width if width > 0 else 0
    mask32 = 0xFFFFFFFF

    matches = 0
    total = 0
    isa_matches = 0
    hard_failures = 0
    failures: list[str] = []

    for member in cluster.members:
        if col_index >= len(member.tokens) or width <= 0:
            continue

        # Extract label target: n-th numeric literal in the raw text,
        # where n = count of NUM tokens before col_index.
        numbers = _BRANCH_NUM_RE.findall(member.text)
        num_index = sum(1 for t in member.tokens[:col_index] if t == "NUM")
        if num_index >= len(numbers):
            continue
        tok = numbers[num_index].lower()
        try:
            if tok.startswith(("0x", "-0x", "+0x")):
                target = int(tok, 16)
            else:
                target = int(tok, 10)
        except ValueError:
            continue

        # Extract raw bit value at the field's positions.
        if field_mapping.pos_end + 1 > len(member.bits):
            continue
        bits_slice = member.bits[field_mapping.pos_start:field_mapping.pos_end + 1]
        if len(bits_slice) != width:
            continue
        try:
            raw = int(bits_slice, 2)
        except ValueError:
            continue
        if signed and (raw & sign_bit):
            raw -= mod

        if relative_to == "absolute":
            predicted = raw * scale
        elif relative_to == "inst_next":
            predicted = member.address + cluster.size + raw * scale
        else:  # "inst_start" or unknown → default
            predicted = member.address + raw * scale

        total += 1
        pred32 = predicted & mask32
        target32 = target & mask32
        if pred32 == target32:
            matches += 1
        elif (target32 & 1) and pred32 == (target32 & ~1):
            # Label has LSB set and otherwise matches: ISA-mode switch bit.
            isa_matches += 1
        else:
            hard_failures += 1
            if len(failures) < 3:
                failures.append(
                    f"addr=0x{member.address:x} label=0x{target32:x} "
                    f"predicted=0x{pred32:x}"
                )

    isa_switch = total > 0 and hard_failures == 0 and isa_matches > 0
    return matches, total, failures, isa_switch


# Deterministic search grid for `_search_branch_info`. 3 × 2 × 3 = 18
# combinations cover every standard branch encoding found in mainstream
# ISAs: PC-relative-from-start (AArch64-style), PC-relative-from-next
# (MIPS/RISC-V), absolute J-type targets; signed (relative branches) and
# unsigned (call/jump-by-absolute); scale 1, 2, 4 (byte/halfword/word
# alignment). Encodings outside this grid (e.g. biased offsets, ARM
# rotated PC offsets) won't auto-correct — those fall through to the
# normal downgrade-to-hypothesis path and the supervisor's verify-fail
# gate.
_BRANCH_INFO_SEARCH_GRID = [
    (rel, signed, scale)
    for rel in ("absolute", "inst_start", "inst_next")
    for signed in (False, True)
    for scale in (1, 2, 4)
]


def _search_branch_info(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    bit_mapping: BitMapping,
    current_formula: dict,
) -> dict | None:
    """Search the standard (relative_to, signed, scale) grid for a branch_info
    formula that reproduces the cluster's labels at ≥0.95 rate.

    Used when the current formula failed verification — typically because the
    LLM or default-inference picked the wrong relative_to/signed combination
    for a relative branch (most common: absolute+unsigned chosen for a
    PC-relative signed branch with negative offsets in the corpus).

    Preserves the `field` of ``current_formula`` (the IMM field name) — we're
    correcting the *interpretation*, not re-discovering which field is the
    target. Returns ``None`` if no candidate reaches the 0.95 threshold; else
    the winning formula dict and its match rate.

    Per-candidate cost: one re-run of `_verify_branch_info` (one pass over
    cluster members, O(members) extracts and integer arithmetic). 18
    candidates × small constant work = milliseconds, well under one LLM call.
    """
    field_name = current_formula.get("field")
    if not field_name:
        return None

    best: dict | None = None
    for rel, signed, scale in _BRANCH_INFO_SEARCH_GRID:
        candidate = {
            "field": field_name,
            "relative_to": rel,
            "scale": scale,
            "signed": signed,
        }
        # Preserve isa_switch_bit annotation if present on the input; the
        # arithmetic isn't affected by it but downstream consumers might
        # look at it.
        if "isa_switch_bit" in current_formula:
            candidate["isa_switch_bit"] = current_formula["isa_switch_bit"]
        matches, total, _, _ = _verify_branch_info(
            cluster, text_analysis, bit_mapping, candidate,
        )
        if total == 0:
            continue
        rate = matches / total
        logger.debug(
            "branch_info search: relative_to=%s signed=%s scale=%d → "
            "%d/%d (%.1f%%)",
            rel, signed, scale, matches, total, rate * 100,
        )
        if best is None or rate > best["rate"]:
            best = {
                "formula": candidate,
                "rate": rate,
                "matches": matches,
                "total": total,
            }

    if best is None or best["rate"] < 0.95:
        return None
    return best


def _compute_sleigh_fragment(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    fields: list[FieldMapping],
    mnemonic: str,
) -> dict | None:
    """Build a serialized SleighFragment for the first IMM field that
    carries a recovered `Solution`. Returns None if no IMM has a Solution.

    The fragment captures the full disassembly action that reconstructs
    the immediate from instruction bits — useful at SLEIGH gen time for
    rendering non-linear encodings (mantissa-shift, multi-piece XOR, etc.)
    that the legacy `encoding_type` → SleighField path can't express.
    """
    solution_field = next(
        (f for f in fields if f.solution is not None and f.name.startswith("IMM")),
        None,
    )
    if solution_field is None:
        return None
    try:
        from imm_recovery import solution_from_dict, solution_to_sleigh
        from imm_recovery.integration import build_recovery_cluster
        from imm_recovery.serialization import sleigh_fragment_to_dict
    except ImportError:
        return None
    sol = solution_from_dict(solution_field.solution)
    rec_cluster = build_recovery_cluster(
        cluster, text_analysis, solution_field.name,
        resolved_fields=[f for f in fields if f.name != solution_field.name],
    )
    if rec_cluster is None:
        return None
    # Restore the recovered Solution onto the rebuilt cluster — solver
    # diagnostics (covered, residuals) aren't needed for fragment emission.
    fragment = solution_to_sleigh(sol, rec_cluster, mnemonic=mnemonic or "instr")
    return sleigh_fragment_to_dict(fragment)


def _auto_build_instruction_entry(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    bit_mapping: BitMapping,
    iteration: int,
    existing: InstructionEntry | None = None,
) -> InstructionEntry:
    """Deterministically build an InstructionEntry from analysis results.

    If `existing` is provided (correction re-run), structural fields are
    updated while preserving status/evidence from the existing entry.
    """
    fields = list(bit_mapping.fields)

    # Confidence = average match_rate, penalized if unmapped placeholders
    if fields:
        avg_rate = sum(f.match_rate for f in fields) / len(fields)
    else:
        avg_rate = 0.0
    if bit_mapping.unmapped_placeholders:
        penalty = 0.1 * len(bit_mapping.unmapped_placeholders)
        avg_rate = max(0.0, avg_rate - penalty)
    confidence = round(avg_rate, 3)

    entry_id = f"instruction:{cluster.id}"
    mask = _compute_opcode_mask(cluster.bit_mask, fields)
    inferred_branch = _infer_branch_info_from_fields(fields)

    # Recovered-equation fragment: if any IMM field carries a Solution,
    # build the SleighFragment now so it's serialized into the checkpoint
    # and available to SLEIGH gen without needing to re-bootstrap.
    mnemonic_for_fragment = (existing.mnemonic if existing else None) or ""
    sleigh_fragment_dict = _compute_sleigh_fragment(
        cluster, text_analysis, fields, mnemonic_for_fragment,
    )

    if existing:
        # Correction re-run: update structural fields, merge evidence
        existing.size = cluster.size
        existing.opcode_mask = mask
        existing.opcode_value = mask.replace("x", "0")
        existing.fields = fields
        existing.text_pattern = text_analysis.pattern
        existing.description = text_analysis.description
        existing.sample_count = cluster.member_count
        existing.confidence = max(existing.confidence, confidence)
        existing.last_updated = iteration
        if cluster.id not in existing.evidence:
            existing.evidence.append(cluster.id)
        # Auto-populate branch_info if not already set (respect LLM's value).
        if existing.branch_info is None and inferred_branch is not None:
            existing.branch_info = inferred_branch
        if sleigh_fragment_dict is not None:
            existing.sleigh_fragment = sleigh_fragment_dict
        return existing

    return InstructionEntry(
        id=entry_id,
        category=KnowledgeCategory.INSTRUCTION,
        status="hypothesis",
        confidence=confidence,
        evidence=[cluster.id],
        created_iteration=iteration,
        last_updated=iteration,
        cluster_id=cluster.id,
        size=cluster.size,
        opcode_mask=mask,
        opcode_value=mask.replace("x", "0"),
        fields=fields,
        text_pattern=text_analysis.pattern,
        description=text_analysis.description,
        sample_count=cluster.member_count,
        branch_info=inferred_branch,
        sleigh_fragment=sleigh_fragment_dict,
    )


def _split_instruction_entry(
    auto_entry: InstructionEntry,
    cluster: Cluster,
    text_analysis: TextAnalysis,
    bit_mapping: BitMapping,
    field_name: str,
    iteration: int,
) -> list[InstructionEntry]:
    """Split an auto-built instruction entry into per-variant entries.

    For each (mnemonic, encoding) in the field's value_mapping:
    - Pin the field's bit positions in the opcode mask
    - Set the mnemonic literally in the text pattern
    - Count members per variant
    - Remove the split field from the fields list

    Returns the list of variant InstructionEntry objects.
    """
    # Find the field to split on
    split_field: FieldMapping | None = None
    for f in bit_mapping.fields:
        if f.name == field_name:
            split_field = f
            break
    if split_field is None or split_field.value_mapping is None:
        return []

    bit_width = len(cluster.bit_mask)
    col_index = text_analysis.placeholders.get(field_name)

    # Build remaining fields (exclude the split field)
    remaining_fields = [f for f in auto_entry.fields if f.name != field_name]

    variants: list[InstructionEntry] = []
    for mnemonic, encoding in split_field.value_mapping.items():
        variant_id = f"instruction:{cluster.id}:{mnemonic}"

        # Pin opcode: write encoding bits into the mask at the field's positions
        mask_chars = list(auto_entry.opcode_mask)
        encoding_bits = format(encoding, f"0{split_field.width}b")
        for i, str_pos in enumerate(range(split_field.pos_start, split_field.pos_end + 1)):
            mask_chars[str_pos] = encoding_bits[i]
        pinned_mask = "".join(mask_chars)
        opcode_value = pinned_mask.replace("x", "0")

        # Replace placeholder with literal mnemonic in text pattern
        # Try braced form first ({WORD1}), fall back to bare (WORD1)
        variant_pattern = auto_entry.text_pattern.replace(
            f"{{{field_name}}}", mnemonic,
        )
        if variant_pattern == auto_entry.text_pattern:
            variant_pattern = auto_entry.text_pattern.replace(
                field_name, mnemonic,
            )

        # Count members for this variant
        if col_index is not None:
            sample_count = sum(
                1 for m in cluster.members
                if col_index < len(m.tokens) and m.tokens[col_index] == mnemonic
            )
        else:
            sample_count = 0

        variant = InstructionEntry(
            id=variant_id,
            category=KnowledgeCategory.INSTRUCTION,
            status="hypothesis",
            confidence=auto_entry.confidence,
            evidence=[cluster.id],
            created_iteration=iteration,
            last_updated=iteration,
            cluster_id=cluster.id,
            size=auto_entry.size,
            opcode_mask=pinned_mask,
            opcode_value=opcode_value,
            fields=list(remaining_fields),
            text_pattern=variant_pattern,
            description=auto_entry.description,
            sample_count=sample_count,
        )
        variants.append(variant)

    return variants


def _detect_conflicts(
    cluster: Cluster,
    bit_mapping: BitMapping,
    knowledge: dict[str, KnowledgeEntryV4],
) -> list[str]:
    """Detect conflicts between current cluster data and existing KB.

    Returns list of human-readable conflict descriptions for the LLM context.
    """
    conflicts: list[str] = []

    # Register encoding conflicts
    for fm in bit_mapping.fields:
        if fm.value_mapping is None or not fm.name.upper().startswith("REG"):
            continue
        for reg_name, encoding in fm.value_mapping.items():
            entry_id = f"register:{reg_name}"
            existing = knowledge.get(entry_id)
            if isinstance(existing, RegisterEntry) and existing.encoding != encoding:
                conflicts.append(
                    f"register:{reg_name}: existing encoding={existing.encoding} "
                    f"(confidence={existing.confidence:.2f}, {len(existing.evidence)} clusters) "
                    f"vs new encoding={encoding} (match_rate={fm.match_rate:.2f}, "
                    f"cluster {cluster.id})"
                )

    # Opcode overlap detection
    instr_id = f"instruction:{cluster.id}"
    new_mask = None
    new_value = None
    new_entry = knowledge.get(instr_id)
    if isinstance(new_entry, InstructionEntry) and new_entry.opcode_mask:
        new_mask = new_entry.opcode_mask
        new_value = new_entry.opcode_value
        for eid, entry in knowledge.items():
            if not isinstance(entry, InstructionEntry) or eid == instr_id:
                continue
            if entry.status == "rejected" or entry.size != cluster.size:
                continue
            if not entry.opcode_mask or len(entry.opcode_mask) != len(new_mask):
                continue
            # Check if all shared fixed bits are identical
            shared_fixed = True
            for i in range(len(new_mask)):
                if new_mask[i] != "x" and entry.opcode_mask[i] != "x":
                    if new_value[i] != entry.opcode_value[i]:
                        shared_fixed = False
                        break
            if shared_fixed:
                # All shared bits match — potential overlap
                n_shared = sum(
                    1 for i in range(len(new_mask))
                    if new_mask[i] != "x" and entry.opcode_mask[i] != "x"
                )
                if n_shared > 0:
                    conflicts.append(
                        f"Opcode overlap: {instr_id} ({new_entry.text_pattern}) "
                        f"shares all {n_shared} fixed bits with "
                        f"{eid} ({entry.text_pattern})"
                    )

    return conflicts


def _build_context(
    cluster: Cluster,
    text_analysis: TextAnalysis,
    bit_mapping: BitMapping,
    knowledge: dict[str, KnowledgeEntryV4],
    correction_feedback: str | None = None,
    ambiguous_fields: list[FieldMapping] | None = None,
    conflicts: list[str] | None = None,
) -> str:
    """Build context for the knowledge manager LLM."""
    lines = [
        f"## Current Cluster: {cluster.id}",
        f"- Byte size: {cluster.size}",
        f"- Members: {cluster.member_count}",
        f"- Bit mask: `{cluster.bit_mask}`",
        "",
        f"## Text Analysis",
        f"- Pattern: `{text_analysis.pattern}`",
        f"- Placeholders: {text_analysis.placeholders}",
        f"- Description: {text_analysis.description}",
        "",
        "## Bit Mapping",
    ]

    for f in bit_mapping.fields:
        vm_str = json.dumps(f.value_mapping) if f.value_mapping else "direct numeric"
        enc_str = f" encoding={f.encoding_type}" if f.encoding_type != "direct" else ""
        lines.append(
            f"- {f.name}: bits [{f.pos_start}:{f.pos_end}] "
            f"width={f.width} match={f.match_rate:.0%} mapping={vm_str}{enc_str}"
        )
    if bit_mapping.unmapped_placeholders:
        lines.append(f"- Unmapped placeholders: {bit_mapping.unmapped_placeholders}")
    if bit_mapping.unmapped_bit_ranges:
        lines.append(f"- Unmapped bit ranges: {bit_mapping.unmapped_bit_ranges}")

    # Auto-built instruction entry
    instr_id = f"instruction:{cluster.id}"
    instr = knowledge.get(instr_id)
    if isinstance(instr, InstructionEntry):
        lines.extend([
            "",
            "## Auto-built Instruction Entry",
            f"- ID: {instr_id}",
            f"- Opcode mask: `{instr.opcode_mask}`",
            f"- Confidence: {instr.confidence:.2f}",
            f"- Status: {instr.status}",
        ])
        if instr.mnemonic:
            lines.append(f"- Mnemonic: {instr.mnemonic}")
        if instr.instr_category:
            lines.append(f"- Category: {instr.instr_category}")
        if instr.semantic:
            lines.append(f"- Semantic: {instr.semantic}")
        # Surface branch_info so the LLM knows whether auto-build already
        # filled it in deterministically. Without this, the LLM is blind to
        # the auto-fill and may author a (potentially wrong) branch_info on
        # top of a correct one. See §3 of the prompt for confirm/override
        # semantics.
        if instr.branch_info:
            lines.append(
                f"- branch_info: {json.dumps(instr.branch_info)}"
            )
            lines.append(
                "  (auto-filled deterministically from the field's "
                "encoding_type tag — confirm or override per §3)"
            )
        elif any(
            f.name.upper().startswith("IMM") for f in bit_mapping.fields
        ):
            # Has IMM fields but auto-fill produced None — likely a `direct`
            # or `twos_complement` tag, which auto-build skips because it's
            # ambiguous between branch target and immediate operand. The
            # LLM has to decide. The prompt's §3 covers this case.
            lines.append(
                "- branch_info: null  (auto-fill skipped — "
                "set explicitly only if this is a branch/call/jump per §3)"
            )

    # Ambiguous fields section
    if ambiguous_fields:
        lines.extend(["", "## Ambiguous Fields (need classification)",
                       "The following fields have value_mapping but are NOT known registers in the KB.",
                       "They may be instruction mnemonics, condition codes, or undiscovered registers.",
                       ""])
        for f in ambiguous_fields:
            lines.append(
                f"- {f.name}: bits [{f.pos_start}:{f.pos_end}], "
                f"values: {json.dumps(f.value_mapping)}"
            )
            lines.append(f'  → If these are instruction variants: use split_instruction("{f.name}")')
            lines.append(f"  → If these are registers: use add_entry to register them")

    # Register file (always in context)
    reg_files = [e for e in knowledge.values() if isinstance(e, RegisterFileEntry)]
    if reg_files:
        lines.extend(["", "## Register File"])
        for rf in reg_files:
            lines.append(
                f"- {rf.file_name}: {rf.register_count} registers discovered, "
                f"{rf.encoding_width}-bit encoding, max_encoding={rf.max_encoding}"
            )
            if rf.special_roles:
                lines.append(f"  Special roles: {json.dumps(rf.special_roles)}")

    # Individual registers with roles (always in context)
    regs_with_roles = [
        e for e in knowledge.values()
        if isinstance(e, RegisterEntry) and e.role and e.status != "rejected"
    ]
    if regs_with_roles:
        lines.extend(["", "## Register Roles"])
        for r in sorted(regs_with_roles, key=lambda x: x.encoding):
            lines.append(f"- {r.name} (encoding={r.encoding}): role={r.role}")

    # Related instruction entries (split variants of current cluster)
    instr_prefix = f"instruction:{cluster.id}"
    related_instrs = [
        e for eid, e in knowledge.items()
        if eid.startswith(instr_prefix) and eid != instr_id
        and isinstance(e, InstructionEntry) and e.status != "rejected"
    ]
    if related_instrs:
        lines.extend(["", "## Related Instruction Variants"])
        for ri in related_instrs:
            lines.append(
                f"- {ri.id}: mnemonic={ri.mnemonic}, "
                f"category={ri.instr_category}, confidence={ri.confidence}"
            )

    # Addressing modes (always in context)
    addr_modes = [
        e for e in knowledge.values()
        if isinstance(e, AddressingModeEntry) and e.status != "rejected"
    ]
    if addr_modes:
        lines.extend(["", "## Addressing Modes"])
        for am in addr_modes:
            lines.append(f"- {am.id}: pattern=`{am.pattern}`, seen in {len(am.seen_in_instructions)} instructions")

    # Flag model (always in context)
    flag_models = [e for e in knowledge.values() if isinstance(e, FlagModelEntry)]
    if flag_models:
        for fm in flag_models:
            lines.extend(["", "## Flag Model"])
            if fm.flags:
                lines.append(f"- Known flags: {fm.flags}")
            lines.append(f"- Producers (set flags): {len(fm.producers)} instructions")
            lines.append(f"- Consumers (read flags): {len(fm.consumers)} instructions")

    # Architecture traits (always in context)
    traits = [e for e in knowledge.values() if isinstance(e, TraitEntry)]
    if traits:
        lines.extend(["", "## Architecture Traits"])
        for t in traits:
            lines.append(f"- {t.trait_type}: {json.dumps(t.value)}")

    # Conflicts detected deterministically
    if conflicts:
        lines.extend(["", "## Conflicts Detected",
                       "The following conflicts were found between this cluster's data and existing KB entries.",
                       "Resolve them using update_entry or explain why the conflict exists.",
                       ""])
        for c in conflicts:
            lines.append(f"- {c}")

    # KB summary stats
    by_cat: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for e in knowledge.values():
        cat = e.category.value
        by_cat[cat] = by_cat.get(cat, 0) + 1
        by_status[e.status] = by_status.get(e.status, 0) + 1
    if by_cat:
        lines.extend(["", "## KB Summary"])
        for cat, count in sorted(by_cat.items()):
            lines.append(f"- {cat}: {count}")
        if by_status:
            status_str = ", ".join(f"{s}={c}" for s, c in sorted(by_status.items()))
            lines.append(f"- By status: {status_str}")

    if correction_feedback:
        lines.extend([
            "",
            "## Supervisor Feedback (correction requested)",
            correction_feedback,
        ])

    return "\n".join(lines)


def _build_knowledge_entry(
    action: dict,
    cluster_id: str,
    iteration: int,
) -> KnowledgeEntryV4 | None:
    """Build a typed knowledge entry from an add_entry tool result."""
    entry_id = action.get("entry_id", "")
    category_str = action.get("category", "")
    content = action.get("content", {})
    status = action.get("status", "hypothesis")
    confidence = action.get("confidence", 0.5)

    try:
        category = KnowledgeCategory(category_str)
    except ValueError:
        logger.warning("Unknown category: %s", category_str)
        return None

    base_kwargs = dict(
        id=entry_id,
        category=category,
        status=status,
        confidence=confidence,
        evidence=[cluster_id],
        created_iteration=iteration,
        last_updated=iteration,
    )

    if category == KnowledgeCategory.REGISTER:
        return RegisterEntry(
            **base_kwargs,
            name=content.get("name", ""),
            encoding=content.get("encoding", 0),
        )
    elif category == KnowledgeCategory.INSTRUCTION:
        fields = []
        for f in content.get("fields", []):
            nf = _normalize_field_dict(f)
            fields.append(FieldMapping(
                name=nf.get("name", ""),
                pos_start=nf.get("pos_start", 0),
                pos_end=nf.get("pos_end", 0),
                width=nf.get("width", 0),
                match_rate=nf.get("match_rate", 0.0),
                value_mapping=nf.get("value_mapping"),
            ))
        return InstructionEntry(
            **base_kwargs,
            cluster_id=content.get("cluster_id", cluster_id),
            size=content.get("size", 0),
            opcode_mask=content.get("opcode_mask", ""),
            opcode_value=content.get("opcode_value", ""),
            fields=fields,
            text_pattern=content.get("text_pattern", ""),
            description=content.get("description", ""),
            sample_count=content.get("sample_count", 0),
        )
    elif category == KnowledgeCategory.ADDRESSING_MODE:
        return AddressingModeEntry(
            **base_kwargs,
            pattern=content.get("pattern", ""),
            components=content.get("components", []),
            seen_in_instructions=content.get("seen_in_instructions", []),
        )
    elif category == KnowledgeCategory.TRAIT:
        return TraitEntry(
            **base_kwargs,
            trait_type=content.get("trait_type", ""),
            value=content.get("value", {}),
        )
    elif category == KnowledgeCategory.REGISTER_FILE:
        raw_registers = content.get("registers", [])
        registers = (
            [str(r) for r in raw_registers]
            if isinstance(raw_registers, list)
            else []
        )
        if not isinstance(raw_registers, list):
            logger.warning(
                "Dropping malformed 'registers' field on register_file create "
                "(got %s, expected list)", type(raw_registers).__name__,
            )
        raw_roles = content.get("special_roles", {})
        special_roles = raw_roles if isinstance(raw_roles, dict) else {}
        return RegisterFileEntry(
            **base_kwargs,
            file_name=content.get("file_name", "default"),
            register_count=content.get("register_count", 0),
            encoding_width=content.get("encoding_width", 0),
            data_width=content.get("data_width"),
            registers=registers,
            max_encoding=content.get("max_encoding", 0),
            special_roles=special_roles,
        )
    elif category == KnowledgeCategory.FLAG_MODEL:
        return FlagModelEntry(
            **base_kwargs,
            flags=content.get("flags", []),
            producers=content.get("producers", []),
            consumers=content.get("consumers", []),
        )
    return None


def knowledge_manager_node(state: PipelineState, config: PipelineConfig) -> dict:
    """Knowledge manager node — updates KB from cluster analysis results."""
    cluster_id = state["current_cluster"]
    cluster = state["clusters"][cluster_id]
    iteration = state.get("iteration", 0)

    # Skip SPLIT clusters — they've been replaced by sub-clusters
    if cluster.status == ClusterStatus.SPLIT:
        logger.info(
            "Skipping SPLIT cluster %s (sub-clusters are pending)", cluster_id,
        )
        log_entry = make_log_entry(
            agent="knowledge_manager",
            iteration=iteration,
            tools_called=[],
            reasoning=f"Cluster {cluster_id} was split, skipping",
            knowledge_changes=[],
            output_summary="Skipped (split cluster)",
        )
        return {"agent_logs": [log_entry]}

    knowledge = dict(state.get("knowledge", {}))

    ta_id = f"ta_{cluster_id}"
    bm_id = f"bm_{cluster_id}"
    text_analysis = state["text_analyses"][ta_id]
    bit_mapping = state["bit_mappings"][bm_id]

    # Check for correction feedback
    correction_feedback = None
    if state.get("correction_target") == "knowledge_manager":
        correction_feedback = state.get("correction_feedback")

    # Auto-populate instruction entry deterministically BEFORE the LLM call
    instr_id = f"instruction:{cluster_id}"
    existing_instr = knowledge.get(instr_id)
    if isinstance(existing_instr, InstructionEntry):
        auto_entry = _auto_build_instruction_entry(
            cluster, text_analysis, bit_mapping, iteration, existing=existing_instr,
        )
    else:
        auto_entry = _auto_build_instruction_entry(
            cluster, text_analysis, bit_mapping, iteration,
        )
    knowledge[instr_id] = auto_entry

    # Track the auto-populated entry
    new_entries: dict[str, KnowledgeEntryV4] = {instr_id: auto_entry}
    auto_action = "AUTO" if not existing_instr else "AUTO-UPDATE"
    knowledge_changes: list[str] = [f"[{auto_action}] {instr_id}"]
    log_kb_change(
        action=auto_action,
        entry_id=instr_id,
        agent="knowledge_manager",
        iteration=iteration,
        category="instruction",
        confidence=auto_entry.confidence,
    )

    # Auto-register registers from REG fields (deterministic)
    reg_changes = _auto_register_registers(
        bit_mapping, cluster_id, iteration, knowledge,
    )
    knowledge_changes.extend(reg_changes)
    for entry_id in knowledge:
        if entry_id.startswith("register:") and entry_id not in new_entries:
            entry = knowledge[entry_id]
            if isinstance(entry, RegisterEntry):
                new_entries[entry_id] = entry

    # Auto-promote hypothesis → confirmed when thresholds met
    promote_changes = _auto_promote(knowledge, config)
    knowledge_changes.extend(promote_changes)

    # Build/update RegisterFileEntry from all registers
    rf_changes = _build_register_file(knowledge, iteration)
    knowledge_changes.extend(rf_changes)
    for entry_id, entry in knowledge.items():
        if isinstance(entry, RegisterFileEntry):
            new_entries[entry_id] = entry

    # Classify value-mapped fields before the LLM call
    _, ambiguous_fields = _classify_value_mapped_fields(bit_mapping, knowledge)

    # Detect conflicts between this cluster and existing KB
    conflicts = _detect_conflicts(cluster, bit_mapping, knowledge)
    if conflicts:
        knowledge_changes.extend(f"[CONFLICT] {c}" for c in conflicts)

    prompt = load_prompt("knowledge_manager")
    context = _build_context(
        cluster, text_analysis, bit_mapping, knowledge,
        correction_feedback,
        ambiguous_fields=ambiguous_fields or None,
        conflicts=conflicts or None,
    )
    actions_out: list[dict] = []
    split_context = None
    if ambiguous_fields:
        split_context = {
            "auto_entry": auto_entry,
            "cluster": cluster,
            "text_analysis": text_analysis,
            "bit_mapping": bit_mapping,
            "iteration": iteration,
            "split_fn": _split_instruction_entry,
        }
    tools = make_knowledge_manager_tools(
        knowledge, actions_out, split_context=split_context,
    )

    response_text, tool_log = invoke_with_retries(
        system_prompt=prompt,
        context_message=context,
        tools=tools,
        config=config,
        agent="knowledge_manager",
        iteration=iteration,
        cluster_id=cluster_id,
    )

    for action in actions_out:
        if action.get("action") == "add":
            entry = _build_knowledge_entry(action, cluster_id, iteration)
            if entry:
                new_entries[entry.id] = entry
                knowledge_changes.append(f"[ADD] {entry.id}")
                log_kb_change(
                    action="ADD",
                    entry_id=entry.id,
                    agent="knowledge_manager",
                    iteration=iteration,
                    category=entry.category.value,
                    confidence=entry.confidence,
                )
        elif action.get("action") == "update":
            entry_id = action.get("entry_id", "")
            updates = action.get("updates", {})
            if entry_id in knowledge:
                existing = knowledge[entry_id]
                # Apply base fields
                if "confidence" in updates:
                    existing.confidence = updates["confidence"]
                if "status" in updates:
                    existing.status = updates["status"]
                if "evidence" in updates and isinstance(updates["evidence"], list):
                    existing.evidence = list(set(existing.evidence + updates["evidence"]))

                # Apply category-specific fields
                if isinstance(existing, InstructionEntry):
                    for key in _INSTRUCTION_FIELDS:
                        if key in updates:
                            setattr(existing, key, updates[key])
                    if "fields" in updates and isinstance(updates["fields"], list):
                        existing.fields = [
                            FieldMapping(
                                name=(nf := _normalize_field_dict(f)).get("name", ""),
                                pos_start=nf.get("pos_start", 0),
                                pos_end=nf.get("pos_end", 0),
                                width=nf.get("width", 0),
                                match_rate=nf.get("match_rate", 0.0),
                                value_mapping=nf.get("value_mapping"),
                            ) if isinstance(f, dict) else f
                            for f in updates["fields"]
                        ]
                elif isinstance(existing, RegisterEntry):
                    for key in _REGISTER_FIELDS:
                        if key in updates:
                            setattr(existing, key, updates[key])
                elif isinstance(existing, AddressingModeEntry):
                    for key in _ADDRESSING_MODE_FIELDS:
                        if key in updates:
                            setattr(existing, key, updates[key])
                elif isinstance(existing, TraitEntry):
                    for key in _TRAIT_FIELDS:
                        if key in updates:
                            setattr(existing, key, updates[key])
                elif isinstance(existing, RegisterFileEntry):
                    for key in _REGISTER_FILE_FIELDS:
                        if key not in updates:
                            continue
                        value = updates[key]
                        if key == "registers":
                            if not isinstance(value, list):
                                logger.warning(
                                    "Skipping malformed 'registers' update on %s "
                                    "(got %s)", entry_id, type(value).__name__,
                                )
                                continue
                            value = [str(r) for r in value]
                        elif key == "special_roles" and not isinstance(value, dict):
                            logger.warning(
                                "Skipping malformed 'special_roles' update on %s "
                                "(got %s)", entry_id, type(value).__name__,
                            )
                            continue
                        setattr(existing, key, value)
                elif isinstance(existing, FlagModelEntry):
                    for key in _FLAG_MODEL_FIELDS:
                        if key in updates:
                            setattr(existing, key, updates[key])

                existing.last_updated = iteration
                new_entries[entry_id] = existing
                knowledge_changes.append(f"[UPDATE] {entry_id}")
                log_kb_change(
                    action="UPDATE",
                    entry_id=entry_id,
                    agent="knowledge_manager",
                    iteration=iteration,
                    category=existing.category.value,
                    confidence=existing.confidence,
                )
        elif action.get("action") == "split":
            variants = action.get("variants", [])
            # Remove the original auto-built combined entry
            orig_id = f"instruction:{cluster_id}"
            new_entries.pop(orig_id, None)
            knowledge.pop(orig_id, None)
            # Add all variant entries
            for variant in variants:
                new_entries[variant.id] = variant
                knowledge[variant.id] = variant
                knowledge_changes.append(f"[SPLIT] {variant.id}")
                log_kb_change(
                    action="SPLIT",
                    entry_id=variant.id,
                    agent="knowledge_manager",
                    iteration=iteration,
                    category="instruction",
                    confidence=variant.confidence,
                )
        elif action.get("action") == "merge":
            keep_id = action["keep_id"]
            absorb_id = action["absorb_id"]
            keep = knowledge.get(keep_id)
            absorb = knowledge.get(absorb_id)
            if isinstance(keep, InstructionEntry) and isinstance(absorb, InstructionEntry):
                # Widen opcode mask: 'x' wherever either has 'x' or they disagree
                if len(keep.opcode_mask) == len(absorb.opcode_mask):
                    merged_mask = []
                    merged_value = []
                    for i in range(len(keep.opcode_mask)):
                        km, am = keep.opcode_mask[i], absorb.opcode_mask[i]
                        kv, av = keep.opcode_value[i], absorb.opcode_value[i]
                        if km == "x" or am == "x" or kv != av:
                            merged_mask.append("x")
                            merged_value.append("0")
                        else:
                            merged_mask.append(km)
                            merged_value.append(kv)
                    keep.opcode_mask = "".join(merged_mask)
                    keep.opcode_value = "".join(merged_value)

                # Combine evidence and sample counts
                keep.evidence = list(set(keep.evidence + absorb.evidence))
                keep.sample_count += absorb.sample_count
                keep.last_updated = iteration

                # Mark absorbed entry
                absorb.status = "merged"
                absorb.last_updated = iteration

                new_entries[keep_id] = keep
                new_entries[absorb_id] = absorb
                knowledge_changes.append(
                    f"[MERGE] {absorb_id} → {keep_id}: {action.get('reason', '')}"
                )
                log_kb_change(
                    action="MERGE",
                    entry_id=keep_id,
                    agent="knowledge_manager",
                    iteration=iteration,
                    category="instruction",
                    confidence=keep.confidence,
                )

    # Verify branch_info on this cluster's instruction entry(ies).
    # If the LLM-chosen (or auto-inferred) formula doesn't reproduce
    # objdump's targets on ≥95% of samples, it's almost certainly wrong —
    # downgrade the entry to hypothesis so the SLEIGH generator doesn't bake
    # in a broken branch formula. Exception: if all mismatches are of the
    # form `label == predicted | 1`, the disassembler is encoding an
    # ISA-switch bit in the label LSB — arithmetic is correct, just annotate.
    for entry_id, entry in list(new_entries.items()):
        if not isinstance(entry, InstructionEntry):
            continue
        if not entry.branch_info:
            continue
        if cluster.id not in entry.evidence:
            continue  # only verify entries tied to the current cluster
        matches, total, failures, isa_switch = _verify_branch_info(
            cluster, text_analysis, bit_mapping, entry.branch_info,
        )
        if total == 0:
            continue
        match_rate = matches / total
        if isa_switch:
            entry.branch_info["isa_switch_bit"] = True
            entry.last_updated = iteration
            bi = entry.branch_info
            knowledge_changes.append(
                f"[BRANCH-INFO-ISA-SWITCH] {entry_id}: "
                f"relative_to={bi.get('relative_to')} scale={bi.get('scale')} "
                f"signed={bi.get('signed')} — label LSB set on "
                f"{total - matches}/{total} samples, formula still valid; "
                f"annotated isa_switch_bit=true"
            )
            logger.info(
                "branch_info ISA-switch bit detected for %s: "
                "%d exact + %d off-by-one matches / %d samples",
                entry_id, matches, total - matches, total,
            )
        elif match_rate < 0.95:
            # The default/LLM-chosen formula doesn't reproduce labels. Before
            # downgrading the entry to hypothesis, search the standard
            # (relative_to, signed, scale) grid for one that does. The
            # common failure mode is an LLM that defaulted to
            # absolute+unsigned for a corpus that's actually PC-relative
            # signed; the search corrects this without an LLM round-trip.
            corrected = _search_branch_info(
                cluster, text_analysis, bit_mapping, entry.branch_info,
            )
            bi = entry.branch_info
            if corrected is not None:
                old_formula = dict(bi)
                # Preserve all keys the LLM may have set (e.g. isa_switch_bit);
                # only override the three grid dimensions.
                for key in ("relative_to", "scale", "signed"):
                    bi[key] = corrected["formula"][key]
                entry.last_updated = iteration
                knowledge_changes.append(
                    f"[BRANCH-INFO-CORRECTED] {entry_id}: "
                    f"old=(relative_to={old_formula.get('relative_to')}, "
                    f"scale={old_formula.get('scale')}, "
                    f"signed={old_formula.get('signed')}) matched "
                    f"{matches}/{total} → "
                    f"new=(relative_to={bi['relative_to']}, "
                    f"scale={bi['scale']}, signed={bi['signed']}) matched "
                    f"{corrected['matches']}/{corrected['total']}"
                )
                logger.info(
                    "branch_info auto-corrected for %s: %s → %s "
                    "(%d/%d → %d/%d)",
                    entry_id, old_formula, bi,
                    matches, total, corrected["matches"], corrected["total"],
                )
                # No downgrade — entry's branch_info is now correct.
                continue
            # No candidate reached 0.95 — the formula's truly non-standard
            # (e.g., biased offset, partial-absolute MIPS J-type with a
            # nonstandard scale, etc.). Fall through to the original
            # downgrade path; the supervisor's verify-fail-evidence gate
            # will escalate the cluster for further attention.
            if entry.status == "confirmed":
                entry.status = "hypothesis"
            entry.confidence = min(entry.confidence, 0.5)
            entry.evidence.extend(
                f"branch_info_verify_fail: {msg}" for msg in failures
            )
            entry.last_updated = iteration
            knowledge_changes.append(
                f"[BRANCH-INFO-BAD] {entry_id}: "
                f"relative_to={bi.get('relative_to')} scale={bi.get('scale')} "
                f"signed={bi.get('signed')} matched {matches}/{total} samples — "
                f"downgraded to hypothesis (search grid found no working formula)"
            )
            logger.warning(
                "branch_info verification failed for %s: %d/%d samples, "
                "formula=%s, failures=%s",
                entry_id, matches, total, bi, failures,
            )

    # IMM-resolution gate: downgrade to hypothesis when any IMM is
    # either unmapped or has poc_coverage below 0.95, so downstream
    # SLEIGH gen doesn't bake in an untrustworthy encoding. See
    # `_downgrade_on_low_poc_coverage` for the rule.
    for entry_id, entry in list(new_entries.items()):
        if not isinstance(entry, InstructionEntry):
            continue
        if cluster.id not in entry.evidence:
            continue
        msg = _downgrade_on_low_poc_coverage(entry, iteration)
        if msg is not None:
            knowledge_changes.append(msg)

    # Update cluster status
    updated_cluster = Cluster(
        id=cluster.id,
        size=cluster.size,
        type_pattern=cluster.type_pattern,
        bit_mask=cluster.bit_mask,
        member_count=cluster.member_count,
        members=cluster.members,
        status=ClusterStatus.DONE,
    )

    # Compute coverage: instructions in DONE clusters / total instructions
    coverage = 0.0
    all_clusters = state.get("clusters", {})
    trait_sizes = knowledge.get("trait:instruction_sizes")
    if isinstance(trait_sizes, TraitEntry) and trait_sizes.value.get("total_instructions"):
        total = trait_sizes.value["total_instructions"]
        covered = sum(
            c.member_count for c in all_clusters.values()
            if c.status == ClusterStatus.DONE
        )
        # Include the cluster we just marked DONE (it's still PENDING in state snapshot)
        if all_clusters.get(cluster_id, Cluster(
            id="", size=0, type_pattern=(), bit_mask="", member_count=0, members=[],
        )).status != ClusterStatus.DONE:
            covered += cluster.member_count
        coverage = covered / total if total > 0 else 0.0

    log_entry = make_log_entry(
        agent="knowledge_manager",
        iteration=iteration,
        tools_called=tool_log,
        reasoning=f"Processed cluster {cluster_id}",
        knowledge_changes=knowledge_changes,
        output_summary=f"Added {len([c for c in knowledge_changes if '[ADD]' in c])}, "
                       f"updated {len([c for c in knowledge_changes if '[UPDATE]' in c])}",
    )

    return {
        "knowledge": new_entries,
        "clusters": {cluster_id: updated_cluster},
        "coverage": coverage,
        "agent_logs": [log_entry],
    }
