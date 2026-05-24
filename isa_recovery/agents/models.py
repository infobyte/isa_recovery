"""V4 blackboard pipeline data types.

Level 0: Clusters (deterministic, from bootstrap)
Level 1: TextAnalysis (per cluster, from text interpreter)
Level 2: BitMapping (per cluster, from bit interpreter)
Level 3: Knowledge entries (accumulated, from knowledge manager)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


# ── Enums ──


class ClusterStatus(Enum):
    PENDING = "pending"
    TEXT_DONE = "text_done"
    BITS_DONE = "bits_done"
    DONE = "done"
    SPLIT = "split"  # replaced by sub-clusters


class KnowledgeCategory(Enum):
    REGISTER = "register"
    REGISTER_FILE = "register_file"
    INSTRUCTION = "instruction"
    ADDRESSING_MODE = "addressing_mode"
    FLAG_MODEL = "flag_model"
    TRAIT = "trait"


# ── Level 0: Clusters ──


@dataclass
class ClusterMember:
    """Single instruction within a cluster."""

    address: int
    raw_bytes: bytes
    text: str
    bits: str
    tokens: list[str]


@dataclass
class Cluster:
    """Group of instructions sharing structural and encoding patterns."""

    id: str  # e.g., "c_4b_033"
    size: int  # byte size
    type_pattern: tuple[str, ...]  # structural shape from clustering
    bit_mask: str  # "01x0x1..." from identify_fixed_bits
    member_count: int
    members: list[ClusterMember]
    status: ClusterStatus = ClusterStatus.PENDING


# ── Level 1: Text Analysis ──


@dataclass
class TextAnalysis:
    """Structural pattern for a cluster's instruction texts."""

    id: str  # "ta_{cluster_id}"
    cluster_id: str
    iteration: int
    pattern: str  # "{REG1} = [{REG2} + {IMM1}]"
    placeholders: dict[str, int]  # name → column index
    description: str
    notes: list[str] = field(default_factory=list)


# ── Level 2: Bit Mapping ──


@dataclass
class FieldMapping:
    """Maps a text placeholder to a bit range.

    Positions use string indexing (0=MSB, left-to-right):
      pos_start <= pos_end
      width = pos_end - pos_start + 1   (single-piece)
      width = sum of piece widths        (multi-piece)
    """

    name: str  # "REG1", "IMM1" — from TextAnalysis placeholders
    pos_start: int  # inclusive, string position (0=MSB); for multi-piece, == pieces[0][0]
    pos_end: int  # inclusive, string position (0=MSB); for multi-piece, == pieces[0][1]
    width: int  # total field width (sum of piece widths for multi-piece)
    match_rate: float  # correlation strength (0.0–1.0)
    value_mapping: dict[str, int] | None = None
    # For REGs: {"r0": 0, "r1": 1, ...} — token value → bit value
    # For IMMs: None (the bit value IS the numeric value)
    encoding_type: str = "direct"
    # How the value is encoded in bits:
    #   "direct"         — stored as-is
    #   "shift_right_1"  — stored as value >> 1 (÷2, half-word aligned)
    #   "shift_right_2"  — stored as value >> 2 (÷4, word aligned)
    #   "twos_complement" — negative values stored as 2's complement
    #   "signed"         — sign-extended immediate
    bank: str | None = None
    # Register bank this field targets (post-partition). None for pure
    # IMM/opcode fields and for single-bank ISAs. Set by the pre-SLEIGH
    # pass `isatools.bank_partition.apply_bank_partition`.
    pieces: list[tuple[int, int]] | None = None
    # Multi-piece encoding: list of (MSB pos_start, MSB pos_end) per
    # architectural piece, ordered LSB-first in the OPERAND VALUE — i.e.
    # pieces[0] holds the lowest-order bits of the value, pieces[-1]
    # holds the highest. None means single-piece (use pos_start/pos_end).
    # Discovery: BI's multi-piece IMM scan emits this when an operand's
    # bits span an opcode-fixed gap and the multi-piece extraction
    # validates against operand values.
    # Invariant: pieces[0] == (pos_start, pos_end) and
    #            width == sum(end - start + 1 for start, end in pieces).
    value_offsets: tuple[int, ...] | None = None
    # Per-piece value-space bit offsets (LSB-first). Only populated
    # when pieces are non-tight-packed in the operand value — i.e. the
    # reconstruction is `value = piece[0] << offset[0] | piece[1] << offset[1] | ...`
    # with offsets that leave zero-gaps between pieces (e.g. pi32v2
    # `imm24 = (imm0003<<16) | (imm2427<<8) | (imm1819<<2)` with gaps
    # at value bits 4..7 and 12..15). When None, the tight-pack default
    # applies: offset[i] = sum_of_prior_piece_widths.
    # Invariant: len(value_offsets) == len(pieces); offsets are
    # monotonically non-decreasing and pieces never overlap in the
    # operand value (offset[i+1] >= offset[i] + piece_widths[i]).
    composite_fields: list[tuple[int, int]] | None = None
    # Auxiliary fields that parameterise the encoding's value transform.
    # Currently used by Family D (mantissa + embedded shift count):
    # composite_fields[0] = (mantissa_pos_start, mantissa_pos_end) — the
    #                       7-bit data field whose MSB is implicit '1'
    # composite_fields[1] = (shift_pos_start, shift_pos_end) — the
    #                       3-bit field that controls the right-shift
    # The reconstruction is
    #   value = ((0x80 | mantissa_bits) << K_0) >> shift_bits
    # where K_0 is encoded in `encoding_type` (e.g. `mantissa_shift_24`).
    # `pos_start`/`pos_end` point at the mantissa field for back-compat.

    solution: dict | None = None
    # Recovered equation from `imm_recovery.recover()`, serialized via
    # `imm_recovery.serialization.solution_to_dict`. When present, this
    # is the canonical encoding description for downstream consumers
    # (KM verification, SLEIGH generation). The `encoding_type` /
    # `composite_fields` fields are kept for backward compatibility
    # with entries produced before imm_recovery integration.
    # Round-trip: `solution_from_dict(field.solution)` → Solution.
    poc_coverage: float | None = None
    # Cached coverage_ratio from the Solution that produced this field.
    # Lets the KM/supervisor consult it without deserializing `solution`.
    poc_held_out_coverage: float | None = None
    # Coverage on samples that were held out during recovery (D2 overfit
    # check). None when no held-out evaluation was performed.


@dataclass
class BitMapping:
    """Bit-level field analysis for a cluster."""

    id: str  # "bm_{cluster_id}"
    cluster_id: str
    iteration: int
    fields: list[FieldMapping]
    unmapped_placeholders: list[str] = field(default_factory=list)
    unmapped_bit_ranges: list[tuple[int, int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    split_request: dict | None = None
    # If set: {"bit_position": int, "reason": str}
    # Signals that the cluster has multiple encoding formats and should be
    # split by the supervisor into sub-clusters based on the bit value.


# ── Level 3: Knowledge Entries ──


@dataclass
class KnowledgeEntryV4:
    """Base knowledge entry. Subclassed per category."""

    id: str  # "register:r0", "instruction:c_4b_033", etc.
    category: KnowledgeCategory
    status: str  # "hypothesis" | "confirmed" | "rejected"
    confidence: float
    evidence: list[str] = field(default_factory=list)  # cluster/entry IDs
    created_iteration: int = 0
    last_updated: int = 0


@dataclass
class RegisterEntry(KnowledgeEntryV4):
    """Discovered register."""

    name: str = ""
    encoding: int = 0
    width: int | None = None  # register width in bits (e.g., 64, 32)
    role: str | None = None  # special role: "gpr", "sp", "pc", "lr", "zero", "fp", "gp", "flags"
    file: str = "default"  # register file: "gpr", "fpr", "control"


@dataclass
class InstructionEntry(KnowledgeEntryV4):
    """Discovered instruction encoding."""

    cluster_id: str = ""
    size: int = 0
    opcode_mask: str = ""
    opcode_value: str = ""
    fields: list[FieldMapping] = field(default_factory=list)
    text_pattern: str = ""
    description: str = ""
    sample_count: int = 0
    # Semantic enrichment (populated by KM LLM)
    mnemonic: str | None = None  # "add", "ldr", "beq"
    instr_category: str | None = None  # "alu", "load", "store", "branch", "call", "return",
    #                                    "move", "compare", "system", "nop"
    affects_flags: bool | None = None
    branch_info: dict | None = None  # {"field": "IMM1",
    #                                   "relative_to": "inst_start"|"inst_next"|"absolute",
    #                                   "scale": 4, "signed": true,
    #                                   "isa_switch_bit": bool (optional)}
    # relative_to semantics for the SLEIGH generator:
    #   "inst_start": target = inst_start + imm*scale   (uncommon)
    #   "inst_next":  target = inst_next  + imm*scale   (standard PC-relative branches)
    #   "absolute":   target = imm*scale                (absolute jumps, e.g. MIPS J/JAL
    #                 within segment 0; target bits are decoded directly with no PC base)
    # isa_switch_bit: set by the verification pass when every label target
    # equals (predicted | 1) — i.e. the disassembler encodes an ISA-mode
    # bit in the label LSB (MIPS jalx, ARM bx/blx, etc.). The arithmetic
    # formula is correct; downstream SLEIGH generation should OR-in the
    # mode bit for this instruction.
    semantic: str | None = None  # structured hint: "REG1 = REG2 + REG3"
    sleigh_fragment: dict | None = None
    # Recovered SLEIGH constructor data from `imm_recovery.sleigh_gen`,
    # serialized via `imm_recovery.serialization.sleigh_fragment_to_dict`.
    # Populated when at least one of this instruction's fields has a
    # recovered Solution. Consumed by `isatools/sleigh.py` to emit
    # constructor text. None means fall back to the legacy
    # encoding_type → SleighField path.


@dataclass
class AddressingModeEntry(KnowledgeEntryV4):
    """Discovered addressing mode pattern."""

    pattern: str = ""  # "[{REG} + {IMM}]"
    components: list[str] = field(default_factory=list)
    seen_in_instructions: list[str] = field(default_factory=list)
    calculation: str | None = None  # "base + offset", "base + index * scale"
    access_size: int | None = None  # memory access width in bytes


@dataclass
class TraitEntry(KnowledgeEntryV4):
    """Architecture-level trait (instruction sizes, endianness, etc.)."""

    trait_type: str = ""
    value: dict = field(default_factory=dict)


@dataclass
class RegisterFileEntry(KnowledgeEntryV4):
    """Unified register file model. Built by KM from individual RegisterEntry objects."""

    file_name: str = "default"  # "gpr", "fpr", "control"
    register_count: int = 0  # how many registers discovered
    encoding_width: int = 0  # bits to encode (e.g., 5 for 32 registers)
    data_width: int | None = None  # register width in bits
    registers: list[str] = field(default_factory=list)  # ordered register entry IDs
    max_encoding: int = 0  # highest encoding value seen
    special_roles: dict[str, str] = field(default_factory=dict)
    # {"sp": "register:x28", "pc": "register:pc", ...}


@dataclass
class FlagModelEntry(KnowledgeEntryV4):
    """Condition flag architecture. Built incrementally by KM."""

    flags: list[str] = field(default_factory=list)  # ["Z", "N", "C", "V"]
    producers: list[str] = field(default_factory=list)  # instruction IDs that set flags
    consumers: list[str] = field(default_factory=list)  # instruction IDs that read flags


# ── Supervisor Output ──


@dataclass
class SupervisorOutput:
    """Supervisor's review decision for the current cluster."""

    decision: str  # "continue" | "correct" | "escalate" | "terminate"
    reasoning: str
    correction_target: str | None = None  # agent to re-run
    correction_feedback: str | None = None  # feedback for targeted agent
