"""Shared data models for the ISA Recovery System."""

from dataclasses import dataclass, field
from enum import Enum


class FieldType(Enum):
    REGISTER = "register"
    IMMEDIATE = "immediate"
    LABEL = "label"
    FLAG = "flag"
    SUB_OPCODE = "sub_opcode"
    UNKNOWN = "unknown"


class TokenType(Enum):
    REGISTER = "register"
    IMMEDIATE = "immediate"
    LABEL = "label"
    OPERATOR = "operator"
    BRACKET = "bracket"
    PUNCTUATION = "punctuation"
    KEYWORD = "keyword"
    UNKNOWN = "unknown"


class KnowledgeStatus(Enum):
    HYPOTHESIS = "hypothesis"
    CONFIRMED = "confirmed"
    REVISED = "revised"
    DEPRECATED = "deprecated"


class ManagerAction(Enum):
    ADDED = "added"
    MERGED = "merged"
    REJECTED = "rejected"
    CONFLICT = "conflict"
    UPDATED = "updated"


class SupervisorDecision(Enum):
    CONTINUE = "continue"
    TERMINATE = "terminate"
    PAUSE = "pause"


# ── Raw Input ──

@dataclass
class RawInstruction:
    """Single instruction parsed from objdump output. No interpretation."""
    address: int        # instruction address
    raw_bytes: bytes    # raw instruction bytes
    text: str           # full instruction text as objdump produced it
    size: int           # len(raw_bytes)

    def __post_init__(self):
        if self.size != len(self.raw_bytes):
            raise ValueError(
                f"size ({self.size}) must equal len(raw_bytes) ({len(self.raw_bytes)})"
            )


# ── Text Tokenization ──

@dataclass
class TextToken:
    """Single token from instruction text."""
    value: str
    token_type: TokenType   # only syntactic classification initially
    position: int
    char_offset: int


# ── Pattern Finder Output ──

@dataclass
class InstructionInstance:
    """Instruction with parsed information attached by agents."""
    address: int
    raw_bytes: bytes
    raw_bits: str
    text: str
    tokens: list[TextToken]
    parsed_operands: dict[str, str]


@dataclass
class InstructionGroup:
    """Group of instructions sharing structural pattern and byte size."""
    structural_pattern: str
    size: int
    operand_roles: dict[str, FieldType]
    instances: list[InstructionInstance]
    text_pattern_examples: list[str]

    @property
    def count(self) -> int:
        return len(self.instances)

    @property
    def all_bits(self) -> list[str]:
        return [i.raw_bits for i in self.instances]


# ── Opcode Interpreter Output ──

@dataclass
class BitField:
    """Named field within an instruction encoding."""
    name: str
    bit_range: tuple[int, int]  # (high_bit, low_bit) inclusive
    field_type: FieldType
    width: int
    value_mapping: dict[int, str] | None = None
    signed: bool = False
    shift: int = 0


@dataclass
class ISAEntry:
    """Complete specification of a single instruction encoding."""
    id: str
    text_pattern: str
    size: int
    opcode_mask: str        # '1'/'0' = fixed, 'x' = variable
    opcode_value: str
    fields: list[BitField]
    display_pattern: str
    semantic_description: str
    pcode_hint: str | None = None
    sample_count: int = 0
    confidence: float = 0.0
    created_iteration: int = 0
    last_updated_iteration: int = 0
    history: list[str] = field(default_factory=list)


# ── Knowledge Base ──

@dataclass
class KnowledgeChange:
    """Single change in a knowledge entry's history."""
    iteration: int
    agent: str
    action: str         # "created"|"updated"|"confirmed"|"revised"|"deprecated"
    old_status: str | None
    new_status: str
    old_confidence: float | None
    new_confidence: float
    reasoning: str      # WHY
    evidence: dict      # supporting data
    timestamp: str


@dataclass
class KnowledgeEntry:
    """Single piece of discovered architectural knowledge."""
    id: str
    category: str
    value: dict
    confidence: float
    status: KnowledgeStatus
    created_iteration: int
    last_updated_iteration: int
    history: list[KnowledgeChange] = field(default_factory=list)

    # Value schemas per category:
    # register:            {"name": "r3", "encoding": 3, "bit_width": 4}
    # alias:               {"alias": "sp", "canonical": "r13", "encoding": 13}
    # operator:            {"symbol": "=", "role": "assignment"}
    # addressing_mode:     {"pattern": "[{reg} + {imm}]", "type": "register_offset"}
    # mnemonic:            {"token": "ldr", "family": "load"}
    # instruction_family:  {"base": "b", "variants": ["beq","bne"]}
    # encoding_convention: {"type": "immediate_shift", "shift": 2}
    # architecture_trait:  {"type": "instruction_sizes", "sizes": [2, 4]}
    # flag:                {"bit": 5, "values": {0: "add", 1: "sub"}}


# ── ISA Manager ──

@dataclass
class Conflict:
    existing_entry_id: str
    proposed_entry_id: str
    overlapping_bits: str
    conflict_type: str      # "sub_opcode"|"misclassification"|"genuine"
    details: str


@dataclass
class ManagerActionLog:
    action: ManagerAction
    entry_id: str
    details: str
    reasoning: str
    before: ISAEntry | None = None
    after: ISAEntry | None = None


# ── Disassembler ──

@dataclass
class UnknownInstruction:
    text_pattern: str
    size: int
    frequency: int
    sample_addresses: list[int]
    sample_texts: list[str]
    priority: float = 0.0


@dataclass
class DisassemblyStats:
    total_instructions: int
    decoded_instructions: int
    failed_instructions: int
    coverage_percent: float
    functions_detected: int
    functions_with_clean_cfg: int
    unknown_distribution: list[UnknownInstruction]
    reference_match_rate: float
    mismatches: list[dict]


# ── Logging ──

@dataclass
class AgentLogEntry:
    agent: str
    iteration: int
    timestamp: str
    tools_called: list[dict]
    reasoning: str
    knowledge_changes: list[str]
    output_summary: str


@dataclass
class IterationSummary:
    iteration: int
    coverage_before: float
    coverage_after: float
    coverage_delta: float
    instructions_learned: list[str]
    knowledge_entries_created: int
    knowledge_entries_confirmed: int
    knowledge_entries_revised: int
    knowledge_entries_deprecated: int
    conflicts_resolved: int
    target_description: str
    supervisor_decision: str
    supervisor_reasoning: str
    duration_seconds: float
    agent_logs: list[AgentLogEntry]
