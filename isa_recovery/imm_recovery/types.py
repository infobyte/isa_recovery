"""Core data types.

BitSource representation: per Q1, each row of E is a bitmask int. Bit
`b` set means instruction bit `b` participates in the XOR for that
output bit. Weight 0 = constant (paired with k bit). Weight 1 = direct
copy (or inverted, depending on k bit). Weight >= 2 = XOR mixing.

f representation: per Q2, a string name plus a registry. See f_library.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# BitSource — bitmask int.
#
# A row of E is just an int. To check whether instruction bit `b` is
# selected: `(row >> b) & 1`. To enumerate selected bits: iterate over
# set bits. Weight = popcount(row).

BitSource = int


def bit_source_weight(row: BitSource) -> int:
    return row.bit_count()


def bit_source_bits(row: BitSource) -> list[int]:
    """Return sorted list of instruction-bit indices selected by this row."""
    out = []
    b = 0
    while row:
        if row & 1:
            out.append(b)
        row >>= 1
        b += 1
    return out


def to_msb_first(lsb_bit: int, total_bits: int) -> int:
    """Translate an LSB-first bit index (internal PoC convention) to the
    MSB-first index used by the pi32v2 pipeline's bit_mappings.

    Pipeline convention: bit 0 = most significant bit of the full instruction
    word; bit (total_bits - 1) = least significant. The mapping is symmetric:
    `msb_b = total_bits - 1 - lsb_b`.
    """
    return total_bits - 1 - lsb_bit


def bit_source_format(row: BitSource, k_bit: int = 0,
                      total_bits: int | None = None) -> str:
    """Compact human-readable form for one row of E.

    Forms emitted:
      - '0' or '1' (constant — row is empty, value is k_bit)
      - 'i[N]' or '!i[N]' (single bit, optionally inverted)
      - '(i[a]^i[b])' or '!(i[a]^i[b])' (multi-bit XOR)

    If `total_bits` is provided, bit indices are emitted in MSB-first
    (pipeline) numbering so the output is comparable to the pipeline's
    bit_mappings. Otherwise LSB-first (PoC internal).
    """
    if row == 0:
        return "1" if k_bit else "0"
    bits = bit_source_bits(row)
    if total_bits is not None:
        bits = [to_msb_first(b, total_bits) for b in bits]
    if len(bits) == 1:
        b = bits[0]
        return f"!i[{b}]" if k_bit else f"i[{b}]"
    prefix = "!(" if k_bit else "("
    suffix = ")" if k_bit else ")"
    return prefix + "^".join(f"i[{b}]" for b in bits) + suffix


# ---------------------------------------------------------------------------
# Cluster + Sample (inputs)


@dataclass(frozen=True)
class Sample:
    """One instruction instance.

    `raw_int` is the instruction bits as a single int, LSB-first byte
    order interpreted as a little-endian word. This is the canonical
    representation the solver operates on; constructors that take
    `bytes` should convert via `Sample.from_bytes`.
    """
    raw_int: int                  # instruction bits, fits in `size_bits` of the cluster
    decoded_imm: int              # ground-truth immediate value from disassembler
    pc: Optional[int] = None      # address of this instruction, if known
    decoded_regs: tuple[int, ...] = ()  # optional, for cross-checks

    @classmethod
    def from_bytes(
        cls,
        raw: bytes,
        decoded_imm: int,
        pc: Optional[int] = None,
        decoded_regs: tuple[int, ...] = (),
        endian: str = "little",
    ) -> "Sample":
        return cls(
            raw_int=int.from_bytes(raw, endian),
            decoded_imm=decoded_imm,
            pc=pc,
            decoded_regs=decoded_regs,
        )


@dataclass(frozen=True)
class Cluster:
    """A group of instructions that share size and opcode.

    The cluster is the unit of work for the recovery algorithm. All
    samples in a cluster are assumed to be the same mnemonic, same
    instruction width, and same fixed-bit pattern.

    Preconditions (per framework):
      - size_bits is known.
      - fixed_mask + fixed_value identify opcode bits that don't vary.
      - reg_field_masks identifies known register-encoding bits.
      - Everything else in `variable_mask & ~union(reg_field_masks)` is
        the search space for the immediate.
    """
    size_bits: int                # 16 / 32 / 48 (for pi32v2)
    fixed_mask: int               # bits that are constant across the cluster
    fixed_value: int              # the constant values of those bits
    reg_field_masks: tuple[int, ...] = ()   # register-encoding fields (excluded from imm search)
    samples: tuple[Sample, ...] = ()
    mnemonic_hint: Optional[str] = None

    def __post_init__(self) -> None:
        full = (1 << self.size_bits) - 1
        # Sanity: fixed_value must be a subset of fixed_mask.
        if (self.fixed_value & ~self.fixed_mask) != 0:
            raise ValueError("fixed_value has bits set outside fixed_mask")
        if (self.fixed_mask & ~full) != 0:
            raise ValueError("fixed_mask has bits outside size_bits")
        # Sanity: each sample's fixed bits must match fixed_value.
        for idx, s in enumerate(self.samples):
            if (s.raw_int & self.fixed_mask) != self.fixed_value:
                raise ValueError(
                    f"sample {idx} fixed bits {(s.raw_int & self.fixed_mask):#x} "
                    f"!= cluster fixed_value {self.fixed_value:#x}"
                )

    @property
    def variable_mask(self) -> int:
        """Bits not pinned by the opcode."""
        return ((1 << self.size_bits) - 1) & ~self.fixed_mask

    @property
    def candidate_imm_mask(self) -> int:
        """Variable bits minus register fields — the imm search space."""
        reg_union = 0
        for m in self.reg_field_masks:
            reg_union |= m
        return self.variable_mask & ~reg_union

    @property
    def candidate_imm_bits(self) -> list[int]:
        """Sorted list of instruction-bit indices in the imm search space."""
        return bit_source_bits(self.candidate_imm_mask)


# ---------------------------------------------------------------------------
# Solution + RecoveryResult (outputs)


@dataclass
class Solution:
    """A recovered immediate-encoding equation.

      imm = f(E . i  XOR  k) + c + r * pc_next

    For multi-input f (e.g. MantissaShift), `E_extra` holds the
    additional extraction matrices keyed by f's input names.
    """
    # The equation parameters
    f_name: str                              # "identity" or e.g. "MantissaShift_16"
    E: tuple[BitSource, ...]                 # rows of the primary extraction matrix
    k: int                                   # XOR mask, as packed int
    c: int = 0                               # integer additive constant
    r: bool = False                          # PC-relative flag
    E_extra: dict[str, tuple[BitSource, ...]] = field(default_factory=dict)

    # Coverage / quality
    covered: frozenset[int] = frozenset()   # sample indices this fits
    coverage: int = 0                        # len(covered)
    coverage_ratio: float = 0.0
    description_length: int = 0              # MDL-style; lower = simpler
    confidence: float = 0.0                  # 1 - P(this many samples fit by chance)
    composite_score: float = 0.0             # used for ranking; higher = better

    # Diagnostics
    residuals: dict[int, int] = field(default_factory=dict)

    def reconstruct(self, sample: Sample, size_bits: int) -> int:
        """Apply this solution to a sample and return the predicted imm.

        Returns a Python int. Sign is whatever the equation produces —
        callers compare directly against ground-truth `decoded_imm`,
        which is also a Python int from the disassembler.
        """
        # Primary extraction: pure bit gather, always non-negative
        value = 0
        for k_idx, row in enumerate(self.E):
            bit = parity(row & sample.raw_int) ^ ((self.k >> k_idx) & 1)
            value |= bit << k_idx
        # Apply f
        from imm_recovery.f_library import apply_f
        out = apply_f(self.f_name, value, sample, self.E_extra, size_bits)
        # Integer bias and PC-relative
        out += self.c
        if self.r and sample.pc is not None:
            out += sample.pc + (size_bits // 8)
        return out

    def format_equation(self, total_bits: int | None = None) -> str:
        """Human-readable rendering of the equation.

        If `total_bits` is provided, bit indices use MSB-first numbering to
        match the pipeline's bit_mapping vocabulary. Otherwise LSB-first.
        """
        parts = []
        rows = [
            bit_source_format(row, (self.k >> idx) & 1, total_bits=total_bits)
            for idx, row in enumerate(self.E)
        ]
        rendered = _compact_rows(rows)
        if self.f_name == "identity":
            parts.append(rendered)
        else:
            parts.append(f"{self.f_name}({rendered}, ...)")
        if self.c:
            parts.append(f"{self.c:+d}")
        if self.r:
            parts.append("+ pc_next")
        return "imm = " + " ".join(parts) if parts else "imm = 0"

    def pipeline_summary(self, size_bits: int) -> dict:
        """Translate this solution into the pipeline's bit_mapping vocabulary.

        Produces a dict shaped like a pipeline FieldMapping:
          {
            "pos_start": int,                  # MSB-first start (lowest pipeline bit index)
            "pos_end": int,                    # MSB-first end (highest pipeline bit index)
            "width": int,                      # number of distinct source instruction bits
            "encoding_type": str,              # 'direct' | 'twos_complement' | 'shift_right_N' | ... + suffixes
            "pieces": list[[int,int]] | None,  # MSB-first per-piece ranges if non-contiguous
            "value_offsets": list[int] | None, # output-bit position where each piece lands
            "bias": int,                       # the integer c term, if non-zero
            "pc_relative": bool,
            "scale": int,                      # 1, 2, 4, ... derived from leading zero rows
            "signed": bool,                    # true if sign-ext pattern detected
            "xor_inv32": bool,                 # true if k is all-ones over the field width
            "f_name": str,
          }

        Best-effort: covers the common cases the PoC produces. Falls back
        to a verbose 'composite' marker when the structure is unusual.
        """
        # Count leading zero rows of E (scaling)
        scale_bits = 0
        for row in self.E:
            if row == 0:
                scale_bits += 1
            else:
                break
        scale = 1 << scale_bits

        # Find distinct (non-zero) sources used by E, in row order
        sources_seen: list[int] = []
        first_idx: dict[int, int] = {}
        last_idx: dict[int, int] = {}
        for idx, row in enumerate(self.E):
            if row == 0:
                continue
            if row not in first_idx:
                sources_seen.append(row)
                first_idx[row] = idx
            last_idx[row] = idx

        # Sign-ext detection: top distinct source is replicated through the
        # remaining high rows (i.e. all rows from its first occurrence to the
        # end equal the same row).
        signed = False
        sign_row = None
        if sources_seen:
            last_source = sources_seen[-1]
            run_start = first_idx[last_source]
            # All rows after run_start, but not necessarily all — sign-ext
            # specifically is "the highest field bit is replicated upward."
            tail = self.E[run_start:]
            if len(tail) > 1 and all(r == last_source for r in tail):
                signed = True
                sign_row = last_source

        # Field bit set (unique instruction bits across E, excluding sign-ext duplicates)
        instr_bits_used: set[int] = set()
        for row in self.E:
            instr_bits_used.update(bit_source_bits(row))

        if not instr_bits_used:
            return {
                "pos_start": None, "pos_end": None, "width": 0,
                "encoding_type": "constant",
                "pieces": None, "value_offsets": None,
                "bias": self.c, "pc_relative": self.r,
                "scale": 1, "signed": False, "xor_inv32": False,
                "f_name": self.f_name,
            }

        # Convert to MSB-first space
        msb_bits = sorted(to_msb_first(b, size_bits) for b in instr_bits_used)
        pos_start = msb_bits[0]
        pos_end = msb_bits[-1]
        width = len(msb_bits)

        # Detect non-contiguous pieces (gaps in msb_bits)
        pieces: list[list[int]] | None = None
        if msb_bits != list(range(pos_start, pos_end + 1)):
            # Build contiguous runs in MSB-first order
            pieces = []
            run_lo = msb_bits[0]
            prev = msb_bits[0]
            for b in msb_bits[1:]:
                if b == prev + 1:
                    prev = b
                else:
                    pieces.append([run_lo, prev])
                    run_lo = b
                    prev = b
            pieces.append([run_lo, prev])

        # xor_inv32 detection: k is all-ones over the field width
        xor_inv32 = False
        if instr_bits_used and self.f_name == "identity":
            # If every k bit corresponding to a non-zero E row is set, treat as XOR-with-mask
            nonzero_indices = [i for i, r in enumerate(self.E) if r != 0]
            if nonzero_indices and all(((self.k >> i) & 1) for i in nonzero_indices):
                xor_inv32 = True

        # Encoding-type string in pipeline vocabulary
        base = "twos_complement" if signed else "direct"
        if scale_bits > 0:
            base = f"shift_right_{scale_bits}" if not signed else f"shift_right_{scale_bits}_twos_complement"
        if self.r:
            base = "pc_relative_next_" + base if not base.startswith("pc_relative_") else base
        if xor_inv32:
            base = base + "_xor_inv32"
        if self.c != 0 and not signed:
            base = f"{base}_biased_{self.c}"
        if self.f_name.startswith("MantissaShift_"):
            k = self.f_name.split("_", 1)[1]
            base = f"mantissa_shift_{k}"

        return {
            "pos_start": pos_start,
            "pos_end": pos_end,
            "width": width,
            "encoding_type": base,
            "pieces": pieces,
            "value_offsets": None,        # PoC doesn't currently compute these
            "bias": self.c,
            "pc_relative": self.r,
            "scale": scale,
            "signed": signed,
            "xor_inv32": xor_inv32,
            "f_name": self.f_name,
        }


def _compact_rows(rows: list[str]) -> str:
    """Collapse consecutive duplicate rows into 'X*n' notation for sign-ext detection."""
    if not rows:
        return "[]"
    out = []
    run_val = rows[0]
    run_len = 1
    for r in rows[1:]:
        if r == run_val:
            run_len += 1
        else:
            out.append(f"{run_val}*{run_len}" if run_len > 1 else run_val)
            run_val = r
            run_len = 1
    out.append(f"{run_val}*{run_len}" if run_len > 1 else run_val)
    return "{" + ", ".join(out) + "}"


@dataclass
class RecoveryResult:
    cluster: Cluster
    primary: Optional[Solution] = None
    partials: list[Solution] = field(default_factory=list)
    unexplained_samples: list[int] = field(default_factory=list)
    selector_hypothesis: Optional[tuple[int, ...]] = None  # candidate selector bit positions
    diagnostics: dict = field(default_factory=dict)

    def summary(self) -> str:
        if self.primary is None:
            return f"No solution found over {len(self.cluster.samples)} samples."
        lines = [
            f"Cluster: {self.cluster.mnemonic_hint or '?'} "
            f"({self.cluster.size_bits}b, {len(self.cluster.samples)} samples)",
            f"Primary: {self.primary.format_equation()}",
            f"  coverage={self.primary.coverage}/{len(self.cluster.samples)}"
            f" ({100*self.primary.coverage_ratio:.1f}%)"
            f" dl={self.primary.description_length}"
            f" conf={self.primary.confidence:.3f}",
        ]
        for i, p in enumerate(self.partials[:5]):
            lines.append(
                f"Partial {i}: {p.format_equation()}  cov={p.coverage}"
            )
        if self.unexplained_samples:
            lines.append(f"Unexplained: {len(self.unexplained_samples)} samples")
        if self.selector_hypothesis:
            lines.append(f"Selector hypothesis: bits {self.selector_hypothesis}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers


def parity(x: int) -> int:
    """GF(2) parity (popcount mod 2) of an int."""
    return x.bit_count() & 1


def _to_signed(value: int, width: int) -> int:
    """Reinterpret unsigned `value` (low `width` bits) as signed two's complement."""
    sign_bit = 1 << (width - 1)
    if value & sign_bit:
        return value - (1 << width)
    return value
