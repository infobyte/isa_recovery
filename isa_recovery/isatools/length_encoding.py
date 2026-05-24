"""Length-encoding discovery for variable-length instruction architectures.

Some architectures use multiple instruction sizes (e.g. pi32v2: 2/4/6 bytes).
The decoder reads the first word, examines specific bits to determine if more
words must be fetched, then proceeds. This module discovers that encoding from
data — the architecture's word size and the bit positions whose values
distinguish between size classes — without any architecture-specific input.

The discriminator MUST live in already-fetched bytes. The decoder reads
instructions one word at a time, so a rule that examines word K is only
applicable once word K has been read; rules that examine fewer words must be
evaluated first so that short instructions can be classified before the
decoder is asked to fetch words that may belong to the next instruction.
For more complex variable-length encodings — x86's prefix state machine
being the primary example — this deterministic approach is out of scope for
discovery, but the data model supports multi-word rules so x86-style specs
could be authored manually if needed.

Phase 1 PoC: discover and validate the rule. Result is exposed as metadata
(LengthEncoding) for downstream consumers (e.g. SLEIGH emission) to use later.
The clustering / bit-interpreter / knowledge-manager pipeline is not affected.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import reduce

from isatools.models import RawInstruction

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WordConstraint:
    """A constraint on a single word of an instruction.

    The constraint passes if ``(word_value & mask) == value``, where the
    word's integer value is read at offset ``word_offset`` (in word units)
    using the architecture's endianness and word size.

    A constraint with mask=0 always passes (used as a "vacuous" component
    in default rules).
    """

    word_offset: int
    mask: int
    value: int

    def __post_init__(self) -> None:
        if self.word_offset < 0:
            raise ValueError(f"word_offset must be >= 0, got {self.word_offset}")
        if self.mask < 0:
            raise ValueError(f"mask must be >= 0, got {self.mask}")
        if (self.value & ~self.mask) != 0:
            raise ValueError(
                f"value={self.value:#x} has bits outside mask={self.mask:#x}"
            )


@dataclass(frozen=True)
class SizeRule:
    """A rule mapping a conjunction of WordConstraints to an instruction size.

    The rule passes if ALL constraints pass (AND semantics). Sizes are
    determined by first-match-wins evaluation against a list of rules; the
    encoding owns the rule list and its evaluation order.

    A rule with no constraints (or only vacuous constraints) acts as the
    default fallback — matches everything.
    """

    constraints: tuple[WordConstraint, ...]
    size: int

    @property
    def highest_word_offset(self) -> int:
        """The largest word_offset across this rule's constraints.

        Used for ordering: rules that examine fewer words must be evaluated
        before rules that examine more, so the decoder doesn't fetch words
        that may belong to the next instruction.

        For a vacuous (default) rule with no real constraints, returns 0.
        """
        active = [c.word_offset for c in self.constraints if c.mask != 0]
        return max(active, default=0)

    @property
    def total_mask_popcount(self) -> int:
        """Sum of popcounts across all constraint masks (specificity score)."""
        return sum(bin(c.mask).count("1") for c in self.constraints)

    def is_default(self) -> bool:
        """A rule with no real constraints (always matches)."""
        return all(c.mask == 0 for c in self.constraints) or not self.constraints


@dataclass(frozen=True)
class LengthEncoding:
    """Discovered length-decode metadata.

    ``rules`` are evaluated top-down; the first match determines size.

    ``confidence`` is the fraction of training instructions whose size the
    discovered rule predicts correctly. Should be 1.0 for clean data; lower
    indicates either real architectural complexity outside our model or
    noisy parser output.
    """

    word_size: int
    endianness: str
    observed_sizes: tuple[int, ...]
    rules: tuple[SizeRule, ...]
    confidence: float
    n_examined: int = 0

    def __post_init__(self) -> None:
        if self.endianness not in ("little", "big"):
            raise ValueError(f"endianness must be 'little' or 'big', got {self.endianness!r}")


# ────────────────────────────────────────────────────────────────────────
# Word extraction / rule evaluation
# ────────────────────────────────────────────────────────────────────────


def _word_at(
    raw_bytes: bytes,
    word_offset: int,
    word_size: int,
    endianness: str,
) -> int | None:
    """Extract the integer value of word `word_offset` from raw_bytes.

    Returns None if the instruction is too short to contain that word.
    """
    start = word_offset * word_size
    if start + word_size > len(raw_bytes):
        return None
    return int.from_bytes(raw_bytes[start:start + word_size], endianness)


def _constraint_matches(
    constraint: WordConstraint,
    raw_bytes: bytes,
    word_size: int,
    endianness: str,
) -> bool:
    if constraint.mask == 0:
        return True
    word = _word_at(raw_bytes, constraint.word_offset, word_size, endianness)
    if word is None:
        return False
    return (word & constraint.mask) == constraint.value


def _rule_matches(
    rule: SizeRule,
    raw_bytes: bytes,
    word_size: int,
    endianness: str,
) -> bool:
    """A rule matches iff every constraint passes (AND semantics)."""
    if rule.is_default():
        return True
    return all(
        _constraint_matches(c, raw_bytes, word_size, endianness)
        for c in rule.constraints
    )


# ────────────────────────────────────────────────────────────────────────
# Word-size discovery
# ────────────────────────────────────────────────────────────────────────


def discover_word_size(
    instructions: list[RawInstruction],
    min_sample_ratio: float = 0.001,
) -> int:
    """GCD of observed sizes, weighted to filter noise.

    Sizes seen fewer than ``min_sample_ratio * max_count`` times are
    discarded as likely parser artifacts. The GCD of the remaining sizes is
    the architecture's fundamental word size.
    """
    if not instructions:
        raise ValueError("no instructions")
    counts = Counter(inst.size for inst in instructions)
    max_count = max(counts.values())
    threshold = max(1, int(min_sample_ratio * max_count))
    significant = sorted(s for s, n in counts.items() if n >= threshold)
    if not significant:
        return min(counts)
    return reduce(math.gcd, significant)


# ────────────────────────────────────────────────────────────────────────
# Discriminator discovery
# ────────────────────────────────────────────────────────────────────────


def _bits_universal_in_size(values: set[int], width_bits: int) -> tuple[int, int]:
    """Common-mask + common-value across a set of integer values.

    Returns (mask, value) where mask has 1 in bit positions where ALL values
    agree, and value has the agreed bit there.
    """
    if not values:
        return 0, 0
    full_mask = (1 << width_bits) - 1
    fixed_mask = full_mask
    iterator = iter(values)
    first = next(iterator)
    for v in iterator:
        agreement = ~(first ^ v) & full_mask
        fixed_mask &= agreement
    return fixed_mask, first & fixed_mask


def _per_size_word_distribution(
    instructions: list[RawInstruction],
    word_offset: int,
    word_size: int,
    endianness: str,
) -> dict[int, set[int]]:
    """For each size class, the set of word values seen at word_offset."""
    seen: dict[int, set[int]] = defaultdict(set)
    for inst in instructions:
        word = _word_at(inst.raw_bytes, word_offset, word_size, endianness)
        if word is not None:
            seen[inst.size].add(word)
    return dict(seen)


def discover_size_rules(
    instructions: list[RawInstruction],
    word_size: int,
    endianness: str,
) -> list[SizeRule]:
    """Find a minimal rule set that distinguishes instruction sizes.

    Generates one candidate per (size, word_offset) pair: a SizeRule with a
    single WordConstraint expressing the bits universally fixed within that
    size class at that word.

    Rules are emitted in evaluation order. The sort key is two-level:
      1. **highest_word_offset ascending** — rules that need fewer words
         come first. This is required for streaming decoders: a rule that
         examines word K can only be evaluated after word K is fetched, and
         we must classify short instructions before fetching words that may
         belong to the next instruction.
      2. **mask popcount descending** — among rules at the same word
         depth, more specific rules come first so first-match-wins picks
         the tighter rule when fingerprints overlap (e.g. pi32v2's size-6
         is a sub-pattern of size-4's group-bits constraint).

    The candidate-generator currently emits single-constraint rules only.
    The data model supports multi-constraint rules for future architectures
    (x86-style multi-word size encoding); discovering those would require
    an extended search procedure not implemented here.
    """
    width_bits = word_size * 8
    sizes_seen = sorted({inst.size for inst in instructions})
    if len(sizes_seen) <= 1:
        if not sizes_seen:
            return []
        # Fixed-width architecture: trivial fallback rule.
        return [SizeRule(constraints=(), size=sizes_seen[0])]

    min_size = min(sizes_seen)
    max_word_offset = (min_size // word_size) - 1
    if max_word_offset < 0:
        return []

    # Generate per-(size, word_offset) candidate rules.
    candidates: list[SizeRule] = []
    for size in sizes_seen:
        for word_offset in range(max_word_offset + 1):
            per_size_words = _per_size_word_distribution(
                instructions, word_offset, word_size, endianness,
            )
            values = per_size_words.get(size, set())
            if not values:
                continue
            mask, value = _bits_universal_in_size(values, width_bits)
            if mask == 0:
                continue
            candidates.append(
                SizeRule(
                    constraints=(WordConstraint(word_offset, mask, value),),
                    size=size,
                )
            )

    # Sort: fewer-words first, then most-specific within the same word depth.
    candidates.sort(
        key=lambda r: (r.highest_word_offset, -r.total_mask_popcount)
    )

    rules: list[SizeRule] = []
    used_sizes: set[int] = set()

    for cand in candidates:
        if cand.size in used_sizes:
            continue
        candidate_rules = rules + [cand]
        # Validate: in first-match-wins evaluation against `candidate_rules`,
        # every matching instruction gets the correct size.
        ok = True
        for inst in instructions:
            for r in candidate_rules:
                if _rule_matches(r, inst.raw_bytes, word_size, endianness):
                    if r.size != inst.size:
                        ok = False
                    break
            if not ok:
                break
        if ok:
            rules.append(cand)
            used_sizes.add(cand.size)

    # Default fallback for any uncovered size. Pick the SMALLEST uncovered
    # size: this is fail-fast (if the decoder misclassifies a longer
    # instruction as shorter, the next instruction will misalign and
    # produce a visible error; the opposite case silently consumes the
    # next instruction's bytes). It also matches typical architectural
    # patterns — shorter instructions are the natural default, longer
    # ones require explicit prefix/marker bits to opt in.
    remaining = sorted(s for s in sizes_seen if s not in used_sizes)
    if remaining:
        fallback_size = remaining[0]
        if len(remaining) > 1:
            logger.warning(
                "discover_size_rules: %d uncovered sizes %s — falling back to "
                "smallest (size=%d). Larger uncovered sizes will be "
                "misclassified; confidence will reflect this.",
                len(remaining), remaining, fallback_size,
            )
        rules.append(SizeRule(constraints=(), size=fallback_size))

    return rules


# ────────────────────────────────────────────────────────────────────────
# Apply rules / validation
# ────────────────────────────────────────────────────────────────────────


def predict_size(
    raw_bytes: bytes,
    encoding: LengthEncoding,
) -> int | None:
    """First matching rule wins; returns None if nothing matches."""
    for rule in encoding.rules:
        if _rule_matches(rule, raw_bytes, encoding.word_size, encoding.endianness):
            return rule.size
    return None


def validate_encoding(
    instructions: list[RawInstruction],
    encoding: LengthEncoding,
) -> tuple[int, int]:
    """Apply the rule to each instruction; return (correct, wrong)."""
    correct = wrong = 0
    for inst in instructions:
        predicted = predict_size(inst.raw_bytes, encoding)
        if predicted == inst.size:
            correct += 1
        else:
            wrong += 1
    return correct, wrong


# ────────────────────────────────────────────────────────────────────────
# Top-level orchestration
# ────────────────────────────────────────────────────────────────────────


def discover_length_encoding(
    instructions: list[RawInstruction],
    endianness: str,
    word_size: int | None = None,
) -> LengthEncoding:
    """Discover the architecture's length-encoding rule from instruction data.

    Pipeline:
      1. Compute (or use provided) word size as GCD of observed sizes.
      2. Generate candidate rules (one constraint per word per size).
      3. Sort by (word-count, specificity); greedy accept rules that
         classify all matching instructions correctly.
      4. Add fallback for uncovered sizes.
      5. Validate against the input data; report confidence.
    """
    if not instructions:
        raise ValueError("no instructions")
    if word_size is None:
        word_size = discover_word_size(instructions)
    observed_sizes = tuple(sorted({inst.size for inst in instructions}))
    rules = tuple(discover_size_rules(instructions, word_size, endianness))
    encoding = LengthEncoding(
        word_size=word_size,
        endianness=endianness,
        observed_sizes=observed_sizes,
        rules=rules,
        confidence=0.0,
        n_examined=len(instructions),
    )
    correct, wrong = validate_encoding(instructions, encoding)
    return LengthEncoding(
        word_size=word_size,
        endianness=endianness,
        observed_sizes=observed_sizes,
        rules=rules,
        confidence=correct / (correct + wrong) if (correct + wrong) else 0.0,
        n_examined=len(instructions),
    )
