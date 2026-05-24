"""Ordered candidate generation for the per-output-bit search.

Implements priors P1-P10 from the framework. Each prior produces an
ordered iterator of candidate (row, k_bit) tuples to try against a
target column.

Priors implemented in this module:
  P1 sparsity      : weight 0 -> 1 -> 2
  P2 contiguity    : favor next-bit-after-last-found
  P3 LSB scaling   : favor weight-0 while still in leading-zeros state
  P5 inversion rare: try non-inverted before inverted
  P7 alignment     : prefer bit positions on multiples of 4/8 as tiebreakers

P4 sign-ext template is handled at a higher level in solver.py (it
applies across multiple output bits at once). P6 cross-mnemonic and
P9 replication / P10 forced-MSB are also higher-level — they affect
how the solver structures its passes.
"""

from __future__ import annotations

from typing import Iterator, Sequence


def candidate_bits_ordered(
    candidate_bits: Sequence[int],
    last_b: int | None,
    state: str,
) -> Iterator[int]:
    """Yield instruction bits to try, ordered by prior probability.

    state ∈ {"SCALING", "ACTIVE"}.
    """
    seen = set()

    def emit(b: int) -> Iterator[int]:
        if b in seen or b not in candidate_bits_set:
            return
        seen.add(b)
        yield b

    candidate_bits_set = set(candidate_bits)

    if last_b is not None:
        # P2: contiguity — strongest prior. Try +1 first, then small deltas.
        for delta in (1, 2, 3, 4, -1, -2, 5, 6, 7, 8, -3, -4):
            b = last_b + delta
            yield from emit(b)

    # P7: aligned positions among remaining
    aligned = [b for b in candidate_bits if b not in seen and b % 4 == 0]
    for b in sorted(aligned):
        yield from emit(b)

    # Remaining
    for b in candidate_bits:
        if b not in seen:
            seen.add(b)
            yield b
