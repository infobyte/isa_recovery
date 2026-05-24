"""GF(2) utilities for the recovery solver.

Operates on samples-as-ints (the canonical Sample.raw_int form) and
output-bit-columns-as-ints across S samples. A "column" packs the kth
bit of each sample's target into a single int: bit s of the column is
the value of imm-bit-k for sample s. With S <= 64 (most clusters) the
column fits in one int; for larger S Python's bigints handle it
transparently.
"""

from __future__ import annotations

import math
from typing import Sequence

from imm_recovery.types import parity


def column_for_imm_bit(samples_imm: Sequence[int], k: int) -> int:
    """Pack bit k of each sample's decoded_imm into a single int (sample 0 in LSB)."""
    out = 0
    for s_idx, v in enumerate(samples_imm):
        # Handle negative values (signed decoded_imm): mask to 64 bits before bit-extract.
        v64 = v & ((1 << 64) - 1)
        out |= ((v64 >> k) & 1) << s_idx
    return out


def column_for_instr_bit(samples_raw: Sequence[int], b: int) -> int:
    """Pack instruction bit b of each sample into a single int (sample 0 in LSB)."""
    out = 0
    for s_idx, v in enumerate(samples_raw):
        out |= ((v >> b) & 1) << s_idx
    return out


def column_all_zero(col: int) -> bool:
    return col == 0


def column_all_one(col: int, n_samples: int) -> bool:
    return col == ((1 << n_samples) - 1)


def column_entropy_bits(col: int, n_samples: int) -> float:
    """Approximate per-bit entropy of a column. 0 = constant, 1 = balanced."""
    if n_samples == 0:
        return 0.0
    p1 = col.bit_count() / n_samples
    if p1 == 0.0 or p1 == 1.0:
        return 0.0
    return -(p1 * math.log2(p1) + (1 - p1) * math.log2(1 - p1))


def matches_column(target: int, source: int, n_samples: int) -> tuple[bool, int]:
    """Return (matches, k_bit) where matches=True if target == source or target == ~source.

    k_bit indicates whether the match required inversion (1 = inverted).
    """
    mask = (1 << n_samples) - 1
    if target == source:
        return True, 0
    if target == (source ^ mask):
        return True, 1
    return False, 0


def evaluate_row(row: int, raw_int: int) -> int:
    """Compute parity(row & raw_int) — one output bit for one sample."""
    return parity(row & raw_int)


def evaluate_row_column(row: int, samples_raw: Sequence[int], n_samples: int) -> int:
    """Compute the column (across samples) that this row would produce.

    For each sample s: bit s = parity(row AND samples_raw[s]).
    """
    out = 0
    for s_idx in range(n_samples):
        if parity(row & samples_raw[s_idx]):
            out |= 1 << s_idx
    return out


def gaussian_solve_gf2(
    A_rows: list[int], y: int, n_unknowns: int, n_samples: int
) -> tuple[bool, int]:
    """Solve A x = y over GF(2).

    A_rows[s] is an n_unknowns-bit int: bit b of row s = coefficient of
    unknown b in equation s. y is an n_samples-bit int: bit s = RHS of
    equation s.

    Returns (consistent, x_as_bitmask). If consistent and underdetermined,
    returns one particular solution. If inconsistent, returns (False, 0).
    """
    # Represent each row as an int = (A_row << 1) | y_bit so row ops XOR
    # the augmented column naturally.
    aug = [
        (A_rows[s] << 1) | ((y >> s) & 1)
        for s in range(n_samples)
    ]
    pivot_rows: list[int] = []  # indices of pivot rows, in pivot order
    pivot_cols: list[int] = []  # the columns they pivot on

    next_row = 0
    for col in range(n_unknowns):
        col_bit = 1 << (col + 1)  # +1 to skip the augmented y-bit at position 0
        # Find a pivot row at or below next_row
        pivot = -1
        for r in range(next_row, n_samples):
            if aug[r] & col_bit:
                pivot = r
                break
        if pivot == -1:
            continue
        # Swap into next_row position
        aug[next_row], aug[pivot] = aug[pivot], aug[next_row]
        # Eliminate this column from all other rows
        for r in range(n_samples):
            if r != next_row and (aug[r] & col_bit):
                aug[r] ^= aug[next_row]
        pivot_rows.append(next_row)
        pivot_cols.append(col)
        next_row += 1

    # Consistency: any row that is all-zero in A-part but has y-bit set is bad.
    for r in range(n_samples):
        if (aug[r] >> 1) == 0 and (aug[r] & 1):
            return False, 0

    # Read off particular solution: for each pivot column, x[col] = y-bit of pivot row.
    x = 0
    for pivot_row, col in zip(pivot_rows, pivot_cols):
        if aug[pivot_row] & 1:
            x |= 1 << col
    return True, x


def fit_row_for_target(
    target_col: int,
    instr_columns_by_bit: dict[int, int],
    candidate_bits: Sequence[int],
    n_samples: int,
    max_weight: int = 2,
) -> tuple[int, int] | None:
    """Find row (BitSource) + k_bit such that the row reproduces target_col.

    Tries weight 0, then weight 1 (with optional inversion), then weight 2.
    Returns (row, k_bit) on success, None on failure.

    instr_columns_by_bit: precomputed columns keyed by instruction bit index.
    candidate_bits: which instruction bits to consider (the imm search space).
    """
    full = (1 << n_samples) - 1

    # Weight 0: constant 0 or constant 1
    if target_col == 0:
        return 0, 0
    if target_col == full:
        return 0, 1

    # Weight 1: single instruction bit, optionally inverted
    for b in candidate_bits:
        src = instr_columns_by_bit[b]
        if src == target_col:
            return 1 << b, 0
        if src == (target_col ^ full):
            return 1 << b, 1

    # Weight 2 and above
    if max_weight >= 2:
        # Try pairs (XOR of two instruction bits)
        bits = list(candidate_bits)
        for i, b1 in enumerate(bits):
            c1 = instr_columns_by_bit[b1]
            for b2 in bits[i + 1:]:
                c2 = instr_columns_by_bit[b2]
                combined = c1 ^ c2
                if combined == target_col:
                    return (1 << b1) | (1 << b2), 0
                if combined == (target_col ^ full):
                    return (1 << b1) | (1 << b2), 1

    return None
