# Bit Analysis

`isatools/bit_analysis.py` provides deterministic bit-level analysis — field correlation, encoding validation, and split field detection. This runs before any LLM involvement.

## Core Functions

### `field_correlator(encodings, operand_values, register_hypotheses)`

The primary deterministic analysis function. Scans all contiguous bit ranges in the encoding to find correlations with operand values from the text analysis.

**Inputs:**

- `encodings`: list of binary strings (one per instruction)
- `operand_values`: dict mapping placeholder names to lists of operand values (one per instruction)
- `register_hypotheses`: known register name → encoding mappings from the knowledge base

**Algorithm:**

1. For each placeholder, extract its values across all instructions
2. For register placeholders: convert values to integers using `register_hypotheses`
3. For immediate placeholders: parse numeric values directly
4. Scan all possible bit ranges `[high:low]` (brute-force, contiguous only)
5. Extract integer values from that bit range across all encodings
6. Compare with expected operand values
7. Score correlation (match_rate = fraction of matching instructions)

**Output:** List of field results:

| Field           | Type                | Description                         |
| --------------- | ------------------- | ----------------------------------- |
| `operand`       | `str`               | Placeholder name (e.g. `"REG1"`)   |
| `bit_range`     | `tuple[int, int]`   | `(high_bit, low_bit)`, 0=MSB       |
| `correlation`   | `float`             | Match rate 0.0–1.0                  |
| `mapping_type`  | `str`               | `"register"` or `"immediate"`      |
| `value_mapping` | `dict \| None`      | Register value map or None for IMM  |

### `identify_fixed_bits(encodings)`

Classifies each bit position as fixed or varying. **Strict semantics**: a position is fixed iff *every* encoding agrees at that position. A single disagreeing sample forces the position to `'x'`.

**Returns:** A string where each character is:

- `'0'` — every encoding has bit 0 at this position
- `'1'` — every encoding has bit 1 at this position
- `'x'` — at least one encoding differs from the others at this position

**Example:** `"10100xxx0011xxxx"` — bits 0-4 and 8-11 are opcode, rest are operand fields.

**Phase contract.** The mask is a lossless summary of observed variability — downstream phases can trust it as ground truth. Statistical reasoning about "mostly fixed" bits (e.g. a position where 99% of samples agree) lives in later phases like `bit_interpreter`, which has access to the raw per-sample bits and can compute its own distributions. Earlier design used a 98% threshold here; it was removed because a lossy summary at this layer cost downstream phases information they needed to reason about architectural field widths.

### `extract_bit_range(encodings, high_bit, low_bit)`

Extracts integer values for a specific bit range across all encodings.

- Bit numbering: 0=MSB (leftmost), inclusive on both ends
- Returns list of integers

## Split Field Detection

### `detect_split_fields(encodings, int_vals)`

Detects non-contiguous (split) field candidates. Some ISAs encode a single logical field across non-adjacent bit ranges (e.g., bits [15:12] and [7:4] together form a register index).

**Returns:** List of split field candidates with:

- Component bit ranges
- Combined width
- Correlation with known operand values

## Analysis Hints

The correlator generates hints for the LLM when it needs to run:

- `imm_min_bits`: minimum bit width needed for observed immediate values
- `unassigned_bits`: bit positions not claimed by any field
- `suspect_fixed_zeros`: fixed-zero bits adjacent to immediate fields (potential zero-extension)
- `suspect_fixed_ones`: fixed-one bits adjacent to immediate fields (potential sign-extension)
- `sign_tokens`: whether `#-` or negative values appear in instruction text

## Bit Position Convention

!!! warning "String Positions"
    All bit positions throughout the pipeline use **string indexing**: position 0 is the MSB (leftmost bit). This is the opposite of hardware bit numbering conventions.

    ```
    Bit string:  1 0 1 0 x x x x
    Position:    0 1 2 3 4 5 6 7
    ```
