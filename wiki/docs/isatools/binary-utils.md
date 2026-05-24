# Binary Utilities

`isatools/binary_utils.py` handles objdump parsing and byte/bit conversion.

## Objdump Parsing

### `parse_objdump(filepath)`

Parses standard objdump disassembly output into `RawInstruction` objects.

**Input format** (standard objdump):
```
   0:   a0 12       mov r0, r1
   2:   b3 45 67 89 addi r3, r4, #0x6789
```

**Parsing rules:**

1. Match lines with regex: `^\s*([0-9a-fA-F]+):\s+(.+)$`
2. After the address and colon, identify contiguous hex byte pairs (`[0-9a-fA-F]{2}`)
3. Everything after the last hex byte pair is the instruction text
4. Comments (text after `#` or `;` that isn't part of the instruction) are stripped

**Returns:** `list[RawInstruction]` where each entry has:

| Field       | Type   | Description                    |
| ----------- | ------ | ------------------------------ |
| `address`   | `str`  | Hex address (e.g. `"0"`)      |
| `raw_bytes` | `str`  | Hex bytes (e.g. `"a012"`)     |
| `text`      | `str`  | Instruction text               |
| `size`      | `int`  | Byte count                     |

## Byte/Bit Conversion

### `bytes_to_bits(hex_bytes, endianness)`

Converts a hex byte string to a binary bit string.

- `endianness`: `"little"` or `"big"`
- For little-endian, reverses byte order before conversion
- Returns MSB-first binary string (e.g. `"10100000"`)

### `bits_to_int(bits, signed=False)`

Converts a binary string to an integer.

- If `signed=True`, interprets as two's complement
- MSB is the sign bit when signed

## Validation

### `validate_bytes_against_binary(instructions, binary_data, endianness)`

Cross-checks objdump byte sequences against the actual binary file at the stated addresses. Catches objdump parsing errors or misalignment.

## Analysis Utilities

### `compute_instruction_size_distribution(instructions)`

Returns a `Counter` of instruction sizes (in bytes) across all parsed instructions.

### `get_instruction_context(instructions, address, window=5)`

Returns surrounding instructions for a given address, useful for providing context to agents.

- `window`: number of instructions before and after
- Returns list of `RawInstruction` objects
