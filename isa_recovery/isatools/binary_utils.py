"""Objdump parsing, byte/bit conversion utilities."""

import re
from collections import Counter
from pathlib import Path

from isatools.exceptions import (
    OutOfBoundsError,
    ParseError,
)
from isatools.models import RawInstruction

# Regex: line starts with optional whitespace, then hex address followed by colon
_INSTRUCTION_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(.+)$")
# Match hex tokens of even length (2, 4, 6, 8 chars → 1–4 bytes)
_HEX_TOKEN_RE = re.compile(r"^(?:[0-9a-fA-F]{2}){1,4}$")


def parse_objdump(filepath: str) -> list[RawInstruction]:
    """Parse a standard objdump output file into RawInstruction objects.

    Parsing strategy:
        1. Skip empty lines, section headers, symbol labels
        2. Match lines with hex address followed by colon
        3. After the address, identify contiguous 2-char hex tokens as bytes
        4. Everything after the last hex byte pair is instruction text

    Returns:
        List of RawInstruction objects in address order.

    Raises:
        ParseError: if file is unreadable or has no valid instruction lines.
    """
    path = Path(filepath)
    if not path.exists():
        raise ParseError(f"Objdump file not found: {filepath}")

    try:
        text = path.read_text()
    except Exception as e:
        raise ParseError(f"Cannot read objdump file: {e}") from e

    instructions = []

    for line in text.splitlines():
        m = _INSTRUCTION_RE.match(line)
        if not m:
            continue

        addr_str = m.group(1)
        rest = m.group(2)

        address = int(addr_str, 16)

        # Split bytes column from instruction text on the first 2+ whitespace
        # gap (or tab). objdump aligns the text column with multiple spaces or
        # a tab; bytes themselves are separated by single spaces. Without this
        # split, register names that happen to be valid hex tokens (e.g. 'cc',
        # 'bb', 'be', 'ad') get gobbled into the bytes section.
        gap = re.search(r"\s{2,}|\t", rest)
        if gap:
            bytes_section = rest[:gap.start()]
            inst_text = rest[gap.end():]
        else:
            # No clear column separator — treat the whole thing as bytes and
            # let downstream validation reject if it's garbled. Preserves the
            # original behavior for unusual objdump formats.
            bytes_section = rest
            inst_text = ""

        # Parse hex tokens from the bytes section only.
        hex_bytes = []
        for tok in bytes_section.split():
            if not _HEX_TOKEN_RE.match(tok):
                # Non-hex token in the bytes column → malformed line, skip it.
                hex_bytes = []
                break
            # Split token into individual bytes (e.g. "03e00021" → [0x03, 0xe0, 0x00, 0x21])
            for j in range(0, len(tok), 2):
                hex_bytes.append(int(tok[j:j+2], 16))

        if not hex_bytes:
            continue

        raw_bytes = bytes(hex_bytes)
        for comment_marker in (";", "##"):
            idx = inst_text.find(comment_marker)
            if idx != -1:
                inst_text = inst_text[:idx]
        inst_text = inst_text.strip()
        if not inst_text:
            continue

        instructions.append(RawInstruction(
            address=address,
            raw_bytes=raw_bytes,
            text=inst_text,
            size=len(raw_bytes),
        ))

    if not instructions:
        raise ParseError(f"No valid instruction lines found in {filepath}")

    instructions.sort(key=lambda i: i.address)
    return instructions


def validate_bytes_against_binary(
    instructions: list[RawInstruction],
    binary: bytes,
    base_address: int = 0,
) -> list[dict]:
    """Verify that bytes in objdump match the actual binary file.

    For each instruction, checks binary[address - base_address : +size]
    against raw_bytes.

    Returns:
        List of mismatch records (empty if all match):
        [{"address": int, "objdump_bytes": bytes, "binary_bytes": bytes}]
    """
    mismatches = []
    for inst in instructions:
        offset = inst.address - base_address
        if offset < 0 or offset + inst.size > len(binary):
            mismatches.append({
                "address": inst.address,
                "objdump_bytes": inst.raw_bytes,
                "binary_bytes": b"",  # out of range
            })
            continue

        binary_bytes = binary[offset:offset + inst.size]
        if binary_bytes != inst.raw_bytes:
            mismatches.append({
                "address": inst.address,
                "objdump_bytes": inst.raw_bytes,
                "binary_bytes": binary_bytes,
            })

    return mismatches


def slice_bytes(binary: bytes, offset: int, size: int) -> bytes:
    """Extract bytes from binary at offset.

    Raises:
        OutOfBoundsError: if offset+size exceeds binary length.
    """
    if offset < 0 or offset + size > len(binary):
        raise OutOfBoundsError(
            f"Requested [{offset}:{offset+size}] but binary is {len(binary)} bytes"
        )
    return binary[offset:offset + size]


def bytes_to_bits(data: bytes, endianness: str = "little") -> str:
    """Convert bytes to bit string respecting endianness. MSB first in output.

    Little-endian: bytes are reversed before conversion (least-significant byte first
    in memory becomes most-significant in the integer).

    Example:
        bytes_to_bits(b'\\x08\\x40', "little") -> "0100000000001000"
        bytes_to_bits(b'\\x08\\x40', "big")    -> "0000100001000000"
    """
    if endianness == "little":
        ordered = bytes(reversed(data))
    else:
        ordered = data
    return "".join(f"{byte:08b}" for byte in ordered)


def bits_to_int(bits: str, signed: bool = False) -> int:
    """Bit string to integer. Supports two's complement for signed."""
    if not bits:
        return 0
    value = int(bits, 2)
    if signed and bits[0] == "1":
        value -= 1 << len(bits)
    return value


def compute_instruction_size_distribution(
    instructions: list[RawInstruction],
) -> dict[int, int]:
    """Returns {size_in_bytes: count}. E.g., {2: 10567, 4: 5280}."""
    return dict(Counter(inst.size for inst in instructions))


def get_instruction_context(
    instructions: list[RawInstruction],
    address: int,
    window: int = 5,
) -> list[RawInstruction]:
    """Surrounding instructions. Returns up to 2*window+1 entries centered on address."""
    # Find the index of the target address
    idx = None
    for i, inst in enumerate(instructions):
        if inst.address == address:
            idx = i
            break

    if idx is None:
        return []

    start = max(0, idx - window)
    end = min(len(instructions), idx + window + 1)
    return instructions[start:end]


def compute_base_address(instructions: list[RawInstruction]) -> int:
    """Lowest instruction address in the list."""
    if not instructions:
        return 0
    return min(inst.address for inst in instructions)
