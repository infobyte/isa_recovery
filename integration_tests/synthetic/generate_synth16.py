#!/usr/bin/env python3
"""Generate synthetic binary + objdump for SYNTH16, a toy 16-bit RISC ISA.

SYNTH16 ISA Specification
=========================
All instructions are 16-bit, little-endian.
16-bit word = (byte_at_addr+1 << 8) | byte_at_addr

Bit layout:
  [15:12]  opcode (4 bits)
  [11:9]   rd     (3 bits → r0–r7)
  [8:6]    rs     (3 bits → r0–r7)
  [5:0]    operand (format-dependent)

Formats:
  R-type: operand = [5:3] rt, [2:0] reserved (0)
  I-type: operand = [5:0] unsigned imm6
  M-type: [11:0] = unsigned imm9 (rd in [11:9], imm in [8:0])
  B-type: [11:0] = signed offset (PC-relative, in units of 2 bytes)
  N-type: [11:0] = 0  (no operands)

Instruction table:
  Opc  Type  Mnemonic  Assembly
  0x0  R     add       add rd, rs, rt
  0x1  R     sub       sub rd, rs, rt
  0x2  R     and       and rd, rs, rt
  0x3  R     or        or  rd, rs, rt
  0x4  I     addi      addi rd, rs, #imm6
  0x5  I     ldr       ldr rd, [rs, #imm6]
  0x6  I     str       str rd, [rs, #imm6]
  0x7  I     ldrb      ldrb rd, [rs, #imm6]
  0x8  M     movi      movi rd, #imm9
  0x9  R     cmp       cmp rs, rt          (rd field = 0)
  0xA  B     beq       beq #off12
  0xB  B     bne       bne #off12
  0xC  B     b         b   #off12
  0xE  N     halt      halt
  0xF  N     nop       nop

Registers: r0–r7
"""

from __future__ import annotations

import random
import struct
import sys
from pathlib import Path

# ── Encoding helpers ──

def _r_type(opcode: int, rd: int, rs: int, rt: int) -> int:
    """Encode R-type: add/sub/and/or/cmp."""
    return (opcode << 12) | (rd << 9) | (rs << 6) | (rt << 3)


def _i_type(opcode: int, rd: int, rs: int, imm6: int) -> int:
    """Encode I-type: addi/ldr/str/ldrb."""
    return (opcode << 12) | (rd << 9) | (rs << 6) | (imm6 & 0x3F)


def _m_type(opcode: int, rd: int, imm9: int) -> int:
    """Encode M-type: movi."""
    return (opcode << 12) | (rd << 9) | (imm9 & 0x1FF)


def _b_type(opcode: int, off12: int) -> int:
    """Encode B-type: beq/bne/b. off12 is signed 12-bit."""
    return (opcode << 12) | (off12 & 0xFFF)


def _n_type(opcode: int) -> int:
    """Encode N-type: nop/halt."""
    return opcode << 12


# ── Disassembly (ground truth) ──

def _reg(n: int) -> str:
    return f"r{n}"


def disassemble(word: int) -> str:
    """Disassemble a 16-bit word into assembly text."""
    opcode = (word >> 12) & 0xF
    rd = (word >> 9) & 0x7
    rs = (word >> 6) & 0x7
    rt = (word >> 3) & 0x7
    imm6 = word & 0x3F
    imm9 = word & 0x1FF
    off12 = word & 0xFFF
    # Sign-extend off12
    if off12 >= 0x800:
        off12 -= 0x1000

    r_mnemonics = {0x0: "add", 0x1: "sub", 0x2: "and", 0x3: "or"}
    i_mnemonics = {0x4: "addi", 0x5: "ldr", 0x6: "str", 0x7: "ldrb"}
    b_mnemonics = {0xA: "beq", 0xB: "bne", 0xC: "b"}

    if opcode in r_mnemonics:
        return f"{r_mnemonics[opcode]} {_reg(rd)}, {_reg(rs)}, {_reg(rt)}"
    if opcode == 0x9:
        return f"cmp {_reg(rs)}, {_reg(rt)}"
    if opcode in i_mnemonics:
        mn = i_mnemonics[opcode]
        if mn in ("ldr", "str", "ldrb"):
            return f"{mn} {_reg(rd)}, [{_reg(rs)}, #{imm6}]"
        return f"{mn} {_reg(rd)}, {_reg(rs)}, #{imm6}"
    if opcode == 0x8:
        return f"movi {_reg(rd)}, #{imm9}"
    if opcode in b_mnemonics:
        sign = "+" if off12 >= 0 else ""
        return f"{b_mnemonics[opcode]} #{sign}{off12}"
    if opcode == 0xE:
        return "halt"
    if opcode == 0xF:
        return "nop"
    return f".word 0x{word:04x}"


# ── Program generation ──

def generate_program(seed: int = 42, n_instructions: int = 80) -> list[int]:
    """Generate a random but realistic SYNTH16 program.

    Creates a mix of instruction types with a distribution that
    resembles real code: lots of arithmetic/memory ops, fewer branches.
    """
    rng = random.Random(seed)

    # Weighted instruction generators
    def rand_r(opc):
        return _r_type(opc, rng.randint(0, 7), rng.randint(0, 7), rng.randint(0, 7))

    def rand_i(opc):
        return _i_type(opc, rng.randint(0, 7), rng.randint(0, 7), rng.randint(0, 63))

    def rand_m():
        return _m_type(0x8, rng.randint(0, 7), rng.randint(0, 255))

    def rand_cmp():
        return _r_type(0x9, 0, rng.randint(0, 7), rng.randint(0, 7))

    def rand_branch(opc):
        return _b_type(opc, rng.randint(-16, 16))

    # Instruction generators with weights (probability of appearing)
    generators = [
        (15, lambda: rand_r(0x0)),   # add
        (10, lambda: rand_r(0x1)),   # sub
        (5,  lambda: rand_r(0x2)),   # and
        (5,  lambda: rand_r(0x3)),   # or
        (10, lambda: rand_i(0x4)),   # addi
        (12, lambda: rand_i(0x5)),   # ldr
        (10, lambda: rand_i(0x6)),   # str
        (5,  lambda: rand_i(0x7)),   # ldrb
        (10, rand_m),                # movi
        (5,  rand_cmp),              # cmp
        (4,  lambda: rand_branch(0xA)),  # beq
        (4,  lambda: rand_branch(0xB)),  # bne
        (2,  lambda: rand_branch(0xC)),  # b
        (2,  lambda: _n_type(0xF)),      # nop
        (1,  lambda: _n_type(0xE)),      # halt
    ]

    weights = [w for w, _ in generators]
    gens = [g for _, g in generators]

    program: list[int] = []
    for _ in range(n_instructions):
        gen = rng.choices(gens, weights=weights, k=1)[0]
        program.append(gen())

    return program


# ── File output ──

def write_binary(program: list[int], path: Path) -> None:
    """Write program as raw little-endian binary."""
    with open(path, "wb") as f:
        for word in program:
            f.write(struct.pack("<H", word))


def write_objdump(program: list[int], path: Path, base_addr: int = 0x1000) -> None:
    """Write program as objdump-style disassembly listing."""
    lines = [
        "",
        "Disassembly of section .text:",
        "",
        f"{base_addr:08x} <_start>:",
    ]
    for i, word in enumerate(program):
        addr = base_addr + i * 2
        lo = word & 0xFF
        hi = (word >> 8) & 0xFF
        text = disassemble(word)
        lines.append(f"    {addr:04x}:\t{lo:02x} {hi:02x}          \t{text}")
    lines.append("")

    path.write_text("\n".join(lines))


def main() -> None:
    out_dir = Path(__file__).parent
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 80

    program = generate_program(seed=seed, n_instructions=n)

    bin_path = out_dir / "synth16.bin"
    asm_path = out_dir / "synth16.asm"

    write_binary(program, bin_path)
    write_objdump(program, asm_path)

    print(f"Generated {n} instructions (seed={seed})")
    print(f"  Binary:  {bin_path}  ({bin_path.stat().st_size} bytes)")
    print(f"  Objdump: {asm_path}")

    # Print instruction distribution
    from collections import Counter
    opcodes = [(w >> 12) & 0xF for w in program]
    dist = Counter(opcodes)
    print("\nInstruction distribution:")
    for opc in sorted(dist):
        print(f"  opcode 0x{opc:X}: {dist[opc]:3d}  ({disassemble(opc << 12).split()[0]})")


if __name__ == "__main__":
    main()
