"""SLEIGH specification generator — two-phase approach.

Phase 1 (deterministic): Generates a compiling skeleton with all constructors
using `unimpl`. Includes flag macros and branch subtables.

Phase 2 (LLM): Fills in p-code semantics one instruction at a time with a
compile-verify-retry loop. Falls back to `unimpl` after retries exhausted.
"""

from __future__ import annotations

import json as _json
import logging
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from langchain_anthropic import ChatAnthropic

from agents.checkpoint import save_sleigh_checkpoint
from agents.config import PipelineConfig
from agents.events import (
    AgentEndEvent,
    AgentStartEvent,
    LLMCallCompletedEvent,
    current_agent_name,
    emit_event,
)
from agents.token_ledger import get_ledger
from isatools.bank_partition import apply_bank_partition
from isatools.imm_decoding import apply_imm_decoding
from isatools.role_inference import apply_role_inference
from isatools.sleigh import (
    compile_spec,
    generate_cspec,
    generate_enhanced_skeleton,
    generate_ldefs,
    generate_pspec,
    load_kb_from_knowledge,
    replace_unimpl,
)

logger = logging.getLogger(__name__)


# ── State ──


@dataclass
class SleighGenerationState:
    status: str = "running"           # running|success|failed|cancelled|paused
    spec_text: str = ""               # latest .slaspec content
    compiles: bool = False            # did last compile succeed?
    compile_errors: list[str] = field(default_factory=list)
    files_written: dict[str, str] = field(default_factory=dict)
    tool_calls: int = 0               # total compile invocations
    llm_calls: int = 0                # total LLM round-trips
    agent_summary: str = ""           # final status text
    # Phase tracking
    skeleton_ok: bool = False
    filled: int = 0
    failed: int = 0
    total: int = 0
    # Resume support — instruction ids already attempted. Matched against
    # instr.id in Phase 2 to skip work on a resume.
    filled_ids: list[str] = field(default_factory=list)
    failed_ids: list[str] = field(default_factory=list)
    # Per-instruction outcome records for the UI tree view. Each entry:
    # {id, mnemonic, category, constructor_line, pcode, status, attempts}
    # where status ∈ {"filled", "failed"}.
    instruction_results: list[dict] = field(default_factory=list)


# ── System prompt and examples for p-code generation ──


_SYSTEM_PROMPT = """\
You are a SLEIGH p-code expert generating semantic blocks for Ghidra processor specifications.

Given a SLEIGH constructor and metadata, return ONLY the p-code statements, one per line.
Do NOT include curly braces, constructor lines, comments, or explanations.

## P-Code Syntax

Arithmetic: +, -, *, s/ (signed div), s% (signed mod)
Bitwise: &, |, ^, ~, <<, >> (logical right), s>> (arithmetic right)
Comparison: ==, !=, <, >, <=, >=, s< (signed less), s> (signed greater)
Boolean: &&, ||, ^^, !
Memory load: result = *[ram]:SIZE addr;     (SIZE in bytes: 1, 2, 4, 8)
Memory store: *[ram]:SIZE addr = value;
Local variable: local tmp:SIZE = expr;      (SIZE in bytes)
Sign extend: sext(value)
Zero extend: zext(value)
Truncate: value:SIZE                        (low SIZE bytes, e.g. reg:1)
Carry (unsigned add overflow): carry(a, b)
Signed overflow (add): scarry(a, b)
Signed borrow (sub): sborrow(a, b)
Branch: goto target;                        (target = subtable or label)
Conditional: if (cond) goto target;
Indirect branch: goto [register];
Call: call target;
Return: return [register];
inst_start = address of current instruction
inst_next = address of next instruction

## Critical Rules

1. Use the EXACT field names from the constructor line, with one exception:
   fields annotated `(zero-folded — use <field>_src for reads)` get the
   `_src` suffix in read positions (see rule 11).
2. For branch targets named Rel_*, use: goto Rel_name; or if (cond) goto Rel_name;
3. For register indirect branches: goto [reg];
4. When affects_flags=true, use the provided flag macros (resultflags, addflags, subflags).
5. Loads smaller than register size: zext() for unsigned, sext() for signed.
6. Stores smaller than register size: truncate with :SIZE (e.g. *[ram]:1 addr = reg:1;).
7. Do NOT add fall-through gotos for non-branch instructions.
8. Output ONLY p-code statements. Nothing else.
9. Size casts (CRITICAL): SLEIGH's width solver cannot infer the byte-width of
   bare token fields. Whenever an expression mixes a register and an immediate
   field, or whenever "Could not resolve variable size" appears, add an explicit
   `:N` cast (N in bytes):
     - sext(imm:1), zext(imm:1)   — 8-bit field  → extend to register width
     - sext(imm:2), zext(imm:2)   — 16-bit field → extend to register width
     - sext(imm:4), zext(imm:4)   — 32-bit field → extend (or identity) at register width
     - sext(imm:8), zext(imm:8)   — 64-bit field
     - local tmp:N = expr;        — declare local var of width N bytes
     - reg:1 / reg:2 / reg:4      — truncate a register to low N bytes
     - *[ram]:1 / :2 / :4 / :8    — size-tagged memory access
   Pick N from the field metadata: for an immediate "X bits", use `:X/8`. For
   arithmetic result width, use the Register size given in the prompt.
10. Conditional execution: SLEIGH does NOT allow `if (cond) <statement>;`. The
    only conditional form is `if (cond) goto <label>;`. For conditional moves
    (movn/movz/cmov), use:
        if (cond) goto <skip>;
        rd = rs;
        <skip>:
    Or write branch-free where possible.
11. Zero-folded reads: when a field is annotated `(zero-folded — use <field>_src
    for reads)`, reference `<field>_src` in p-code for any READ position. Use
    the raw `<field>` only for WRITE destinations (left-hand side of `=`). The
    `_src` form makes the SLEIGH compiler substitute a literal `0:N` when the
    field decodes to the zero register's encoding, and the decompiler then
    folds it via standard arithmetic — no register tracking. Examples:
        rd = rs_src + rt_src;           # both rs and rt are reads → use _src
        rd = rs_src + sext(imm:2);      # rs is read → _src; rd is destination → raw
        local addr:4 = rs_src + offset; # rs is the load base → _src
        rt = *[ram]:4 addr;             # rt is the load destination → raw, NOT rt_src
    Writing to `<field>_src` is a compile error (you cannot assign to an
    exported temp). If a field is NOT annotated zero-folded, use the raw name
    everywhere — `<field>_src` does not exist for it."""

_EXAMPLES = {
    "alu": (
        "# add: rd = rs + rt;\n# addi: rd = rs + imm;\n"
        "# and: rd = rs & rt;\n# shift: rd = rs << imm;\n"
        "# logical right: rd = rs >> imm;\n# arithmetic right: rd = rs s>> imm;\n"
        "# When inputs are annotated (zero-folded — use rs_src for reads):\n"
        "# add (with zero-fold): rd = rs_src + rt_src;     (rd is destination → raw)"
    ),
    "alu_flags": (
        "# adds:\nlocal result:RSIZE = rs + rt;\naddflags(rs, rt);\n"
        "resultflags(result);\nrd = result;\n\n"
        "# subs:\nlocal result:RSIZE = rs - rt;\nsubflags(rs, rt);\n"
        "resultflags(result);\nrd = result;"
    ),
    "load": (
        "# word load, 16-bit signed offset:\n"
        "local addr:RSIZE = base + sext(offset:2);\n"
        "rd = *[ram]:RSIZE addr;\n\n"
        "# byte load, zero-extended (e.g. lbu):\n"
        "local addr:RSIZE = base + sext(offset:2);\n"
        "rd = zext(*[ram]:1 addr);\n\n"
        "# byte load, sign-extended (e.g. lb):\n"
        "local addr:RSIZE = base + sext(offset:2);\n"
        "rd = sext(*[ram]:1 addr);\n\n"
        "# halfword load, zero-extended (e.g. lhu):\n"
        "local addr:RSIZE = base + sext(offset:2);\n"
        "rd = zext(*[ram]:2 addr);\n\n"
        "# halfword load, sign-extended (e.g. lh):\n"
        "local addr:RSIZE = base + sext(offset:2);\n"
        "rd = sext(*[ram]:2 addr);\n\n"
        "# double-word load (e.g. ldc1):\n"
        "local addr:RSIZE = base + sext(offset:2);\n"
        "rd = *[ram]:8 addr;\n\n"
        "# NOTE: `offset:2` assumes a 16-bit offset. For an 8-bit offset use `:1`, "
        "for 32-bit use `:4`. Pick N from the field's bit width / 8."
    ),
    "store": (
        "# word store (e.g. sw):\n"
        "local addr:RSIZE = base + sext(offset:2);\n"
        "*[ram]:RSIZE addr = rs;\n\n"
        "# byte store (e.g. sb):\n"
        "local addr:RSIZE = base + sext(offset:2);\n"
        "*[ram]:1 addr = rs:1;\n\n"
        "# halfword store (e.g. sh):\n"
        "local addr:RSIZE = base + sext(offset:2);\n"
        "*[ram]:2 addr = rs:2;\n\n"
        "# double-word store (e.g. sdc1):\n"
        "local addr:RSIZE = base + sext(offset:2);\n"
        "*[ram]:8 addr = rs;\n\n"
        "# NOTE: `offset:2` assumes a 16-bit offset. For an 8-bit offset use `:1`, "
        "for 32-bit use `:4`."
    ),
    "branch": (
        "# uncond: goto Rel_target;\n# flag set: if (Z) goto Rel_target;\n"
        "# flag clear: if (Z == 0) goto Rel_target;\n"
        "# cbz: if (rs == 0) goto Rel_target;\n"
        "# signed ge: local cond:1 = (N == V);\nif (cond) goto Rel_target;\n"
        "# signed lt: local cond:1 = (N != V);\nif (cond) goto Rel_target;\n"
        "# signed gt: local cond:1 = (Z == 0) && (N == V);\nif (cond) goto Rel_target;\n"
        "# signed le: local cond:1 = Z || (N != V);\nif (cond) goto Rel_target;"
    ),
    "call": "# call: LR = inst_next;\ncall Rel_target;",
    "return": "# return: return [LR];",
    "move": "# reg: rd = rs;\n# imm: rd = imm;\n# shift: local s:RSIZE = shift * 16;\nrd = zext(imm) << s;",
    "compare": "# cmp: local result:RSIZE = rs - rt;\nsubflags(rs, rt);\nresultflags(result);",
}

_CATEGORY_ORDER = {
    "nop": 0, "move": 1, "alu": 2, "load": 5, "store": 6,
    "compare": 7, "branch": 8, "call": 9, "return": 10, "system": 11,
}


# ── Helpers ──


def _sort_key(instr):
    cat = instr.instr_category or "unknown"
    p = _CATEGORY_ORDER.get(cat, 50)
    if cat == "alu" and instr.affects_flags:
        p = 4
    if cat == "branch" and instr.semantic and "if" in str(instr.semantic):
        p = 8.5
    return (p, instr.mnemonic or "")


def _get_example(instr, reg_size):
    cat = instr.instr_category or ""
    key = "alu_flags" if (cat == "alu" and instr.affects_flags) else cat
    if key not in _EXAMPLES:
        key = "alu"
    return _EXAMPLES.get(key, "").replace("RSIZE", str(reg_size))


def _build_prompt(instr, constructor_line, meta):
    """Build per-instruction prompt for p-code generation."""
    reg_size = meta["reg_size"]
    flag_names = meta["flag_names"]
    lr_name = meta["lr_name"]
    subtables = meta["subtable_map"].get(instr.id, {})
    zero_fold_fields = meta.get("zero_fold_fields") or set()

    parts = []
    clean_line = constructor_line.split("  #")[0].strip()
    parts.append(f"Constructor: {clean_line}")
    parts.append(f"Mnemonic: {instr.mnemonic or '?'}")
    parts.append(f"Category: {instr.instr_category or '?'}")

    if instr.semantic:
        parts.append(f"Semantic hint: {instr.semantic}")
    parts.append(f"Affects flags: {'yes' if instr.affects_flags else 'no'}")

    # Per-word field structure: build_constructor consumed all_fields_by_word.
    # For prompt building we want a flat per-instruction view of which SLEIGH
    # name each FieldMapping resolved to. Reuse the per-word resolver.
    from isatools.sleigh import _build_field_map_per_word
    fields_by_word = meta["all_fields_by_word"]
    word_size_bits = meta["word_size_bits"]
    field_map, _ = _build_field_map_per_word(instr, fields_by_word, word_size_bits)

    for fm in instr.fields:
        sn = field_map.get(fm.name, fm.name.lower())
        if sn in subtables:
            sn = subtables[sn]
            ft = "branch target (subtable)"
        elif fm.value_mapping:
            ft = "register"
            # Mark fields that have a zero-fold sub-constructor available so
            # the LLM picks `<field>_src` for read positions. See SLEIGH
            # critical rule about zero-folded reads.
            if sn in zero_fold_fields:
                ft += f" (zero-folded — use {sn}_src for reads)"
        else:
            ft = "immediate"
            et = fm.encoding_type or ""
            # Any tag ending in "twos_complement" denotes a signed field
            # (includes composed PC-relative variants like
            # "pc_relative_start_shift_2_twos_complement").
            if et == "signed" or et.endswith("twos_complement"):
                ft += " (signed)"
        # Byte-cast hint for size-resolution: immediates with a clean
        # bits-per-byte width get an explicit `:N` suggestion so the LLM
        # doesn't have to derive it. Registers are attach-variables-ed to
        # register-width varnodes, so no cast hint is needed for them.
        if (ft.startswith("immediate") and fm.width
                and fm.width % 8 == 0 and fm.width > 0):
            cast_hint = f", cast ':{fm.width // 8}'"
        else:
            cast_hint = ""
        parts.append(f"  {sn}: {ft}, {fm.width} bits{cast_hint}")

    parts.append(f"Register size: {reg_size} bytes")

    if flag_names:
        parts.append(f"Flag registers: {' '.join(flag_names)}")
        if instr.affects_flags:
            parts.append("Available macros: resultflags(result), addflags(a,b), subflags(a,b)")

    if lr_name:
        parts.append(f"Link register: {lr_name}")

    if instr.branch_info:
        bi = instr.branch_info
        parts.append(f"Branch info: field={bi.get('field')}, "
                      f"relative_to={bi.get('relative_to')}, "
                      f"scale={bi.get('scale', 1)}")

    example = _get_example(instr, reg_size)
    if example:
        parts.append(f"\nReference examples:\n{example}")

    parts.append("\nReturn ONLY the p-code statements.")
    return "\n".join(parts)


def _extract_pcode(text):
    """Extract p-code from LLM response."""
    text = re.sub(r"```\w*\n?", "", text.strip()).strip("`").strip()
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#"):
            continue
        if s.startswith(":") and " is " in s:
            continue
        if s in ("{", "}"):
            continue
        lines.append(line)
    return "\n".join(lines)


def _constructor_prefix(line: str) -> str:
    """Identity of a constructor line independent of whether its body is
    filled (``{ ... }``) or still a placeholder (``unimpl``).

    Used by resume compatibility: after Phase 2 fills a constructor, its line
    no longer contains ``unimpl`` — a resume that compares whole lines would
    think the KB changed and discard the filled spec. Matching on the prefix
    up to the body marker avoids that.
    """
    # Order matters: prefer the " {" / " unimpl" variants with the leading
    # space so we don't slice through a register/operand name that happens to
    # contain those substrings. Every real constructor line has whitespace
    # before the body marker.
    for marker in (" unimpl", " {"):
        idx = line.find(marker)
        if idx >= 0:
            return line[:idx].rstrip()
    return line.rstrip()


def _resume_spec_is_compatible(
    resume_spec_text: str, fresh_constructor_lines: list[str]
) -> bool:
    """True if every fresh-skeleton constructor has a matching line in the
    saved spec (whether still ``unimpl`` or already filled). False means the
    KB changed and the cached spec_text must be discarded.
    """
    if not resume_spec_text:
        return False
    fresh_prefixes = {_constructor_prefix(ln) for ln in fresh_constructor_lines}
    saved_prefixes = {
        _constructor_prefix(ln)
        for ln in resume_spec_text.splitlines()
        if ln.lstrip().startswith(":")
    }
    return fresh_prefixes.issubset(saved_prefixes)


def _enrich_errors(compiler_output: str) -> str:
    """Append actionable hints to SLEIGH compiler errors."""
    hints = []
    out_lower = compiler_output.lower()
    if "!=" in compiler_output:
        hints.append("HINT: SLEIGH does NOT support '!=' in constraints. Use '=' only.")
    if re.search(r"\[.*(?:sext|zext)\s*\(", compiler_output):
        hints.append("HINT: sext()/zext() cannot appear inside [ ] constraint brackets.")
    if "Redefining operand" in compiler_output:
        hints.append("HINT: An operand name appears more than once in the constructor.")
    if "Impossible" in compiler_output or "table conflict" in out_lower:
        hints.append("HINT: Two constructors match the same bit pattern. Add constraints.")
    if "could not resolve" in out_lower and "variable size" in out_lower:
        hints.append(
            "HINT: SLEIGH's width solver failed. Add explicit `:N` size casts "
            "(N in bytes) wherever an immediate field meets a register:\n"
            "  - sext(imm:1) / zext(imm:1)    for an 8-bit field\n"
            "  - sext(imm:2) / zext(imm:2)    for a 16-bit field\n"
            "  - sext(imm:4) / zext(imm:4)    for a 32-bit field\n"
            "  - local addr:N = base + sext(offset:M);\n"
            "  - narrow stores: *[ram]:1 addr = reg:1;\n"
            "Pick N = field bits / 8 for immediates; use the Register size for "
            "arithmetic result width."
        )
    if "unknown varnode" in out_lower or "is not a varnode symbol" in out_lower:
        hints.append(
            "HINT: A symbol in the p-code is not declared as a register or field. "
            "Use ONLY names from the constructor line and from the prompt's field "
            "list. Do NOT invent HI/LO, flag names, or cross-ISA registers."
        )
    if "syntax error" in out_lower:
        hints.append(
            "HINT: SLEIGH syntax is strict:\n"
            "  - The ONLY conditional form is `if (cond) goto <label>;` — no "
            "`if (cond) <stmt>;`, no ternary, no `else`.\n"
            "  - For conditional moves use:  if (cond) goto skip; rd = rs; skip:\n"
            "  - Statement terminator is `;`. Each statement on its own line.\n"
            "  - No `return value;` in a constructor body — only `return [reg];`."
        )
    if not hints:
        return compiler_output
    return compiler_output + "\n\n" + "\n\n".join(hints)


# ── Public Entry Point ──


def run_sleigh_generation(
    knowledge: dict,
    config: PipelineConfig,
    output_dir: str,
    progress_callback: Callable[[SleighGenerationState], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    resume_state: SleighGenerationState | None = None,
    on_instruction_done: Callable[[dict], None] | None = None,
) -> tuple[str, SleighGenerationState]:
    """Generate a SLEIGH specification from the Knowledge Base.

    Phase 1: Deterministic skeleton (always runs, zero LLM cost).
    Phase 2: LLM-powered p-code semantics (optional, per-instruction).

    Args:
        knowledge: V4 knowledge base (entry_id → serialized entry dict).
        config: Pipeline configuration.
        output_dir: Directory to write output files.
        progress_callback: Called after each instruction with current state.
        cancel_check: Returns True if generation should be cancelled.
        resume_state: If provided, counters and filled/failed instruction ids
            are restored. Any instruction id in ``filled_ids``/``failed_ids``
            is skipped in Phase 2. If the previously saved ``spec_text`` matches
            the freshly-generated skeleton's constructor set, it is used as the
            working spec (preserving already-filled p-code); otherwise the KB
            is considered changed and the stale filled p-code is discarded
            (counters are still preserved).

    Returns:
        (spec_text, state) — the final .slaspec content and generation state.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    state = SleighGenerationState()
    proc_name = config.project.name or "recovered"

    # Transcript logging
    transcript_path = output_path / "sleigh_transcript.jsonl"

    def _log(entry: dict) -> None:
        entry["timestamp"] = datetime.now(timezone.utc).isoformat()
        with open(transcript_path, "a") as f:
            f.write(_json.dumps(entry, default=str) + "\n")

    # Full per-attempt LLM prompt/response/compile-outcome logging. Kept in a
    # separate file so sleigh_transcript.jsonl stays lightweight (event-only)
    # and this file absorbs the bulk of the p-code debugging detail.
    llm_responses_path = output_path / "sleigh_llm_responses.jsonl"

    def _log_response(entry: dict) -> None:
        entry["timestamp"] = datetime.now(timezone.utc).isoformat()
        with open(llm_responses_path, "a") as f:
            f.write(_json.dumps(entry, default=str) + "\n")

    current_agent_name.set("sleigh_generator")
    emit_event(AgentStartEvent(agent="sleigh_generator", iteration=0))

    # ── Phase 1: Deterministic skeleton ──

    logger.info("SLEIGH Phase 1: generating skeleton from KB (%d entries)", len(knowledge))
    _log({"event": "phase1_start", "kb_entries": len(knowledge)})

    # Serialize typed entries to dicts if needed (pipeline passes typed objects)
    raw_kb = {}
    for k, v in knowledge.items():
        if hasattr(v, "__dataclass_fields__"):
            from dataclasses import asdict
            d = asdict(v)
            d["category"] = d["category"].value if hasattr(d["category"], "value") else d["category"]
            raw_kb[k] = d
        else:
            raw_kb[k] = v

    kb = load_kb_from_knowledge(raw_kb)
    kb = apply_imm_decoding(kb)
    if kb.get("imm_decoding_corrections"):
        logger.info(
            "imm_decoding pass corrected %d branch_info entries",
            len(kb["imm_decoding_corrections"]),
        )
        for c in kb["imm_decoding_corrections"]:
            logger.info(
                "  %s (%s) field=%s tag=%s: %r→%r",
                c["instruction_id"], c["mnemonic"], c["field"],
                c["encoding_type"], c["old"], c["new"],
            )
    kb = apply_role_inference(kb)
    kb = apply_bank_partition(kb)
    spec_text, constructors, meta = generate_enhanced_skeleton(kb)

    state.total = len(constructors)
    state.spec_text = spec_text

    # Find SLEIGH compiler
    sleigh_bin = _find_sleigh_compiler_path(config.ghidra.install_path)

    # Verify skeleton compiles
    with tempfile.TemporaryDirectory() as work_dir:
        ok, errors = compile_spec(spec_text, sleigh_bin, work_dir)

    if not ok:
        logger.error("Skeleton does not compile: %s", errors[:200])
        state.status = "failed"
        state.compile_errors = errors.splitlines()
        state.agent_summary = f"Skeleton compilation failed: {errors[:200]}"
        _write_output(output_path, state, kb, proc_name)
        # Checkpoint lives alongside the main pipeline checkpoint, not in
        # the sleigh artifact subdir.
        save_sleigh_checkpoint(state, config.logging.output_dir)
        return state.spec_text, state

    state.skeleton_ok = True
    state.compiles = True
    logger.info("Skeleton compiles: %d constructors", state.total)
    _log({"event": "phase1_done", "constructors": state.total, "compiles": True})

    # ── Resume: fold restored state into fresh skeleton ──
    if resume_state is not None:
        # Only reuse the saved spec_text if its constructors match the fresh
        # skeleton — otherwise the KB changed and the cached p-code is stale.
        # Match on constructor *prefix* so a saved spec with already-filled
        # bodies (":add ... { rd = rs + rt; }") still counts as compatible
        # with the fresh skeleton's unfilled form (":add ... unimpl").
        fresh_lines = [ln for _, ln in constructors]
        kb_compatible = _resume_spec_is_compatible(
            resume_state.spec_text, fresh_lines
        )
        if kb_compatible:
            state.spec_text = resume_state.spec_text
            spec_text = resume_state.spec_text
            logger.info(
                "Resume: reusing saved spec_text (%d constructors match)",
                len(fresh_lines),
            )
        else:
            logger.warning(
                "Resume: skeleton constructors changed — discarding saved "
                "spec_text, keeping counters only",
            )
        # Always restore counters + id lists. filled_ids stale against the new
        # skeleton are filtered below during the Phase 2 loop.
        state.filled = resume_state.filled
        state.failed = resume_state.failed
        state.llm_calls = resume_state.llm_calls
        state.tool_calls = resume_state.tool_calls
        state.filled_ids = list(resume_state.filled_ids)
        state.failed_ids = list(resume_state.failed_ids)
        state.instruction_results = list(resume_state.instruction_results)
        _log({
            "event": "resume",
            "filled": state.filled, "failed": state.failed,
            "kb_compatible": kb_compatible,
        })

    if progress_callback:
        progress_callback(state)

    # ── Phase 2: LLM semantics (per-instruction) ──

    model_config = config.model_for_agent("sleigh_generator")
    logger.info("SLEIGH Phase 2: filling semantics (model=%s)", model_config.name)
    _log({"event": "phase2_start", "model": model_config.name})

    llm = ChatAnthropic(
        model=model_config.name,
        temperature=model_config.temperature,
        max_tokens=500,
    )

    sorted_constructors = sorted(constructors, key=lambda p: _sort_key(p[0]))

    already_done = set(state.filled_ids) | set(state.failed_ids)

    with tempfile.TemporaryDirectory() as work_dir:
        for instr, constructor_line in sorted_constructors:
            if cancel_check and cancel_check():
                state.status = "paused"
                _log({"event": "paused"})
                break

            if instr.id in already_done:
                # Restored from checkpoint — skip, counters were already
                # restored above.
                continue

            mnem = instr.mnemonic or "?"
            cat = instr.instr_category or "?"

            # Extract comment from spec
            comment = ""
            for spec_line in spec_text.splitlines():
                if constructor_line in spec_line and "#" in spec_line:
                    comment = "#" + spec_line.split("#", 1)[1]
                    break

            prompt = _build_prompt(instr, constructor_line, meta)
            last_error = ""
            max_retries = 3
            pcode = ""
            status = "failed"

            for attempt in range(1, max_retries + 2):
                if attempt == 1:
                    user_msg = prompt
                else:
                    enriched = _enrich_errors(last_error)
                    user_msg = (
                        f"{prompt}\n\nPrevious attempt:\n{pcode}\n\n"
                        f"SLEIGH compiler error:\n{enriched}\n\n"
                        f"Fix the p-code. Return ONLY the corrected statements."
                    )

                state.llm_calls += 1
                _log({"event": "llm_call", "instruction": instr.id,
                      "mnemonic": mnem, "attempt": attempt})

                try:
                    response = llm.invoke(user_msg, system=_SYSTEM_PROMPT)
                    # Step label = mnemonic (with attempt suffix if retrying)
                    # so the token history graph shows per-instruction costs.
                    step_label = mnem if attempt == 1 else f"{mnem} (retry {attempt - 1})"
                    usage = get_ledger().record_from_response(
                        response,
                        agent="sleigh_generator",
                        sleigh=True,
                        step_label=step_label,
                    )
                    get_ledger().record_llm_call(agent="sleigh_generator")
                    response_text = (
                        response.content if isinstance(response.content, str) else ""
                    )
                    emit_event(LLMCallCompletedEvent(
                        agent="sleigh_generator",
                        iteration=0,
                        model=model_config.name,
                        system_prompt=_SYSTEM_PROMPT,
                        context=user_msg,
                        response=response_text,
                        tool_calls=[],
                        latency_s=0.0,
                        step_count=0,
                        input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens,
                        cache_creation_tokens=usage.cache_creation_tokens,
                        cache_read_tokens=usage.cache_read_tokens,
                    ))
                    pcode = _extract_pcode(response_text)
                except Exception as exc:
                    logger.warning("LLM call failed for %s: %s", mnem, exc)
                    last_error = str(exc)
                    continue

                if not pcode.strip():
                    last_error = "Empty response"
                    continue

                test_spec = replace_unimpl(spec_text, constructor_line, pcode, comment)
                state.tool_calls += 1
                get_ledger().record_tool_call(agent="sleigh_generator")
                ok, error_output = compile_spec(test_spec, sleigh_bin, work_dir)

                # Per-attempt full record: prompt, raw response, extracted
                # p-code, compile verdict, and the raw compiler output. Goes to
                # sleigh_llm_responses.jsonl — see _log_response() above.
                _log_response({
                    "instruction": instr.id,
                    "mnemonic": mnem,
                    "category": cat,
                    "attempt": attempt,
                    "constructor_line": constructor_line,
                    "user_prompt": user_msg,
                    "response": response_text,
                    "extracted_pcode": pcode,
                    "compile_ok": ok,
                    "compile_error": error_output if not ok else "",
                })

                if ok:
                    spec_text = test_spec
                    state.spec_text = spec_text
                    status = "ok"
                    state.filled += 1
                    state.filled_ids.append(instr.id)
                    _log({"event": "filled", "instruction": instr.id,
                          "mnemonic": mnem, "attempts": attempt})
                    break

                last_error = error_output

            if status != "ok":
                state.failed += 1
                state.failed_ids.append(instr.id)
                _log({"event": "unimpl", "instruction": instr.id,
                      "mnemonic": mnem, "last_error": last_error[:200]})

            logger.info(
                "  %s %s (%s%s)",
                "OK " if status == "ok" else "FAIL",
                mnem, cat,
                f", {attempt} attempts" if attempt > 1 else "",
            )

            # Record the outcome for the UI tree. Pending constructors never
            # hit this point, so the list only ever contains finished ones.
            result_record = {
                "id": instr.id,
                "mnemonic": mnem,
                "category": cat,
                "constructor_line": constructor_line,
                "pcode": pcode if status == "ok" else "",
                "status": "filled" if status == "ok" else "failed",
                "attempts": attempt,
            }
            state.instruction_results.append(result_record)
            if on_instruction_done:
                on_instruction_done(result_record)

            if progress_callback:
                progress_callback(state)

            # Persist after each constructor so an interrupted run retains
            # filled spec_text and counters. Checkpoint lives at the pipeline
            # root (alongside the unified checkpoint.json), not in the sleigh
            # artifact subdir.
            save_sleigh_checkpoint(state, config.logging.output_dir)

    # ── Finalize ──

    state.compiles = True  # we only apply changes that compile
    # "paused" and "cancelled" are terminal-interrupted states — leave them.
    # Only a run that reached the end of the loop flips running → success.
    if state.status == "running":
        state.status = "success"
    state.agent_summary = (
        f"Filled {state.filled}/{state.total} constructors, "
        f"{state.failed} kept as unimpl, "
        f"{state.llm_calls} LLM calls"
    )

    _write_output(output_path, state, kb, proc_name)
    save_sleigh_checkpoint(state, config.logging.output_dir)

    emit_event(AgentEndEvent(agent="sleigh_generator", iteration=0))
    _log({"event": "done", "filled": state.filled, "failed": state.failed,
          "total": state.total, "llm_calls": state.llm_calls})

    logger.info(
        "SLEIGH generation complete: %d/%d filled, %d LLM calls",
        state.filled, state.total, state.llm_calls,
    )

    return state.spec_text, state


def _find_sleigh_compiler_path(ghidra_path: str) -> str:
    """Find the sleigh compiler binary."""
    import os
    import shutil

    on_path = shutil.which("sleigh")
    if on_path:
        return on_path

    for subpath in [
        "Ghidra/Features/Decompiler/os/linux_x86_64/sleigh",
        "Ghidra/Features/Decompiler/os/mac_arm_64/sleigh",
        "Ghidra/Features/Decompiler/os/mac_x86_64/sleigh",
        "Ghidra/Features/Decompiler/os/win_x86_64/sleigh.exe",
    ]:
        candidate = os.path.join(ghidra_path, subpath)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate

    raise FileNotFoundError(f"sleigh compiler not found in '{ghidra_path}'")


def _write_output(output_path: Path, state: SleighGenerationState, kb: dict, proc_name: str) -> None:
    """Write all generated files to the output directory."""
    # Write slaspec
    slaspec_path = output_path / f"{proc_name}.slaspec"
    slaspec_path.write_text(state.spec_text)
    state.files_written[f"{proc_name}.slaspec"] = state.spec_text

    # Write support files
    for ext, gen in [("pspec", generate_pspec), ("cspec", generate_cspec), ("ldefs", generate_ldefs)]:
        content = gen(kb, proc_name)
        path = output_path / f"{proc_name}.{ext}"
        path.write_text(content)
        state.files_written[f"{proc_name}.{ext}"] = content

    # Write report
    report = "\n".join([
        f"Status: {state.status}",
        f"Compiles: {state.compiles}",
        f"Skeleton OK: {state.skeleton_ok}",
        f"Constructors: {state.filled}/{state.total} filled, {state.failed} unimpl",
        f"LLM calls: {state.llm_calls}",
        f"Compile checks: {state.tool_calls}",
        f"Files: {list(state.files_written.keys())}",
    ])
    (output_path / "generation_report.txt").write_text(report)

    logger.info("Wrote %d files to %s", len(state.files_written), output_path)
