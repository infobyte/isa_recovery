"""Tests for agents.sleigh_generator — two-phase SLEIGH generation.

Tests the state dataclass, helper functions, error enrichment, and
the library integration without invoking LLM calls.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agents.sleigh_generator import (
    SleighGenerationState,
    _build_prompt,
    _constructor_prefix,
    _enrich_errors,
    _extract_pcode,
    _find_sleigh_compiler_path,
    _resume_spec_is_compatible,
    _sort_key,
)
from isatools.sleigh import (
    build_flag_macros,
    compile_spec,
    generate_cspec,
    generate_enhanced_skeleton,
    generate_ldefs,
    generate_pspec,
    generate_skeleton,
    load_kb,
    replace_unimpl,
)


# ── Fixtures ──


@pytest.fixture
def legv8_kb():
    """Load the LEGv8 test KB if available."""
    checkpoint = Path(__file__).parent.parent.parent.parent / "integration_tests" / "legv8" / "output" / "checkpoint.json"
    if not checkpoint.exists():
        pytest.skip("LEGv8 checkpoint not available")
    return load_kb(str(checkpoint))


# ── SleighGenerationState ──


class TestSleighGenerationState:
    def test_defaults(self):
        s = SleighGenerationState()
        assert s.status == "running"
        assert s.spec_text == ""
        assert s.compiles is False
        assert s.compile_errors == []
        assert s.files_written == {}
        assert s.tool_calls == 0
        assert s.llm_calls == 0
        assert s.agent_summary == ""

    def test_new_fields(self):
        s = SleighGenerationState()
        assert s.skeleton_ok is False
        assert s.filled == 0
        assert s.failed == 0
        assert s.total == 0


# ── _find_sleigh_compiler_path ──


class TestFindSleighCompiler:
    def test_finds_on_path(self):
        with patch("shutil.which", return_value="/usr/bin/sleigh"):
            assert _find_sleigh_compiler_path("") == "/usr/bin/sleigh"

    def test_finds_in_ghidra(self, tmp_path):
        sleigh_dir = tmp_path / "Ghidra" / "Features" / "Decompiler" / "os" / "mac_arm_64"
        sleigh_dir.mkdir(parents=True)
        sleigh_bin = sleigh_dir / "sleigh"
        sleigh_bin.write_text("#!/bin/sh\n")
        sleigh_bin.chmod(0o755)

        with patch("shutil.which", return_value=None):
            result = _find_sleigh_compiler_path(str(tmp_path))
            assert result == str(sleigh_bin)

    def test_not_found_raises(self, tmp_path):
        with patch("shutil.which", return_value=None):
            with pytest.raises(FileNotFoundError, match="sleigh compiler"):
                _find_sleigh_compiler_path(str(tmp_path))


# ── _enrich_errors ──


class TestEnrichErrors:
    def test_neq_hint(self):
        result = _enrich_errors("line:1 - ERROR hw!=0")
        assert "HINT" in result
        assert "!=" in result

    def test_sext_in_brackets(self):
        result = _enrich_errors("ERROR [target = sext(imm) << 2;]")
        assert "HINT" in result
        assert "sext" in result

    def test_redefining_operand(self):
        result = _enrich_errors("ERROR Redefining operand rd")
        assert "HINT" in result

    def test_impossible_pattern(self):
        result = _enrich_errors("ERROR Impossible pattern")
        assert "HINT" in result

    def test_no_hint_clean(self):
        result = _enrich_errors("SUCCESS")
        assert "HINT" not in result
        assert result == "SUCCESS"


# ── _extract_pcode ──


class TestExtractPcode:
    def test_clean_response(self):
        assert _extract_pcode("rd = rs + rt;") == "rd = rs + rt;"

    def test_strips_fences(self):
        resp = "```sleigh\nrd = rs + rt;\n```"
        assert _extract_pcode(resp) == "rd = rs + rt;"

    def test_strips_comments(self):
        resp = "// add instruction\nrd = rs + rt;\n# done"
        assert _extract_pcode(resp) == "rd = rs + rt;"

    def test_strips_braces(self):
        resp = "{\n    rd = rs + rt;\n}"
        assert _extract_pcode(resp) == "    rd = rs + rt;"

    def test_strips_constructor_leakage(self):
        resp = ":add rd, rs, rt is ... {\nrd = rs + rt;\n}"
        assert _extract_pcode(resp) == "rd = rs + rt;"

    def test_multiline(self):
        resp = "local result:4 = rs + rt;\naddflags(rs, rt);\nrd = result;"
        lines = _extract_pcode(resp).splitlines()
        assert len(lines) == 3


# ── _sort_key ──


class TestSortKey:
    def test_nop_first(self):
        nop = MagicMock(instr_category="nop", mnemonic="nop", affects_flags=False, semantic=None)
        alu = MagicMock(instr_category="alu", mnemonic="add", affects_flags=False, semantic=None)
        assert _sort_key(nop) < _sort_key(alu)

    def test_alu_before_load(self):
        alu = MagicMock(instr_category="alu", mnemonic="add", affects_flags=False, semantic=None)
        load = MagicMock(instr_category="load", mnemonic="ldur", affects_flags=False, semantic=None)
        assert _sort_key(alu) < _sort_key(load)

    def test_flags_after_no_flags(self):
        add = MagicMock(instr_category="alu", mnemonic="add", affects_flags=False, semantic=None)
        adds = MagicMock(instr_category="alu", mnemonic="adds", affects_flags=True, semantic=None)
        assert _sort_key(add) < _sort_key(adds)

    def test_conditional_after_unconditional(self):
        b = MagicMock(instr_category="branch", mnemonic="b", affects_flags=False, semantic="goto")
        beq = MagicMock(instr_category="branch", mnemonic="beq", affects_flags=False, semantic="if (Z) goto")
        assert _sort_key(b) < _sort_key(beq)


# ── Library: skeleton generation ──


class TestSkeletonGeneration:
    def test_generates_valid_spec(self, legv8_kb):
        spec = generate_skeleton(legv8_kb)
        assert "define endian=" in spec
        assert "define space ram" in spec
        assert "define register" in spec
        assert "define token" in spec
        assert "attach variables" in spec
        assert "unimpl" in spec

    def test_enhanced_has_macros_and_subtables(self, legv8_kb):
        spec, constructors, meta = generate_enhanced_skeleton(legv8_kb)
        assert "macro resultflags" in spec
        assert "macro addflags" in spec
        assert "Rel_" in spec
        assert len(constructors) > 0
        assert "flag_names" in meta

    def test_no_underscore_registers(self, legv8_kb):
        spec = generate_skeleton(legv8_kb)
        # Register definitions should use _r{N} not bare _
        for line in spec.splitlines():
            if line.startswith("define register") or line.startswith("attach"):
                # Allow _ only as part of _r{N}
                parts = line.split()
                for p in parts:
                    if p == "_" or (p == "_]" or p == "[_"):
                        pytest.fail(f"Found bare '_' in: {line}")

    def test_support_files(self, legv8_kb):
        pspec = generate_pspec(legv8_kb, "test")
        assert "programcounter" in pspec

        cspec = generate_cspec(legv8_kb, "test")
        assert "compiler_spec" in cspec
        assert "stackpointer" in cspec

        ldefs = generate_ldefs(legv8_kb, "test")
        assert "language_definitions" in ldefs
        assert "test" in ldefs


# ── Library: flag macros ──


class TestFlagMacros:
    def test_generates_all_macros(self):
        macros = build_flag_macros(["Z", "N", "C", "V"])
        assert "resultflags" in macros
        assert "addflags" in macros
        assert "subflags" in macros
        assert "carry(a, b)" in macros
        assert "sborrow(a, b)" in macros

    def test_empty_flags(self):
        assert build_flag_macros([]) == ""

    def test_partial_flags(self):
        macros = build_flag_macros(["Z"])
        assert "resultflags" in macros
        assert "addflags" not in macros


# ── Library: replace_unimpl ──


class TestReplaceUnimpl:
    def test_replaces_correctly(self):
        spec = ":add rd, rs, rt is op=0x5 & rd & rs & rt unimpl  # instruction:test | alu: add\n"
        result = replace_unimpl(spec, ":add rd, rs, rt is op=0x5 & rd & rs & rt unimpl", "rd = rs + rt;")
        assert "unimpl" not in result
        assert "rd = rs + rt;" in result
        assert "{" in result
        assert "}" in result

    def test_preserves_comment(self):
        spec = ":add rd, rs is op=0x5 & rd & rs unimpl  # instruction:c_4b_000 | alu: add\n"
        result = replace_unimpl(spec, ":add rd, rs is op=0x5 & rd & rs unimpl", "rd = rs;")
        assert "# instruction:c_4b_000" in result

    def test_no_match_returns_unchanged(self):
        spec = ":add rd, rs is op=0x5 unimpl\n"
        result = replace_unimpl(spec, ":sub rd, rs is op=0x6 unimpl", "rd = rs;")
        assert "unimpl" in result  # original line preserved, no substitution


# ── Resume spec-text compatibility (regression: filled spec_text was being
#    discarded on resume, causing _write_output to overwrite the completed
#    slaspec with the bare skeleton.) ──


class TestConstructorPrefix:
    def test_strips_unimpl_marker(self):
        line = ":add rd, rs, rt is op=0x5 & rd & rs & rt unimpl  # instruction:c_4b_024"
        assert _constructor_prefix(line) == ":add rd, rs, rt is op=0x5 & rd & rs & rt"

    def test_strips_filled_brace(self):
        line = ":add rd, rs, rt is op=0x5 & rd & rs & rt {  # instruction:c_4b_024"
        assert _constructor_prefix(line) == ":add rd, rs, rt is op=0x5 & rd & rs & rt"

    def test_unimpl_and_filled_prefix_equal(self):
        unfilled = ":add rd, rs, rt is op=0x5 & rd & rs & rt unimpl  # cmt"
        filled = ":add rd, rs, rt is op=0x5 & rd & rs & rt {  # cmt"
        assert _constructor_prefix(unfilled) == _constructor_prefix(filled)


class TestResumeSpecIsCompatible:
    def _skeleton(self) -> list[str]:
        return [
            ":add rd, rs, rt is op=0x5 & rd & rs & rt unimpl  # instruction:a",
            ":sub rd, rs, rt is op=0x6 & rd & rs & rt unimpl  # instruction:b",
        ]

    def test_empty_spec_text_incompatible(self):
        assert _resume_spec_is_compatible("", self._skeleton()) is False

    def test_unfilled_spec_is_compatible(self):
        fresh = self._skeleton()
        saved = "\n".join(fresh)
        assert _resume_spec_is_compatible(saved, fresh) is True

    def test_filled_spec_is_compatible(self):
        """Regression: after Phase 2 fills constructors, the saved spec_text
        no longer contains 'unimpl' lines — it has '{ ... }' bodies instead.
        The old whole-line-equality check discarded this spec on resume,
        causing the subsequent _write_output to clobber the completed file
        with the bare skeleton."""
        fresh = self._skeleton()
        saved = (
            ":add rd, rs, rt is op=0x5 & rd & rs & rt {  # instruction:a\n"
            "    rd = rs + rt;\n"
            "}\n"
            ":sub rd, rs, rt is op=0x6 & rd & rs & rt {  # instruction:b\n"
            "    rd = rs - rt;\n"
            "}\n"
        )
        assert _resume_spec_is_compatible(saved, fresh) is True

    def test_mixed_filled_and_unfilled_compatible(self):
        fresh = self._skeleton()
        saved = (
            ":add rd, rs, rt is op=0x5 & rd & rs & rt {  # instruction:a\n"
            "    rd = rs + rt;\n"
            "}\n"
            ":sub rd, rs, rt is op=0x6 & rd & rs & rt unimpl  # instruction:b\n"
        )
        assert _resume_spec_is_compatible(saved, fresh) is True

    def test_kb_changed_incompatible(self):
        """Fresh skeleton has an instruction not present in saved spec →
        saved p-code is stale and must be discarded."""
        fresh = self._skeleton() + [
            ":mul rd, rs, rt is op=0x7 & rd & rs & rt unimpl  # instruction:c",
        ]
        saved = "\n".join(self._skeleton())
        assert _resume_spec_is_compatible(saved, fresh) is False


# ── Phase 2 prompt: zero-fold annotation ──


class TestZeroFoldPromptAnnotation:
    """The per-instruction LLM prompt must annotate fields that have a
    zero-fold sub-constructor available, so the LLM picks `<field>_src` for
    read positions. See Phase 1 emission in build_zero_fold_subconstructors.
    """

    def _instr(self, fields):
        from agents.models import (
            FieldMapping, InstructionEntry, KnowledgeCategory,
        )
        return InstructionEntry(
            id="instruction:add",
            category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=0.9,
            cluster_id="add", size=4,
            opcode_mask="111111" + "x" * 26,
            opcode_value="000000" + "0" * 26,
            fields=[
                FieldMapping(
                    name=fn, pos_start=p, pos_end=p + 4, width=5,
                    match_rate=1.0,
                    value_mapping={"zero": 0, "t0": 8},
                )
                for fn, p in fields
            ],
            text_pattern="add {REG1}, {REG2}, {REG3}",
            description="test", sample_count=10,
            mnemonic="add", instr_category="alu",
        )

    def _meta(self, zero_fold_fields):
        return {
            "reg_size": 4,
            "flag_names": [],
            "lr_name": None,
            "subtable_map": {},
            "all_fields_by_word": {0: []},
            "word_size_bits": 32,
            "zero_fold_fields": set(zero_fold_fields),
        }

    def test_annotates_field_in_zero_fold_set(self):
        instr = self._instr([("rs", 21), ("rt", 16), ("rd", 11)])
        meta = self._meta({"rs", "rt", "rd"})
        prompt = _build_prompt(instr, ":add rd, rs, rt is rd & rs & rt", meta)

        # All three fields appear with the zero-fold annotation.
        assert "rs: register (zero-folded — use rs_src for reads)" in prompt
        assert "rt: register (zero-folded — use rt_src for reads)" in prompt
        assert "rd: register (zero-folded — use rd_src for reads)" in prompt

    def test_does_not_annotate_field_not_in_zero_fold_set(self):
        # Multi-bank case: only `rs` is in the GPR bank, `fs` is FPU.
        instr = self._instr([("rs", 21), ("fs", 6)])
        meta = self._meta({"rs"})  # only rs has a zero-fold form
        prompt = _build_prompt(instr, ":madd rs, fs is rs & fs", meta)

        assert "rs: register (zero-folded — use rs_src for reads)" in prompt
        # fs has no annotation — bare "register" entry only.
        assert "fs: register," in prompt
        assert "fs: register (zero-folded" not in prompt

    def test_no_annotation_when_meta_lacks_zero_fold_fields(self):
        # Backward compat: older meta dicts without "zero_fold_fields" key
        # must not crash and produce no per-field annotations. (The word
        # "zero-folded" still appears in the canonical ALU example block —
        # we check the field section specifically, not the whole prompt.)
        instr = self._instr([("rs", 21)])
        meta = self._meta(set())
        meta.pop("zero_fold_fields")  # simulate pre-Phase-2 meta
        prompt = _build_prompt(instr, ":mov rs is rs", meta)

        # Field-level annotation is absent — line is the bare form.
        # (The example block legitimately mentions "_src" / "zero-folded",
        # so we check the field listing specifically by exact prefix.)
        assert "  rs: register, 5 bits" in prompt
        assert "  rs: register (zero-folded" not in prompt
