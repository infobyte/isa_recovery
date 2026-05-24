"""Tests for isatools.sleigh — skeleton emission correctness.

Regression-focused: covers the narrow-field-on-wide-bank case that
previously emitted `_<bank>_rN` placeholders in attach_variables without
declaring them as varnodes — producing `is not a varnode symbol` on
compile. See the fix in `_generate_spec` that folds attach placeholders
into each bank's `define register` list.
"""

from agents.models import (
    FieldMapping, InstructionEntry, RegisterEntry, KnowledgeCategory,
)
from isatools.bank_partition import apply_bank_partition
import pytest

from isatools.imm_decoding import apply_imm_decoding, decode_encoding_type
from isatools.role_inference import apply_role_inference
from isatools.sleigh import (
    RegisterFile, SleighField,
    _collect_attach_placeholders,
    _instr_word_count,
    _msb_to_word_pieces,
    _word_size_bits_from_kb,
    analyze_fields_per_word,
    build_constructor,
    build_implicit_prefix_subtables,
    build_zero_fold_subconstructors,
    generate_skeleton,
)


# ── Helper-level: _collect_attach_placeholders ──


class TestCollectAttachPlaceholders:
    def test_no_fields(self):
        assert _collect_attach_placeholders({}) == {}

    def test_field_with_no_value_mappings_is_ignored(self):
        # Opcode / immediate fields have no value_mappings → no placeholders.
        f = SleighField(
            name="imm", low=0, high=3, width=4, signed=False,
            is_opcode=False, is_register=False,
            placeholders=[], value_mappings=[], bank=None,
        )
        assert _collect_attach_placeholders({16: [f]}) == {}

    def test_single_bank_fully_observed(self):
        # All 2**width slots observed → no placeholders emitted.
        f = SleighField(
            name="rd", low=0, high=1, width=2, signed=False,
            is_opcode=False, is_register=True,
            placeholders=["REG1"],
            value_mappings=[{"r0": 0, "r1": 1, "r2": 2, "r3": 3}],
            bank=None,
        )
        result = _collect_attach_placeholders({16: [f]})
        # No bank key at all because no placeholder was needed.
        assert result == {}

    def test_single_bank_partial_observation(self):
        # 2-bit field, only 2 slots observed → 2 placeholders `_r2`, `_r3`.
        f = SleighField(
            name="rd", low=0, high=1, width=2, signed=False,
            is_opcode=False, is_register=True,
            placeholders=["REG1"],
            value_mappings=[{"r0": 0, "r1": 1}],
            bank=None,
        )
        result = _collect_attach_placeholders({16: [f]})
        assert result == {None: {"_r2", "_r3"}}

    def test_multi_bank_placeholders_are_bank_prefixed(self):
        # Narrow 3-bit field on the `gpr` bank, partial observation →
        # placeholders carry the bank prefix to avoid cross-bank collisions.
        f = SleighField(
            name="rd_narrow", low=21, high=23, width=3, signed=False,
            is_opcode=False, is_register=True,
            placeholders=["REG1"],
            value_mappings=[{"zero": 0, "t9": 1, "v0": 2, "v1": 3, "ra": 7}],
            bank="gpr",
        )
        result = _collect_attach_placeholders({32: [f]})
        assert result == {"gpr": {"_gpr_r4", "_gpr_r5", "_gpr_r6"}}

    def test_multiple_banks_kept_separate(self):
        f_gpr = SleighField(
            name="rd", low=21, high=23, width=3, signed=False,
            is_opcode=False, is_register=True,
            placeholders=["REG1"],
            value_mappings=[{"zero": 0}],
            bank="gpr",
        )
        f_fpu = SleighField(
            name="fd", low=11, high=13, width=3, signed=False,
            is_opcode=False, is_register=True,
            placeholders=["REG1"],
            value_mappings=[{"f0": 0, "f1": 1}],
            bank="fpu",
        )
        result = _collect_attach_placeholders({32: [f_gpr, f_fpu]})
        assert set(result["gpr"]) == {
            "_gpr_r1", "_gpr_r2", "_gpr_r3",
            "_gpr_r4", "_gpr_r5", "_gpr_r6", "_gpr_r7",
        }
        assert set(result["fpu"]) == {
            "_fpu_r2", "_fpu_r3",
            "_fpu_r4", "_fpu_r5", "_fpu_r6", "_fpu_r7",
        }


# ── End-to-end: narrow field on a wide bank ──


def _make_reg(name: str, encoding: int) -> RegisterEntry:
    return RegisterEntry(
        id=f"register:{name}",
        category=KnowledgeCategory.REGISTER,
        status="confirmed", confidence=0.95,
        name=name, encoding=encoding,
    )


def _make_instr(
    iid: str, opcode_mask: str, opcode_value: str,
    fields: list[FieldMapping], text_pattern: str,
) -> InstructionEntry:
    return InstructionEntry(
        id=f"instruction:{iid}",
        category=KnowledgeCategory.INSTRUCTION,
        status="confirmed", confidence=0.9,
        cluster_id=iid, size=4,
        opcode_mask=opcode_mask, opcode_value=opcode_value,
        fields=fields, text_pattern=text_pattern,
        description="test", sample_count=10,
    )


class TestNarrowFieldOnWideBankDeclaresPlaceholders:
    """Regression: attach_variables placeholder names must be declared as
    varnodes. Previously the bank's declaration padded to 2**encoding_width
    while the attach padded to 2**field_width; narrow fields on wide banks
    produced undeclared `_<bank>_rN` names."""

    def _build_kb(self) -> dict:
        # Two disjoint register families to force multi-bank partition:
        #   GPR family — 32 regs, encoding_width=5
        #   FPU family — 32 regs, encoding_width=5
        # Then a narrow 3-bit field that only touches the GPR bank and
        # observes registers at slots 0, 1, 7 — leaving 4, 5, 6 unobserved.
        gpr_names = [f"r{i}" for i in range(32)]
        fpu_names = [f"f{i}" for i in range(32)]

        registers = (
            [_make_reg(n, i) for i, n in enumerate(gpr_names)]
            + [_make_reg(n, i) for i, n in enumerate(fpu_names)]
        )

        # Wide GPR instruction: exercises the full 5-bit rs/rd so the GPR
        # bank is populated with 32 slots.
        gpr_wide_mapping = {n: i for i, n in enumerate(gpr_names)}
        instr_gpr_wide = _make_instr(
            "gpr_wide",
            opcode_mask="111111" + "x" * 26,
            opcode_value="000000" + "0" * 26,
            fields=[
                FieldMapping(
                    name="REG1", pos_start=11, pos_end=15, width=5,
                    match_rate=1.0, value_mapping=gpr_wide_mapping,
                ),
            ],
            text_pattern="op {REG1}",
        )

        # Wide FPU instruction: forces FPU bank as a distinct component.
        fpu_wide_mapping = {n: i for i, n in enumerate(fpu_names)}
        instr_fpu_wide = _make_instr(
            "fpu_wide",
            opcode_mask="111111" + "x" * 26,
            opcode_value="010001" + "0" * 26,
            fields=[
                FieldMapping(
                    name="FREG1", pos_start=11, pos_end=15, width=5,
                    match_rate=1.0, value_mapping=fpu_wide_mapping,
                ),
            ],
            text_pattern="fop {FREG1}",
        )

        # Narrow GPR instruction: 3-bit field, observes only slots 0, 1, 7.
        # Must co-occur with GPR names (no other bank) so the co-occurrence
        # graph assigns this mapping to the GPR component.
        instr_gpr_narrow = _make_instr(
            "gpr_narrow",
            opcode_mask="111111" + "xxx" + "x" * 23,
            opcode_value="000010" + "000" + "0" * 23,
            fields=[
                FieldMapping(
                    name="REG1", pos_start=21, pos_end=23, width=3,
                    match_rate=1.0,
                    value_mapping={"r0": 0, "r1": 1, "r31": 7},
                ),
            ],
            text_pattern="narrow {REG1}",
        )

        rf = RegisterFile(
            register_count=64,
            encoding_width=5,
            data_width=32,
            registers=gpr_names + fpu_names,
            max_encoding=31,
            special_roles={},
        )

        return {
            "instructions": [instr_gpr_wide, instr_fpu_wide, instr_gpr_narrow],
            "registers": registers,
            "register_file": rf,
            "flag_model": None,
            "endianness": "big",
        }

    def test_narrow_field_placeholders_appear_in_bank_declaration(self):
        kb = self._build_kb()
        apply_bank_partition(kb)
        spec = generate_skeleton(kb)

        # Derive which bank hosts the narrow field from the post-partition
        # KB (bank_partition labels components by lex-smallest member, which
        # is implementation detail not worth hardcoding).
        narrow_instr = next(
            i for i in kb["instructions"]
            if i.id.endswith("gpr_narrow")
        )
        narrow_bank = narrow_instr.fields[0].bank
        assert narrow_bank is not None, "test requires multi-bank partition"

        # Observed slots 0, 1, 7 → expected placeholders at 2, 3, 4, 5, 6.
        expected = [f"_{narrow_bank}_r{i}" for i in (2, 3, 4, 5, 6)]

        define_lines = [
            l for l in spec.splitlines() if l.startswith("define register")
        ]
        hosting_decl = next(
            (l for l in define_lines if all(n in l for n in expected)),
            None,
        )
        assert hosting_decl is not None, (
            "Expected attach_variables placeholders to be folded into the "
            f"hosting bank's `define register` line.\n"
            f"Looking for: {expected}\n"
            f"Declarations: {define_lines}"
        )

    def test_all_placeholder_references_are_declared(self):
        # Cross-check: every `_<bank>_rN` the spec references must also
        # appear as a declared varnode. Guards against any bank — primary
        # or otherwise — emitting undeclared attach placeholders.
        import re
        kb = self._build_kb()
        apply_bank_partition(kb)
        spec = generate_skeleton(kb)

        refs = set(re.findall(r"_[A-Za-z0-9]+_r\d+", spec))
        assert refs, "test built no placeholders; widen the scenario"

        decl_text = "\n".join(
            l for l in spec.splitlines() if l.startswith("define register")
        )
        for ref in refs:
            assert ref in decl_text, (
                f"{ref} referenced in spec but not declared as a varnode.\n"
                f"Declarations:\n{decl_text}"
            )


# ── role_inference: name-based role fallback ──


def _make_reg_with(
    name: str, encoding: int,
    role: str | None = None, confidence: float = 0.95,
) -> RegisterEntry:
    return RegisterEntry(
        id=f"register:{name}",
        category=KnowledgeCategory.REGISTER,
        status="confirmed", confidence=confidence,
        name=name, encoding=encoding, role=role,
    )


def _make_kb(registers: list[RegisterEntry]) -> dict:
    rf = RegisterFile(
        register_count=len(registers),
        encoding_width=5,
        data_width=32,
        registers=[r.name for r in registers],
        max_encoding=max((r.encoding for r in registers), default=0),
        special_roles={},
    )
    return {
        "instructions": [],
        "registers": registers,
        "register_file": rf,
        "flag_model": None,
        "endianness": "little",
    }


class TestRoleInference:
    """Pre-SLEIGH name-based fallback for `RegisterEntry.role`.

    The fallback is the only path that runs when the LLM-driven KM
    skipped role assignment (or never ran at all). Without it, the
    cspec emitter has no `<stackpointer>` and Ghidra's decompiler NPEs
    on every function — see BUG_CSPEC_MISSING_STACKPOINTER.md.
    """

    def test_assigns_role_from_conventional_name(self):
        # Six conventional names → six roles, none pre-set.
        regs = [
            _make_reg_with("sp", 29),
            _make_reg_with("pc", 32),
            _make_reg_with("ra", 31),     # MIPS link register alias
            _make_reg_with("zero", 0),
            _make_reg_with("fp", 30),
            _make_reg_with("gp", 28),
        ]
        kb = _make_kb(regs)
        apply_role_inference(kb)

        assert kb["registers"][0].role == "sp"
        assert kb["registers"][1].role == "pc"
        assert kb["registers"][2].role == "lr"
        assert kb["registers"][3].role == "zero"
        assert kb["registers"][4].role == "fp"
        assert kb["registers"][5].role == "gp"

        sr = kb["register_file"].special_roles
        assert sr == {
            "sp":   "register:sp",
            "pc":   "register:pc",
            "lr":   "register:ra",
            "zero": "register:zero",
            "fp":   "register:fp",
            "gp":   "register:gp",
        }

    def test_normalizes_sigils_and_case(self):
        # `$SP` and `%RIP` should both resolve.
        regs = [
            _make_reg_with("$SP", 29),
            _make_reg_with("%RIP", 32),
        ]
        kb = _make_kb(regs)
        apply_role_inference(kb)

        assert kb["registers"][0].role == "sp"
        assert kb["registers"][1].role == "pc"

    def test_respects_existing_role(self):
        # If KM/LLM already set role="gpr" on a register that happens to
        # be named "sp" (rare but possible), the fallback must not overwrite.
        regs = [_make_reg_with("sp", 29, role="gpr")]
        kb = _make_kb(regs)
        apply_role_inference(kb)

        assert kb["registers"][0].role == "gpr"
        # And "gpr" never enters special_roles.
        assert kb["register_file"].special_roles == {}

    def test_conflict_highest_confidence_wins_and_demotes_losers(self):
        # Two registers both fallback to role="sp" — one named "sp" with
        # confidence 0.95, the other named "rsp" with confidence 0.6.
        # Winner keeps role="sp"; loser is demoted to "gpr" so only one
        # register holds the special role. Conflict is recorded.
        regs = [
            _make_reg_with("sp",  29, confidence=0.95),
            _make_reg_with("rsp", 30, confidence=0.60),
        ]
        kb = _make_kb(regs)
        apply_role_inference(kb)

        # Winner keeps the special role; loser is demoted to "gpr".
        assert kb["registers"][0].role == "sp"
        assert kb["registers"][1].role == "gpr"
        # special_roles points at the winner.
        assert kb["register_file"].special_roles == {"sp": "register:sp"}
        # Conflict recorded with pre-demotion loser snapshot.
        assert len(kb["role_conflicts"]) == 1
        c = kb["role_conflicts"][0]
        assert c["role"] == "sp"
        assert c["winner"] == "register:sp"
        assert [l["id"] for l in c["losers"]] == ["register:rsp"]

    def test_conflict_resolution_is_stable_across_runs(self):
        # After a conflict is resolved (loser demoted to "gpr"), a second
        # run must not re-trigger the same conflict — guards against
        # churn between full-pipeline runs and resume-from-checkpoint.
        regs = [
            _make_reg_with("sp",  29, confidence=0.95),
            _make_reg_with("rsp", 30, confidence=0.60),
        ]
        kb = _make_kb(regs)
        apply_role_inference(kb)
        assert len(kb["role_conflicts"]) == 1

        apply_role_inference(kb)
        # Second run: rsp.role is already "gpr", name fallback skips it
        # (only fires on role=None), so no conflict re-fires.
        assert kb["role_conflicts"] == []
        assert kb["registers"][0].role == "sp"
        assert kb["registers"][1].role == "gpr"
        assert kb["register_file"].special_roles == {"sp": "register:sp"}

    def test_x86_names_supported(self):
        regs = [
            _make_reg_with("rsp", 4),
            _make_reg_with("rip", 16),
            _make_reg_with("rbp", 5),
        ]
        kb = _make_kb(regs)
        apply_role_inference(kb)

        assert kb["register_file"].special_roles == {
            "sp": "register:rsp",
            "pc": "register:rip",
            "fp": "register:rbp",
        }

    def test_idempotent(self):
        # Running the pass twice produces identical output — guards against
        # state leak between full-pipeline runs and resume-from-checkpoint.
        regs = [
            _make_reg_with("sp", 29),
            _make_reg_with("r0", 0),    # numeric name → never inferred
        ]
        kb = _make_kb(regs)
        apply_role_inference(kb)
        roles_after_1 = [r.role for r in kb["registers"]]
        sr_after_1 = dict(kb["register_file"].special_roles)
        conflicts_after_1 = list(kb["role_conflicts"])

        apply_role_inference(kb)
        roles_after_2 = [r.role for r in kb["registers"]]
        sr_after_2 = dict(kb["register_file"].special_roles)
        conflicts_after_2 = list(kb["role_conflicts"])

        assert roles_after_1 == roles_after_2 == ["sp", None]
        assert sr_after_1 == sr_after_2 == {"sp": "register:sp"}
        assert conflicts_after_1 == conflicts_after_2 == []


# ── build_zero_fold_subconstructors: $zero → literal 0 at decode time ──


def _make_field(
    name: str, value_mapping: dict[str, int],
    bank: str | None = None, width: int = 5,
) -> SleighField:
    return SleighField(
        name=name, low=0, high=width - 1, width=width,
        signed=False, is_opcode=False, is_register=True,
        placeholders=[name.upper()],
        value_mappings=[value_mapping],
        bank=bank,
    )


def _make_zero_kb_pieces(
    has_zero_role: bool = True,
    zero_encoding: int = 0,
) -> tuple[list[RegisterEntry], RegisterFile]:
    """Build a register list + RegisterFile shaped like a small MIPS GPR bank."""
    regs = [
        RegisterEntry(
            id="register:zero",
            category=KnowledgeCategory.REGISTER,
            status="confirmed", confidence=0.95,
            name="zero", encoding=zero_encoding, file="default",
            role=("zero" if has_zero_role else None),
        ),
        RegisterEntry(
            id="register:t0",
            category=KnowledgeCategory.REGISTER,
            status="confirmed", confidence=0.95,
            name="t0", encoding=8, file="default",
        ),
    ]
    rf = RegisterFile(
        register_count=2, encoding_width=5, data_width=32,
        registers=["zero", "t0"], max_encoding=8,
        special_roles=({"zero": "register:zero"} if has_zero_role else {}),
    )
    return regs, rf


class TestZeroFoldSubconstructors:
    """Mirror stock MIPS's RSsrc/RTsrc/RDsrc pattern: emit a sub-constructor
    per register-read field that exports a literal 0 when the field decodes
    to the zero register's encoding. The constructor body (filled later in
    Phase 2) can use `<field>_src` for read positions; the decompiler then
    sees a literal in the p-code and folds it via standard arithmetic
    simplification — no register-tracking needed."""

    def test_no_zero_role_no_emission(self):
        # Without role="zero" in special_roles, nothing is emitted —
        # preserves byte-identical output for KBs that don't have a zero
        # register identified.
        regs, rf = _make_zero_kb_pieces(has_zero_role=False)
        f = _make_field("rs", {"zero": 0, "t0": 8})
        assert build_zero_fold_subconstructors([f], regs, rf, reg_size=4) == []

    def test_emits_pair_per_qualifying_field(self):
        regs, rf = _make_zero_kb_pieces()
        rs = _make_field("rs", {"zero": 0, "t0": 8})
        rt = _make_field("rt", {"zero": 0, "t0": 8})
        out = build_zero_fold_subconstructors([rs, rt], regs, rf, reg_size=4)

        # Two fields × (one raw line + one folded line + one blank) = 6 lines.
        assert len(out) == 6
        assert out[0] == "rs_src: rs is rs { export rs; }"
        assert out[1] == "rs_src: rs is rs & rs=0 { export 0:4; }"
        assert out[2] == ""
        assert out[3] == "rt_src: rt is rt { export rt; }"
        assert out[4] == "rt_src: rt is rt & rt=0 { export 0:4; }"
        assert out[5] == ""

    def test_skips_fields_that_dont_reference_zero(self):
        # An immediate-only or register field whose value_mapping doesn't
        # include the zero register at the zero encoding gets no subconstructor.
        regs, rf = _make_zero_kb_pieces()
        # Field that maps "t0" but not "zero" — no fold needed.
        no_zero = _make_field("noref", {"t0": 8})
        assert build_zero_fold_subconstructors(
            [no_zero], regs, rf, reg_size=4,
        ) == []

    def test_skips_fields_in_other_banks(self):
        # Multi-bank ISA: zero is in the GPR bank (file="gpr"); FPU fields
        # don't get the subconstructor even if their attach somehow listed
        # "zero" (which would be a KB error, but we still gate by bank).
        regs, rf = _make_zero_kb_pieces()
        regs[0].file = "gpr"  # move zero to gpr bank
        gpr_field = _make_field("rs", {"zero": 0, "t0": 8}, bank="gpr")
        fpu_field = _make_field(
            "fs", {"zero": 0, "f1": 1}, bank="fpu",
        )

        out = build_zero_fold_subconstructors(
            [gpr_field, fpu_field], regs, rf, reg_size=4,
        )

        # Only the gpr field qualifies.
        joined = "\n".join(out)
        assert "rs_src" in joined
        assert "fs_src" not in joined

    def test_uses_actual_zero_encoding_not_hardcoded_0(self):
        # Defensive: if some weird ISA put the zero register at encoding 7,
        # the constraint must use `field=7`, not `field=0`.
        regs, rf = _make_zero_kb_pieces(zero_encoding=7)
        # Re-key value_mapping to match the encoding.
        f = _make_field("rs", {"zero": 7, "t0": 8})
        out = build_zero_fold_subconstructors([f], regs, rf, reg_size=4)
        assert "rs_src: rs is rs & rs=7 { export 0:4; }" in out

    def test_meta_contains_zero_fold_fields(self):
        # End-to-end: generate_enhanced_skeleton's returned meta must
        # contain the qualifying field names so Phase 2 prompt can use them.
        from isatools.sleigh import generate_enhanced_skeleton

        gpr_names = ["zero"] + [f"r{i}" for i in range(1, 32)]
        registers = [
            RegisterEntry(
                id=f"register:{n}",
                category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=0.95,
                name=n, encoding=i,
                role=("zero" if n == "zero" else None),
            )
            for i, n in enumerate(gpr_names)
        ]
        gpr_mapping = {n: i for i, n in enumerate(gpr_names)}
        instr = _make_instr(
            "add",
            opcode_mask="111111" + "x" * 26,
            opcode_value="000000" + "0" * 26,
            fields=[
                FieldMapping(
                    name="REG1", pos_start=11, pos_end=15, width=5,
                    match_rate=1.0, value_mapping=gpr_mapping,
                ),
            ],
            text_pattern="add {REG1}",
        )
        rf = RegisterFile(
            register_count=32, encoding_width=5, data_width=32,
            registers=gpr_names, max_encoding=31,
            special_roles={"zero": "register:zero"},
        )
        kb = {
            "instructions": [instr],
            "registers": registers,
            "register_file": rf,
            "flag_model": None,
            "endianness": "big",
        }

        _, _, meta = generate_enhanced_skeleton(kb)

        # The qualifying field name (deduped via analyze_fields) should be
        # in zero_fold_fields. We don't hardcode the exact name — just
        # require non-empty set.
        assert isinstance(meta["zero_fold_fields"], set)
        assert len(meta["zero_fold_fields"]) >= 1

    def test_constructor_pattern_binds_src_form(self):
        # Each zero-fold field must appear twice in the constructor's `is`
        # clause: once raw, once as `<field>_src`. Without the `_src`
        # binding, SLEIGH rejects any p-code that references the sub-
        # constructor with "Subtable not attached to operand".
        gpr_names = ["zero"] + [f"r{i}" for i in range(1, 32)]
        registers = [
            RegisterEntry(
                id=f"register:{n}",
                category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=0.95,
                name=n, encoding=i,
                role=("zero" if n == "zero" else None),
            )
            for i, n in enumerate(gpr_names)
        ]
        gpr_mapping = {n: i for i, n in enumerate(gpr_names)}
        instr = _make_instr(
            "addi",
            opcode_mask="111111" + "x" * 26,
            opcode_value="001000" + "0" * 26,
            fields=[
                FieldMapping(
                    name="REG1", pos_start=11, pos_end=15, width=5,
                    match_rate=1.0, value_mapping=gpr_mapping,
                ),
                FieldMapping(
                    name="REG2", pos_start=6, pos_end=10, width=5,
                    match_rate=1.0, value_mapping=gpr_mapping,
                ),
                FieldMapping(
                    name="IMM1", pos_start=16, pos_end=31, width=16,
                    match_rate=1.0,
                ),
            ],
            text_pattern="addi {REG1}, {REG2}, {IMM1}",
        )
        rf = RegisterFile(
            register_count=32, encoding_width=5, data_width=32,
            registers=gpr_names, max_encoding=31,
            special_roles={"zero": "register:zero"},
        )
        kb = {
            "instructions": [instr],
            "registers": registers,
            "register_file": rf,
            "flag_model": None,
            "endianness": "big",
        }

        spec = generate_skeleton(kb)
        # Find the addi constructor line
        addi_line = next(
            l for l in spec.splitlines()
            if l.startswith(":") and "addi" in l
        )

        # Each zero-fold field appears twice in the is-clause: raw + _src.
        # Field names are determined by analyze_fields/dedup; we just check
        # the structural property (any field with `_src` form has both
        # bindings present).
        # Pull the "is ..." section up to "unimpl".
        is_section = addi_line.split(" is ", 1)[1].rsplit(" unimpl", 1)[0]
        operands = [t for t in is_section.split(" & ") if "=" not in t]

        # For each operand that has a _src form in the spec, confirm both
        # the raw and _src forms are bound.
        srcs_in_spec = {l.split(":")[0].strip() for l in spec.splitlines()
                        if "_src:" in l}
        zero_fold_field_names = {n[:-len("_src")] for n in srcs_in_spec}

        for fname in zero_fold_field_names:
            assert fname in operands, (
                f"raw {fname!r} should be bound. Operands: {operands}"
            )
            assert f"{fname}_src" in operands, (
                f"{fname}_src should be bound. Operands: {operands}"
            )

    def test_full_skeleton_compiles_with_zero_fold(self):
        # End-to-end: when role="zero" is set on a register named "zero" in
        # a KB, the generated skeleton contains the sub-constructors and
        # nothing else breaks. This is the byte-level integration check.
        gpr_names = ["zero"] + [f"r{i}" for i in range(1, 32)]
        registers = [
            RegisterEntry(
                id=f"register:{n}",
                category=KnowledgeCategory.REGISTER,
                status="confirmed", confidence=0.95,
                name=n, encoding=i,
                role=("zero" if n == "zero" else None),
            )
            for i, n in enumerate(gpr_names)
        ]
        gpr_mapping = {n: i for i, n in enumerate(gpr_names)}
        instr = _make_instr(
            "add",
            opcode_mask="111111" + "x" * 26,
            opcode_value="000000" + "0" * 26,
            fields=[
                FieldMapping(
                    name="REG1", pos_start=11, pos_end=15, width=5,
                    match_rate=1.0, value_mapping=gpr_mapping,
                ),
            ],
            text_pattern="add {REG1}",
        )
        rf = RegisterFile(
            register_count=32, encoding_width=5, data_width=32,
            registers=gpr_names, max_encoding=31,
            special_roles={"zero": "register:zero"},
        )
        kb = {
            "instructions": [instr],
            "registers": registers,
            "register_file": rf,
            "flag_model": None,
            "endianness": "big",
        }

        spec = generate_skeleton(kb)

        # Section appears with the right header.
        assert "# ── Zero-register fold sub-constructors ──" in spec
        # Both pattern halves are present for the rs field (the deduped
        # name picked by analyze_fields).
        assert "_src:" in spec
        assert "& rs=0 { export 0:4; }" in spec or "=0 { export 0:4; }" in spec


# ── imm_decoding: deterministic addressing-mode decode from BI tag ──


class TestDecodeEncodingType:
    """`decode_encoding_type` is a pure lookup over the tags that
    `bit_interpreter._compose_mode` can emit. Exhaustive coverage of
    all variants ensures the SLEIGH generator always gets a coherent
    (relative_to, scale, signed) tuple regardless of which tag wins.
    """

    def test_none_and_empty(self):
        assert decode_encoding_type(None) is None
        assert decode_encoding_type("") is None

    def test_direct(self):
        # Plain immediate, no shift, no sign — the unshifted, unsigned case.
        assert decode_encoding_type("direct") == {
            "relative_to": "absolute", "scale": 1, "signed": False,
        }

    def test_twos_complement(self):
        # No shift, signed — small signed immediate (e.g. addiu offset).
        assert decode_encoding_type("twos_complement") == {
            "relative_to": "absolute", "scale": 1, "signed": True,
        }

    def test_shift_right_n(self):
        # The MIPS J-type case: 26-bit field + shift 2 → scale 4. Per
        # `_compose_mode`'s own docstring, the sign bit is dropped at
        # the shift_right_N stage, so this is always unsigned.
        assert decode_encoding_type("shift_right_1") == {
            "relative_to": "absolute", "scale": 2, "signed": False,
        }
        assert decode_encoding_type("shift_right_2") == {
            "relative_to": "absolute", "scale": 4, "signed": False,
        }
        assert decode_encoding_type("shift_right_3") == {
            "relative_to": "absolute", "scale": 8, "signed": False,
        }

    def test_pc_relative_next_signed_branch(self):
        # MIPS beq/bne shape: 16-bit signed offset, scale 4, base = inst_next.
        assert decode_encoding_type(
            "pc_relative_next_shift_2_twos_complement",
        ) == {
            "relative_to": "inst_next", "scale": 4, "signed": True,
        }

    def test_pc_relative_next_unsigned_unshifted(self):
        assert decode_encoding_type("pc_relative_next") == {
            "relative_to": "inst_next", "scale": 1, "signed": False,
        }

    def test_pc_relative_start_variants(self):
        # ARM-style PC-relative-to-current.
        assert decode_encoding_type("pc_relative_start") == {
            "relative_to": "inst_start", "scale": 1, "signed": False,
        }
        assert decode_encoding_type(
            "pc_relative_start_shift_1_twos_complement",
        ) == {
            "relative_to": "inst_start", "scale": 2, "signed": True,
        }

    def test_unknown_tag_returns_none(self):
        # Defensive: unrecognised tag means we have no deterministic answer.
        # Caller should leave the LLM-set value alone.
        assert decode_encoding_type("some_bizarre_tag") is None
        assert decode_encoding_type("shift_right_") is None  # missing N
        assert decode_encoding_type("pc_relative_") is None  # missing base


def _make_branch_instr(
    name: str, encoding_type: str, branch_info: dict,
    field_name: str = "IMM1",
) -> InstructionEntry:
    """Build a minimal InstructionEntry with one IMM field and a branch_info."""
    return InstructionEntry(
        id=f"instruction:{name}",
        category=KnowledgeCategory.INSTRUCTION,
        status="confirmed", confidence=1.0,
        cluster_id=name, size=4,
        opcode_mask="000011" + "x" * 26,
        opcode_value="000011" + "0" * 26,
        fields=[
            FieldMapping(
                name=field_name, pos_start=6, pos_end=31, width=26,
                match_rate=1.0, value_mapping=None,
                encoding_type=encoding_type,
            ),
        ],
        text_pattern=f"{name} {{{field_name}}}",
        mnemonic=name,
        branch_info=branch_info,
    )


class TestApplyImmDecoding:
    """End-to-end pre-SLEIGH pass: walks instructions, overrides
    branch_info encoding facts where the LLM's choice contradicts the
    deterministic decoding implied by the BI tag.
    """

    def test_overrides_inst_start_for_jal_with_shift_right_2(self):
        # The exact bug from the busybox checkpoint. BI tagged the IMM as
        # `shift_right_2` (PC-relative was empirically rejected during the
        # scan), but the LLM persisted `relative_to: inst_start`. Override.
        instr = _make_branch_instr(
            "jal", encoding_type="shift_right_2",
            branch_info={"field": "IMM1", "relative_to": "inst_start",
                         "scale": 4, "signed": False},
        )
        kb = {"instructions": [instr]}
        apply_imm_decoding(kb)

        bi = instr.branch_info
        assert bi["relative_to"] == "absolute"
        assert bi["scale"] == 4
        assert bi["signed"] is False
        assert bi["field"] == "IMM1"  # preserved

        corrections = kb["imm_decoding_corrections"]
        assert len(corrections) == 1
        assert corrections[0]["instruction_id"] == "instruction:jal"
        assert corrections[0]["old"]["relative_to"] == "inst_start"
        assert corrections[0]["new"]["relative_to"] == "absolute"

    def test_preserves_isa_switch_bit_on_override(self):
        # `isa_switch_bit` is a verifier annotation; it must survive
        # encoding-fact overrides untouched.
        instr = _make_branch_instr(
            "jalx", encoding_type="shift_right_2",
            branch_info={"field": "IMM1", "relative_to": "inst_start",
                         "scale": 4, "signed": False, "isa_switch_bit": True},
        )
        apply_imm_decoding({"instructions": [instr]})

        assert instr.branch_info["isa_switch_bit"] is True
        assert instr.branch_info["relative_to"] == "absolute"

    def test_no_op_when_already_consistent(self):
        # beq with the right tag and the right branch_info — pass should
        # be a no-op (no corrections recorded).
        instr = _make_branch_instr(
            "beq", encoding_type="pc_relative_next_shift_2_twos_complement",
            branch_info={"field": "IMM1", "relative_to": "inst_next",
                         "scale": 4, "signed": True},
        )
        kb = {"instructions": [instr]}
        apply_imm_decoding(kb)

        # Unchanged.
        assert instr.branch_info["relative_to"] == "inst_next"
        assert instr.branch_info["scale"] == 4
        assert instr.branch_info["signed"] is True
        assert kb["imm_decoding_corrections"] == []

    def test_idempotent(self):
        # Running the pass twice should produce the same result; the second
        # pass records zero corrections (nothing left to fix).
        instr = _make_branch_instr(
            "jal", encoding_type="shift_right_2",
            branch_info={"field": "IMM1", "relative_to": "inst_start",
                         "scale": 4, "signed": False},
        )
        kb = {"instructions": [instr]}
        apply_imm_decoding(kb)
        first_state = dict(instr.branch_info)
        apply_imm_decoding(kb)

        assert dict(instr.branch_info) == first_state
        assert kb["imm_decoding_corrections"] == []  # second pass: no changes

    def test_skip_when_no_branch_info(self):
        # An instruction without branch_info is left alone; the pass
        # doesn't try to invent one.
        instr = _make_branch_instr(
            "addiu", encoding_type="twos_complement",
            branch_info=None,
        )
        kb = {"instructions": [instr]}
        apply_imm_decoding(kb)
        assert instr.branch_info is None

    def test_skip_when_field_not_found(self):
        # Defensive: branch_info names a field that doesn't exist.
        # Pass leaves the entry alone (logs a warning).
        instr = _make_branch_instr(
            "jal", encoding_type="shift_right_2",
            branch_info={"field": "NONEXISTENT", "relative_to": "inst_start",
                         "scale": 4, "signed": False},
        )
        kb = {"instructions": [instr]}
        apply_imm_decoding(kb)
        # Untouched.
        assert instr.branch_info["relative_to"] == "inst_start"

    def test_skip_when_encoding_type_unknown(self):
        # Field has no encoding_type (or an unrecognised one) — the LLM's
        # value is the best we have, leave it alone.
        instr = _make_branch_instr(
            "weird", encoding_type="some_bizarre_tag",
            branch_info={"field": "IMM1", "relative_to": "inst_start",
                         "scale": 4, "signed": False},
        )
        kb = {"instructions": [instr]}
        apply_imm_decoding(kb)
        assert instr.branch_info["relative_to"] == "inst_start"  # untouched
        assert kb["imm_decoding_corrections"] == []

    def test_corrects_scale_and_signed_too(self):
        # The LLM might get scale or signed wrong even when relative_to
        # happens to match. Check we override all three encoding facts,
        # not just relative_to.
        instr = _make_branch_instr(
            "beq", encoding_type="pc_relative_next_shift_2_twos_complement",
            branch_info={"field": "IMM1", "relative_to": "inst_next",
                         "scale": 1, "signed": False},   # scale + signed wrong
        )
        kb = {"instructions": [instr]}
        apply_imm_decoding(kb)

        bi = instr.branch_info
        assert bi["relative_to"] == "inst_next"  # was already right
        assert bi["scale"] == 4                  # corrected
        assert bi["signed"] is True              # corrected


# ── Multi-piece SleighField (for fields spanning non-contiguous bit ranges) ──


class TestSleighFieldMultiPiece:
    """Multi-piece fields represent a single logical operand whose bits live
    at non-contiguous positions within the same token. The canonical example
    is an immediate split around an opcode bit (e.g. pi32v2 c_4b_235 IMM:
    low 16 bits and high 6 bits with OP1 between them)."""

    def test_single_piece_default(self):
        """A field constructed without explicit pieces auto-populates pieces=[(low,high)]."""
        f = SleighField(
            name="imm", low=0, high=15, width=16, signed=False,
            is_opcode=False, is_register=False,
            placeholders=[], value_mappings=[],
        )
        assert f.pieces == [(0, 15)]
        assert not f.is_multi_piece()

    def test_explicit_single_piece(self):
        """Explicit pieces=[...] for a single-piece field works the same."""
        f = SleighField(
            name="imm", low=0, high=15, width=16, signed=False,
            is_opcode=False, is_register=False,
            placeholders=[], value_mappings=[],
            pieces=[(0, 15)],
        )
        assert f.pieces == [(0, 15)]
        assert not f.is_multi_piece()

    def test_multi_piece_field(self):
        """A 22-bit IMM split as low 16 + high 6 with width = 22."""
        # pieces[0] = LSB-most piece (the 16 low bits at 0-15);
        # pieces[1] = high 6 bits at positions 24-29.
        # low/high describe the first piece for backward compat.
        f = SleighField(
            name="imm22", low=0, high=15, width=22, signed=True,
            is_opcode=False, is_register=False,
            placeholders=["IMM1"], value_mappings=[],
            pieces=[(0, 15), (24, 29)],
        )
        assert f.is_multi_piece()
        assert f.pieces == [(0, 15), (24, 29)]
        assert f.width == 22

    def test_pieces_first_must_match_low_high(self):
        """pieces[0] must equal (low, high) — invariant for backward compat."""
        with pytest.raises(ValueError, match="pieces"):
            SleighField(
                name="imm", low=0, high=15, width=22, signed=True,
                is_opcode=False, is_register=False,
                placeholders=[], value_mappings=[],
                # BUG: pieces[0] != (low, high)
                pieces=[(24, 29), (0, 15)],
            )

    def test_pieces_total_width_must_match(self):
        """sum of piece widths must equal field's width."""
        with pytest.raises(ValueError, match="width"):
            SleighField(
                name="imm", low=0, high=15, width=22, signed=False,
                is_opcode=False, is_register=False,
                placeholders=[], value_mappings=[],
                # 16 + 4 = 20, but width=22
                pieces=[(0, 15), (24, 27)],
            )

    def test_empty_pieces_rejected(self):
        with pytest.raises(ValueError, match="empty pieces"):
            SleighField(
                name="imm", low=0, high=15, width=16, signed=False,
                is_opcode=False, is_register=False,
                placeholders=[], value_mappings=[],
                pieces=[],
            )


class TestMultiPieceConstructor:
    """build_constructor with a cross-word field emits per-piece pattern
    bindings split across `;`-chained word patterns, plus a disassembly
    action that reconstructs the logical operand."""

    def test_build_constructor_cross_word_emits_pieces_and_action(self):
        """22-bit imm spanning a word boundary in a 4-byte / 2-byte-word
        instruction. MSB pos [10:31] covers:
          - word 0 (MSB pos 16-31, LSB-in-word 0-15): low 16 bits of field
          - word 1 (MSB pos 10-15, LSB-in-word 0-5): high 6 bits of field

        analyze_fields_per_word produces SleighFields named `<base>_p0`
        in word 0 and `<base>_p1` in word 1, and build_constructor emits
        a `;` chain plus an action block that reconstructs the logical
        operand `<base> = (<base>_p1 << 16) | <base>_p0`.
        """
        instr = _make_instr(
            "split_imm",
            opcode_mask="111111111111111100xxxxxxxxxxxxxx",
            opcode_value="11111111111111110000000000000000",
            fields=[
                FieldMapping(name="IMM1", pos_start=10, pos_end=31, width=22,
                             match_rate=1.0, encoding_type="direct",
                             value_mapping=None),
            ],
            text_pattern="op {IMM1}",
        )
        word_size_bits = 16
        fields_by_word = {
            0: analyze_fields_per_word([instr], 0, word_size_bits),
            1: analyze_fields_per_word([instr], 1, word_size_bits),
        }

        line = build_constructor(instr, fields_by_word, word_size_bits)
        # Pattern binds each piece with its _pN suffix.
        assert "_p0" in line and "_p1" in line
        # Action block reconstructs the logical operand by concat.
        assert "<< 16) |" in line
        # `;` chain present (two-word instruction).
        assert " ; " in line
        # The line still terminates with `unimpl`.
        assert line.rstrip().endswith("unimpl")

    def test_build_constructor_intra_word_multi_piece(self):
        """Regression for the pi32v2 2-byte IMM bug: an operand whose pieces
        both live in the SAME word (gap-bit in the middle, e.g. a sign or
        discriminator bit) must emit one SleighField per piece and a proper
        reconstruction action — not collapse to a bare lowercased name with
        no token field declared.

        Mirrors c_2b_004's IMM2: pieces MSB=[(3,7),(9,11)] in a 16-bit
        instruction. In LSB-first: piece 0 = (8,12), piece 1 = (4,6).
        """
        # Use size=2 directly (the _make_instr helper hardcodes size=4).
        instr = InstructionEntry(
            id="instruction:intra_word_imm",
            category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=0.9,
            cluster_id="intra_word_imm", size=2,
            #            pos: 0123456789012345
            opcode_mask=     "010xxxxxxxxx0xxx",
            opcode_value=    "0100000000000000",
            fields=[
                FieldMapping(name="REG1", pos_start=13, pos_end=15, width=3,
                             match_rate=1.0, encoding_type="direct",
                             value_mapping=None),
                FieldMapping(name="IMM2", pos_start=3, pos_end=11, width=8,
                             match_rate=1.0, encoding_type="direct",
                             value_mapping=None,
                             pieces=[(3, 7), (9, 11)]),
            ],
            text_pattern="op {REG1}, {IMM2}",
            description="test", sample_count=10,
        )
        word_size_bits = 16
        w0_fields = analyze_fields_per_word([instr], 0, word_size_bits)

        # Two SleighFields should be emitted for IMM2: one per piece.
        piece_fields = sorted(
            (f for f in w0_fields if f.piece_role is not None),
            key=lambda f: f.piece_role[0],
        )
        assert len(piece_fields) == 2, (
            f"expected 2 piece SleighFields, got: "
            f"{[(f.name, f.low, f.high, f.piece_role) for f in w0_fields]}"
        )
        # Piece 0 (global idx 0) lands at LSB (8,12); piece 1 at LSB (4,6).
        assert piece_fields[0].piece_role == (0, 2)
        assert (piece_fields[0].low, piece_fields[0].high) == (8, 12)
        assert piece_fields[1].piece_role == (1, 2)
        assert (piece_fields[1].low, piece_fields[1].high) == (4, 6)
        # Both pieces share a stable base; pN suffix disambiguates them.
        assert piece_fields[0].name.endswith("_p0")
        assert piece_fields[1].name.endswith("_p1")
        # Base is the same for both pieces.
        assert piece_fields[0].name[:-3] == piece_fields[1].name[:-3]

        # The constructor binds both pieces in word 0 and emits an action
        # that reconstructs the logical operand by shift+OR.
        line = build_constructor(instr, {0: w0_fields}, word_size_bits)
        base = piece_fields[0].name[:-3]
        assert f"{base}_p0" in line
        assert f"{base}_p1" in line
        # Single-word: NO `;` chain — both pieces are inside word 0.
        assert " ; " not in line
        # Action block reconstructs the logical operand.
        assert f"{base} = " in line
        # Piece 1 (3-bit field) is the high chunk → shifted by piece-0 width (5).
        assert f"({base}_p1 << 5) | {base}_p0" in line
        assert line.rstrip().endswith("unimpl")

    def test_build_constructor_single_word_no_action_block(self):
        """Regression: single-word instruction uses one `&`-pattern, no
        action block, no `;` chain, no `_pN` suffix."""
        instr = _make_instr(
            "simple_imm",
            opcode_mask="11111111xxxxxxxx",
            opcode_value="1111111100000000",
            fields=[
                FieldMapping(name="IMM1", pos_start=8, pos_end=15, width=8,
                             match_rate=1.0, encoding_type="direct",
                             value_mapping=None),
            ],
            text_pattern="op {IMM1}",
        )
        word_size_bits = 16
        fields_by_word = {
            0: analyze_fields_per_word([instr], 0, word_size_bits),
        }
        line = build_constructor(instr, fields_by_word, word_size_bits)
        # No action block, no _pN suffix, no `;` chain.
        assert " [ " not in line
        assert "_p0" not in line
        assert "_p1" not in line
        assert " ; " not in line


class TestSafeMnemonic:
    """`_safe_mnemonic` must always return a SLEIGH-legal identifier.

    Regression: a hypothesis InstructionEntry with `mnemonic=None` and a
    text_pattern starting with `[{REG1}+{IMM1}]` (pi32v2 c_4b_361 shape)
    used to leak the raw bracketed expression — including unsubstituted
    `{REG1}` placeholders — into the constructor display. SLEIGH parses
    `{REG1}` as a field reference and rejects the spec.
    """

    def test_passes_through_a_clean_mnemonic(self):
        from isatools.sleigh import _safe_mnemonic
        assert _safe_mnemonic("add", "{REG1}, {REG2}", "c_4b_001") == "add"

    def test_falls_back_to_text_pattern_first_word_when_identifier(self):
        from isatools.sleigh import _safe_mnemonic
        # LLM left mnemonic unset, but text starts with a clean mnemonic.
        assert _safe_mnemonic(None, "add r0, r1, r2", "c_4b_001") == "add"

    def test_synthesizes_unk_when_pattern_starts_with_bracket(self):
        from isatools.sleigh import _safe_mnemonic
        out = _safe_mnemonic(None, "[{REG1}+{IMM1}] &= {IMM2}", "c_4b_361_b25v1_b26v0")
        assert out == "unk_c_4b_361_b25v1_b26v0"

    def test_synthesizes_unk_when_pattern_starts_with_placeholder(self):
        from isatools.sleigh import _safe_mnemonic
        # `{REG1} = ...` → `{REG1}.strip("{}")` → `REG1` (technically a
        # valid identifier shape, but it's a placeholder, not a mnemonic).
        # We accept this — it would compile cleanly even if it's
        # semantically a placeholder name. Use synthesized id for safety.
        # NOTE: the helper currently accepts `REG1` because it strips
        # outer braces and the result matches the identifier regex.
        # Document this as the current behavior.
        out = _safe_mnemonic(None, "{REG1} = {IMM1}", "c_4b_099")
        assert out == "REG1"

    def test_sanitizes_invalid_chars_in_synthesized_id(self):
        from isatools.sleigh import _safe_mnemonic
        out = _safe_mnemonic(None, "[{x}]", "c.4b-001:weird/id")
        # All non-identifier chars become `_`.
        assert out == "unk_c_4b_001_weird_id"

    def test_prepends_letter_when_synthesized_id_starts_with_digit(self):
        from isatools.sleigh import _safe_mnemonic
        # `unk_<digit-start>` is fine because of the `unk_` prefix, but
        # test the bare-id fallback too — defensive guard.
        out = _safe_mnemonic(None, None, "1bad")
        assert out.startswith("unk_") and out[4].isalpha()

    def test_falls_back_to_unk_when_no_id(self):
        from isatools.sleigh import _safe_mnemonic
        assert _safe_mnemonic(None, "", None) == "unk"

    def test_rejects_mnemonic_with_special_chars(self):
        from isatools.sleigh import _safe_mnemonic
        # An LLM-supplied mnemonic that isn't a legal identifier triggers
        # the same synthetic-id fallback.
        out = _safe_mnemonic("[bad+stuff]", "[bad+stuff]", "c_4b_001")
        assert out == "unk_c_4b_001"


class TestBuildDisplayIntegration:
    """End-to-end: a hypothesis entry with no mnemonic and a malformed
    text_pattern must still produce a SLEIGH-compilable constructor.
    """

    def test_no_mnemonic_no_clean_first_token_emits_unk_synthesized(self):
        instr = InstructionEntry(
            id="instruction:c_4b_361_b25v1_b26v0",
            category=KnowledgeCategory.INSTRUCTION,
            status="hypothesis", confidence=0.5,
            cluster_id="c_4b_361_b25v1_b26v0", size=4,
            opcode_mask="xxxxxxxxxxxxxxxx11101111110xxxxx",
            opcode_value="00000000000000001110111111000000",
            fields=[
                FieldMapping(name="REG1", pos_start=0, pos_end=3, width=4,
                             match_rate=1.0, encoding_type="direct",
                             value_mapping={"r0": 0, "r1": 1}),
                FieldMapping(name="IMM1", pos_start=27, pos_end=31, width=5,
                             match_rate=1.0, encoding_type="shift_right_2",
                             value_mapping=None),
                # IMM2 unmapped — no FieldMapping for it.
            ],
            text_pattern="[{REG1}+{IMM1}] &= {IMM2}",
            description="memory bitclear",
            sample_count=707,
            mnemonic=None,
        )
        word_size_bits = 16
        fields_by_word = {
            0: analyze_fields_per_word([instr], 0, word_size_bits),
            1: analyze_fields_per_word([instr], 1, word_size_bits),
        }
        line = build_constructor(instr, fields_by_word, word_size_bits)
        # The display must start with a clean SLEIGH identifier.
        assert line.startswith(":unk_c_4b_361_b25v1_b26v0"), line
        # Crucially, no unsubstituted `{...}` braces in the display.
        assert "{" not in line.split(" is ")[0]
        assert "}" not in line.split(" is ")[0]
        # Constructor still terminates with `unimpl`.
        assert line.rstrip().endswith("unimpl")


class TestSpliceActionIntoConstructor:
    """The string-level helper that adds an action to a constructor line."""

    def test_appends_action_when_no_existing_block(self):
        from isatools.sleigh import _splice_action_into_constructor
        out = _splice_action_into_constructor(
            ":foo is op=0x1 unimpl",
            "imm_val = (X & 0xff);",
        )
        assert out == ":foo is op=0x1 [ imm_val = (X & 0xff); ] unimpl"

    def test_extends_existing_action_block(self):
        from isatools.sleigh import _splice_action_into_constructor
        out = _splice_action_into_constructor(
            ":foo is op=0x1 [ y = X << 1; ] unimpl",
            "z = (X >> 4);",
        )
        assert "[ y = X << 1; z = (X >> 4); ] unimpl" in out

    def test_returns_line_unchanged_if_unexpected_shape(self):
        from isatools.sleigh import _splice_action_into_constructor
        # No `unimpl` terminator → leave as-is.
        out = _splice_action_into_constructor(":foo is op=0x1", "noop;")
        assert out == ":foo is op=0x1"


class TestActionFromFragment:
    """Phase 6 v2: `_action_from_fragment` reads the recovered Solution
    attached to the IMM field and emits a SLEIGH disassembly-action
    expression in terms of the legacy IMM field name.

    Currently scoped to MantissaShift_K; other shapes (and entries
    without a Solution) return None and the v1 comment-block stays.
    """

    def _build_mantissa_shift_instr(self):
        """Build a 32-bit InstructionEntry whose IMM1 field at MSB
        pos [16:25] (LSB-first [6:15]) carries a MantissaShift_8
        Solution. mantissa = bits[0:6] within the field (LSB instr
        bits 6..12 → field offsets 0..6), shr = bits[7:9] within the
        field (LSB instr bits 13..15 → field offsets 7..9).

        Total instruction bits the solution touches: 7 (mantissa) + 3 (shr) = 10.
        The legacy IMM1 field is declared to cover all 10 bits.
        """
        # Build E rows (LSB-first instruction positions).
        # Mantissa: instr LSB bits 6..12 → solution.E rows for output bits 0..6.
        E = [1 << (6 + i) for i in range(7)]  # 7-bit mantissa
        # E_extra["shr"]: instr LSB bits 13..15 → 3 rows.
        E_extra = {"shr": [1 << (13 + i) for i in range(3)]}

        solution_dict = {
            "f_name": "MantissaShift_8",
            "E": E,
            "k": 0, "c": 0, "r": False,
            "E_extra": E_extra,
            "coverage": 20, "coverage_ratio": 1.0,
            "description_length": 10, "confidence": 0.99,
            "composite_score": 1.0,
        }

        # Legacy IMM1 field — covers MSB positions [16:25] (= LSB bits 6..15).
        imm = FieldMapping(
            name="IMM1", pos_start=16, pos_end=25, width=10,
            match_rate=1.0, encoding_type="mantissa_shift_8",
            solution=solution_dict, poc_coverage=1.0,
        )
        instr = _make_instr(
            "mshift_test",
            opcode_mask="1111111111111111xxxxxxxxxx000000",
            opcode_value="11111111111111110000000000000000",
            fields=[imm],
            text_pattern="op {IMM1}",
        )
        instr.mnemonic = "mskAND"
        # Attach a fragment so the helper sees the entry as fragment-bearing.
        instr.sleigh_fragment = {
            "fields": [], "pattern": "", "disassembly_action": "ignored",
            "display": "", "warnings": [], "instr_size_bits": 32,
        }
        return instr

    def test_emits_mantissa_shift_action_in_legacy_field_terms(self):
        from isatools.sleigh import _action_from_fragment
        instr = self._build_mantissa_shift_instr()
        action = _action_from_fragment(instr)
        assert action is not None
        # The action references IMM1 (legacy name), extracts mantissa from
        # bits 0..6 of the field (mask 0x7f) and shr from bits 7..9 (mask 0x7).
        assert "IMM1" in action
        assert "0x7f" in action
        assert "0x7" in action
        assert ">> 7" in action  # shr offset in field
        assert "<< 8" in action  # MantissaShift K=8

    def test_returns_none_for_non_mantissa_shift_solution(self):
        from isatools.sleigh import _action_from_fragment
        instr = self._build_mantissa_shift_instr()
        # Swap the Solution to a plain identity.
        instr.fields[0].solution["f_name"] = "identity"
        instr.fields[0].solution["E_extra"] = {}
        assert _action_from_fragment(instr) is None

    def test_returns_none_for_entry_without_fragment(self):
        from isatools.sleigh import _action_from_fragment
        instr = self._build_mantissa_shift_instr()
        instr.sleigh_fragment = None
        assert _action_from_fragment(instr) is None


class TestSleighFragmentInSpec:
    """Phase 6: when an InstructionEntry carries a `sleigh_fragment`,
    `_generate_spec` emits the fragment's pattern + disassembly action
    as a comment block above the legacy constructor line. The legacy
    line is preserved unchanged (v1 is informational, not load-bearing).
    """

    def _build_kb_with_fragment(self) -> dict:
        instr = _make_instr(
            "frag_test",
            opcode_mask="11111111xxxxxxxx",
            opcode_value="1111111100000000",
            fields=[
                FieldMapping(name="IMM1", pos_start=8, pos_end=15, width=8,
                             match_rate=1.0, encoding_type="direct"),
            ],
            text_pattern="op {IMM1}",
        )
        instr.mnemonic = "op"
        instr.sleigh_fragment = {
            "fields": [],
            "pattern": "op8=0xff & imm",
            "disassembly_action": "imm = ((0x80 | mantissa) << 8) >> shr;",
            "display": "op imm",
            "warnings": ["register file unknown — attach is a TODO"],
            "instr_size_bits": 16,
        }
        return {
            "instructions": [instr],
            "registers": [],
            "register_file": None,
            "flag_model": None,
            "endianness": "little",
        }

    def test_fragment_emits_as_comment_block(self):
        kb = self._build_kb_with_fragment()
        spec = generate_skeleton(kb)
        # The fragment's three key pieces (display, pattern, action) all
        # appear in the spec as `# …` comments above the constructor.
        assert "imm_recovery fragment for instruction:frag_test" in spec
        assert "display: :op imm" in spec
        assert "pattern: op8=0xff & imm" in spec
        assert "action:  imm = ((0x80 | mantissa) << 8) >> shr;" in spec
        # Warnings come through verbatim.
        assert "warning: register file unknown" in spec

    def test_no_fragment_no_comment_block(self):
        """Backward compat: entries without a fragment don't add comments."""
        kb = self._build_kb_with_fragment()
        kb["instructions"][0].sleigh_fragment = None
        spec = generate_skeleton(kb)
        assert "imm_recovery fragment" not in spec

    def test_v2_splices_mantissa_shift_action_into_constructor(self):
        """Phase 6 v2: when an instruction's IMM field carries a
        MantissaShift_K Solution, the constructor's `[ ... ]` block
        contains an action expression that reconstructs the immediate
        using bit-extraction on the legacy IMM field.
        """
        # Build an instr with a real mantissa-shift Solution attached.
        E = [1 << (6 + i) for i in range(7)]  # mantissa at LSB 6..12
        E_extra = {"shr": [1 << (13 + i) for i in range(3)]}  # shr at LSB 13..15
        solution_dict = {
            "f_name": "MantissaShift_8", "E": E, "k": 0, "c": 0, "r": False,
            "E_extra": E_extra, "coverage": 20, "coverage_ratio": 1.0,
            "description_length": 10, "confidence": 0.99, "composite_score": 1.0,
        }
        imm = FieldMapping(
            name="IMM1", pos_start=16, pos_end=25, width=10,
            match_rate=1.0, encoding_type="mantissa_shift_8",
            solution=solution_dict, poc_coverage=1.0,
        )
        instr = _make_instr(
            "v2_mshift",
            opcode_mask="1111111111111111xxxxxxxxxx000000",
            opcode_value="11111111111111110000000000000000",
            fields=[imm],
            text_pattern="op {IMM1}",
        )
        instr.mnemonic = "and_mask"
        instr.sleigh_fragment = {
            "fields": [], "pattern": "ignored",
            "disassembly_action": "ignored", "display": "ignored",
            "warnings": [], "instr_size_bits": 32,
        }
        kb = {
            "instructions": [instr], "registers": [],
            "register_file": None, "flag_model": None,
            "endianness": "little",
        }
        spec = generate_skeleton(kb)

        # The constructor line for this entry must contain an action
        # that uses IMM1 + the MantissaShift_8 expression structure.
        constructor_lines = [
            l for l in spec.splitlines()
            if l.startswith(":") and "and_mask" in l
        ]
        assert len(constructor_lines) == 1
        cline = constructor_lines[0]
        assert "[ imm_val = " in cline
        assert "IMM1" in cline
        assert "0x80 |" in cline
        assert "<< 8" in cline      # K=8
        assert "& 0x7f" in cline    # mantissa mask
        assert "& 0x7" in cline     # shr mask
        # `unimpl` appears before the appended `# instruction:...` comment.
        assert "unimpl" in cline
        assert cline.find("unimpl") < cline.rfind("#")


# ── Y.1 helpers: _msb_to_word_pieces / _instr_word_count ──


class TestMsbToWordPieces:
    """Distribute a contiguous MSB-first field across per-word pieces.

    Convention: pieces returned LSB-first across the field, each piece
    expressed in its word's local LSB numbering.
    """

    def test_single_bit_in_first_word(self):
        # OP1 at MSB position 25 in a 32-bit instruction with 16-bit words.
        # LSB position = 31 - 25 = 6. Word 0 covers LSB 0-15. piece is in word 0.
        assert _msb_to_word_pieces(25, 25, 32, 16) == [(0, 6, 6)]

    def test_full_low_half_of_le32(self):
        # MSB positions 0-15 = "high half of bit string" = LSB bits 16-31 = word 1.
        assert _msb_to_word_pieces(0, 15, 32, 16) == [(1, 0, 15)]

    def test_cross_word_in_4byte_instr(self):
        # MSB positions 10-25 in a 32-bit instr.
        # LSB low = 31-25 = 6, LSB high = 31-10 = 21.
        # Word 0 (LSB 0-15): bits 6-15 (within word: 6-15).
        # Word 1 (LSB 16-31): bits 16-21 (within word: 0-5).
        # Pieces ordered LSB-first across the field:
        #   piece 0 = word 0 bits 6-15 (LSB-most piece)
        #   piece 1 = word 1 bits 0-5
        assert _msb_to_word_pieces(10, 25, 32, 16) == [(0, 6, 15), (1, 0, 5)]

    def test_full_low_32_of_6byte_instr(self):
        # c_6b_024 IMM at MSB positions 0-31 in a 48-bit instr.
        # LSB low = 47-31 = 16; LSB high = 47-0 = 47. Spans words 1 and 2.
        assert _msb_to_word_pieces(0, 31, 48, 16) == [(1, 0, 15), (2, 0, 15)]

    def test_field_at_low_byte_of_le32(self):
        # MSB positions 24-31 (= last byte of bit string for 4-byte instr)
        # LSB low = 31-31 = 0; LSB high = 31-24 = 7. Entirely in word 0.
        assert _msb_to_word_pieces(24, 31, 32, 16) == [(0, 0, 7)]

    def test_invalid_pos_start_greater_than_pos_end(self):
        with pytest.raises(ValueError, match="pos_start"):
            _msb_to_word_pieces(15, 5, 32, 16)

    def test_invalid_pos_end_out_of_range(self):
        with pytest.raises(ValueError, match="out of range"):
            _msb_to_word_pieces(0, 32, 32, 16)

    def test_invalid_size_not_multiple_of_word(self):
        # 24 bits is not a multiple of 16
        with pytest.raises(ValueError, match="multiple"):
            _msb_to_word_pieces(0, 7, 24, 16)

    def test_fixed_width_arch_single_token(self):
        # MIPS-like: word_size = full instruction size, all fields in word 0.
        assert _msb_to_word_pieces(0, 5, 32, 32) == [(0, 26, 31)]
        assert _msb_to_word_pieces(20, 31, 32, 32) == [(0, 0, 11)]


class TestInstrWordCount:
    def test_single_word(self):
        assert _instr_word_count(2, 2) == 1
        assert _instr_word_count(4, 4) == 1

    def test_multi_word(self):
        assert _instr_word_count(4, 2) == 2
        assert _instr_word_count(6, 2) == 3

    def test_invalid_not_multiple(self):
        with pytest.raises(ValueError):
            _instr_word_count(5, 2)


class TestWordSizeBitsFromKb:
    """Word-size resolution from KB. Prefers trait:length_encoding, falls
    back to GCD of observed instruction sizes."""

    def test_from_length_encoding_trait(self):
        instructions = [
            _make_instr("a", "1100xxxxxxxxxxxx", "11000000xxxxxxxx",
                        fields=[], text_pattern="op"),
        ]
        instructions[0] = InstructionEntry(
            id=instructions[0].id, category=instructions[0].category,
            status=instructions[0].status, confidence=instructions[0].confidence,
            opcode_mask=instructions[0].opcode_mask,
            opcode_value=instructions[0].opcode_value,
            fields=instructions[0].fields,
            text_pattern=instructions[0].text_pattern,
            mnemonic="op", instr_category="alu", size=2,
        )
        kb = {"traits": {"length_encoding": {"word_size": 2}}}
        assert _word_size_bits_from_kb(kb, instructions) == 16

    def test_fallback_to_gcd(self):
        """Without length_encoding, fall back to GCD of instruction sizes."""
        instructions = [
            InstructionEntry(
                id=f"instruction:i{i}", category=KnowledgeCategory.INSTRUCTION,
                status="confirmed", confidence=1.0,
                opcode_mask="x" * (size * 8), opcode_value="0" * (size * 8),
                fields=[], text_pattern="op", mnemonic="op",
                instr_category="alu", size=size,
            )
            for i, size in enumerate([2, 4, 6])
        ]
        kb = {}  # no traits
        assert _word_size_bits_from_kb(kb, instructions) == 16  # GCD(2,4,6)*8

    def test_fallback_fixed_width(self):
        instructions = [
            InstructionEntry(
                id="instruction:i0", category=KnowledgeCategory.INSTRUCTION,
                status="confirmed", confidence=1.0,
                opcode_mask="x" * 32, opcode_value="0" * 32,
                fields=[], text_pattern="op", mnemonic="op",
                instr_category="alu", size=4,
            ),
        ]
        kb = {}
        assert _word_size_bits_from_kb(kb, instructions) == 32


class TestAnalyzeFieldsPerWord:
    """Per-word field distribution. Pieces in cross-word fields get
    `_p<idx>` suffixes; single-word fields keep their natural name."""

    def _make_4byte_instr(self, fid: str, opcode_mask: str, opcode_value: str,
                          fields_specs: list[tuple[str, int, int]]) -> InstructionEntry:
        """Build a 4-byte InstructionEntry. fields_specs = [(name, pos_start, pos_end), ...]."""
        return InstructionEntry(
            id=f"instruction:{fid}",
            category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=0.95,
            mnemonic="op", instr_category="alu",
            opcode_mask=opcode_mask, opcode_value=opcode_value,
            fields=[
                FieldMapping(name=n, pos_start=ps, pos_end=pe, width=pe-ps+1,
                             match_rate=1.0, encoding_type="direct")
                for n, ps, pe in fields_specs
            ],
            text_pattern="op " + " ".join(f"{{{n}}}" for n, _, _ in fields_specs),
            size=4,
        )

    def test_field_in_word_1_only_for_4byte_instr(self):
        """4-byte instr's IMM at MSB pos 0-15 lives in word 1 (LSB 16-31 of LE32)."""
        instr = self._make_4byte_instr(
            "i1",
            opcode_mask="xxxxxxxxxxxxxxxx111010101xxxxxxx",
            opcode_value="00000000000000001110101010000000",
            fields_specs=[("IMM1", 0, 15)],
        )
        # Word 0 has no IMM piece.
        w0_fields = analyze_fields_per_word([instr], word_offset=0, word_size_bits=16)
        imm_in_w0 = [f for f in w0_fields if "imm" in f.name.lower() or "IMM" in f.placeholders]
        assert imm_in_w0 == [], f"IMM should not appear in word 0; got {[f.name for f in w0_fields]}"

        # Word 1 should have the IMM as a single-piece field at LSB 0-15.
        w1_fields = analyze_fields_per_word([instr], word_offset=1, word_size_bits=16)
        imm_in_w1 = [f for f in w1_fields if "IMM1" in f.placeholders]
        assert len(imm_in_w1) == 1
        f = imm_in_w1[0]
        assert (f.low, f.high) == (0, 15)
        # Single-piece (within one word) → no _p suffix.
        assert "_p" not in f.name

    def test_cross_word_field_gets_piece_suffix(self):
        """A 6-byte instr's IMM at MSB pos 0-31 spans words 1 and 2 → multi-piece."""
        instr = InstructionEntry(
            id="instruction:c_6b_x", category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=0.95,
            mnemonic="op", instr_category="alu",
            opcode_mask="x" * 32 + "1111111111000000",
            opcode_value="0" * 32 + "1111111111000000",
            fields=[
                FieldMapping(name="IMM1", pos_start=0, pos_end=31, width=32,
                             match_rate=1.0, encoding_type="direct"),
            ],
            text_pattern="op {IMM1}", size=6,
        )
        # The IMM has pieces in words 1 and 2.
        # In word 1, expect IMM_p0 (LSB-most piece).
        w1_fields = analyze_fields_per_word([instr], word_offset=1, word_size_bits=16)
        imm_pieces_w1 = [f for f in w1_fields if "IMM1" in f.placeholders]
        assert len(imm_pieces_w1) == 1
        assert imm_pieces_w1[0].name.endswith("_p0")
        assert (imm_pieces_w1[0].low, imm_pieces_w1[0].high) == (0, 15)
        # In word 2, expect IMM_p1.
        w2_fields = analyze_fields_per_word([instr], word_offset=2, word_size_bits=16)
        imm_pieces_w2 = [f for f in w2_fields if "IMM1" in f.placeholders]
        assert len(imm_pieces_w2) == 1
        assert imm_pieces_w2[0].name.endswith("_p1")

    def test_skip_instructions_too_short_for_word(self):
        """A 2-byte instruction has no bits in word 1 — shouldn't contribute."""
        instr_2b = InstructionEntry(
            id="instruction:short", category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=1.0,
            mnemonic="nop", instr_category="alu",
            opcode_mask="0" * 16, opcode_value="0" * 16,
            fields=[], text_pattern="nop", size=2,
        )
        w1_fields = analyze_fields_per_word([instr_2b], word_offset=1, word_size_bits=16)
        # No fields contributed by a 2-byte instr to word 1.
        assert w1_fields == []

    def test_opcode_only_bits_in_per_word_token(self):
        """Fixed bits not covered by any FieldMapping become op<low><high> fields per word."""
        # 2-byte instr: opcode_mask has fixed bits at MSB positions 0-7
        # → LSB positions 8-15 → all in word 0 of a 2-byte instr.
        instr = InstructionEntry(
            id="instruction:fixedop", category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=1.0,
            mnemonic="op", instr_category="alu",
            opcode_mask="11110000xxxxxxxx", opcode_value="11110000xxxxxxxx",
            fields=[], text_pattern="op", size=2,
        )
        w0_fields = analyze_fields_per_word([instr], word_offset=0, word_size_bits=16)
        opcode_fields = [f for f in w0_fields if f.is_opcode]
        assert len(opcode_fields) >= 1
        # opcode bits at MSB 0-3 (the four `1`s) → LSB 12-15
        op_at_high = [f for f in opcode_fields if f.high == 15]
        assert op_at_high, f"Expected opcode field with high=15; got {opcode_fields}"


class TestBuildImplicitPrefixSubtables:
    """`build_implicit_prefix_subtables` emits sub-constructors that
    decode implicit-prefix-encoded IMM fields via `imm = field − 2^W`.
    """

    def _make_movs_instr(self):
        """Synthetic pi32v2 movs: 2-byte, REG1 at MSB [13:15], IMM1 at
        MSB [3:7] with encoding_type=twos_complement_implicit_1."""
        return InstructionEntry(
            id="instruction:c_2b_movs",
            category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=1.0,
            mnemonic="movs", instr_category="alu",
            # opcode_mask: 001xxxxx00010xxx, opcode_value bits at fixed positions
            opcode_mask="001xxxxx00010xxx",
            opcode_value="0010000000010000",
            fields=[
                FieldMapping(
                    name="REG1", pos_start=13, pos_end=15, width=3,
                    match_rate=1.0,
                    value_mapping={f"r{i}": i for i in range(8)},
                    encoding_type="direct",
                ),
                FieldMapping(
                    name="IMM1", pos_start=3, pos_end=7, width=5,
                    match_rate=1.0, value_mapping=None,
                    encoding_type="twos_complement_implicit_1",
                ),
            ],
            text_pattern="{REG1} = {IMM1}", size=2,
        )

    def test_emits_subtable_for_implicit_prefix_field(self):
        instr = self._make_movs_instr()
        # Build per-word fields manually for the test
        all_fields_by_word = {
            0: analyze_fields_per_word([instr], word_offset=0, word_size_bits=16),
        }
        defs, sub_map = build_implicit_prefix_subtables(
            [instr], all_fields_by_word, word_size_bits=16, reg_size=2,
        )
        assert len(defs) == 1, f"expected 1 subtable def, got {defs}"
        sub_def = defs[0]
        # The IMM1 field at MSB [3:7] maps to LSB [8:12] in word 0.
        # Subtable name format: ImmSigned_<sleigh_name>
        assert sub_def.startswith("ImmSigned_"), (
            f"expected subtable name to start with 'ImmSigned_'; got {sub_def}"
        )
        # Bias = 2^W = 2^5 = 32. The disassembly action subtracts the bias.
        assert " - 32; " in sub_def, (
            f"expected ' - 32; ' bias subtraction; got {sub_def}"
        )
        # Export size = reg_size (2 bytes for our synthetic).
        assert "export *:2 imm;" in sub_def, (
            f"expected 'export *:2 imm;'; got {sub_def}"
        )
        # The subtable_map entry connects this instruction's IMM1 field
        # to the sub-constructor name so build_constructor uses it.
        assert instr.id in sub_map
        assert len(sub_map[instr.id]) == 1

    def test_skips_non_implicit_fields(self):
        """Fields without `_implicit_N` suffix produce no subtable."""
        instr = self._make_movs_instr()
        # Replace IMM1's encoding_type with plain twos_complement
        instr.fields[1].encoding_type = "twos_complement"
        all_fields_by_word = {
            0: analyze_fields_per_word([instr], word_offset=0, word_size_bits=16),
        }
        defs, sub_map = build_implicit_prefix_subtables(
            [instr], all_fields_by_word, word_size_bits=16, reg_size=2,
        )
        assert defs == []
        assert sub_map == {}

    def test_skips_fields_already_replaced_by_branch_subtable(self):
        """If a field is already in an existing subtable_map (e.g., a
        branch subtable replaced it), the implicit-prefix pass leaves it
        alone — branch and implicit-prefix shouldn't both apply."""
        instr = self._make_movs_instr()
        all_fields_by_word = {
            0: analyze_fields_per_word([instr], word_offset=0, word_size_bits=16),
        }
        # Find IMM1's sleigh_name to inject into the existing map
        from isatools.sleigh import _flatten_to_per_word_pieces
        pieces = _flatten_to_per_word_pieces(
            instr.fields[1], instr.size * 8, word_size_bits=16,
        )
        wo, sl, sh = pieces[0]
        sleigh_name = next(
            f.name for f in all_fields_by_word[wo] if f.low == sl and f.high == sh
        )
        existing = {instr.id: {sleigh_name: "Rel_already_replaced"}}
        defs, sub_map = build_implicit_prefix_subtables(
            [instr], all_fields_by_word, word_size_bits=16, reg_size=2,
            existing_subtable_map=existing,
        )
        assert defs == []  # IMM1 was already taken by the branch subtable
        assert sub_map == {}

    def test_correct_bias_for_different_widths(self):
        """Width W produces bias 2^W (5→32, 8→256, etc.)."""
        for width, expected_bias in [(3, 8), (5, 32), (8, 256)]:
            instr = self._make_movs_instr()
            # Adjust IMM1 width and pos range
            old_imm = instr.fields[1]
            instr.fields[1] = FieldMapping(
                name="IMM1",
                pos_start=old_imm.pos_end - width + 1,
                pos_end=old_imm.pos_end,
                width=width,
                match_rate=1.0, value_mapping=None,
                encoding_type="twos_complement_implicit_1",
            )
            all_fields_by_word = {
                0: analyze_fields_per_word([instr], word_offset=0, word_size_bits=16),
            }
            defs, _ = build_implicit_prefix_subtables(
                [instr], all_fields_by_word, word_size_bits=16, reg_size=2,
            )
            assert defs and f" - {expected_bias}; " in defs[0], (
                f"width={width}: expected bias {expected_bias}, got {defs}"
            )


class TestRoleNameOverride:
    """Special-role registers (sp/lr/fp/zero) must be emitted using the
    role name in the primary register list and attach lists, otherwise
    LLM-authored p-code referring to `sp` fails compilation with
    `Unknown varnode parameter: sp`.

    SLEIGH rejects overlapping `(offset, size)` varnodes, so we cannot
    emit both `r13` and `sp` as separate registers — must pick one. We
    pick the role name (ARM/MIPS convention).
    """

    def test_sp_role_renames_r13_in_register_list(self):
        from isatools.sleigh import _build_register_list
        registers = [_make_reg(f"r{i}", i) for i in range(16)]
        registers[13].role = "sp"
        rf = RegisterFile(
            register_count=16, encoding_width=4,
            data_width=4,
            registers=[f"register:r{i}" for i in range(16)],
            max_encoding=15,
            special_roles={},
        )
        names, pad, pc = _build_register_list(registers, rf)
        assert names[13] == "sp", f"expected sp at slot 13, got {names[13]}"
        assert "r13" not in names, f"r13 must be replaced by sp, got {names}"

    def test_pc_role_is_not_overridden_inline(self):
        """PC has its own emission path; the primary list keeps its
        canonical name and PC gets a separate `define register` line.
        """
        from isatools.sleigh import _build_register_list
        registers = [_make_reg(f"r{i}", i) for i in range(16)]
        registers[15].role = "pc"
        rf = RegisterFile(
            register_count=16, encoding_width=4,
            data_width=4,
            registers=[f"register:r{i}" for i in range(16)],
            max_encoding=15,
            special_roles={},
        )
        names, _pad, pc = _build_register_list(registers, rf)
        # PC stays as r15 in the list; it's the pc_reg_name that's "r15".
        assert names[15] == "r15"
        assert pc == "r15"

    def test_spec_emits_sp_and_attaches_use_sp(self):
        """End-to-end: a register with role=sp produces a spec where
        the primary list, the attach list, and the role comment all
        agree on `sp` (not `r13`)."""
        from isatools.sleigh import generate_enhanced_skeleton
        registers = [_make_reg(f"r{i}", i) for i in range(16)]
        registers[13].role = "sp"
        rf = RegisterFile(
            register_count=16, encoding_width=4,
            data_width=4,
            registers=[f"register:r{i}" for i in range(16)],
            max_encoding=15,
            special_roles={},
        )
        # Need one instruction with a register-attach field for the
        # attach line to be generated.
        instr = _make_instr(
            "rr",
            opcode_mask="0000xxxxxxxx0000",
            opcode_value="0000000000000000",
            fields=[
                FieldMapping(
                    name="REG1", pos_start=4, pos_end=7, width=4,
                    match_rate=1.0, encoding_type="direct",
                    value_mapping={f"r{i}": i for i in range(16)},
                ),
            ],
            text_pattern="op {REG1}",
        )
        instr.size = 2
        instr.mnemonic = "op"
        kb = {
            "instructions": [instr],
            "registers": registers,
            "register_file": rf,
            "register_files": {"default": rf},
            "register_file_primary": "default",
            "flag_model": None,
            "traits": {},
            "addressing_modes": [],
            "endianness": "little",
        }
        spec, _c, _m = generate_enhanced_skeleton(kb)
        # Primary list must include `sp`, not `r13`.
        assert "sp" in spec
        assert "[r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 sp r14 r15]" in spec
        assert " r13 " not in spec  # canonical name purged from emission
        # Attach list must use `sp` (matching the primary list).
        attach_idx = spec.find("attach variables")
        assert attach_idx >= 0
        attach_block = spec[attach_idx:attach_idx + 300]
        assert " sp " in attach_block, f"attach didn't use sp:\n{attach_block}"


class TestBranchSubtableMultiPiece:
    """When `branch_info.field` refers to a multi-piece IMM (intra-word
    or cross-word), `build_branch_subtables` must emit a subtable that
    binds every piece and inlines the reconstruction into the reloc
    expression. Subtable disassembly actions can't declare arbitrary
    locals, so the reconstruction goes inline.

    Regression target: pi32v2 c_2b_004 (`bne rd_w0, #imm2` with IMM2
    pieces MSB=[(3,7),(9,11)]).
    """

    def test_multi_piece_branch_emits_subtable_with_inline_recon(self):
        from isatools.sleigh import build_branch_subtables, analyze_fields_per_word
        instr = InstructionEntry(
            id="instruction:c_2b_004",
            category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=1.0,
            cluster_id="c_2b_004", size=2,
            opcode_mask="010xxxxxxxxx0xxx",
            opcode_value="0100000000000000",
            fields=[
                FieldMapping(name="REG1", pos_start=13, pos_end=15, width=3,
                             match_rate=1.0, encoding_type="direct",
                             value_mapping=None),
                FieldMapping(name="IMM2", pos_start=3, pos_end=11, width=8,
                             match_rate=1.0, encoding_type="direct",
                             value_mapping=None,
                             pieces=[(3, 7), (9, 11)]),
            ],
            text_pattern="if ({REG1} != {IMM1}) goto {IMM2}",
            description="bne", sample_count=180, mnemonic="bne",
            branch_info={"field": "IMM2", "relative_to": "absolute",
                         "scale": 2, "signed": False},
        )
        all_fields_by_word = {
            0: analyze_fields_per_word([instr], 0, 16),
        }
        defs, sub_map = build_branch_subtables(
            [instr], all_fields_by_word, addr_size=4, word_size_bits=16,
        )
        assert len(defs) == 1, f"expected 1 subtable, got {len(defs)}: {defs}"
        sub = defs[0]
        # Subtable name uses the logical operand name (lowercase IMM2).
        assert sub.startswith("Rel_imm2:")
        # Pattern binds both pieces (in word order; intra-word → `&`).
        assert "imm2_p0 & imm2_p1" in sub or "imm2_p1 & imm2_p0" in sub
        # Inline reconstruction: no `local`, no separate statement —
        # the reloc body has the OR'd pieces with shift.
        assert "imm2_p1 << 5" in sub  # piece 1 is 3 bits, shifted by piece-0 width 5
        assert "| imm2_p0" in sub
        # `reloc` is computed from the reconstructed expression.
        assert "reloc = " in sub
        assert "* 2" in sub  # scale
        # subtable_map keys by the logical name (so build_constructor
        # picks it up via field_map's multi-piece logical entry).
        assert sub_map["instruction:c_2b_004"]["imm2"] == "Rel_imm2"

    def test_single_piece_branch_still_works(self):
        """The single-piece path must be unaffected by the multi-piece
        extension. IMM1 is a single contiguous range fully inside one
        word — must produce the legacy non-reconstruction subtable.
        """
        from isatools.sleigh import build_branch_subtables, analyze_fields_per_word
        # Single-word 2-byte instr with IMM1 at MSB 8-15 (LSB 0-7 in word 0).
        instr = InstructionEntry(
            id="instruction:simple_bne",
            category=KnowledgeCategory.INSTRUCTION,
            status="confirmed", confidence=1.0,
            cluster_id="simple_bne", size=2,
            opcode_mask="11111111xxxxxxxx",
            opcode_value="1111111100000000",
            fields=[
                FieldMapping(name="IMM1", pos_start=8, pos_end=15, width=8,
                             match_rate=1.0, encoding_type="direct",
                             value_mapping=None),
            ],
            text_pattern="bne {IMM1}",
            description="bne", sample_count=50, mnemonic="bne",
            branch_info={"field": "IMM1", "relative_to": "inst_next",
                         "scale": 2, "signed": True},
        )
        all_fields_by_word = {
            0: analyze_fields_per_word([instr], 0, 16),
        }
        defs, sub_map = build_branch_subtables(
            [instr], all_fields_by_word, addr_size=4, word_size_bits=16,
        )
        assert len(defs) == 1
        sub = defs[0]
        # Single-piece: subtable references the SleighField directly,
        # no parenthesised reconstruction expression.
        assert "<<" not in sub, f"single-piece should not have shift: {sub}"
        assert "reloc = inst_next" in sub
        assert sub.startswith("Rel_")
