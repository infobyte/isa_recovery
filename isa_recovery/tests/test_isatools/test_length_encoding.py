"""Tests for length-encoding discovery."""

from __future__ import annotations

import pytest

from isatools.models import RawInstruction
from isatools.length_encoding import (
    LengthEncoding,
    SizeRule,
    WordConstraint,
    discover_length_encoding,
    discover_size_rules,
    discover_word_size,
    predict_size,
    validate_encoding,
    _bits_universal_in_size,
    _constraint_matches,
    _rule_matches,
    _word_at,
)


def _inst(address: int, raw: bytes, text: str = "stub") -> RawInstruction:
    return RawInstruction(address=address, raw_bytes=raw, text=text, size=len(raw))


def _single(word_offset: int, mask: int, value: int, size: int) -> SizeRule:
    """Convenience: SizeRule with a single WordConstraint."""
    return SizeRule(constraints=(WordConstraint(word_offset, mask, value),), size=size)


def _default(size: int) -> SizeRule:
    """Convenience: default fallback rule (no constraints)."""
    return SizeRule(constraints=(), size=size)


class TestWordConstraint:
    def test_construction(self):
        c = WordConstraint(word_offset=0, mask=0xff00, value=0xff00)
        assert c.word_offset == 0
        assert c.mask == 0xff00
        assert c.value == 0xff00

    def test_invalid_word_offset(self):
        with pytest.raises(ValueError, match="word_offset"):
            WordConstraint(word_offset=-1, mask=0, value=0)

    def test_value_outside_mask(self):
        with pytest.raises(ValueError, match="value"):
            WordConstraint(word_offset=0, mask=0x00ff, value=0xff00)


class TestSizeRule:
    def test_single_constraint(self):
        r = _single(0, 0xff00, 0xff00, 6)
        assert r.size == 6
        assert len(r.constraints) == 1
        assert r.highest_word_offset == 0
        assert r.total_mask_popcount == 8

    def test_multi_constraint(self):
        r = SizeRule(
            constraints=(
                WordConstraint(0, 0xff, 0xc0),
                WordConstraint(1, 0xc0, 0xc0),
            ),
            size=3,
        )
        assert r.highest_word_offset == 1
        assert r.total_mask_popcount == 8 + 2  # 0xff + 0xc0

    def test_default_rule(self):
        r = _default(2)
        assert r.is_default()
        assert r.highest_word_offset == 0  # vacuous


class TestRuleMatches:
    def test_single_constraint_le(self):
        r = _single(0, 0xff00, 0xff00, 6)
        # bytes [0x12, 0xff] in LE → word = 0xff12; word & 0xff00 == 0xff00
        assert _rule_matches(r, b"\x12\xff\xab\xcd", word_size=2, endianness="little")
        assert not _rule_matches(r, b"\xff\x12", word_size=2, endianness="little")

    def test_be_endianness(self):
        r = _single(0, 0xff00, 0xff00, 6)
        # bytes [0xff, 0x12] in BE → word = 0xff12 ✓
        assert _rule_matches(r, b"\xff\x12\xab\xcd", word_size=2, endianness="big")

    def test_default_always_matches(self):
        r = _default(2)
        assert _rule_matches(r, b"\x00\x00", word_size=2, endianness="little")
        assert _rule_matches(r, b"", word_size=2, endianness="little")

    def test_multi_constraint_and_semantics(self):
        # Rule: word[0] == 0xc0?? AND word[1] & 0xc0 == 0xc0  →  size 3
        r = SizeRule(
            constraints=(
                WordConstraint(0, 0xff, 0xc0),
                WordConstraint(1, 0xc0, 0xc0),
            ),
            size=3,
        )
        # bytes [0xc0, ?, 0xc0] (1 byte words, BE here for clarity):
        # word 0 = 0xc0, word 1 = anything-with-top-2-set, word 2...
        # Use word_size=1, endianness either since single-byte.
        assert _rule_matches(r, b"\xc0\xff\x00", word_size=1, endianness="little")
        # word[0] != 0xc0 → fails
        assert not _rule_matches(r, b"\x80\xff\x00", word_size=1, endianness="little")
        # word[1] & 0xc0 != 0xc0 → fails
        assert not _rule_matches(r, b"\xc0\x3f\x00", word_size=1, endianness="little")

    def test_word_out_of_range_fails(self):
        r = _single(2, 0xff, 0xff, 6)
        # only 4 bytes, word_size=2 → word 2 starts at byte 4, OOR
        assert not _rule_matches(r, b"\x12\x34\x56\x78", word_size=2, endianness="little")


class TestWordAt:
    def test_le_extraction(self):
        assert _word_at(b"\xbf\xea\xe1\xfe", 0, 2, "little") == 0xeabf
        assert _word_at(b"\xbf\xea\xe1\xfe", 1, 2, "little") == 0xfee1

    def test_be_extraction(self):
        assert _word_at(b"\x12\x34", 0, 2, "big") == 0x1234

    def test_out_of_range(self):
        assert _word_at(b"\x12\x34", 1, 2, "little") is None
        assert _word_at(b"\x12", 0, 2, "little") is None


class TestBitsUniversalInSize:
    def test_single_value(self):
        assert _bits_universal_in_size({0xab}, width_bits=8) == (0xff, 0xab)

    def test_pi32v2_4byte_byte1_values(self):
        values = {0xe0, 0xe1, 0xe4, 0xe5, 0xe8, 0xe9, 0xea, 0xeb,
                  0xec, 0xed, 0xee, 0xef, 0xf0, 0xf1, 0xf4, 0xf5,
                  0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe}
        mask, value = _bits_universal_in_size(values, width_bits=8)
        assert mask == 0xe0
        assert value == 0xe0

    def test_word_level_values(self):
        values = {0xff00, 0xff01, 0xff7f, 0xffaa}
        mask, value = _bits_universal_in_size(values, width_bits=16)
        assert mask == 0xff00
        assert value == 0xff00


class TestDiscoverWordSize:
    def test_pi32v2_sizes(self):
        insts = (
            [_inst(0, b"\x00\x00") for _ in range(100)]
            + [_inst(0, b"\x00\x00\x00\x00") for _ in range(100)]
            + [_inst(0, b"\x00\x00\x00\x00\x00\x00") for _ in range(100)]
        )
        assert discover_word_size(insts) == 2

    def test_byte_unit(self):
        insts = (
            [_inst(0, b"\x00") for _ in range(100)]
            + [_inst(0, b"\x00\x00") for _ in range(100)]
            + [_inst(0, b"\x00\x00\x00") for _ in range(100)]
        )
        assert discover_word_size(insts) == 1

    def test_fixed_width(self):
        insts = [_inst(0, b"\x00\x00\x00\x00") for _ in range(100)]
        assert discover_word_size(insts) == 4

    def test_gcd_disagrees_with_min_diff(self):
        insts = (
            [_inst(0, b"\x00" * 4) for _ in range(100)]
            + [_inst(0, b"\x00" * 6) for _ in range(100)]
            + [_inst(0, b"\x00" * 10) for _ in range(100)]
        )
        assert discover_word_size(insts) == 2

    def test_filters_noisy_sizes(self):
        many = [_inst(0, b"\x00" * 4) for _ in range(10000)]
        noisy = [_inst(0, b"\x00" * 3)]
        assert discover_word_size(many + noisy, min_sample_ratio=0.01) == 4


class TestDiscoverSizeRules:
    def test_fixed_width(self):
        insts = [_inst(0, b"\x12\x34\x56\x78")] * 5
        rules = discover_size_rules(insts, word_size=4, endianness="little")
        assert len(rules) == 1
        assert rules[0].size == 4
        assert rules[0].is_default()

    def test_pi32v2_shape(self):
        insts = []
        # 2-byte: byte 1 in 0x00..0xdf, byte 0 varies
        for i in range(50):
            insts.append(_inst(i, bytes([i % 256, i % 0xe0])))
        # 4-byte: byte 1 in {0xe0, 0xe1, 0xea, 0xfe}, byte 0 varies
        for i in range(50):
            byte1 = [0xe0, 0xe1, 0xea, 0xfe][i % 4]
            insts.append(_inst(100 + i, bytes([(i + 7) % 256, byte1, 0x12, i % 256])))
        # 6-byte: byte 1 = 0xff, byte 0 varies
        for i in range(20):
            insts.append(
                _inst(200 + i, bytes([(i + 13) % 256, 0xff, 0x12, 0x34, 0x56, i % 256]))
            )

        rules = discover_size_rules(insts, word_size=2, endianness="little")
        # Apply rules: every instruction must classify correctly.
        for inst in insts:
            matched = False
            for rule in rules:
                if _rule_matches(rule, inst.raw_bytes, 2, "little"):
                    assert rule.size == inst.size, (
                        f"rule for size={rule.size} mis-classified bytes={inst.raw_bytes.hex()}"
                    )
                    matched = True
                    break
            assert matched, f"no rule matched {inst.raw_bytes.hex()}"
        # Specific rule (size=6) must come before general rule (size=4).
        size6_idx = next((i for i, r in enumerate(rules) if r.size == 6), None)
        size4_idx = next((i for i, r in enumerate(rules) if r.size == 4), None)
        assert size6_idx is not None and size4_idx is not None
        assert size6_idx < size4_idx

    def test_word_count_ordering(self):
        """Rules examining fewer words must come before rules examining more.

        Architecture: word_size=1 byte (so each byte is one word).
          Size 1: word[0] == 0xc3              (matches single byte 0xc3)
          Size 2: word[0] == 0xc4 (any second byte)
        """
        insts = []
        for i in range(20):
            insts.append(_inst(i, bytes([0xc3])))           # size 1
        for i in range(20):
            insts.append(_inst(100 + i, bytes([0xc4, i & 0xff])))  # size 2
        rules = discover_size_rules(insts, word_size=1, endianness="little")
        # All rules in this test happen to involve only word 0,
        # but verify the ordering invariant: highest_word_offset is monotonic.
        prev_word = 0
        for r in rules:
            assert r.highest_word_offset >= prev_word
            prev_word = r.highest_word_offset

    def test_cross_byte_discriminator(self):
        """A discriminator that spans byte boundaries within a single word."""
        insts = []
        for i in range(40):
            byte0 = (i << 1) & 0xfe
            byte1 = ((i * 3) << 1) & 0xfe
            insts.append(_inst(i, bytes([byte0, byte1])))
        for i in range(40):
            byte0 = ((i << 1) | 0x01) & 0xff
            byte1 = (((i * 3) << 1) | 0x01) & 0xff
            insts.append(_inst(100 + i, bytes([byte0, byte1, 0x42, 0x42])))
        rules = discover_size_rules(insts, word_size=2, endianness="little")
        for inst in insts:
            matched = False
            for r in rules:
                if _rule_matches(r, inst.raw_bytes, 2, "little"):
                    assert r.size == inst.size
                    matched = True
                    break
            assert matched

    def test_specific_before_general_within_word(self):
        """Specific rule must precede less-specific overlapping rule."""
        insts = []
        for i in range(20):
            insts.append(_inst(i, bytes([i, 0xff, 0, 0])))   # size 4
        for i in range(20):
            insts.append(_inst(100 + i, bytes([i, 0xf0])))    # size 2
        rules = discover_size_rules(insts, word_size=2, endianness="little")
        for inst in insts:
            for r in rules:
                if _rule_matches(r, inst.raw_bytes, 2, "little"):
                    assert r.size == inst.size
                    break

    def test_no_discriminator(self):
        insts = [_inst(i, b"\x00\x00") for i in range(10)] + [
            _inst(100 + i, b"\x00\x00\x00\x00") for i in range(20)
        ]
        rules = discover_size_rules(insts, word_size=2, endianness="little")
        # At minimum a fallback rule must be present.
        assert any(r.is_default() for r in rules)

    def test_default_picks_smallest_uncovered(self):
        """When no rule discriminates, the default falls back to the smallest size."""
        # Two sizes, both with the same byte pattern → no discriminator possible.
        # Even with way more 4-byte instructions than 2-byte, default should pick 2.
        insts = [_inst(i, b"\x00\x00") for i in range(5)] + [
            _inst(100 + i, b"\x00\x00\x00\x00") for i in range(50)
        ]
        rules = discover_size_rules(insts, word_size=2, endianness="little")
        default_rules = [r for r in rules if r.is_default()]
        assert len(default_rules) == 1
        # Smallest uncovered size = 2 (despite size 4 having more samples)
        assert default_rules[0].size == 2

    def test_multiple_uncovered_sizes(self):
        """When multiple sizes lack discriminators, default = smallest of them."""
        # Three sizes, none have discriminating bits. All fall to default.
        insts = (
            [_inst(i, b"\x00\x00") for i in range(5)]
            + [_inst(100 + i, b"\x00\x00\x00\x00") for i in range(5)]
            + [_inst(200 + i, b"\x00\x00\x00\x00\x00\x00") for i in range(5)]
        )
        rules = discover_size_rules(insts, word_size=2, endianness="little")
        # Only one default rule, picks size 2 (smallest).
        defaults = [r for r in rules if r.is_default()]
        assert len(defaults) == 1
        assert defaults[0].size == 2

    def test_partial_discovery_default_smallest(self):
        """If only some sizes have discoverable rules, the others (regardless
        of how many) collapse into one default for the smallest uncovered."""
        insts = []
        # Size 6: byte 1 = 0xff (discoverable)
        for i in range(20):
            insts.append(_inst(i, bytes([i % 256, 0xff, 0, 0, 0, 0])))
        # Size 4: NO discriminating bits (byte 1 in same range as size 2)
        for i in range(20):
            insts.append(_inst(100 + i, bytes([i % 256, i % 0xe0, 0, 0])))
        # Size 2: also no discriminating bits
        for i in range(20):
            insts.append(_inst(200 + i, bytes([i % 256, i % 0xe0])))
        rules = discover_size_rules(insts, word_size=2, endianness="little")
        # Size 6 should have a specific rule.
        size6_rules = [r for r in rules if r.size == 6 and not r.is_default()]
        assert len(size6_rules) == 1
        # Default catches sizes 2 and 4 — picks smallest = 2.
        defaults = [r for r in rules if r.is_default()]
        assert len(defaults) == 1
        assert defaults[0].size == 2


class TestPredictSize:
    def test_first_match_wins(self):
        # pi32v2-style: most specific (size 6) first
        rules = (
            _single(0, 0xff00, 0xff00, 6),
            _single(0, 0xe000, 0xe000, 4),
            _default(2),
        )
        encoding = LengthEncoding(2, "little", (2, 4, 6), rules, 1.0)
        assert predict_size(b"\x12\xff\x00\x00\x00\x00", encoding) == 6
        assert predict_size(b"\xab\xea\x00\x00", encoding) == 4
        assert predict_size(b"\x55\x10", encoding) == 2

    def test_multi_constraint_rule(self):
        # word[0] = 0xc0 AND word[1] & 0xc0 = 0xc0 → size 3
        rules = (
            SizeRule(
                constraints=(
                    WordConstraint(0, 0xff, 0xc0),
                    WordConstraint(1, 0xc0, 0xc0),
                ),
                size=3,
            ),
            _default(1),
        )
        encoding = LengthEncoding(1, "little", (1, 3), rules, 1.0)
        assert predict_size(b"\xc0\xff\xab", encoding) == 3
        assert predict_size(b"\xc0\x3f\xab", encoding) == 1  # second constraint fails


class TestDiscoverLengthEncodingEndToEnd:
    def test_pi32v2_shape(self):
        insts = []
        for i in range(100):
            insts.append(_inst(i, bytes([i % 256, i % 0xe0])))
        for i in range(100):
            byte1 = 0xe0 + (i % 0x1f)
            insts.append(_inst(100 + i, bytes([0x55, byte1, 0x12, i % 256])))
        for i in range(50):
            insts.append(
                _inst(200 + i, bytes([0x00, 0xff, 0x12, 0x34, 0x56, i % 256]))
            )
        encoding = discover_length_encoding(insts, endianness="little")
        assert encoding.word_size == 2
        assert encoding.endianness == "little"
        assert encoding.observed_sizes == (2, 4, 6)
        assert encoding.confidence == 1.0
        # Ordering invariant: highest_word_offset is non-decreasing.
        prev = 0
        for r in encoding.rules:
            assert r.highest_word_offset >= prev
            prev = r.highest_word_offset

    def test_fixed_width(self):
        insts = [_inst(i, bytes([i & 0xff, 0, 0, 0])) for i in range(100)]
        encoding = discover_length_encoding(insts, endianness="little")
        assert encoding.word_size == 4
        assert encoding.observed_sizes == (4,)
        assert encoding.confidence == 1.0
        assert len(encoding.rules) == 1
        assert encoding.rules[0].is_default()


class TestValidateEncoding:
    def test_perfect(self):
        rules = (_default(2),)
        encoding = LengthEncoding(2, "little", (2,), rules, 1.0)
        insts = [_inst(i, b"\x00\x00") for i in range(10)]
        correct, wrong = validate_encoding(insts, encoding)
        assert correct == 10
        assert wrong == 0

    def test_misclassification(self):
        rules = (_default(2),)
        encoding = LengthEncoding(2, "little", (2, 4), rules, 1.0)
        insts = [_inst(0, b"\x00\x00"), _inst(2, b"\x00\x00\x00\x00")]
        correct, wrong = validate_encoding(insts, encoding)
        assert correct == 1
        assert wrong == 1
