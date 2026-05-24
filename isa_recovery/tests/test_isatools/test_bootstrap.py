"""Tests for isatools.bootstrap — token-column instruction clustering."""

import os

import pytest

from isatools.binary_utils import parse_objdump
from isatools.bootstrap import (
    cluster_instructions,
    compute_token_stats,
    find_discriminating_columns,
    tokenize_minimal,
)
from isatools.models import RawInstruction

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "fixtures")
SYNTHETIC = os.path.join(os.path.dirname(__file__), "..", "..", "..", "integration_tests", "synthetic")
SAMPLE_OBJDUMP = os.path.join(FIXTURES, "sample_objdump.txt")
SYNTH16_ASM = os.path.join(SYNTHETIC, "synth16.asm")


# ── tokenize_minimal ──


class TestTokenizeMinimal:
    def test_mnemonic_style(self):
        assert tokenize_minimal("add r0, r1, r2") == [
            "add", "r0", ",", "r1", ",", "r2",
        ]

    def test_load_bracket_style(self):
        assert tokenize_minimal("ldr r0, [r3, #53]") == [
            "ldr", "r0", ",", "[", "r3", ",", "#", "NUM", "]",
        ]

    def test_assignment_style(self):
        assert tokenize_minimal("r0 = b[r4+0]") == [
            "r0", "=", "b", "[", "r4", "+", "NUM", "]",
        ]

    def test_immediate_load(self):
        assert tokenize_minimal("r1 = 0x4b") == ["r1", "=", "NUM"]

    def test_stack_load(self):
        assert tokenize_minimal("r3 = [sp + 0x4]") == [
            "r3", "=", "[", "sp", "+", "NUM", "]",
        ]

    def test_nop(self):
        assert tokenize_minimal("nop") == ["nop"]

    def test_branch(self):
        assert tokenize_minimal("beq #+9") == ["beq", "#", "+", "NUM"]

    def test_digraph(self):
        assert tokenize_minimal("r0 >> r1") == ["r0", ">>", "r1"]

    def test_empty_string(self):
        assert tokenize_minimal("") == []

    def test_compound_split(self):
        # r4+0 should split into r4, +, NUM
        tokens = tokenize_minimal("r4+0")
        assert "r4" in tokens
        assert "+" in tokens
        assert "NUM" in tokens

    def test_hex_normalizes(self):
        assert tokenize_minimal("0x4b") == ["NUM"]

    def test_hash_separates(self):
        tokens = tokenize_minimal("#53")
        assert tokens == ["#", "NUM"]

    def test_decimal_normalizes(self):
        assert tokenize_minimal("4112") == ["NUM"]

    def test_non_numeric_preserved(self):
        # register-like tokens should NOT be normalized
        assert tokenize_minimal("r0") == ["r0"]
        assert tokenize_minimal("sp") == ["sp"]


# ── find_discriminating_columns ──


class TestFindDiscriminatingColumns:
    def test_mnemonic_column_is_discriminating(self):
        rows = [
            ["add", "r0", ",", "r1", ",", "r2"],
            ["add", "r1", ",", "r3", ",", "r3"],
            ["sub", "r4", ",", "r0", ",", "r2"],
            ["sub", "r5", ",", "r1", ",", "r3"],
            ["and", "r3", ",", "r4", ",", "r6"],
            ["and", "r2", ",", "r5", ",", "r7"],
        ]
        # Simulate token_columns: mnemonics appear only in col 0,
        # registers appear in cols 1, 3, 5
        token_columns = {
            "add": {0}, "sub": {0}, "and": {0},
            "r0": {1, 3, 5}, "r1": {1, 3, 5}, "r2": {1, 3, 5},
            "r3": {1, 3, 5}, "r4": {1, 3, 5}, "r5": {1, 3, 5},
            "r6": {1, 3, 5}, "r7": {1, 3, 5},
            ",": {2, 4},
        }
        disc = find_discriminating_columns(rows, 6, token_columns)
        assert 0 in disc  # mnemonic column
        assert 1 not in disc  # register column
        assert 2 not in disc  # fixed comma

    def test_all_fixed_no_discriminating(self):
        rows = [
            ["nop", "=", "x"],
            ["nop", "=", "y"],
            ["nop", "=", "z"],
        ]
        token_columns = {"nop": {0}, "=": {1}, "x": {2}, "y": {2}, "z": {2}}
        disc = find_discriminating_columns(rows, 3, token_columns)
        # col 0: fixed (1 value)
        # col 1: fixed (1 value)
        # col 2: all-unique (3 values, 3 rows)
        assert disc == []

    def test_empty_rows(self):
        assert find_discriminating_columns([], 3, {}) == []

    def test_single_row(self):
        rows = [["add", "r0", "r1"]]
        token_columns = {"add": {0}, "r0": {1}, "r1": {2}}
        # Single row → all columns have 1 unique value → all fixed
        assert find_discriminating_columns(rows, 3, token_columns) == []


# ── cluster_instructions ──


class TestClusterInstructions:
    def test_basic_clustering(self):
        """Three instruction types should form three clusters."""
        instructions = [
            RawInstruction(address=0x00, raw_bytes=b"\x00\x20", text="add r0, r1, r2", size=2),
            RawInstruction(address=0x02, raw_bytes=b"\x01\x20", text="add r1, r2, r3", size=2),
            RawInstruction(address=0x04, raw_bytes=b"\x10\x20", text="sub r4, r0, r2", size=2),
            RawInstruction(address=0x06, raw_bytes=b"\xA0\x09", text="beq #+9", size=2),
            RawInstruction(address=0x08, raw_bytes=b"\xB0\x04", text="bne #+4", size=2),
        ]
        clusters = cluster_instructions(instructions)
        assert isinstance(clusters, list)
        assert all(isinstance(c, list) for c in clusters)
        # Each cluster item has the required keys
        for cluster in clusters:
            for item in cluster:
                assert "address" in item
                assert "bytes" in item
                assert "text" in item
                assert "bits" in item

    def test_different_sizes_separate(self):
        """2-byte and 4-byte instructions must land in different clusters."""
        instructions = [
            RawInstruction(address=0x00, raw_bytes=b"\x08\x40", text="r0 = b[r0+0]", size=2),
            RawInstruction(address=0x02, raw_bytes=b"\x05\x40", text="r0 = b[r1+0]", size=2),
            RawInstruction(
                address=0x04,
                raw_bytes=b"\xa0\xf3\x10\x00",
                text="r0 = [r3 + 0x10]",
                size=4,
            ),
            RawInstruction(
                address=0x08,
                raw_bytes=b"\x80\xf3\x20\x00",
                text="r0 = [r3 + 0x20]",
                size=4,
            ),
        ]
        clusters = cluster_instructions(instructions)
        # Collect byte sizes per cluster
        for cluster in clusters:
            sizes = {len(bytes.fromhex(item["bytes"])) for item in cluster}
            assert len(sizes) == 1, "Mixed sizes within a cluster"

    def test_deduplication(self):
        """Duplicate bytes should be de-duplicated."""
        instructions = [
            RawInstruction(address=0x00, raw_bytes=b"\x08\x40", text="r0 = b[r0+0]", size=2),
            RawInstruction(address=0x10, raw_bytes=b"\x08\x40", text="r0 = b[r0+0]", size=2),
            RawInstruction(address=0x20, raw_bytes=b"\x08\x40", text="r0 = b[r0+0]", size=2),
        ]
        clusters = cluster_instructions(instructions)
        total = sum(len(c) for c in clusters)
        assert total == 1

    def test_empty_input(self):
        clusters = cluster_instructions([])
        assert clusters == []

    def test_single_instruction(self):
        instructions = [
            RawInstruction(address=0x00, raw_bytes=b"\xF0\x00", text="nop", size=2),
        ]
        clusters = cluster_instructions(instructions)
        assert len(clusters) == 1
        assert len(clusters[0]) == 1
        assert clusters[0][0]["text"] == "nop"

    def test_output_format(self):
        """Verify exact output dict format."""
        instructions = [
            RawInstruction(address=0x1000, raw_bytes=b"\xAB\xCD", text="add r0, r1, r2", size=2),
        ]
        clusters = cluster_instructions(instructions)
        item = clusters[0][0]
        assert item["address"] == 0x1000
        assert item["bytes"] == "abcd"
        assert item["text"] == "add r0, r1, r2"
        assert isinstance(item["bits"], str)
        assert all(c in "01" for c in item["bits"])
        assert len(item["bits"]) == 16  # 2 bytes → 16 bits


# ── Integration with real data ──


class TestClusterSynth16:
    @pytest.fixture()
    def synth16_instructions(self):
        return parse_objdump(SYNTH16_ASM)

    def test_clusters_formed(self, synth16_instructions):
        clusters = cluster_instructions(synth16_instructions)
        assert len(clusters) >= 10  # 15 opcodes, some may merge

    def test_no_mixed_mnemonics_in_cluster(self, synth16_instructions):
        """Each cluster should contain at most 3 distinct mnemonics.

        Perfect would be 1 per cluster. We allow 3 because related opcodes
        (like branch variants beq/bne/b) share the same encoding format
        and correctly cluster together.
        """
        clusters = cluster_instructions(synth16_instructions)
        for cluster in clusters:
            mnemonics = {item["text"].split()[0] for item in cluster}
            assert len(mnemonics) <= 3, (
                f"Cluster has {len(mnemonics)} mnemonics: {mnemonics}"
            )

    def test_all_instructions_present(self, synth16_instructions):
        clusters = cluster_instructions(synth16_instructions)
        cluster_addrs = set()
        for cluster in clusters:
            for item in cluster:
                cluster_addrs.add(item["address"])
        # De-duplicated, so count unique byte patterns not addresses
        unique_bytes = {inst.raw_bytes for inst in synth16_instructions}
        total_clustered = sum(len(c) for c in clusters)
        assert total_clustered == len(unique_bytes)


class TestClusterSampleObjdump:
    @pytest.fixture()
    def sample_instructions(self):
        return parse_objdump(SAMPLE_OBJDUMP)

    def test_clusters_formed(self, sample_instructions):
        clusters = cluster_instructions(sample_instructions)
        assert len(clusters) >= 3

    def test_size_separation(self, sample_instructions):
        """2-byte and 4-byte never share a cluster."""
        clusters = cluster_instructions(sample_instructions)
        for cluster in clusters:
            sizes = {len(bytes.fromhex(item["bytes"])) for item in cluster}
            assert len(sizes) == 1

    def test_all_unique_bytes_present(self, sample_instructions):
        clusters = cluster_instructions(sample_instructions)
        unique_bytes = {inst.raw_bytes for inst in sample_instructions}
        total_clustered = sum(len(c) for c in clusters)
        assert total_clustered == len(unique_bytes)


# ── compute_token_stats ──


class TestComputeTokenStats:
    def test_return_shape(self):
        instructions = [
            RawInstruction(address=0x00, raw_bytes=b"\x00\x20", text="add r0, r1, r2", size=2),
            RawInstruction(address=0x02, raw_bytes=b"\x01\x20", text="add r1, r2, r3", size=2),
            RawInstruction(address=0x04, raw_bytes=b"\x10\x20", text="sub r4, r0, r2", size=2),
        ]
        clusters = cluster_instructions(instructions)
        global_stats, per_cluster = compute_token_stats(clusters)
        assert isinstance(global_stats, dict)
        assert isinstance(per_cluster, list)
        assert len(per_cluster) == len(clusters)

    def test_global_stats_fields(self):
        instructions = [
            RawInstruction(address=0x00, raw_bytes=b"\x00\x20", text="add r0, r1, r2", size=2),
            RawInstruction(address=0x02, raw_bytes=b"\x10\x20", text="sub r4, r0, r2", size=2),
        ]
        clusters = cluster_instructions(instructions)
        global_stats, _ = compute_token_stats(clusters)
        for tok, info in global_stats.items():
            assert "clusters" in info
            assert "column_span" in info
            assert "column_occurrences" in info
            assert isinstance(info["clusters"], int)
            assert isinstance(info["column_span"], int)
            assert isinstance(info["column_occurrences"], dict)

    def test_per_cluster_stats_fields(self):
        instructions = [
            RawInstruction(address=0x00, raw_bytes=b"\x00\x20", text="add r0, r1, r2", size=2),
            RawInstruction(address=0x02, raw_bytes=b"\x10\x20", text="sub r4, r0, r2", size=2),
        ]
        clusters = cluster_instructions(instructions)
        _, per_cluster = compute_token_stats(clusters)
        for stats in per_cluster:
            for tok, info in stats.items():
                assert "column_occurrences" in info
                assert "instruction_count" in info
                assert isinstance(info["instruction_count"], int)

    def test_exclusive_token(self):
        """A mnemonic appearing in only one cluster should have clusters=1."""
        instructions = parse_objdump(SYNTH16_ASM)
        clusters = cluster_instructions(instructions)
        global_stats, _ = compute_token_stats(clusters)
        # "ldr" and "str" are exclusive to their own clusters
        assert global_stats["ldr"]["clusters"] == 1
        assert global_stats["str"]["clusters"] == 1

    def test_shared_token(self):
        """Registers should appear in multiple clusters."""
        instructions = [
            RawInstruction(address=0x00, raw_bytes=b"\x00\x20", text="add r0, r1, r2", size=2),
            RawInstruction(address=0x02, raw_bytes=b"\x01\x20", text="add r1, r2, r3", size=2),
            RawInstruction(address=0x04, raw_bytes=b"\x10\x20", text="sub r0, r1, r2", size=2),
            RawInstruction(address=0x06, raw_bytes=b"\x11\x20", text="sub r1, r2, r3", size=2),
        ]
        clusters = cluster_instructions(instructions)
        global_stats, _ = compute_token_stats(clusters)
        # r0 appears in both add and sub clusters
        if len(clusters) > 1:
            assert global_stats["r0"]["clusters"] >= 2

    def test_column_span(self):
        """Registers should have higher column_span than mnemonics."""
        instructions = [
            RawInstruction(address=0x00, raw_bytes=b"\x00\x20", text="add r0, r1, r2", size=2),
            RawInstruction(address=0x02, raw_bytes=b"\x01\x20", text="add r2, r0, r1", size=2),
        ]
        clusters = cluster_instructions(instructions)
        global_stats, _ = compute_token_stats(clusters)
        assert global_stats["add"]["column_span"] == 1  # always col 0
        assert global_stats["r0"]["column_span"] >= 2  # appears in multiple cols

    def test_instruction_count(self):
        """instruction_count should reflect how many instructions contain the token."""
        instructions = [
            RawInstruction(address=0x00, raw_bytes=b"\x00\x20", text="add r0, r1, r2", size=2),
            RawInstruction(address=0x02, raw_bytes=b"\x01\x20", text="add r1, r2, r3", size=2),
            RawInstruction(address=0x04, raw_bytes=b"\x02\x20", text="add r3, r4, r5", size=2),
        ]
        clusters = cluster_instructions(instructions)
        _, per_cluster = compute_token_stats(clusters)
        # All in one cluster, "add" appears in all 3
        for stats in per_cluster:
            if "add" in stats:
                assert stats["add"]["instruction_count"] == 3

    def test_empty_clusters(self):
        global_stats, per_cluster = compute_token_stats([])
        assert global_stats == {}
        assert per_cluster == []

    def test_synth16(self):
        instructions = parse_objdump(SYNTH16_ASM)
        clusters = cluster_instructions(instructions)
        global_stats, per_cluster = compute_token_stats(clusters)
        # Mnemonics should have column_span=1
        for mne in ["add", "sub", "beq", "ldr", "str"]:
            if mne in global_stats:
                assert global_stats[mne]["column_span"] == 1
        # Registers should have column_span > 1
        for reg in ["r0", "r1", "r2", "r3"]:
            if reg in global_stats:
                assert global_stats[reg]["column_span"] > 1
