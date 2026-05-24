"""Tests for the cluster sub-split pass."""

from __future__ import annotations

import pytest

from agents.models import Cluster, ClusterMember, ClusterStatus
from isatools.cluster_subsplit import (
    SubSplitConfig,
    _approach1_variable_rule_bits,
    _approach2_variable_opcode_bits,
    _contiguous_runs,
    _dedup_by_mask,
    _hw0_offset,
    _hw0_to_full_position,
    _keep_contiguous_only,
    _split_cluster,
    compute_free_bits_per_size,
    compute_statistical_opcode_region,
    subsplit_clusters,
)
from isatools.length_encoding import (
    LengthEncoding,
    SizeRule,
    WordConstraint,
)


# ────────────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────────────


def _member(address: int, bits: str, text: str = "stub") -> ClusterMember:
    """Construct a member from a bit string; raw_bytes are unused by the
    sub-split logic so we synthesise zeros."""
    n_bytes = len(bits) // 8
    return ClusterMember(
        address=address,
        raw_bytes=b"\x00" * n_bytes,
        text=text,
        bits=bits,
        tokens=[],
    )


def _cluster(
    cid: str,
    size: int,
    bit_mask: str,
    members: list[ClusterMember],
    type_pattern: tuple[str, ...] = ("WORD",),
) -> Cluster:
    return Cluster(
        id=cid,
        size=size,
        type_pattern=type_pattern,
        bit_mask=bit_mask,
        member_count=len(members),
        members=members,
        status=ClusterStatus.PENDING,
    )


def _pi32v2_length_encoding() -> LengthEncoding:
    """The actual length-encoding rules pi32v2 produced (validated on
    full firmware): word_size=2, three rules.
    """
    return LengthEncoding(
        word_size=2,
        endianness="little",
        observed_sizes=(2, 4, 6),
        rules=(
            SizeRule(
                constraints=(WordConstraint(0, 0xFF10, 0xFF00),),
                size=6,
            ),
            SizeRule(
                constraints=(WordConstraint(0, 0xE000, 0xE000),),
                size=4,
            ),
            SizeRule(constraints=(), size=2),
        ),
        confidence=1.0,
        n_examined=100,
    )


def _fixed_width_encoding(size: int = 4, endianness: str = "big") -> LengthEncoding:
    """Trivial fixed-width encoding (one default rule)."""
    return LengthEncoding(
        word_size=size,
        endianness=endianness,
        observed_sizes=(size,),
        rules=(SizeRule(constraints=(), size=size),),
        confidence=1.0,
        n_examined=100,
    )


# ────────────────────────────────────────────────────────────────────────
# Pure helpers
# ────────────────────────────────────────────────────────────────────────


class TestContiguousRuns:
    def test_empty(self):
        assert _contiguous_runs([]) == []

    def test_singleton(self):
        assert _contiguous_runs([3]) == [[3]]

    def test_full_contiguous(self):
        assert _contiguous_runs([0, 1, 2, 3]) == [[0, 1, 2, 3]]

    def test_gapped(self):
        assert _contiguous_runs([0, 1, 5, 6, 9]) == [[0, 1], [5, 6], [9]]

    def test_input_unsorted(self):
        # Helper should sort input.
        assert _contiguous_runs([5, 0, 6, 1]) == [[0, 1], [5, 6]]


class TestKeepContiguous:
    def test_drops_singletons(self):
        assert _keep_contiguous_only([0, 1, 5, 8, 9]) == [0, 1, 8, 9]

    def test_min_run_3(self):
        assert _keep_contiguous_only([0, 1, 2, 5, 6], min_run_len=3) == [0, 1, 2]

    def test_keeps_all_when_contiguous(self):
        assert _keep_contiguous_only([2, 3, 4, 5]) == [2, 3, 4, 5]


class TestHw0Mapping:
    def test_offset_variable_length(self):
        # pi32v2: word_size=2 → halfword 0 lives at the tail in LE.
        assert _hw0_offset(2, 2) == 0
        assert _hw0_offset(4, 2) == 16
        assert _hw0_offset(6, 2) == 32

    def test_offset_fixed_width(self):
        # MIPS: word_size=4, size=4 → halfword 0 is the whole instruction.
        assert _hw0_offset(4, 4) == 0

    def test_full_position(self):
        # hw0 position 3 of a 4-byte pi32v2 cluster = full position 19.
        assert _hw0_to_full_position(3, 4, 2) == 19
        assert _hw0_to_full_position(0, 2, 2) == 0


# ────────────────────────────────────────────────────────────────────────
# Approach 1: free rule bits per size
# ────────────────────────────────────────────────────────────────────────


class TestFreeRuleBits:
    def test_pi32v2_contiguous_only(self):
        free = compute_free_bits_per_size(_pi32v2_length_encoding(), contiguous_only=True)
        # Size 2 (default fallback): all of bits 0-7 can vary (bit 11
        # dropped as isolated singleton).
        assert free[2] == [0, 1, 2, 3, 4, 5, 6, 7]
        # Size 4 (top 3 bits pinned to 111): bits 3-7 free.
        assert free[4] == [3, 4, 5, 6, 7]
        # Size 6 (all rule bits pinned): no free bits.
        assert free[6] == []

    def test_pi32v2_with_singletons(self):
        free = compute_free_bits_per_size(_pi32v2_length_encoding(), contiguous_only=False)
        # Without singleton-drop, bit 11 reappears for sizes 2 and 4.
        assert free[2] == [0, 1, 2, 3, 4, 5, 6, 7, 11]
        assert free[4] == [3, 4, 5, 6, 7, 11]
        assert free[6] == []

    def test_fixed_width(self):
        free = compute_free_bits_per_size(_fixed_width_encoding(4))
        # No rule bits anywhere → nothing free.
        assert free == {4: []}


# ────────────────────────────────────────────────────────────────────────
# Approach 2: statistical opcode region
# ────────────────────────────────────────────────────────────────────────


class TestStatisticalRegion:
    def test_single_cluster(self):
        clusters = [_cluster("c1", 2, "0011xxxxxxxxxxxx", [_member(0, "0011000000000000")])]
        region = compute_statistical_opcode_region(clusters, 2, 0.8, contiguous_only=True)
        assert region == [0, 1, 2, 3]

    def test_threshold_filters_low_fixedness(self):
        # 3 clusters: bit 0 fixed in all 3 (100%), bit 5 fixed in 1 (33%).
        clusters = [
            _cluster("c1", 2, "00xxxxxxxxxxxxxx", [_member(0, "0000000000000000")]),
            _cluster("c2", 2, "01xxxxxxxxxxxxxx", [_member(1, "0100000000000000")]),
            _cluster("c3", 2, "0010xxxxxxxxxxxx", [_member(2, "0010000000000000")]),
        ]
        # threshold 0.8 → only positions fixed in ≥ 2.4 of 3 clusters = 3/3 = bits 0 and 1
        region = compute_statistical_opcode_region(clusters, 2, 0.8, contiguous_only=False)
        assert 0 in region
        assert 1 in region
        # Bit 2 fixed in c1 (no, wait bit 2 of c1 is x) — actually 0 only in c3
        # so it's fixed in 1/3 = 33% < 80% → excluded
        assert 2 not in region

    def test_contiguous_only_drops_singletons(self):
        # Two clusters, both fixing bits 0,1,2 and bit 7 (isolated).
        clusters = [
            _cluster("c1", 2, "001xxxxx0xxxxxxx", [_member(0, "0010000000000000")]),
            _cluster("c2", 2, "001xxxxx0xxxxxxx", [_member(1, "0010000000000000")]),
        ]
        region = compute_statistical_opcode_region(clusters, 2, 0.8, contiguous_only=True)
        # Bits 0,1,2 (run of 3) keep; bit 8 is an isolated singleton → drop.
        assert 0 in region and 1 in region and 2 in region
        assert 8 not in region

    def test_empty_size_class(self):
        clusters = [_cluster("c1", 2, "xxxxxxxxxxxxxxxx", [_member(0, "0" * 16)])]
        assert compute_statistical_opcode_region(clusters, 4, 0.8) == []


# ────────────────────────────────────────────────────────────────────────
# Per-cluster prediction
# ────────────────────────────────────────────────────────────────────────


class TestApproach1Prediction:
    def test_no_variable_rule_bits(self):
        # 2B cluster, top 3 bits fixed → bits 0-2 not in variable set
        cluster = _cluster("c", 2, "010xxxxx0xxx0xxx", [_member(0, "0100000000000000")])
        free = {2: [0, 1, 2, 3, 4, 5, 6, 7]}
        bits = _approach1_variable_rule_bits(cluster, free, word_size=2)
        # Only bits 3..7 are 'x' AND free → split candidates
        assert bits == [3, 4, 5, 6, 7]

    def test_no_free_bits(self):
        cluster = _cluster("c", 6, "xxxxxxxxxxxxxxxx" * 3, [_member(0, "0" * 48)])
        assert _approach1_variable_rule_bits(cluster, {6: []}, 2) == []


class TestApproach2Prediction:
    def test_full_mask_positions(self):
        cluster = _cluster(
            "c", 4, "xxxxxxxxxxxxxxxx" + "111010101xxxxxxx",
            [_member(0, "0" * 32)],
        )
        region = [16, 17, 18, 19, 20, 21, 22, 23, 24]
        bits = _approach2_variable_opcode_bits(cluster, region, exclude=None)
        # Position 16-24 in mask: 1110101 01 x — only position 25 'x' but we asked up to 24
        # Mask pos 16='1', 17='1', 18='1', 19='0', 20='1', 21='0', 22='1', 23='0', 24='1'
        # All fixed in [16..24] → no variables in region.
        assert bits == []

    def test_excludes_overlap(self):
        cluster = _cluster("c", 2, "00xxxxxxxxxxxxxx", [_member(0, "0" * 16)])
        region = [0, 1, 2]
        bits = _approach2_variable_opcode_bits(cluster, region, exclude=[2])
        # Mask pos 0='0' fixed, 1='0' fixed, 2='x' but excluded → empty
        assert bits == []


# ────────────────────────────────────────────────────────────────────────
# Splitting
# ────────────────────────────────────────────────────────────────────────


class TestSplitCluster:
    def test_no_split_positions(self):
        cluster = _cluster("c", 2, "xxxxxxxxxxxxxxxx", [_member(0, "0" * 16)])
        assert _split_cluster(cluster, []) == [cluster]

    def test_single_value_tightens_mask(self):
        # All members have bit 5 = '1' → no split, but mask should be tightened.
        cluster = _cluster(
            "c",
            2,
            "xxxxxxxxxxxxxxxx",
            [_member(0, "00000100000000" + "00"), _member(1, "11111111111111" + "00")],
        )
        leaves = _split_cluster(cluster, [5])
        assert len(leaves) == 1
        assert leaves[0].bit_mask[5] == "1"
        assert leaves[0].id == "c"

    def test_real_split_two_way(self):
        cluster = _cluster(
            "c",
            2,
            "xxxxxxxxxxxxxxxx",
            [
                _member(0, "0000000000000000"),
                _member(1, "0000010000000000"),  # bit 5 = '1'
                _member(2, "0000000000000000"),
            ],
        )
        leaves = _split_cluster(cluster, [5])
        assert len(leaves) == 2
        # One leaf has 2 members (bit 5 = '0'), the other has 1.
        sizes = sorted(l.member_count for l in leaves)
        assert sizes == [1, 2]
        ids = sorted(l.id for l in leaves)
        assert ids == ["c_b5v0", "c_b5v1"]

    def test_multibit_split(self):
        cluster = _cluster(
            "c",
            2,
            "xxxxxxxxxxxxxxxx",
            [
                _member(0, "0000000000000000"),  # b0=0 b1=0
                _member(1, "0100000000000000"),  # b0=0 b1=1
                _member(2, "1000000000000000"),  # b0=1 b1=0
            ],
        )
        leaves = _split_cluster(cluster, [0, 1])
        assert len(leaves) == 3
        ids = {l.id for l in leaves}
        assert "c_b0v0_b1v0" in ids
        assert "c_b0v0_b1v1" in ids
        assert "c_b0v1_b1v0" in ids


# ────────────────────────────────────────────────────────────────────────
# Dedup
# ────────────────────────────────────────────────────────────────────────


class TestDedup:
    def test_no_duplicates(self):
        clusters = [
            _cluster("c1", 2, "0xxxxxxxxxxxxxxx", [_member(0, "0" * 16)]),
            _cluster("c2", 2, "1xxxxxxxxxxxxxxx", [_member(1, "1" + "0" * 15)]),
        ]
        merged, log = _dedup_by_mask(clusters)
        assert len(merged) == 2
        assert log == []

    def test_two_way_merge(self):
        m0 = _member(0, "00" + "0" * 14)
        m1 = _member(1, "00" + "1" * 14)
        clusters = [
            _cluster("c1", 2, "00xxxxxxxxxxxxxx", [m0]),
            _cluster("c2", 2, "00xxxxxxxxxxxxxx", [m1]),
        ]
        merged, log = _dedup_by_mask(clusters)
        assert len(merged) == 1
        # Canonical id is c1 (first seen). Members from c2 are appended.
        assert merged[0].id == "c1"
        assert merged[0].member_count == 2
        assert len(log) == 1
        assert log[0].canonical_id == "c1"
        assert log[0].merged_ids == ["c2"]


# ────────────────────────────────────────────────────────────────────────
# Top-level
# ────────────────────────────────────────────────────────────────────────


class TestSubsplitTopLevel:
    def test_disabled_passes_through(self):
        clusters = [_cluster("c", 4, "x" * 32, [_member(0, "0" * 32)])]
        result, report = subsplit_clusters(
            clusters, _fixed_width_encoding(4), SubSplitConfig(enabled=False)
        )
        assert result == clusters
        assert report.input_cluster_count == 1
        assert report.output_cluster_count == 1

    def test_fixed_width_with_gate_no_explosion(self):
        # MIPS-style fixed-width: many "well-formed" clusters fix the top
        # 6 bits (primary opcode), plus one catch-all where everything is
        # variable. Approach 2's statistical region should pick up [0..5]
        # because >80% of clusters fix those positions. The catch-all,
        # split on [0..5], would produce many leaves — so the gate should
        # preserve it.
        clusters: list[Cluster] = []
        # 10 well-formed clusters, each fixes top 6 bits.
        for i in range(10):
            prefix = format(i, "06b")
            mask = prefix + "x" * 26
            members = [_member(i, prefix + "0" * 26)]
            clusters.append(_cluster(f"c_4b_{i:03d}", 4, mask, members))
        # The catch-all: top 6 bits variable, 64 members spanning all
        # primary opcodes so the split would produce > 4 leaves.
        catchall_members = [
            _member(i, format(i, "06b") + "0" * 26) for i in range(64)
        ]
        catchall = _cluster("c_4b_999", 4, "x" * 32, catchall_members)
        clusters.append(catchall)

        result, report = subsplit_clusters(
            clusters, _fixed_width_encoding(4), SubSplitConfig()
        )
        # Statistical region should be [0..5].
        assert report.statistical_opcode_regions[4] == [0, 1, 2, 3, 4, 5]
        # Catch-all should be gated (it would split into > 4 leaves).
        gated_ids = [d.cluster_id for d in report.decisions if d.gated_by_max_leaves]
        assert "c_4b_999" in gated_ids
        # The well-formed clusters pass through unchanged.
        assert len(result) == 11

    def test_pi32v2_real_split(self):
        # Synthetic 4B pi32v2 cluster where hw0 bits 5,6,7 (full positions
        # 21,22,23) take two distinct values across members. Approach 1
        # should flag those positions because they're rule-free for size 4
        # and variable in the cluster.
        encoding = _pi32v2_length_encoding()
        members = []
        for i in range(8):
            # Halfword 0 layout (16 bits, MSB-first):
            #   bits 0-2 = "111" (size-4 discriminator)
            #   bits 3-4 = "00"  (fixed)
            #   bits 5-7 = "010" for i<4, "011" for i>=4 (variability)
            #   bits 8-15 = "00000000" (fixed)
            b57 = "010" if i < 4 else "011"
            hw0 = "111" + "00" + b57 + "00000000"
            assert len(hw0) == 16
            # Word-1 (bits 0-15 of the LE bit string) — keep fixed so the
            # cluster's variability lives in hw0 only.
            word1 = "0" * 16
            full_bits = word1 + hw0
            members.append(_member(i, full_bits))
        # Build the cluster mask from the actual member values.
        width = 32
        mask_chars = []
        for pos in range(width):
            vals = {m.bits[pos] for m in members}
            mask_chars.append(vals.pop() if len(vals) == 1 else "x")
        mask = "".join(mask_chars)
        cluster = _cluster("c_4b_test", 4, mask, members)

        result, report = subsplit_clusters([cluster], encoding, SubSplitConfig())

        assert len(result) == 2
        for leaf in result:
            assert leaf.id.startswith("c_4b_test_")
        decision = report.decisions[0]
        # hw0 positions 5,6,7 are rule-free for size 4 and variable.
        # Position 5 distinguishes the two groups; positions 6 and 7
        # differ only across the i<4 vs i>=4 boundary so they're also
        # variable. All three should be detected.
        assert 7 in decision.approach1_hw0_bits
        assert decision.n_leaves == 2

    def test_pre_split_dedup_merges_identical_masks(self):
        m0 = _member(0, "00" + "0" * 14)
        m1 = _member(1, "00" + "1" * 14)
        clusters = [
            _cluster("c_2b_050", 2, "00xxxxxxxxxxxxxx", [m0]),
            _cluster("c_2b_051", 2, "00xxxxxxxxxxxxxx", [m1]),
        ]
        result, report = subsplit_clusters(
            clusters, _pi32v2_length_encoding(),
            SubSplitConfig(enable_approach1=False, enable_approach2=False),
        )
        # Pre-split dedup merges the two into one canonical cluster.
        assert len(result) == 1
        assert result[0].id == "c_2b_050"
        assert result[0].member_count == 2
        assert len(report.pre_split_dedup) == 1
