"""Cluster sub-splitting — pre-emptively split bootstrap clusters that mix
multiple instruction encodings, before the LangGraph pipeline starts.

Two complementary analyses run on top of bootstrap output:

**Approach 1 (architectural, anchored in length-encoding rules).** The
length-encoding rules examine specific bits of halfword 0 to decide
instruction size. Bits that the size-S rule does NOT pin to a single
value can legally vary across members of an S-cluster — but each
distinct value represents a different group/variant of size-S
instruction. A cluster with such a "free rule bit" variable inside it
is provably a mixture.

**Approach 2 (empirical, anchored in cross-cluster fixedness).** For
each size class, bits that are fixed in ≥ ``statistical_threshold``
fraction of clusters are likely architectural opcode bits even when the
length rules don't reference them (variant sub-opcodes, secondary
operation selectors). A cluster with variability in any such bit is
likely a mixture.

Both approaches default to **contiguous-only**: isolated singleton bits
are dropped from each opcode region. Singletons in the rule region tend
to be conditionally-examined bits (e.g. pi32v2's bit 11, only relevant
when byte1 = 0xFF) and tend to be used as operand bits in most encoding
contexts. Singletons in the statistical region tend to be coincidence
(operand bits that happened to be fixed in a sub-population).

A "max-leaves" gate caps the per-cluster split fan-out: if the analysis
would produce more than ``max_leaves`` sub-clusters, the original
cluster is preserved unchanged. A real instruction family rarely has
more than a handful of architectural variants sharing the same textual
structure, so a wide split is evidence of either a noise cluster or
operand-as-opcode confusion. Empirically, max_leaves=4 catches the
catch-all clusters in pi32v2 and the .word catch-all in MIPS without
losing meaningful splits.

A pre-split mask-dedup pass merges bootstrap clusters that share the
exact same (size, mask) but were split apart by token-shape differences
(e.g. ``rep N M`` vs ``rep N M {`` are the same instruction with a
context marker that bootstrap reads as a token-shape variation).

The pipeline as a whole is deterministic — no LLM, no agent
dependencies. It is invoked once at bootstrap time and is opt-out via
configuration.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product

from agents.models import Cluster, ClusterMember, ClusterStatus
from isatools.length_encoding import LengthEncoding, SizeRule


# ────────────────────────────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SubSplitConfig:
    """Knobs for the sub-split pass. All defaults are tuned for safety.

    The thresholds were chosen empirically on pi32v2 and MIPS. See
    ``wiki/docs/isatools/cluster-subsplit.md`` for the trade-off study.
    """

    enabled: bool = True

    # Approach 1 — length-rule free bits
    enable_approach1: bool = True

    # Approach 2 — statistical opcode region
    enable_approach2: bool = True
    statistical_threshold: float = 0.8

    # Contiguity filter for both opcode regions
    contiguous_only: bool = True

    # Absurdity gate
    max_leaves: int | None = 4

    # Mask-based deduplication
    enable_pre_split_dedup: bool = True
    enable_post_split_dedup: bool = False  # unsafe — merges same-prefix but different instructions


# ────────────────────────────────────────────────────────────────────────
# Report
# ────────────────────────────────────────────────────────────────────────


@dataclass
class ClusterDecision:
    """Per-cluster diagnostic record. Useful for debugging "why did this
    cluster get split this way".
    """

    cluster_id: str
    size: int
    members: int
    approach1_hw0_bits: list[int] = field(default_factory=list)
    approach2_full_bits: list[int] = field(default_factory=list)
    n_leaves: int = 1
    gated_by_max_leaves: bool = False
    leaf_ids: list[str] = field(default_factory=list)


@dataclass
class DedupEntry:
    """One mask-collision merge."""

    size: int
    mask: str
    canonical_id: str
    merged_ids: list[str]
    total_members: int


@dataclass
class SubSplitReport:
    """Diagnostic record for the whole pass. Serialised into the
    ``trait:cluster_subsplit`` knowledge entry.
    """

    free_rule_bits_per_size: dict[int, list[int]] = field(default_factory=dict)
    statistical_opcode_regions: dict[int, list[int]] = field(default_factory=dict)
    config: SubSplitConfig = field(default_factory=SubSplitConfig)
    decisions: list[ClusterDecision] = field(default_factory=list)
    pre_split_dedup: list[DedupEntry] = field(default_factory=list)
    post_split_dedup: list[DedupEntry] = field(default_factory=list)
    input_cluster_count: int = 0
    output_cluster_count: int = 0

    def to_dict(self) -> dict:
        """JSON-serialisable view for persistence in the knowledge base."""
        return {
            "config": {
                "enabled": self.config.enabled,
                "enable_approach1": self.config.enable_approach1,
                "enable_approach2": self.config.enable_approach2,
                "statistical_threshold": self.config.statistical_threshold,
                "contiguous_only": self.config.contiguous_only,
                "max_leaves": self.config.max_leaves,
                "enable_pre_split_dedup": self.config.enable_pre_split_dedup,
                "enable_post_split_dedup": self.config.enable_post_split_dedup,
            },
            "free_rule_bits_per_size": {
                str(k): v for k, v in self.free_rule_bits_per_size.items()
            },
            "statistical_opcode_regions": {
                str(k): v for k, v in self.statistical_opcode_regions.items()
            },
            "input_cluster_count": self.input_cluster_count,
            "output_cluster_count": self.output_cluster_count,
            "splits_by_approach1": sum(
                1
                for d in self.decisions
                if d.n_leaves > 1 and d.approach1_hw0_bits
            ),
            "splits_by_approach2_only": sum(
                1
                for d in self.decisions
                if d.n_leaves > 1
                and d.approach2_full_bits
                and not d.approach1_hw0_bits
            ),
            "gated_by_max_leaves": sum(
                1 for d in self.decisions if d.gated_by_max_leaves
            ),
            "pre_split_dedup": [
                {
                    "size": e.size,
                    "mask": e.mask,
                    "canonical_id": e.canonical_id,
                    "merged_ids": e.merged_ids,
                    "total_members": e.total_members,
                }
                for e in self.pre_split_dedup
            ],
            "post_split_dedup": [
                {
                    "size": e.size,
                    "mask": e.mask,
                    "canonical_id": e.canonical_id,
                    "merged_ids": e.merged_ids,
                    "total_members": e.total_members,
                }
                for e in self.post_split_dedup
            ],
        }


# ────────────────────────────────────────────────────────────────────────
# Bit-position helpers
# ────────────────────────────────────────────────────────────────────────


def _contiguous_runs(positions: list[int]) -> list[list[int]]:
    """Group sorted positions into maximal contiguous runs."""
    if not positions:
        return []
    sorted_pos = sorted(positions)
    runs: list[list[int]] = [[sorted_pos[0]]]
    for p in sorted_pos[1:]:
        if p == runs[-1][-1] + 1:
            runs[-1].append(p)
        else:
            runs.append([p])
    return runs


def _keep_contiguous_only(
    positions: list[int], min_run_len: int = 2
) -> list[int]:
    """Drop positions that don't belong to a contiguous run of at least
    ``min_run_len``. Removes isolated singletons.
    """
    kept: list[int] = []
    for run in _contiguous_runs(positions):
        if len(run) >= min_run_len:
            kept.extend(run)
    return kept


def _word_value_bit_to_hw0_position(bit_index: int, word_size_bits: int) -> int:
    """Convert a word-value bit index (LSB=0) to an MSB-first halfword-0
    position. For a 16-bit word: word bit 15 = position 0, word bit 0 =
    position 15.
    """
    return word_size_bits - 1 - bit_index


def _rule_bit_positions(rule: SizeRule, word_size_bits: int) -> list[int]:
    """Halfword-0 MSB-first positions referenced by a rule's constraints.

    The PoC operates on single-word-offset rules at offset 0 only. Multi-
    word rules are an unimplemented extension (would need different bit
    coordinates).
    """
    positions: set[int] = set()
    for c in rule.constraints:
        if c.word_offset != 0 or c.mask == 0:
            continue
        for b in range(word_size_bits):
            if (c.mask >> b) & 1:
                positions.add(_word_value_bit_to_hw0_position(b, word_size_bits))
    return sorted(positions)


def _all_rule_bit_positions(
    rules: tuple[SizeRule, ...], word_size_bits: int
) -> list[int]:
    """Union of bit positions any rule examines (halfword 0 only)."""
    s: set[int] = set()
    for r in rules:
        s.update(_rule_bit_positions(r, word_size_bits))
    return sorted(s)


def _rule_matches_pattern(rule: SizeRule, hw0_value: int) -> bool:
    """Match a rule against a single hw0 integer value. Single-word-offset-0
    rules only.
    """
    if rule.is_default():
        return True
    for c in rule.constraints:
        if c.word_offset != 0:
            return False
        if (hw0_value & c.mask) != c.value:
            return False
    return True


def _classify_size(rules: tuple[SizeRule, ...], hw0_value: int) -> int | None:
    """First-match-wins size classification for a halfword-0 integer."""
    for r in rules:
        if _rule_matches_pattern(r, hw0_value):
            return r.size
    return None


# ────────────────────────────────────────────────────────────────────────
# Approach 1: legal-pattern enumeration over rule bits
# ────────────────────────────────────────────────────────────────────────


def compute_free_bits_per_size(
    encoding: LengthEncoding,
    *,
    contiguous_only: bool = True,
) -> dict[int, list[int]]:
    """For each observed size, find halfword-0 bit positions that can
    legally vary across members of a size-S cluster.

    Implementation: enumerate every assignment of 0/1 to the rule bits,
    classify each via first-match-wins, then for each size collect bits
    that take both 0 and 1 across the legal patterns.

    With ``contiguous_only=True``, isolated singleton rule bits are
    dropped before enumeration. The singleton-drop is applied to the
    full rule region; the per-size legal patterns are computed on the
    reduced region.
    """
    word_size_bits = encoding.word_size * 8
    rule_positions = _all_rule_bit_positions(encoding.rules, word_size_bits)
    if contiguous_only:
        rule_positions = _keep_contiguous_only(rule_positions, min_run_len=2)
    n = len(rule_positions)
    if n > 16:
        raise RuntimeError(
            f"too many rule bits to enumerate ({n} > 16); refactor needed"
        )

    legal_patterns: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    for combo in product((0, 1), repeat=n):
        hw0_value = 0
        for pos, bit in zip(rule_positions, combo):
            word_bit = _word_value_bit_to_hw0_position(pos, word_size_bits)
            hw0_value |= bit << word_bit
        size = _classify_size(encoding.rules, hw0_value)
        if size is not None:
            legal_patterns[size].append(combo)

    free: dict[int, list[int]] = {}
    for size in encoding.observed_sizes:
        patterns = legal_patterns.get(size, [])
        free_positions: list[int] = []
        for i, pos in enumerate(rule_positions):
            values = {pat[i] for pat in patterns}
            if len(values) > 1:
                free_positions.append(pos)
        free[size] = free_positions
    return free


# ────────────────────────────────────────────────────────────────────────
# Approach 2: statistical per-position fixedness
# ────────────────────────────────────────────────────────────────────────


def compute_statistical_opcode_region(
    clusters: list[Cluster],
    size: int,
    threshold: float,
    *,
    contiguous_only: bool = True,
) -> list[int]:
    """For all clusters of a given size, count per-bit fixedness across
    the full instruction mask. Return positions fixed in ≥ threshold
    fraction.

    With ``contiguous_only=True``, isolated singleton positions are
    dropped.
    """
    grp = [c for c in clusters if c.size == size]
    if not grp:
        return []
    width = size * 8
    counts = [0] * width
    for c in grp:
        for i, ch in enumerate(c.bit_mask):
            if ch in "01":
                counts[i] += 1
    n = len(grp)
    positions = [i for i, k in enumerate(counts) if k / n >= threshold]
    if contiguous_only:
        positions = _keep_contiguous_only(positions, min_run_len=2)
    return positions


# ────────────────────────────────────────────────────────────────────────
# Mask slicing for halfword 0
# ────────────────────────────────────────────────────────────────────────


def _hw0_offset(size: int, word_size: int) -> int:
    """Offset (in bits) where halfword 0 starts in a size-S cluster mask.

    For LE byte-reversed bit strings (which is how bootstrap stores them
    via ``bytes_to_bits``), halfword 0 — the first halfword the
    processor reads — lives at the TAIL of the bit string.

    For fixed-width architectures (size == word_size), halfword 0 is the
    entire mask, so the offset is 0.
    """
    return max(0, (size - word_size) * 8)


def _hw0_to_full_position(hw0_pos: int, size: int, word_size: int) -> int:
    """Translate a halfword-0 MSB-first position into the full mask's
    position.
    """
    return _hw0_offset(size, word_size) + hw0_pos


def _hw0_mask_slice(cluster: Cluster, word_size: int) -> str:
    off = _hw0_offset(cluster.size, word_size)
    return cluster.bit_mask[off : off + word_size * 8]


# ────────────────────────────────────────────────────────────────────────
# Per-approach predictions
# ────────────────────────────────────────────────────────────────────────


def _approach1_variable_rule_bits(
    cluster: Cluster,
    free_bits_per_size: dict[int, list[int]],
    word_size: int,
) -> list[int]:
    """Halfword-0 positions where this cluster's mask has 'x' AND the
    size rule allows that bit to vary. Non-empty list → guaranteed
    mixture.
    """
    free = free_bits_per_size.get(cluster.size, [])
    if not free:
        return []
    hw0 = _hw0_mask_slice(cluster, word_size)
    return [b for b in free if b < len(hw0) and hw0[b] == "x"]


def _approach2_variable_opcode_bits(
    cluster: Cluster,
    opcode_region: list[int],
    exclude: list[int] | None = None,
) -> list[int]:
    """Full-mask positions where this cluster's mask has 'x' AND the
    position is in the statistical opcode region. ``exclude`` lists
    positions already handled by Approach 1.
    """
    exclude_set = set(exclude or [])
    mask = cluster.bit_mask
    return [
        b
        for b in opcode_region
        if b < len(mask) and mask[b] == "x" and b not in exclude_set
    ]


# ────────────────────────────────────────────────────────────────────────
# Splitting
# ────────────────────────────────────────────────────────────────────────


def _split_cluster(
    cluster: Cluster, split_positions: list[int]
) -> list[Cluster]:
    """Partition cluster.members on their bit values at split_positions.

    Leaf id encodes the fixed-bit choices: parent_bP1vV1_bP2vV2_...
    matches the convention the supervisor uses for runtime splits.
    """
    if not split_positions:
        return [cluster]

    groups: dict[tuple[str, ...], list[ClusterMember]] = defaultdict(list)
    for m in cluster.members:
        key = tuple(m.bits[p] for p in split_positions)
        groups[key].append(m)

    if len(groups) == 1:
        # All members agree on the supposedly-variable bits. Tighten the
        # mask and return the cluster as a single leaf.
        only_key = next(iter(groups))
        mask_chars = list(cluster.bit_mask)
        for pos, v in zip(split_positions, only_key):
            mask_chars[pos] = v
        return [
            Cluster(
                id=cluster.id,
                size=cluster.size,
                type_pattern=cluster.type_pattern,
                bit_mask="".join(mask_chars),
                member_count=cluster.member_count,
                members=cluster.members,
                status=cluster.status,
            )
        ]

    leaves: list[Cluster] = []
    for key, members in groups.items():
        mask_chars = list(cluster.bit_mask)
        suffix_parts = []
        for pos, v in zip(split_positions, key):
            mask_chars[pos] = v
            suffix_parts.append(f"b{pos}v{v}")
        leaf_id = cluster.id + "_" + "_".join(suffix_parts)
        leaves.append(
            Cluster(
                id=leaf_id,
                size=cluster.size,
                type_pattern=cluster.type_pattern,
                bit_mask="".join(mask_chars),
                member_count=len(members),
                members=members,
                status=ClusterStatus.PENDING,
            )
        )
    return leaves


# ────────────────────────────────────────────────────────────────────────
# Mask-based deduplication
# ────────────────────────────────────────────────────────────────────────


def _dedup_by_mask(
    clusters: list[Cluster],
) -> tuple[list[Cluster], list[DedupEntry]]:
    """Merge clusters that share (size, bit_mask). First-seen wins as the
    canonical id; siblings' members are appended.
    """
    by_mask: dict[tuple[int, str], list[Cluster]] = defaultdict(list)
    for c in clusters:
        by_mask[(c.size, c.bit_mask)].append(c)

    merged: list[Cluster] = []
    log: list[DedupEntry] = []
    for (size, mask), group in by_mask.items():
        if len(group) == 1:
            merged.append(group[0])
            continue
        canonical = group[0]
        all_members: list[ClusterMember] = list(canonical.members)
        for sib in group[1:]:
            all_members.extend(sib.members)
        merged_cluster = Cluster(
            id=canonical.id,
            size=canonical.size,
            type_pattern=canonical.type_pattern,
            bit_mask=canonical.bit_mask,
            member_count=len(all_members),
            members=all_members,
            status=canonical.status,
        )
        merged.append(merged_cluster)
        log.append(
            DedupEntry(
                size=size,
                mask=mask,
                canonical_id=canonical.id,
                merged_ids=[c.id for c in group[1:]],
                total_members=len(all_members),
            )
        )
    return merged, log


# ────────────────────────────────────────────────────────────────────────
# Top-level entry point
# ────────────────────────────────────────────────────────────────────────


def subsplit_clusters(
    clusters: list[Cluster],
    length_encoding: LengthEncoding,
    config: SubSplitConfig = SubSplitConfig(),
) -> tuple[list[Cluster], SubSplitReport]:
    """Run the full sub-split pass on a bootstrap cluster list.

    Pipeline:
      1. Optional pre-split mask dedup (catches bootstrap token-shape
         fragmentation).
      2. Predict per-cluster split positions via Approach 1 + Approach 2.
      3. Apply splits, gated by ``max_leaves``.
      4. Optional post-split mask dedup (off by default — unsafe).

    Returns (final_clusters, diagnostic_report).
    """
    if not config.enabled:
        report = SubSplitReport(
            config=config,
            input_cluster_count=len(clusters),
            output_cluster_count=len(clusters),
        )
        return list(clusters), report

    word_size = length_encoding.word_size

    # Stage 0 — pre-split dedup
    if config.enable_pre_split_dedup:
        clusters, pre_log = _dedup_by_mask(clusters)
    else:
        pre_log = []

    # Precompute opcode regions
    free_per_size = (
        compute_free_bits_per_size(length_encoding, contiguous_only=config.contiguous_only)
        if config.enable_approach1
        else {}
    )
    sizes = sorted({c.size for c in clusters})
    opcode_regions: dict[int, list[int]] = {}
    if config.enable_approach2:
        for s in sizes:
            opcode_regions[s] = compute_statistical_opcode_region(
                clusters,
                s,
                config.statistical_threshold,
                contiguous_only=config.contiguous_only,
            )

    # Stage 1 — predict + split
    new_clusters: list[Cluster] = []
    decisions: list[ClusterDecision] = []
    for c in clusters:
        a1_hw0 = (
            _approach1_variable_rule_bits(c, free_per_size, word_size)
            if config.enable_approach1
            else []
        )
        a1_full = [_hw0_to_full_position(p, c.size, word_size) for p in a1_hw0]
        a2_full = (
            _approach2_variable_opcode_bits(
                c, opcode_regions.get(c.size, []), exclude=a1_full
            )
            if config.enable_approach2
            else []
        )

        split_positions = sorted(set(a1_full + a2_full))
        leaves = _split_cluster(c, split_positions)
        gated = False
        if (
            config.max_leaves is not None
            and len(leaves) > config.max_leaves
        ):
            leaves = [c]
            gated = True

        decisions.append(
            ClusterDecision(
                cluster_id=c.id,
                size=c.size,
                members=c.member_count,
                approach1_hw0_bits=a1_hw0,
                approach2_full_bits=a2_full,
                n_leaves=len(leaves),
                gated_by_max_leaves=gated,
                leaf_ids=[leaf.id for leaf in leaves] if len(leaves) > 1 else [],
            )
        )
        new_clusters.extend(leaves)

    # Stage 2 — optional post-split dedup
    if config.enable_post_split_dedup:
        new_clusters, post_log = _dedup_by_mask(new_clusters)
    else:
        post_log = []

    report = SubSplitReport(
        free_rule_bits_per_size=free_per_size,
        statistical_opcode_regions=opcode_regions,
        config=config,
        decisions=decisions,
        pre_split_dedup=pre_log,
        post_split_dedup=post_log,
        input_cluster_count=len(clusters) + sum(len(e.merged_ids) for e in pre_log),
        output_cluster_count=len(new_clusters),
    )
    return new_clusters, report
