"""Tests for v4 bootstrap node — clustering, IDs, fixed bits, queue ordering."""

import os

import pytest

from agents.bootstrap import bootstrap_node, next_cluster, _build_clusters
from agents.config import PipelineConfig, ProjectConfig
from agents.models import Cluster, ClusterMember, ClusterStatus, KnowledgeCategory
from isatools.bootstrap import cluster_instructions
from isatools.binary_utils import parse_objdump
from isatools.exceptions import ParseError

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "fixtures")
OBJDUMP_PATH = os.path.join(FIXTURES, "sample_objdump.txt")


def _make_config(**overrides) -> PipelineConfig:
    proj = ProjectConfig(
        name="test",
        assembly_path=overrides.pop("assembly_path", OBJDUMP_PATH),
        endianness=overrides.pop("endianness", "little"),
    )
    return PipelineConfig(project=proj)


class TestBootstrapNode:
    def test_returns_dict(self):
        state = bootstrap_node(_make_config())
        assert isinstance(state, dict)

    def test_parses_instructions(self):
        state = bootstrap_node(_make_config())
        assert len(state["instructions"]) == 51

    def test_creates_clusters(self):
        state = bootstrap_node(_make_config())
        clusters = state["clusters"]
        assert len(clusters) > 0
        for cid, cluster in clusters.items():
            assert isinstance(cluster, Cluster)
            assert cluster.id == cid
            assert cluster.status == ClusterStatus.PENDING
            assert cluster.member_count == len(cluster.members)
            assert len(cluster.bit_mask) > 0

    def test_cluster_ids_unique(self):
        state = bootstrap_node(_make_config())
        ids = list(state["clusters"].keys())
        assert len(ids) == len(set(ids))

    def test_cluster_members_have_tokens(self):
        state = bootstrap_node(_make_config())
        for cluster in state["clusters"].values():
            for member in cluster.members:
                assert isinstance(member, ClusterMember)
                assert len(member.tokens) > 0

    def test_endianness(self):
        state = bootstrap_node(_make_config(endianness="big"))
        assert state["endianness"] == "big"

    def test_auto_endianness_defaults_little(self):
        state = bootstrap_node(_make_config(endianness="auto"))
        assert state["endianness"] == "little"

    def test_iteration_zero(self):
        state = bootstrap_node(_make_config())
        assert state["iteration"] == 0

    def test_coverage_zero(self):
        state = bootstrap_node(_make_config())
        assert state["coverage"] == 0.0

    def test_supervisor_decision_continue(self):
        state = bootstrap_node(_make_config())
        assert state["supervisor_decision"] == "continue"

    def test_no_current_cluster(self):
        state = bootstrap_node(_make_config())
        assert state["current_cluster"] is None

    def test_empty_analyses(self):
        state = bootstrap_node(_make_config())
        assert state["text_analyses"] == {}
        assert state["bit_mappings"] == {}

    def test_bootstrap_log_entry(self):
        state = bootstrap_node(_make_config())
        assert len(state["agent_logs"]) == 1
        log = state["agent_logs"][0]
        assert log.agent == "bootstrap"
        assert "instructions" in log.output_summary
        assert "clusters" in log.output_summary
        assert state["iteration_summaries"] == []
        assert state["error_log"] == []


class TestBootstrapKnowledge:
    def test_has_size_trait(self):
        state = bootstrap_node(_make_config())
        kb = state["knowledge"]
        assert "trait:instruction_sizes" in kb
        entry = kb["trait:instruction_sizes"]
        assert entry.category == KnowledgeCategory.TRAIT
        assert entry.confidence == 1.0
        assert 2 in entry.value["sizes"]
        assert 4 in entry.value["sizes"]
        assert entry.value["total_instructions"] == 51

    def test_has_cluster_summary_trait(self):
        state = bootstrap_node(_make_config())
        kb = state["knowledge"]
        assert "trait:cluster_summary" in kb
        entry = kb["trait:cluster_summary"]
        assert entry.value["total_clusters"] == len(state["clusters"])

    def test_size_distribution_sums(self):
        state = bootstrap_node(_make_config())
        dist = state["knowledge"]["trait:instruction_sizes"].value["distribution"]
        assert sum(dist.values()) == 51


class TestBootstrapErrors:
    def test_bad_assembly_path(self):
        with pytest.raises(ParseError):
            bootstrap_node(_make_config(assembly_path="/nonexistent.asm"))


class TestBuildClusters:
    def test_builds_from_raw(self):
        instructions = parse_objdump(OBJDUMP_PATH)
        raw = cluster_instructions(instructions, "little")
        clusters = _build_clusters(raw)
        assert len(clusters) > 0

    def test_cluster_id_format(self):
        instructions = parse_objdump(OBJDUMP_PATH)
        raw = cluster_instructions(instructions, "little")
        clusters = _build_clusters(raw)
        for cid in clusters:
            assert cid.startswith("c_")
            assert "b_" in cid


class TestNextCluster:
    def test_picks_largest_pending(self):
        clusters = {
            "c_2b_000": Cluster(
                id="c_2b_000", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=5, members=[],
            ),
            "c_2b_001": Cluster(
                id="c_2b_001", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=10, members=[],
            ),
        }
        assert next_cluster(clusters) == "c_2b_001"

    def test_tiebreaks_by_fixed_bits(self):
        clusters = {
            "c_2b_000": Cluster(
                id="c_2b_000", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=5, members=[],
            ),
            "c_2b_001": Cluster(
                id="c_2b_001", size=2, type_pattern=("WORD",),
                bit_mask="01100000", member_count=5, members=[],
            ),
        }
        # c_2b_001 has more fixed bits
        assert next_cluster(clusters) == "c_2b_001"

    def test_skips_done_clusters(self):
        clusters = {
            "c_2b_000": Cluster(
                id="c_2b_000", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=10, members=[],
                status=ClusterStatus.DONE,
            ),
            "c_2b_001": Cluster(
                id="c_2b_001", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=5, members=[],
            ),
        }
        assert next_cluster(clusters) == "c_2b_001"

    def test_returns_none_when_empty(self):
        assert next_cluster({}) is None

    def test_returns_none_when_all_done(self):
        clusters = {
            "c_2b_000": Cluster(
                id="c_2b_000", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=5, members=[],
                status=ClusterStatus.DONE,
            ),
        }
        assert next_cluster(clusters) is None

    def test_priority_overrides_default(self):
        """Priority clusters are selected before larger non-priority clusters."""
        clusters = {
            "c_2b_big": Cluster(
                id="c_2b_big", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=100, members=[],
            ),
            "c_2b_small": Cluster(
                id="c_2b_small", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=2, members=[],
            ),
        }
        # Without priority: biggest wins
        assert next_cluster(clusters) == "c_2b_big"
        # With priority: small cluster wins
        assert next_cluster(clusters, {"c_2b_small"}) == "c_2b_small"

    def test_priority_uses_old_sort_within_subset(self):
        """When multiple clusters are priority, sort by (member_count, fixed_bits)."""
        clusters = {
            "c_2b_a": Cluster(
                id="c_2b_a", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=5, members=[],
            ),
            "c_2b_b": Cluster(
                id="c_2b_b", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=10, members=[],
            ),
            "c_2b_c": Cluster(
                id="c_2b_c", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=50, members=[],
            ),
        }
        # Both a and b are priority — b wins by member_count
        assert next_cluster(clusters, {"c_2b_a", "c_2b_b"}) == "c_2b_b"

    def test_priority_ignores_done_clusters(self):
        """Priority clusters that are DONE don't block selection."""
        clusters = {
            "c_2b_done": Cluster(
                id="c_2b_done", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=100, members=[],
                status=ClusterStatus.DONE,
            ),
            "c_2b_pending": Cluster(
                id="c_2b_pending", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=5, members=[],
            ),
        }
        # Priority cluster is done → falls back to normal pending
        assert next_cluster(clusters, {"c_2b_done"}) == "c_2b_pending"

    def test_empty_priority_set_same_as_none(self):
        """Empty priority set behaves like no priority."""
        clusters = {
            "c_2b_000": Cluster(
                id="c_2b_000", size=2, type_pattern=("WORD",),
                bit_mask="01xx0000", member_count=5, members=[],
            ),
        }
        assert next_cluster(clusters, set()) == "c_2b_000"
