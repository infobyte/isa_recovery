"""Tests for v4 tool factories."""

import json

from agents.models import KnowledgeCategory, RegisterEntry
from agents.tools import (
    compute_column_stats,
    make_bit_interpreter_tools,
    make_knowledge_manager_tools,
    make_supervisor_tools,
    make_text_interpreter_tools,
)
from tests.conftest import _make_sample_cluster


class TestTextInterpreterTools:
    def test_creates_tools(self):
        cluster = _make_sample_cluster()
        tools = make_text_interpreter_tools(cluster)
        assert len(tools) == 1
        assert tools[0].name == "get_samples"

    def test_get_samples(self):
        cluster = _make_sample_cluster()
        tools = make_text_interpreter_tools(cluster)
        get_samples = tools[0]
        result = json.loads(get_samples.invoke({"n": 2, "offset": 0}))
        assert len(result) == 2
        assert "text" in result[0]
        assert "tokens" in result[0]


class TestComputeColumnStats:
    def test_returns_one_entry_per_column(self):
        cluster = _make_sample_cluster()
        stats = compute_column_stats(cluster)
        assert len(stats) == len(cluster.type_pattern)

    def test_fixed_column(self):
        cluster = _make_sample_cluster()
        stats = compute_column_stats(cluster)
        # Column 1 is "=" for all members
        col1 = stats[1]
        assert col1["unique_count"] == 1
        assert "=" in col1["values"]

    def test_varying_column(self):
        cluster = _make_sample_cluster()
        stats = compute_column_stats(cluster)
        # Column 0 is a register (varies across members)
        col0 = stats[0]
        assert col0["unique_count"] > 1


class TestBitInterpreterTools:
    def test_creates_tools(self):
        cluster = _make_sample_cluster()
        tools = make_bit_interpreter_tools(cluster)
        assert len(tools) == 4
        names = {t.name for t in tools}
        assert "get_samples" in names
        assert "get_column_values" in names
        assert "diff_bits" in names
        assert "extract_bits" in names

    def test_extract_bits(self):
        cluster = _make_sample_cluster()
        tools = make_bit_interpreter_tools(cluster)
        extract = next(t for t in tools if t.name == "extract_bits")
        result = json.loads(extract.invoke({"pos_start": 5, "pos_end": 7, "n": 3}))
        assert len(result) == 3
        assert "text" in result[0]
        assert "decimal" in result[0]
        assert "hex" in result[0]
        assert "bits" in result[0]
        # Bits should be 3 chars wide (positions 5-7)
        assert len(result[0]["bits"]) == 3

    def test_get_samples_includes_bits(self):
        cluster = _make_sample_cluster()
        tools = make_bit_interpreter_tools(cluster)
        get_samples = next(t for t in tools if t.name == "get_samples")
        result = json.loads(get_samples.invoke({"n": 1}))
        assert "bits" in result[0]

    def test_diff_bits(self):
        cluster = _make_sample_cluster()
        tools = make_bit_interpreter_tools(cluster)
        diff = next(t for t in tools if t.name == "diff_bits")
        result = json.loads(diff.invoke({"sample_indices": [0, 1]}))
        assert "differing_positions" in result
        assert "samples" in result

    def test_diff_bits_needs_two(self):
        cluster = _make_sample_cluster()
        tools = make_bit_interpreter_tools(cluster)
        diff = next(t for t in tools if t.name == "diff_bits")
        result = json.loads(diff.invoke({"sample_indices": [0]}))
        assert "error" in result


class TestKnowledgeManagerTools:
    def test_creates_tools(self):
        tools = make_knowledge_manager_tools({})
        assert len(tools) == 5
        names = {t.name for t in tools}
        assert names == {"get_entry", "get_instructions", "add_entry",
                         "update_entry", "merge_instructions"}

    def test_get_entry_found(self):
        kb = {
            "register:r0": RegisterEntry(
                id="register:r0",
                category=KnowledgeCategory.REGISTER,
                status="hypothesis",
                confidence=0.5,
                name="r0",
                encoding=0,
            ),
        }
        tools = make_knowledge_manager_tools(kb)
        get = next(t for t in tools if t.name == "get_entry")
        result = json.loads(get.invoke({"entry_id": "register:r0"}))
        assert result["name"] == "r0"

    def test_get_entry_not_found(self):
        tools = make_knowledge_manager_tools({})
        get = next(t for t in tools if t.name == "get_entry")
        result = json.loads(get.invoke({"entry_id": "nonexistent"}))
        assert "error" in result

    def test_add_entry_returns_action(self):
        tools = make_knowledge_manager_tools({})
        add = next(t for t in tools if t.name == "add_entry")
        result = json.loads(add.invoke({
            "entry_id": "register:r0",
            "category": "register",
            "status": "hypothesis",
            "confidence": 0.5,
            "content": {"name": "r0", "encoding": 0},
        }))
        assert result["action"] == "add"

    def test_add_entry_rejects_duplicate(self):
        kb = {
            "register:r0": RegisterEntry(
                id="register:r0",
                category=KnowledgeCategory.REGISTER,
                status="hypothesis",
                confidence=0.5,
                name="r0",
                encoding=0,
            ),
        }
        tools = make_knowledge_manager_tools(kb)
        add = next(t for t in tools if t.name == "add_entry")
        result = json.loads(add.invoke({
            "entry_id": "register:r0",
            "category": "register",
            "status": "hypothesis",
            "confidence": 0.5,
            "content": {},
        }))
        assert "error" in result


class TestSupervisorTools:
    def test_creates_tools(self):
        cluster = _make_sample_cluster()
        tools = make_supervisor_tools(cluster, {})
        assert len(tools) == 7
        names = {t.name for t in tools}
        assert names == {
            "get_samples", "get_column_values", "search_kb", "get_entry",
            "get_instructions", "get_cluster_kb_changes", "verify_field",
        }

    def test_tools_are_callable(self):
        cluster = _make_sample_cluster()
        tools = make_supervisor_tools(cluster, {})
        for t in tools:
            assert callable(t.invoke)
