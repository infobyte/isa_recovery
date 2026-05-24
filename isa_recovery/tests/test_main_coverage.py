"""Tests for main.py — CLI, dotenv, headless helpers."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from main import (
    _load_dotenv,
    _print_coverage_report,
    _print_node_summary,
    parse_args,
)


# ── parse_args ──


class TestParseArgs:
    def test_requires_config(self):
        with pytest.raises(SystemExit):
            parse_args([])

    def test_config_only(self):
        args = parse_args(["--config", "test.yaml"])
        assert args.config == "test.yaml"
        assert args.resume is False
        assert args.headless is False
        assert args.sleigh is False

    def test_all_flags(self):
        args = parse_args(["--config", "c.yaml", "--resume", "--headless", "--sleigh", "--log-level", "DEBUG"])
        assert args.resume is True
        assert args.headless is True
        assert args.sleigh is True
        assert args.log_level == "DEBUG"


# ── _load_dotenv ──


class TestLoadDotenv:
    def test_loads_env_vars(self, tmp_path, monkeypatch):
        env_file = tmp_path / ".env"
        env_file.write_text("TEST_ISA_VAR=hello\n# comment\n\nOTHER=world\n")
        monkeypatch.chdir(tmp_path)

        # Patch the path to point to our tmp .env
        with patch("main.Path") as MockPath:
            mock_parent = MagicMock()
            mock_env = tmp_path / ".env"
            MockPath.return_value.__truediv__ = lambda self, x: mock_env
            MockPath.return_value.parent = tmp_path
            # Use direct approach
            pass

        # Simpler: just test the function logic directly
        monkeypatch.delenv("TEST_ISA_VAR", raising=False)
        monkeypatch.delenv("OTHER", raising=False)

        # Write to the actual location _load_dotenv reads
        project_env = Path(__file__).parent.parent.parent / ".env"
        original = project_env.read_text() if project_env.exists() else None

        try:
            project_env.write_text("TEST_ISA_VAR=hello\n# comment\n\nOTHER=world\n")
            _load_dotenv()
            assert os.environ.get("TEST_ISA_VAR") == "hello"
            assert os.environ.get("OTHER") == "world"
        finally:
            if original is not None:
                project_env.write_text(original)
            else:
                project_env.unlink(missing_ok=True)
            os.environ.pop("TEST_ISA_VAR", None)
            os.environ.pop("OTHER", None)

    def test_does_not_override_existing(self, monkeypatch):
        monkeypatch.setenv("TEST_ISA_VAR", "existing")
        project_env = Path(__file__).parent.parent.parent / ".env"
        original = project_env.read_text() if project_env.exists() else None

        try:
            project_env.write_text("TEST_ISA_VAR=new_value\n")
            _load_dotenv()
            assert os.environ["TEST_ISA_VAR"] == "existing"
        finally:
            if original is not None:
                project_env.write_text(original)
            else:
                project_env.unlink(missing_ok=True)
            monkeypatch.delenv("TEST_ISA_VAR", raising=False)


# ── _print_node_summary ──


class TestPrintNodeSummary:
    def test_bootstrap(self, capsys):
        state = {"instructions": [1, 2, 3], "clusters": {"a": 1, "b": 2}}
        _print_node_summary("bootstrap", state)
        assert "3 instructions" in capsys.readouterr().out

    def test_select_cluster_with_cluster(self, capsys):
        cluster = MagicMock()
        cluster.member_count = 10
        state = {"current_cluster": "c_2b_000", "clusters": {"c_2b_000": cluster}}
        _print_node_summary("select_cluster", state)
        assert "c_2b_000" in capsys.readouterr().out

    def test_select_cluster_empty(self, capsys):
        state = {"current_cluster": None, "clusters": {}}
        _print_node_summary("select_cluster", state)
        assert "empty" in capsys.readouterr().out

    def test_text_interpreter(self, capsys):
        ta = MagicMock()
        ta.pattern = "{REG} = {IMM}"
        state = {"current_cluster": "c_2b_000", "text_analyses": {"ta_c_2b_000": ta}}
        _print_node_summary("text_interpreter", state)
        assert "REG" in capsys.readouterr().out

    def test_bit_interpreter(self, capsys):
        bm = MagicMock()
        bm.fields = [1, 2, 3]
        state = {"current_cluster": "c_2b_000", "bit_mappings": {"bm_c_2b_000": bm}}
        _print_node_summary("bit_interpreter", state)
        assert "3 fields" in capsys.readouterr().out

    def test_knowledge_manager(self, capsys):
        state = {"knowledge": {"a": 1, "b": 2}}
        _print_node_summary("knowledge_manager", state)
        assert "KB=2" in capsys.readouterr().out

    def test_supervisor(self, capsys):
        state = {"supervisor_decision": "correct", "correction_target": "bit_interpreter"}
        _print_node_summary("supervisor", state)
        out = capsys.readouterr().out
        assert "correct" in out
        assert "bit_interpreter" in out

    def test_supervisor_terminate(self, capsys):
        state = {"supervisor_decision": "terminate", "correction_target": None}
        _print_node_summary("supervisor", state)
        assert "terminate" in capsys.readouterr().out

    def test_unknown_node(self, capsys):
        _print_node_summary("custom_node", {})
        assert "custom_node" in capsys.readouterr().out


# ── _print_coverage_report ──


class TestPrintCoverageReport:
    def test_all_covered(self, capsys):
        from agents.models import Cluster, ClusterMember, ClusterStatus
        cluster = Cluster(
            id="c1", size=2, type_pattern=("WORD",), bit_mask="x",
            member_count=1, members=[], status=ClusterStatus.DONE,
        )
        state = {"clusters": {"c1": cluster}, "knowledge": {}}
        _print_coverage_report(state)
        assert "All clusters covered" in capsys.readouterr().out

    def test_uncovered_clusters(self, capsys):
        from agents.models import Cluster, ClusterStatus
        cluster = Cluster(
            id="c1", size=2, type_pattern=("WORD",), bit_mask="x",
            member_count=5, members=[], status=ClusterStatus.PENDING,
        )
        state = {"clusters": {"c1": cluster}, "knowledge": {}}
        _print_coverage_report(state)
        out = capsys.readouterr().out
        assert "Uncovered" in out
        assert "c1" in out

    def test_low_confidence(self, capsys):
        from agents.models import (
            ClusterStatus, InstructionEntry, KnowledgeCategory,
        )
        entry = InstructionEntry(
            id="instruction:c1", category=KnowledgeCategory.INSTRUCTION,
            status="tentative", confidence=0.3,
            cluster_id="c1", text_pattern="{REG} = {IMM}",
        )
        state = {"clusters": {}, "knowledge": {"instruction:c1": entry}}
        _print_coverage_report(state)
        out = capsys.readouterr().out
        assert "Low-Confidence" in out
        assert "0.30" in out
