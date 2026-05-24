"""Tests for main.py — CLI entry point, logging setup, headless runner."""

import json
import logging
import os
from unittest.mock import MagicMock, patch

import pytest

from agents.config import PipelineConfig, ProjectConfig, LoggingConfig
from agents.logging_config import setup_pipeline_logging
from main import cli, parse_args, run_headless

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def _make_config(**logging_overrides):
    return PipelineConfig(
        project=ProjectConfig(name="test", assembly_path="a.asm"),
        logging=LoggingConfig(**logging_overrides) if logging_overrides else LoggingConfig(),
    )


# ── parse_args ──


class TestParseArgs:
    def test_config_required(self):
        with pytest.raises(SystemExit):
            parse_args([])

    def test_config_value(self):
        args = parse_args(["--config", "my.yaml"])
        assert args.config == "my.yaml"

    def test_defaults(self):
        args = parse_args(["--config", "c.yaml"])
        assert args.resume is False
        assert args.headless is False
        assert args.log_level is None

    def test_all_flags(self):
        args = parse_args(["--config", "c.yaml", "--resume", "--headless", "--log-level", "INFO"])
        assert args.resume is True
        assert args.headless is True
        assert args.log_level == "INFO"


# ── setup_logging ──


class TestSetupLogging:
    def test_creates_log_dir(self, tmp_path):
        log_dir = tmp_path / "logs"
        logging.getLogger().handlers.clear()
        setup_pipeline_logging(str(log_dir))
        assert log_dir.exists()
        assert (log_dir / "pipeline.log").exists()

    def test_creates_domain_log_files(self, tmp_path):
        log_dir = tmp_path / "logs"
        logging.getLogger().handlers.clear()
        setup_pipeline_logging(str(log_dir))
        assert (log_dir / "errors.log").exists()
        assert (log_dir / "knowledge_base.log").exists()
        assert (log_dir / "isa_database.log").exists()
        assert (log_dir / "unknown.log").exists()

    def test_log_level(self, tmp_path):
        logging.getLogger().handlers.clear()
        setup_pipeline_logging(str(tmp_path / "logs"), level=logging.WARNING)
        assert logging.getLogger().level == logging.WARNING

    def test_handlers_configured(self, tmp_path):
        logging.getLogger().handlers.clear()
        setup_pipeline_logging(str(tmp_path / "logs"))
        root = logging.getLogger()
        handler_types = [type(h).__name__ for h in root.handlers]
        assert "FileHandler" in handler_types

    def test_headless_adds_stderr(self, tmp_path):
        logging.getLogger().handlers.clear()
        setup_pipeline_logging(str(tmp_path / "logs"), headless=True)
        root = logging.getLogger()
        handler_types = [type(h).__name__ for h in root.handlers]
        assert "StreamHandler" in handler_types
        assert "FileHandler" in handler_types


# ── run_headless ──


class TestRunHeadless:
    def test_streams_graph(self, capsys, tmp_path):
        mock_graph = MagicMock()
        mock_graph.stream.return_value = iter([
            {"bootstrap": {"coverage": 0.0}},
            {"supervisor": {"coverage": 0.42}},
        ])
        run_headless(mock_graph, {"configurable": {"thread_id": "test"}}, str(tmp_path))
        mock_graph.stream.assert_called_once()
        out = capsys.readouterr().out
        assert "42.0%" in out

    def test_handles_empty_stream(self, capsys, tmp_path):
        mock_graph = MagicMock()
        mock_graph.stream.return_value = iter([])
        run_headless(mock_graph, {}, str(tmp_path))
        out = capsys.readouterr().out
        assert "0.0%" in out


# ── cli wiring ──


class TestCLI:
    @patch("tui.app.ISARecoveryApp")
    @patch("main.build_graph")
    @patch("main.validate_config", side_effect=lambda c, **kw: c)
    @patch("main.load_config")
    def test_headless_path(self, mock_load_config, mock_validate, mock_build_graph, mock_app):
        config = _make_config(output_dir="/tmp/test_isa_logs")
        mock_load_config.return_value = config

        mock_graph = MagicMock()
        mock_graph.stream.return_value = iter([])
        mock_build_graph.return_value = mock_graph

        logging.getLogger().handlers.clear()
        cli(["--config", "c.yaml", "--headless"])

        mock_build_graph.assert_called_once_with(config, headless=True, resume_data=None)
        mock_app.assert_not_called()

    @patch("tui.app.ISARecoveryApp")
    @patch("main.build_graph")
    @patch("main.validate_config", side_effect=lambda c, **kw: c)
    @patch("main.load_config")
    def test_tui_path(self, mock_load_config, mock_validate, mock_build_graph, mock_app):
        config = _make_config(output_dir="/tmp/test_isa_logs")
        mock_load_config.return_value = config

        mock_graph = MagicMock()
        mock_build_graph.return_value = mock_graph

        logging.getLogger().handlers.clear()
        cli(["--config", "c.yaml"])

        mock_build_graph.assert_called_once_with(config, headless=False, resume_data=None)
        mock_app.assert_called_once()
        mock_app.return_value.run.assert_called_once()


class TestCheckpointWarning:
    @patch("tui.app.ISARecoveryApp")
    @patch("main.build_graph")
    @patch("main.validate_config", side_effect=lambda c, **kw: c)
    @patch("main.load_config")
    def test_warns_when_checkpoint_exists_without_resume(
        self, mock_load_config, mock_validate, mock_build_graph, mock_app, tmp_path, capsys
    ):
        output_dir = str(tmp_path / "logs")
        os.makedirs(output_dir, exist_ok=True)
        # Create a fake checkpoint
        cp = tmp_path / "logs" / "checkpoint.json"
        cp.write_text(json.dumps({"iteration": 5, "coverage": 0.675}))

        config = _make_config(output_dir=output_dir)
        mock_load_config.return_value = config
        mock_build_graph.return_value = MagicMock()

        logging.getLogger().handlers.clear()
        cli(["--config", "c.yaml"])

        captured = capsys.readouterr()
        assert "Checkpoint exists" in captured.err
        assert "iter 5" in captured.err
        assert "67.5%" in captured.err

    @patch("tui.app.ISARecoveryApp")
    @patch("main.build_graph")
    @patch("main.validate_config", side_effect=lambda c, **kw: c)
    @patch("main.load_config")
    def test_no_warning_without_checkpoint(
        self, mock_load_config, mock_validate, mock_build_graph, mock_app, tmp_path, capsys
    ):
        output_dir = str(tmp_path / "logs")
        os.makedirs(output_dir, exist_ok=True)

        config = _make_config(output_dir=output_dir)
        mock_load_config.return_value = config
        mock_build_graph.return_value = MagicMock()

        logging.getLogger().handlers.clear()
        cli(["--config", "c.yaml"])

        captured = capsys.readouterr()
        assert "Checkpoint exists" not in captured.err
