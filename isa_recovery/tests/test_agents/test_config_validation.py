"""Tests for validate_config in agents/config.py (HIGH 7)."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from agents.config import PipelineConfig, ProjectConfig, LoggingConfig, validate_config


def _make_config(assembly_path="a.asm", output_dir="./logs"):
    return PipelineConfig(
        project=ProjectConfig(name="test", assembly_path=assembly_path),
        logging=LoggingConfig(output_dir=output_dir),
    )


class TestValidateConfig:
    def test_resolves_relative_paths(self, tmp_path):
        (tmp_path / "fw.asm").write_text("0x0: 0001 nop")
        config = _make_config(assembly_path="fw.asm")
        result = validate_config(config, config_dir=tmp_path)
        assert Path(result.project.assembly_path).is_absolute()

    def test_raises_on_missing_assembly(self, tmp_path):
        config = _make_config(assembly_path="missing.asm")
        with pytest.raises(ValueError, match="assembly_path does not exist"):
            validate_config(config, config_dir=tmp_path)

    def test_resolves_log_dir(self, tmp_path):
        (tmp_path / "fw.asm").write_text("nop")
        config = _make_config(assembly_path="fw.asm", output_dir="./out")
        result = validate_config(config, config_dir=tmp_path)
        assert Path(result.logging.output_dir).is_absolute()

    def test_absolute_paths_unchanged(self, tmp_path):
        asm_path = tmp_path / "fw.asm"
        asm_path.write_text("nop")
        config = _make_config(assembly_path=str(asm_path))
        result = validate_config(config, config_dir=tmp_path)
        assert result.project.assembly_path == str(asm_path)

    def test_warns_on_missing_ghidra(self, tmp_path, caplog):
        (tmp_path / "fw.asm").write_text("nop")
        config = _make_config(assembly_path="fw.asm")
        with caplog.at_level("WARNING"):
            validate_config(config, config_dir=tmp_path)
        assert any("Ghidra not found" in r.message for r in caplog.records)

    @patch.dict(os.environ, {}, clear=True)
    def test_warns_on_missing_api_key(self, tmp_path, caplog):
        (tmp_path / "fw.asm").write_text("nop")
        config = _make_config(assembly_path="fw.asm")
        env = dict(os.environ)
        env.pop("ANTHROPIC_API_KEY", None)
        with patch.dict(os.environ, env, clear=True), caplog.at_level("WARNING"):
            validate_config(config, config_dir=tmp_path)
        assert any("ANTHROPIC_API_KEY" in r.message for r in caplog.records)
