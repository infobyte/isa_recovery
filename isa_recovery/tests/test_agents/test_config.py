"""Tests for agents.config — YAML config loading and validation."""

import tempfile
from pathlib import Path

import pytest

from agents.config import (
    ErrorHandlingConfig,
    GhidraConfig,
    KnowledgeConfig,
    LoggingConfig,
    ModelConfig,
    PipelineConfig,
    ProjectConfig,
    SleighReferenceConfig,
    SupervisorConfig,
    load_config,
)


def _write_yaml(content: str) -> Path:
    """Write YAML content to a temp file and return its path."""
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    f.write(content)
    f.close()
    return Path(f.name)


MINIMAL_YAML = """\
project:
  name: "test-project"
  assembly_path: "./test.asm"
"""

FULL_YAML = """\
project:
  name: "jieli-pi32v2"
  assembly_path: "./firmware.asm"
  endianness: "little"

model:
  provider: "anthropic"
  name: "claude-sonnet-4-20250514"
  temperature: 0.1

supervisor:
  min_coverage_delta: 0.01
  max_stall_iterations: 5
  human_review: false
  max_iterations: 50

knowledge:
  confirmation_threshold: 0.9
  min_samples_to_confirm: 30

sleigh_reference:
  excluded_architectures: ["x86", "arm"]

error_handling:
  agent_max_retries: 3
  supervisor_max_alternatives: 4
  supervisor_max_alternatives_auto: 6
  critical_failure_always_pause: false
  log_level: "INFO"

logging:
  level: "INFO"
  output_dir: "./output/logs"
  trace_langsmith: false

ghidra:
  install_path: "/usr/local/ghidra"
  headless: false
"""


# ── load_config: happy paths ──


class TestLoadConfigMinimal:
    def test_loads_minimal(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(path)
        assert isinstance(cfg, PipelineConfig)
        assert cfg.project.name == "test-project"
        assert cfg.project.assembly_path == "./test.asm"

    def test_defaults_endianness_to_auto(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(path)
        assert cfg.project.endianness == "auto"

    def test_defaults_model(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(path)
        assert cfg.model.provider == "anthropic"
        assert cfg.model.temperature == 0.0

    def test_defaults_supervisor(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(path)
        assert cfg.supervisor.human_review is True
        assert cfg.supervisor.max_iterations == 100
        assert cfg.supervisor.min_coverage_delta == 0.005
        assert cfg.supervisor.max_stall_iterations == 3

    def test_defaults_knowledge(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(path)
        assert cfg.knowledge.confirmation_threshold == 0.85
        assert cfg.knowledge.min_samples_to_confirm == 20

    def test_defaults_sleigh_reference(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(path)
        assert cfg.sleigh_reference.excluded_architectures == []

    def test_defaults_error_handling(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(path)
        assert cfg.error_handling.agent_max_retries == 2
        assert cfg.error_handling.supervisor_max_alternatives == 3
        assert cfg.error_handling.supervisor_max_alternatives_auto == 5
        assert cfg.error_handling.critical_failure_always_pause is True

    def test_defaults_logging(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(path)
        assert cfg.logging.level == "DEBUG"
        assert cfg.logging.output_dir == "./logs"

    def test_defaults_ghidra(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(path)
        assert cfg.ghidra.install_path == "/opt/ghidra"
        assert cfg.ghidra.headless is True


class TestLoadConfigFull:
    def test_loads_all_sections(self):
        path = _write_yaml(FULL_YAML)
        cfg = load_config(path)
        assert cfg.project.name == "jieli-pi32v2"
        assert cfg.project.endianness == "little"
        assert cfg.model.temperature == 0.1
        assert cfg.supervisor.max_iterations == 50
        assert cfg.supervisor.human_review is False
        assert cfg.knowledge.confirmation_threshold == 0.9
        assert cfg.sleigh_reference.excluded_architectures == ["x86", "arm"]
        assert cfg.error_handling.agent_max_retries == 3
        assert cfg.error_handling.critical_failure_always_pause is False
        assert cfg.logging.level == "INFO"
        assert cfg.logging.trace_langsmith is False
        assert cfg.ghidra.install_path == "/usr/local/ghidra"
        assert cfg.ghidra.headless is False


# ── load_config: validation errors ──


class TestLoadConfigErrors:
    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")

    def test_missing_project(self):
        path = _write_yaml("model:\n  provider: anthropic\n")
        with pytest.raises(ValueError, match="project"):
            load_config(path)

    def test_missing_project_name(self):
        path = _write_yaml("project:\n  assembly_path: ./b\n")
        with pytest.raises(ValueError, match="name"):
            load_config(path)

    def test_missing_assembly_path(self):
        path = _write_yaml("project:\n  name: test\n")
        with pytest.raises(ValueError, match="assembly_path"):
            load_config(path)

    def test_non_mapping_root(self):
        path = _write_yaml("- item1\n- item2\n")
        with pytest.raises(ValueError, match="mapping"):
            load_config(path)

    def test_non_mapping_project(self):
        path = _write_yaml("project: just_a_string\n")
        with pytest.raises(ValueError, match="project.*mapping"):
            load_config(path)

    def test_non_mapping_section(self):
        path = _write_yaml(MINIMAL_YAML + "model: not_a_dict\n")
        with pytest.raises(ValueError, match="model.*mapping"):
            load_config(path)


class TestLoadConfigEdgeCases:
    def test_unknown_keys_ignored(self):
        """Extra keys in YAML are silently ignored (forward-compat)."""
        yaml_content = MINIMAL_YAML + "model:\n  provider: anthropic\n  future_field: 42\n"
        path = _write_yaml(yaml_content)
        cfg = load_config(path)
        assert cfg.model.provider == "anthropic"

    def test_null_section_uses_defaults(self):
        yaml_content = MINIMAL_YAML + "model:\n"
        path = _write_yaml(yaml_content)
        cfg = load_config(path)
        assert cfg.model.provider == "anthropic"

    def test_accepts_path_object(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(Path(path))
        assert cfg.project.name == "test-project"

    def test_accepts_string_path(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(str(path))
        assert cfg.project.name == "test-project"


class TestAgentModels:
    """Per-agent model override loading and model_for_agent resolution."""

    def test_omitted_defaults_to_empty(self):
        path = _write_yaml(MINIMAL_YAML)
        cfg = load_config(path)
        assert cfg.agent_models == {}

    def test_null_section_defaults_to_empty(self):
        path = _write_yaml(MINIMAL_YAML + "agent_models:\n")
        cfg = load_config(path)
        assert cfg.agent_models == {}

    def test_override_name_only(self):
        yaml_content = MINIMAL_YAML + (
            "model:\n"
            "  name: claude-sonnet-4-20250514\n"
            "  temperature: 0.1\n"
            "agent_models:\n"
            "  bit_interpreter:\n"
            "    name: claude-opus-4-20250514\n"
        )
        path = _write_yaml(yaml_content)
        cfg = load_config(path)
        bm = cfg.agent_models["bit_interpreter"]
        assert bm.name == "claude-opus-4-20250514"
        # Inherits from global model
        assert bm.temperature == 0.1
        assert bm.provider == "anthropic"

    def test_override_temperature_only(self):
        yaml_content = MINIMAL_YAML + (
            "agent_models:\n"
            "  supervisor:\n"
            "    temperature: 0.3\n"
        )
        path = _write_yaml(yaml_content)
        cfg = load_config(path)
        sm = cfg.agent_models["supervisor"]
        assert sm.temperature == 0.3
        assert sm.name == cfg.model.name

    def test_multiple_agents(self):
        yaml_content = MINIMAL_YAML + (
            "agent_models:\n"
            "  bit_interpreter:\n"
            "    name: claude-opus-4-20250514\n"
            "  text_interpreter:\n"
            "    name: claude-haiku-4-5-20251001\n"
        )
        path = _write_yaml(yaml_content)
        cfg = load_config(path)
        assert len(cfg.agent_models) == 2
        assert cfg.agent_models["bit_interpreter"].name == "claude-opus-4-20250514"
        assert cfg.agent_models["text_interpreter"].name == "claude-haiku-4-5-20251001"

    def test_non_mapping_raises(self):
        path = _write_yaml(MINIMAL_YAML + "agent_models: bad_value\n")
        with pytest.raises(ValueError, match="agent_models.*mapping"):
            load_config(path)

    def test_non_mapping_agent_entry_raises(self):
        yaml_content = MINIMAL_YAML + (
            "agent_models:\n"
            "  bit_interpreter: just_a_string\n"
        )
        path = _write_yaml(yaml_content)
        with pytest.raises(ValueError, match="agent_models.bit_interpreter.*mapping"):
            load_config(path)

    def test_model_for_agent_returns_override(self):
        cfg = PipelineConfig(
            project=ProjectConfig(name="t", assembly_path="b"),
            model=ModelConfig(name="default-model"),
            agent_models={"bit_interpreter": ModelConfig(name="big-model")},
        )
        assert cfg.model_for_agent("bit_interpreter").name == "big-model"

    def test_model_for_agent_falls_back_to_global(self):
        cfg = PipelineConfig(
            project=ProjectConfig(name="t", assembly_path="b"),
            model=ModelConfig(name="default-model"),
        )
        assert cfg.model_for_agent("bit_interpreter").name == "default-model"
