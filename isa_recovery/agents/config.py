"""Configuration loading and validation for the ISA Recovery pipeline."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


@dataclass
class ProjectConfig:
    name: str
    assembly_path: str
    endianness: str = "auto"


@dataclass
class ModelConfig:
    provider: str = "anthropic"
    name: str = "claude-sonnet-4-20250514"
    temperature: float = 0.0
    max_tokens: int = 4096


@dataclass
class SupervisorConfig:
    min_coverage_delta: float = 0.005
    max_stall_iterations: int = 3
    human_review: bool = True
    max_iterations: int = 100


@dataclass
class KnowledgeConfig:
    confirmation_threshold: float = 0.85
    min_samples_to_confirm: int = 20


@dataclass
class SleighReferenceConfig:
    excluded_architectures: list[str] = field(default_factory=list)


@dataclass
class ErrorHandlingConfig:
    agent_max_retries: int = 2
    supervisor_max_alternatives: int = 3
    supervisor_max_alternatives_auto: int = 5
    critical_failure_always_pause: bool = True
    log_level: str = "DEBUG"


@dataclass
class LoggingConfig:
    level: str = "DEBUG"
    output_dir: str = "./logs"
    trace_langsmith: bool = True


@dataclass
class GhidraConfig:
    install_path: str = "/opt/ghidra"
    headless: bool = True


@dataclass
class SubSplitConfig:
    """Configuration for bootstrap-time cluster sub-splitting.

    See ``isa_recovery/isatools/cluster_subsplit.py`` for the algorithm
    and ``wiki/docs/isatools/cluster-subsplit.md`` for the rationale.
    All defaults are tuned for safety; disabling is opt-out.
    """

    enabled: bool = True
    enable_approach1: bool = True
    enable_approach2: bool = True
    statistical_threshold: float = 0.8
    contiguous_only: bool = True
    max_leaves: int = 4  # 0 disables the gate
    enable_pre_split_dedup: bool = True
    enable_post_split_dedup: bool = False


@dataclass
class PipelineConfig:
    """Top-level configuration composing all sections."""

    project: ProjectConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    agent_models: dict[str, ModelConfig] = field(default_factory=dict)
    supervisor: SupervisorConfig = field(default_factory=SupervisorConfig)
    knowledge: KnowledgeConfig = field(default_factory=KnowledgeConfig)
    sleigh_reference: SleighReferenceConfig = field(
        default_factory=SleighReferenceConfig
    )
    error_handling: ErrorHandlingConfig = field(default_factory=ErrorHandlingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    ghidra: GhidraConfig = field(default_factory=GhidraConfig)
    subsplit: SubSplitConfig = field(default_factory=SubSplitConfig)

    def model_for_agent(self, agent: str) -> ModelConfig:
        """Return the model config for *agent*, falling back to global ``model``."""
        return self.agent_models.get(agent, self.model)


def load_config(path: str | Path) -> PipelineConfig:
    """Load pipeline configuration from a YAML file.

    Validates required fields and applies defaults for optional ones.
    Raises ValueError for missing required fields or invalid values.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping, got {type(raw).__name__}")

    # --- Required: project section ---
    if "project" not in raw:
        raise ValueError("Config missing required section: 'project'")
    proj = raw["project"]
    if not isinstance(proj, dict):
        raise ValueError("'project' must be a mapping")
    for req in ("name", "assembly_path"):
        if req not in proj:
            raise ValueError(f"'project' missing required field: '{req}'")

    project = ProjectConfig(
        name=proj["name"],
        assembly_path=proj["assembly_path"],
        endianness=proj.get("endianness", "auto"),
    )

    # --- Optional sections (defaults applied via dataclass) ---
    def _build(cls, section_name):
        section = raw.get(section_name, {})
        if section is None:
            section = {}
        if not isinstance(section, dict):
            raise ValueError(f"'{section_name}' must be a mapping")
        # Filter to only known fields
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in section.items() if k in known}
        return cls(**filtered)

    # --- Per-agent model overrides (merge with global model defaults) ---
    global_model = _build(ModelConfig, "model")
    agent_models: dict[str, ModelConfig] = {}
    raw_agent_models = raw.get("agent_models", {})
    if raw_agent_models is None:
        raw_agent_models = {}
    if not isinstance(raw_agent_models, dict):
        raise ValueError("'agent_models' must be a mapping")
    for agent_name, overrides in raw_agent_models.items():
        if not isinstance(overrides, dict):
            raise ValueError(f"'agent_models.{agent_name}' must be a mapping")
        merged = {
            "provider": overrides.get("provider", global_model.provider),
            "name": overrides.get("name", global_model.name),
            "temperature": overrides.get("temperature", global_model.temperature),
            "max_tokens": overrides.get("max_tokens", global_model.max_tokens),
        }
        agent_models[agent_name] = ModelConfig(**merged)

    return PipelineConfig(
        project=project,
        model=global_model,
        agent_models=agent_models,
        supervisor=_build(SupervisorConfig, "supervisor"),
        knowledge=_build(KnowledgeConfig, "knowledge"),
        sleigh_reference=_build(SleighReferenceConfig, "sleigh_reference"),
        error_handling=_build(ErrorHandlingConfig, "error_handling"),
        logging=_build(LoggingConfig, "logging"),
        ghidra=_build(GhidraConfig, "ghidra"),
        subsplit=_build(SubSplitConfig, "subsplit"),
    )


def validate_config(
    config: PipelineConfig, config_dir: Path | None = None,
) -> PipelineConfig:
    """Validate semantic correctness and resolve relative paths.

    Raises ValueError for fatal misconfigurations.
    Logs warnings for non-fatal issues (missing Ghidra, missing API key).
    """
    base = config_dir or Path.cwd()

    # Resolve project paths relative to config directory
    assembly_path = Path(config.project.assembly_path)

    if not assembly_path.is_absolute():
        assembly_path = (base / assembly_path).resolve()

    if not assembly_path.is_file():
        raise ValueError(f"assembly_path does not exist: {assembly_path}")

    project = replace(
        config.project,
        assembly_path=str(assembly_path),
    )

    # Resolve logging output_dir
    log_dir = Path(config.logging.output_dir)
    if not log_dir.is_absolute():
        log_dir = (base / log_dir).resolve()
    logging_cfg = replace(config.logging, output_dir=str(log_dir))

    # Warn about Ghidra (non-fatal — pipeline works without it)
    ghidra_path = Path(config.ghidra.install_path)
    if not ghidra_path.is_dir():
        logger.warning(
            "Ghidra not found at '%s' — Ghidra-based features will be unavailable",
            config.ghidra.install_path,
        )

    # Warn about missing API key (non-fatal — user may set it later)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        logger.warning("ANTHROPIC_API_KEY not set — LLM calls will fail")

    return replace(config, project=project, logging=logging_cfg)
