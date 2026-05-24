# Configuration Reference

The pipeline is configured via a YAML file passed with `--config`. All paths are resolved relative to the config file's directory.

## Full Reference

```yaml
# ─── Project ───────────────────────────────────────────────
project:
  name: my-firmware               # Project name (used in logs, output dirs)
  assembly_path: ./objdump.txt    # Path to objdump disassembly output
  endianness: little              # "little", "big", or "auto"

# ─── Model ─────────────────────────────────────────────────
model:
  provider: anthropic             # LLM provider (default: "anthropic")
  name: claude-sonnet-4-20250514  # Model name
  temperature: 0.0                # Base temperature (varies on retries)

# ─── Supervisor ────────────────────────────────────────────
supervisor:
  max_iterations: 100             # Hard cap on pipeline iterations
  max_stall_iterations: 3         # Terminate after N iterations with no progress
  min_coverage_delta: 0.005       # Minimum coverage gain to count as progress
  human_review: true              # Enable escalation to human (TUI interrupt)

# ─── Knowledge ─────────────────────────────────────────────
knowledge:
  confirmation_threshold: 0.85    # Confidence needed to auto-confirm hypothesis
  min_samples_to_confirm: 20      # Minimum cluster members for auto-confirmation

# ─── Error Handling ────────────────────────────────────────
error_handling:
  agent_max_retries: 2            # Default retry count per agent invocation
  supervisor_max_alternatives: 3  # Max alternative approaches supervisor can try
  critical_failure_always_pause: true  # Pause on critical errors for human review
  log_level: DEBUG                # Error handler log level

# ─── Logging ───────────────────────────────────────────────
logging:
  level: DEBUG                    # Root log level (DEBUG|INFO|WARNING|ERROR)
  output_dir: ./logs              # Output directory for all logs and checkpoints
  trace_langsmith: true           # Enable LangSmith tracing (if configured)

# ─── Ghidra (optional) ─────────────────────────────────────
ghidra:
  install_path: /opt/ghidra       # Ghidra installation directory
  headless: true                  # Use headless Ghidra for SLEIGH compilation

# ─── SLEIGH Reference (optional) ──────────────────────────
sleigh_reference:
  excluded_architectures: []      # Architectures to skip when searching SLEIGH docs
```

## Sections

### `project`

| Key             | Type   | Default | Description                                             |
| --------------- | ------ | ------- | ------------------------------------------------------- |
| `name`          | string | —       | **Required.** Project identifier.                       |
| `assembly_path` | string | —       | **Required.** Path to objdump disassembly.              |
| `endianness`    | string | `auto`  | Byte order: `little`, `big`, or `auto` (detect from disassembly). |

### `model`

| Key           | Type   | Default                      | Description                        |
| ------------- | ------ | ---------------------------- | ---------------------------------- |
| `provider`    | string | `anthropic`                  | LLM provider.                      |
| `name`        | string | `claude-sonnet-4-20250514` | Model identifier.                  |
| `temperature` | float  | `0.0`                        | Base temperature. Retries add +0.1 per attempt (capped at 1.0). |

Per-agent model overrides can be specified with a `models` map at the top level:

```yaml
models:
  supervisor:
    name: claude-sonnet-4-20250514
    temperature: 0.2
```

Accessed via `config.model_for_agent(agent_name)`.

### `supervisor`

| Key                    | Type  | Default | Description                                              |
| ---------------------- | ----- | ------- | -------------------------------------------------------- |
| `max_iterations`       | int   | `100`   | Hard cap on total pipeline iterations.                   |
| `max_stall_iterations` | int   | `3`     | Terminate after this many iterations with coverage delta below threshold. |
| `min_coverage_delta`   | float | `0.005` | Minimum coverage gain per iteration to count as progress. |
| `human_review`         | bool  | `true`  | Allow supervisor to escalate to human via TUI interrupt. |

### `knowledge`

| Key                      | Type  | Default | Description                                        |
| ------------------------ | ----- | ------- | -------------------------------------------------- |
| `confirmation_threshold` | float | `0.85`  | Confidence threshold for auto-confirming hypotheses. |
| `min_samples_to_confirm` | int   | `20`    | Minimum cluster members before auto-confirmation.   |

### `error_handling`

| Key                            | Type | Default | Description                                      |
| ------------------------------ | ---- | ------- | ------------------------------------------------ |
| `agent_max_retries`            | int  | `2`     | Default retry budget per agent invocation.        |
| `supervisor_max_alternatives`  | int  | `3`     | Max alternative approaches before escalating.     |
| `critical_failure_always_pause`| bool | `true`  | Always pause on critical errors for human input.  |
| `log_level`                    | str  | `DEBUG` | Error handler log verbosity.                      |

### `logging`

| Key              | Type   | Default  | Description                              |
| ---------------- | ------ | -------- | ---------------------------------------- |
| `level`          | string | `DEBUG`  | Root log level.                           |
| `output_dir`     | string | `./logs` | Output directory for logs and checkpoints. |
| `trace_langsmith`| bool   | `true`   | Enable LangSmith tracing if available.    |

## Environment Variables

| Variable            | Description                         |
| ------------------- | ----------------------------------- |
| `ANTHROPIC_API_KEY` | Anthropic API key. **Required.**    |

The pipeline loads `.env` files from the project root automatically (no external dependency required).
