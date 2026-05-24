# Quickstart

## Prerequisites

- Python 3.11+
- An Anthropic API key (`ANTHROPIC_API_KEY` environment variable)
- A firmware binary and its objdump output
- Optional: Ghidra (for SLEIGH compilation and validation)

## Install

```bash
git clone <repo-url> && cd isa-recovery
pip install -e ".[all]"
```

The `[all]` extra installs agents (LangGraph, LangChain), TUI (Textual, Rich), and docs (MkDocs) dependencies. For a minimal install use `pip install -e ".[agents]"`.

Individual extras:

| Extra    | Packages                                    |
| -------- | ------------------------------------------- |
| `agents` | langgraph, langchain-anthropic, langchain-core |
| `tui`    | textual, rich                               |
| `docs`   | mkdocs, mkdocs-material                     |
| `dev`    | pytest, pytest-cov, pytest-asyncio          |

## Configure

Copy the sample config and edit it:

```bash
cp config.sample.yaml config.yaml
```

At minimum, set these fields:

```yaml
project:
  name: my-firmware
  assembly_path: ./path/to/objdump.txt
  endianness: little  # or "big" or "auto"

model:
  provider: anthropic
  name: claude-sonnet-4-20250514
  temperature: 0.0
```

Set your API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Or create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=sk-ant-...
```

## Run

### Interactive (TUI)

```bash
python -m main --config config.yaml
```

This launches the Textual dashboard with live cluster progress, conversation logs, and a knowledge browser.

### Headless

```bash
python -m main --config config.yaml --headless
```

Logs progress to stdout. Suitable for CI or unattended runs.

### Resume from Checkpoint

```bash
python -m main --config config.yaml --resume
```

Loads the last checkpoint from the output directory and continues where it left off. Binary data and instructions are re-derived from config; knowledge, analyses, and cluster statuses are restored.

## Expected Output

The pipeline writes to the configured `logging.output_dir` (default `./logs`):

```
logs/
├── pipeline.log           # Main pipeline log
├── errors.log             # ERROR+ messages
├── knowledge_base.log     # KB changes
├── isa_database.log       # ISA database changes
├── unknown.log            # Unknown queue rebuilds
├── agents/                # Per-agent conversation logs
│   ├── text_interpreter.log
│   ├── bit_interpreter.log
│   └── ...
├── conversations/         # Markdown transcripts per iteration
│   ├── text_interpreter_iter1.md
│   └── ...
└── checkpoint.json        # Resumable state
```

## CLI Reference

```
usage: main.py [-h] --config CONFIG [--resume] [--headless] [--log-level {DEBUG,INFO,WARNING,ERROR}]

options:
  --config CONFIG       Path to YAML config file (required)
  --resume              Resume from last checkpoint
  --headless            Run without TUI (log to stdout)
  --log-level LEVEL     Override log level (DEBUG|INFO|WARNING|ERROR)
```
