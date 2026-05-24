# Running the Pipeline

## CLI Usage

```bash
python -m main --config config.yaml [--resume] [--headless] [--log-level LEVEL]
```

| Flag           | Description                                   |
| -------------- | --------------------------------------------- |
| `--config`     | **Required.** Path to YAML config file.       |
| `--resume`     | Resume from last checkpoint in output dir.    |
| `--headless`   | Run without TUI, log to stdout.               |
| `--log-level`  | Override log level: `DEBUG`, `INFO`, `WARNING`, `ERROR`. |

## Docker Run Script

`docker/run.sh` wraps the Docker workflow into a single command. It takes a directory containing `config.yaml`, the binary, and the `.asm` file, and writes output to `<dir>/output/`.

```bash
./docker/run.sh <dir>
```

**Example:**

```bash
./docker/run.sh integration_tests/mips
```

The script:

1. Sources `.env` from the project root if `ANTHROPIC_API_KEY` is not set
2. Verifies `config.yaml` exists in the input directory
3. Creates `<dir>/output/` for results
4. Builds the Docker image (cached) and starts the container
5. Mounts the input directory read-only at `/data/input` and output at `/data/output`

**Environment variables:**

| Variable         | Default | Description                              |
| ---------------- | ------- | ---------------------------------------- |
| `ANTHROPIC_API_KEY` | —    | Required. Loaded from `.env` if not set. |
| `HEADLESS`       | `1`     | Set to `0` to launch the TUI inside the container. |
| `RESUME`         | `0`     | Set to `1` to resume from a checkpoint.  |

**Resume a previous run:**

```bash
RESUME=1 ./docker/run.sh integration_tests/mips
```

!!! note
    Paths in `config.yaml` must use `/data/input/` as the prefix (the container mount point), not local paths. See [Configuration](../getting-started/configuration.md).

---

## Modes

### TUI Mode (default)

```bash
python -m main --config config.yaml
```

Launches the interactive Textual dashboard. See [TUI Guide](../tui/guide.md).

### Headless Mode

```bash
python -m main --config config.yaml --headless
```

Streams pipeline execution to stdout with human-readable progress summaries after each node. Suitable for CI, remote servers, or piping to log files.

**Output includes:**

- Node completion summaries (cluster processed, coverage change)
- Coverage reports at pipeline end
- Error messages and warnings

### Resume Mode

```bash
python -m main --config config.yaml --resume
```

Loads the last checkpoint from `logging.output_dir` and continues processing.

**What's restored:** iteration count, coverage, knowledge base, text analyses, bit mappings, cluster statuses, priority clusters.

**What's re-derived:** binary data and instructions are re-parsed from the paths in the config file (not stored in checkpoints).

If a checkpoint exists but `--resume` is not specified, the pipeline warns and starts fresh.

## Startup Flow

1. Load `.env` file (if present)
2. Parse CLI arguments
3. Load and validate config from YAML
4. Set up structured logging (see [Logging](logging.md))
5. Check for existing checkpoint
6. Build LangGraph pipeline via `build_graph()`
7. Route to TUI or headless execution
8. On each supervisor node completion: save checkpoint
9. Print final coverage report

## Output Directory

All output goes to `logging.output_dir` (default: `./logs`):

```
logs/
├── pipeline.log              # Main pipeline log
├── errors.log                # ERROR+ messages only
├── knowledge_base.log        # KB changes
├── isa_database.log          # ISA database changes
├── unknown.log               # Unknown queue rebuilds
├── checkpoint.json           # Resumable pipeline state
├── agents/                   # Per-agent log files
│   ├── text_interpreter.log
│   ├── bit_interpreter.log
│   ├── knowledge_manager.log
│   └── supervisor.log
└── conversations/            # Markdown transcripts
    ├── text_interpreter_iter1.md
    ├── bit_interpreter_iter1.md
    └── ...
```

## Headless Progress Output

In headless mode, `_print_node_summary(node_name, state)` prints after each graph node:

```
── supervisor (iteration 5) ──
  Cluster: c_4b_033 → DONE
  Coverage: 34.2% (+2.1%)
  Decision: continue
```

At pipeline end, `_print_coverage_report(state)` lists:

- Total coverage percentage
- Uncovered clusters with member counts
- Low-confidence knowledge entries

---

## Step-by-Step Scripts

The `scripts/` directory contains standalone tools for running each pipeline step independently. This is useful for debugging, testing individual agents, and understanding the pipeline's behavior on specific clusters.

### Workflow

Each script feeds into the next. The typical flow:

```mermaid
flowchart LR
    A["<b>cluster.py</b><br/><i>objdump → clusters.json</i>"] --> B["<b>text_interpret.py</b><br/><i>cluster → text_analyses.json</i>"]
    B --> C["<b>bit_interpret.py</b><br/><i>cluster + text → bit_mappings.json</i>"]

    D["<b>analyze_cluster.py</b><br/><i>full pipeline for one cluster</i>"]

    style D fill:#3a3a5c,stroke:#6666aa,color:#fff
```

You can run them individually (top row) or use `analyze_cluster.py` to chain all steps automatically.

### `cluster.py` — Clustering

Runs the deterministic clustering algorithm on an objdump file. Produces a JSON file with all clusters and optionally an interactive HTML report.

```bash
python scripts/cluster.py <objdump> <output_json> [--endianness little|big] [--html PATH]
```

| Argument | Description |
|----------|-------------|
| `objdump` | Path to objdump disassembly file |
| `output_json` | Path to write clusters JSON |
| `--endianness` | Byte endianness: `little` (default) or `big` |
| `--html PATH` | Generate an interactive HTML report at this path |

**Example:**

```bash
python scripts/cluster.py integration_tests/legv8/legv8.asm \
    integration_tests/legv8/clusters.json \
    --html integration_tests/legv8/report.html
```

The HTML report provides expandable cluster details, sortable table, and bit mask visualization.

### `text_interpret.py` — Text Interpreter

Runs the text interpreter LLM on a single cluster. Accumulates results in the output JSON (existing entries are preserved).

```bash
python scripts/text_interpret.py <clusters_json> <cluster_id> <output_json> [--model MODEL] [--temperature T]
```

| Argument | Description |
|----------|-------------|
| `clusters_json` | Clusters JSON from `cluster.py` |
| `cluster_id` | Cluster to analyze (e.g., `c_4b_024`) |
| `output_json` | Path to output JSON (accumulates results across runs) |
| `--model` | LLM model (default: `claude-sonnet-4-20250514`) |
| `--temperature` | Temperature (default: `0.0`) |

**Example:**

```bash
python scripts/text_interpret.py integration_tests/legv8/clusters.json \
    c_4b_024 \
    integration_tests/legv8/text_analyses.json
```

Run multiple clusters by calling the script repeatedly — results accumulate in the same output file:

```bash
for id in c_4b_024 c_4b_032 c_4b_004; do
    python scripts/text_interpret.py clusters.json "$id" text_analyses.json
done
```

### `bit_interpret.py` — Bit Interpreter

Runs the deterministic bit analysis and optionally the LLM on a single cluster. Requires an existing text analysis for the cluster.

```bash
python scripts/bit_interpret.py <clusters_json> <text_analyses_json> <cluster_id> <output_json> \
    [--model MODEL] [--temperature T] [--force-llm]
```

| Argument | Description |
|----------|-------------|
| `clusters_json` | Clusters JSON from `cluster.py` |
| `text_analyses_json` | Text analyses JSON from `text_interpret.py` |
| `cluster_id` | Cluster to analyze |
| `output_json` | Path to output JSON (accumulates results) |
| `--model` | LLM model for fallback (default: `claude-sonnet-4-20250514`) |
| `--temperature` | Temperature (default: `0.0`) |
| `--force-llm` | Force LLM call even if deterministic analysis resolves everything |

**Example:**

```bash
python scripts/bit_interpret.py integration_tests/legv8/clusters.json \
    integration_tests/legv8/text_analyses.json \
    c_4b_024 \
    integration_tests/legv8/bit_mappings.json
```

The script prints whether each field was resolved deterministically or by the LLM, and reports any split requests.

### `analyze_cluster.py` — Full Pipeline (Single Cluster)

Chains text interpreter → bit interpreter → split → recurse on sub-clusters. This is the most convenient way to test the full pipeline on one cluster without running the supervisor.

```bash
python scripts/analyze_cluster.py <clusters_json> <cluster_id> <output_dir> \
    [--model MODEL] [--temperature T]
```

| Argument | Description |
|----------|-------------|
| `clusters_json` | Clusters JSON from `cluster.py` |
| `cluster_id` | Cluster to analyze |
| `output_dir` | Directory for output files |
| `--model` | LLM model (default: `claude-sonnet-4-20250514`) |
| `--temperature` | Temperature (default: `0.0`) |

**Example:**

```bash
python scripts/analyze_cluster.py integration_tests/legv8/clusters.json \
    c_4b_024 \
    integration_tests/legv8/output/
```

**Output files:**

| File | Content |
|------|---------|
| `text_analyses.json` | Text analyses for the cluster (and sub-clusters if split) |
| `bit_mappings.json` | Bit mappings for the cluster (and sub-clusters if split) |
| `summary.txt` | Human-readable summary of all results |

The script handles cluster splitting automatically (max depth 3): if the bit interpreter detects a format selector, it splits the cluster and recursively analyzes each sub-cluster.

### `bench_text_interpret.py` — Model Benchmark

Runs the text interpreter across multiple models on a fixed set of clusters to compare quality and latency.

```bash
python scripts/bench_text_interpret.py <output_dir> [--models MODEL ...] [--clusters-file PATH]
```

| Argument | Description |
|----------|-------------|
| `output_dir` | Directory for benchmark results |
| `--models` | Models to test: `haiku`, `sonnet`, `opus` (default: `haiku sonnet`) |
| `--clusters-file` | Custom JSON file with cluster definitions (overrides defaults) |

**Example:**

```bash
python scripts/bench_text_interpret.py output/bench --models haiku sonnet opus
```

### End-to-End Example

Analyzing a LEGv8 binary from scratch:

```bash
# 1. Cluster the objdump
python scripts/cluster.py legv8.asm clusters.json --html report.html

# 2. Pick a cluster from the report, run text interpreter
python scripts/text_interpret.py clusters.json c_4b_024 text_analyses.json

# 3. Run bit interpreter (uses text analysis from step 2)
python scripts/bit_interpret.py clusters.json text_analyses.json c_4b_024 bit_mappings.json

# Or: run the full pipeline on one cluster in a single command
python scripts/analyze_cluster.py clusters.json c_4b_024 output/
```
