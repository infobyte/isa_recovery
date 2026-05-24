# Docker

## Multi-Stage Build

The `Dockerfile` uses a two-stage build:

1. **`ghidra-download`** — Downloads and extracts Ghidra 12.0.3 (x86_64 only)
2. **`runtime`** — Python 3.11 slim image with JDK 17 for Ghidra, installs the package with `pip install -e ".[all]"`

Key paths inside the container:

| Path                   | Purpose                              |
| ---------------------- | ------------------------------------ |
| `/app`                 | Application root                     |
| `/opt/ghidra`          | Ghidra installation                  |
| `/usr/local/bin/sleigh` | Symlink to SLEIGH compiler          |
| `/data/input`          | Mount point for firmware + objdump   |
| `/data/output`         | Pipeline output (logs, checkpoints)  |
| `/data/checkpoints`    | Checkpoint storage                   |

The healthcheck verifies that `agents` and `isatools` modules import successfully.

## Docker Compose

Use `docker-compose.real-mac.yml` for macOS development:

```bash
docker compose -f docker-compose.real-mac.yml up
```

### Volume Mounts

Mount your input files and capture output:

```yaml
volumes:
  - ./firmware:/data/input:ro        # Binary + objdump (read-only)
  - ./output:/data/output            # Logs, checkpoints, SLEIGH output
```

### Config Inside Container

The config file should reference container paths:

```yaml
project:
  assembly_path: /data/input/objdump.txt

logging:
  output_dir: /data/output
```

### Environment

Pass your API key via the environment:

```yaml
environment:
  - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
```

Or use an `.env` file:

```yaml
env_file:
  - .env
```

## Building Manually

```bash
docker build -t isa-recovery .
docker run -v ./firmware:/data/input:ro \
           -v ./output:/data/output \
           -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY \
           isa-recovery \
           --config /app/config.yaml --headless
```

The entrypoint is `/app/docker/entrypoint.sh`, which delegates to the `isa-recovery` CLI with any additional arguments.
