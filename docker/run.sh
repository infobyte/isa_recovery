#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<EOF
Usage: $0 [options] <dir>

Run the ISA recovery pipeline inside a Docker container.

Arguments:
  dir                     Directory containing config.yaml, binary, and .asm file.
                          Output is written to <dir>/output/ on the host.

Options:
  --headless, -H          Run without TUI (default — streams to stdout)
  --tui, -t               Launch the Textual TUI inside the container
  --resume, -r            Resume from the last checkpoint in <dir>/output/
  --sleigh, -s            Run SLEIGH generation from an existing checkpoint
  --log-level LEVEL       Override log level (DEBUG, INFO, WARNING, ERROR)
  --no-cache              Force Docker rebuild without cache
  --help, -h              Show this help

Examples:
  $0 integration_tests/legv8                      # headless run
  $0 --tui integration_tests/legv8                # TUI mode
  $0 --tui --resume integration_tests/legv8       # resume with TUI
  $0 --sleigh integration_tests/legv8             # generate SLEIGH spec
  $0 --log-level DEBUG integration_tests/legv8    # verbose logging
EOF
    exit "${1:-0}"
}

# ── Argument parsing ──

TUI=0
RESUME=0
SLEIGH=0
LOG_LEVEL=""
NO_CACHE=0
INPUT_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage 0
            ;;
        -H|--headless)
            TUI=0
            shift
            ;;
        -t|--tui)
            TUI=1
            shift
            ;;
        -r|--resume)
            RESUME=1
            shift
            ;;
        -s|--sleigh)
            SLEIGH=1
            shift
            ;;
        --log-level)
            [[ $# -lt 2 ]] && echo "ERROR: --log-level requires a value" && exit 1
            LOG_LEVEL="$2"
            shift 2
            ;;
        --no-cache)
            NO_CACHE=1
            shift
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "ERROR: Unknown option: $1" >&2
            usage 1
            ;;
        *)
            if [[ -z "$INPUT_DIR" ]]; then
                INPUT_DIR="$1"
            else
                echo "ERROR: Too many positional arguments: $1" >&2
                usage 1
            fi
            shift
            ;;
    esac
done

[[ -z "$INPUT_DIR" ]] && echo "ERROR: Missing <dir> argument" >&2 && usage 1

# ── Load .env from project root ──

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -z "${ANTHROPIC_API_KEY:-}" && -f "$SCRIPT_DIR/.env" ]]; then
    set -a
    source "$SCRIPT_DIR/.env"
    set +a
fi

if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
    echo "ERROR: ANTHROPIC_API_KEY not set (expected in environment or $SCRIPT_DIR/.env)" >&2
    exit 1
fi

# ── Resolve paths and verify config ──

if [[ ! -d "$INPUT_DIR" ]]; then
    echo "ERROR: Not a directory: $INPUT_DIR" >&2
    exit 1
fi
INPUT_DIR="$(cd "$INPUT_DIR" && pwd)"
OUTPUT_DIR="$INPUT_DIR/output"
mkdir -p "$OUTPUT_DIR"

CONFIG="$INPUT_DIR/config.yaml"
if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: No config.yaml in $INPUT_DIR" >&2
    exit 1
fi

# ── Build pipeline command args ──

CMD_ARGS=("--config" "/data/input/config.yaml")
[[ "$TUI" -eq 0 ]] && CMD_ARGS+=("--headless")
[[ "$RESUME" -eq 1 ]] && CMD_ARGS+=("--resume")
[[ "$SLEIGH" -eq 1 ]] && CMD_ARGS+=("--sleigh")
[[ -n "$LOG_LEVEL" ]] && CMD_ARGS+=("--log-level" "$LOG_LEVEL")

# ── Summary ──

mode="headless"
[[ "$TUI" -eq 1 ]] && mode="tui"
echo "Input:   $INPUT_DIR"
echo "Output:  $OUTPUT_DIR"
echo "Mode:    $mode"
[[ "$RESUME" -eq 1 ]] && echo "Resume:  yes"
[[ "$SLEIGH" -eq 1 ]] && echo "SLEIGH:  yes"
[[ -n "$LOG_LEVEL" ]] && echo "Level:   $LOG_LEVEL"
echo

# ── Build image ──

BUILD_FLAGS=()
[[ "$NO_CACHE" -eq 1 ]] && BUILD_FLAGS+=("--no-cache")

IMAGE_TAG="isa-recovery:local"

echo "Building Docker image..."
docker build \
    ${BUILD_FLAGS[@]+"${BUILD_FLAGS[@]}"} \
    -t "$IMAGE_TAG" \
    -f "$SCRIPT_DIR/docker/Dockerfile" \
    "$SCRIPT_DIR"
echo "Image: $IMAGE_TAG"
echo

# ── Run ──

echo "Starting container..."
exec docker run --rm -it \
    -v "$INPUT_DIR:/data/input:ro" \
    -v "$OUTPUT_DIR:/data/output" \
    -e "ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY" \
    -e "TERM=xterm-256color" \
    -e "COLORTERM=truecolor" \
    "$IMAGE_TAG" \
    "${CMD_ARGS[@]}"
