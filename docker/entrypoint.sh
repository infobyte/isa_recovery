#!/usr/bin/env bash
set -euo pipefail

# Source JAVA_HOME (set at build time for the detected architecture)
[[ -f /etc/environment ]] && set -a && source /etc/environment && set +a

# If first argument is an executable (not --flag), run it directly.
# This allows: docker run isa-recovery python -c "..."
#              docker run isa-recovery pytest
if [[ $# -gt 0 && "$1" != --* ]]; then
    exec "$@"
fi

# Otherwise, parse --config/--resume and launch the pipeline.
CONFIG=""
RESUME=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --resume)
            RESUME=true
            shift
            ;;
        *)
            shift
            ;;
    esac
done

CMD=(isa-recovery)

if [[ -n "$CONFIG" ]]; then
    CMD+=(--config "$CONFIG")
fi

if [[ "$RESUME" == true ]]; then
    CMD+=(--resume)
fi

exec "${CMD[@]}"
