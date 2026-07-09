#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
setup_python_runtime
source "$SCRIPT_DIR/pipeline_config.sh"

require_dir "$DATA_DIR"

cmd=(
    "$PYTHON_BIN" "$PROJECT_ROOT/data_process_util/make_mlp_data.py"
    --data-dir "$DATA_DIR"
    --output-dir "$DATA_DIR"
    --sample-mode "$SAMPLE_MODE"
    --sample-strategy "$SAMPLE_STRATEGY"
    --sample-scope "$SAMPLE_SCOPE"
)

if is_enabled "$SAMPLE_ALL"; then
    cmd+=(--sample-all)
elif [[ -n "${PAIR_SAMPLE_SIZE:-}" ]]; then
    cmd+=(--n "$PAIR_SAMPLE_SIZE")
fi

if is_enabled "$EMIT_ENTITIES_ONLY"; then
    cmd+=(--emit-entities-only)
fi

run_cmd "${cmd[@]}" "$@"