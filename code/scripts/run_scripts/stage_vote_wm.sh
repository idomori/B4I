#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
setup_python_runtime
source "$SCRIPT_DIR/pipeline_config.sh"

train_scores="${TRAIN_SCORES:-$(score_output_path_for_item_file "$TRAIN_ITEMS_FILE")}"
val_scores="${VAL_SCORES:-$(score_output_path_for_item_file "$DEV_ITEMS_FILE")}"
test_scores="${TEST_SCORES:-$(score_output_path_for_item_file "$TEST_ITEMS_FILE")}"
wm_output_dir="${WM_OUTPUT_DIR:-$SCORE_LOG_DIR/wm_voting}"

require_file "$train_scores"
require_file "$val_scores"
require_file "$test_scores"
require_file "$ITEM_LABEL_FILE"

run_cmd \
    "$PYTHON_BIN" "$SCRIPTS_DIR/wm_voting.py" \
    --train-scores "$train_scores" \
    --val-scores "$val_scores" \
    --test-scores "$test_scores" \
    --label-file "$ITEM_LABEL_FILE" \
    --beta "$WM_BETA" \
    --output-dir "$wm_output_dir" \
    --user-rule "$WM_USER_RULE" \
    --agg-mode "$WM_AGG_MODE" \
    --min-weight "$WM_MIN_WEIGHT" \
    "$@"