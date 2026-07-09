#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
setup_python_runtime
source "$SCRIPT_DIR/pipeline_config.sh"

if is_enabled "${AGG_SKIP_SCORES:-0}"; then
    train_scores="${TRAIN_SCORES:-$TRAIN_INTERACTIONS_FILE}"
    val_scores="${VAL_SCORES:-$DEV_INTERACTIONS_FILE}"
    test_scores="${TEST_SCORES:-$TEST_INTERACTIONS_FILE}"
else
    train_scores="${TRAIN_SCORES:-$(latest_score_output_path_for_item_file "$TRAIN_ITEMS_FILE")}"
    val_scores="${VAL_SCORES:-$(latest_score_output_path_for_item_file "$DEV_ITEMS_FILE")}"
    test_scores="${TEST_SCORES:-$(latest_score_output_path_for_item_file "$TEST_ITEMS_FILE")}"
fi

require_file "$train_scores"
require_file "$val_scores"
require_file "$test_scores"
require_file "$ITEM_LABEL_FILE"

cmd=(
    "$PYTHON_BIN" "$SCRIPTS_DIR/item_voting_mlp.py"
    --aggregation-model attention
    --use-attention
    --train-scores "$train_scores"
    --val-scores "$val_scores"
    --test-scores "$test_scores"
    --label-file "$ITEM_LABEL_FILE"
    --normalize "$AGG_NORMALIZE"
    --epochs "$AGG_EPOCHS"
    --batch-size "$AGG_BATCH_SIZE"
    --lr "$AGG_LR"
    --weight-decay "$AGG_WEIGHT_DECAY"
    --val-ratio "$AGG_VAL_RATIO"
    --device "$AGG_DEVICE"
    --user-embed-dim "$AGG_USER_EMBED_DIM"
    --item-embed-dim "$AGG_ITEM_EMBED_DIM"
    --attention-hidden-dim "$AGG_ATTENTION_HIDDEN_DIM"
    --score-embed-dim "$AGG_SCORE_EMBED_DIM"
    --interaction-chunk-size "$AGG_INTERACTION_CHUNK_SIZE"
    --early-stop "$AGG_EARLY_STOP"
)

if [[ "${USE_FINE_LABELS:-0}" == "1" ]]; then
    cmd+=(--use-fine-labels)
fi

if [[ -n "${AGG_MONITOR_METRIC:-}" ]]; then
    cmd+=(--monitor-metric "$AGG_MONITOR_METRIC")
fi
if [[ -n "${AGG_COMBINED_MONITOR_ALPHA:-}" ]]; then
    cmd+=(--combined-monitor-alpha "$AGG_COMBINED_MONITOR_ALPHA")
fi
if [[ -n "${AGG_MSE_LOSS_WEIGHT:-}" ]]; then
    cmd+=(--mse-loss-weight "$AGG_MSE_LOSS_WEIGHT")
fi
if [[ -n "${AGG_FINE_MONITOR_VIEW:-}" ]]; then
    cmd+=(--fine-monitor-view "$AGG_FINE_MONITOR_VIEW")
fi
if [[ -n "${AGG_RESOLVED_CONFIG_OUTPUT:-}" ]]; then
    cmd+=(--resolved-config-output "$AGG_RESOLVED_CONFIG_OUTPUT")
fi

if is_enabled "${AGG_SKIP_SCORES:-0}"; then
    cmd+=(--skip-scores)
fi

if is_enabled "${USE_USER_FEATURES:-1}" && [[ -f "$USER_META" ]]; then
    cmd+=(--user-meta "$USER_META" --user-fields "$AGG_USER_FIELDS")
fi
if is_enabled "${USE_ITEM_FEATURES:-1}" && [[ -f "$ITEM_META" ]]; then
    cmd+=(--item-meta "$ITEM_META")
fi
if is_enabled "${AGG_USE_ID_ITEM_FEATURES:-0}"; then
    cmd+=(--use-id-item-features)
fi
if is_enabled "${USE_INSIGHTS:-1}" && [[ -f "$ITEM_INSIGHTS" ]]; then
    cmd+=(--item-insights "$ITEM_INSIGHTS")
fi
if is_enabled "${USE_PACKING:-1}" && [[ -f "$ITEM_PACKING" ]]; then
    cmd+=(--item-packing "$ITEM_PACKING")
fi
if [[ -n "${AGG_DROPOUT:-}" ]]; then
    cmd+=(--dropout "$AGG_DROPOUT")
fi
if [[ -n "${FI_TRAIN:-}" ]]; then
    cmd+=(--fi-train "$FI_TRAIN")
fi
if [[ -n "${FI_VAL:-}" ]]; then
    cmd+=(--fi-val "$FI_VAL")
fi
if [[ -n "${FI_TEST:-}" ]]; then
    cmd+=(--fi-test "$FI_TEST")
fi
if [[ -n "${RULE_TRAIN:-}" ]]; then
    cmd+=(--rule-train "$RULE_TRAIN")
fi
if [[ -n "${RULE_VAL:-}" ]]; then
    cmd+=(--rule-val "$RULE_VAL")
fi
if [[ -n "${RULE_TEST:-}" ]]; then
    cmd+=(--rule-test "$RULE_TEST")
fi
if [[ -n "${RULE_EMBED_AGG:-}" ]]; then
    cmd+=(--rule-embed-agg "$RULE_EMBED_AGG")
fi
if [[ -n "${RULE_TOPN:-}" ]]; then
    cmd+=(--rule-topn "$RULE_TOPN")
fi
if is_enabled "${RULE_INCLUDE_SYMBOLS:-0}"; then
    cmd+=(--rule-include-symbols)
fi

run_cmd "${cmd[@]}" "$@"