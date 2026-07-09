#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
setup_python_runtime
source "$SCRIPT_DIR/pipeline_config.sh"

train_scores="${TRAIN_SCORES:-$(latest_score_output_path_for_item_file "$TRAIN_ITEMS_FILE")}"
val_scores="${VAL_SCORES:-$(latest_score_output_path_for_item_file "$DEV_ITEMS_FILE")}"
test_scores="${TEST_SCORES:-$(latest_score_output_path_for_item_file "$TEST_ITEMS_FILE")}"

require_file "$train_scores"
require_file "$val_scores"
require_file "$test_scores"
require_file "$ITEM_LABEL_FILE"

base_cmd=(
    "$PYTHON_BIN" "$SCRIPTS_DIR/item_voting_mlp.py"
    --aggregation-model stacking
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
    --early-stop "$AGG_EARLY_STOP"
    --stacking-hidden-dims "$STACKING_HIDDEN_DIMS"
    --stacking-meta-hidden-dims "$STACKING_META_HIDDEN_DIMS"
    --stacking-num-base-models "$STACKING_NUM_BASE_MODELS"
    --stacking-feature-subsample-ratio "$STACKING_FEATURE_SUBSAMPLE_RATIO"
    --stacking-oof-folds "$STACKING_OOF_FOLDS"
)

# Default behavior is coarse mode; set USE_FINE_LABELS=1 to enable fine mode.
if [[ "${USE_FINE_LABELS:-}" == "1" ]]; then
    base_cmd+=(--use-fine-labels)
fi

if [[ -n "${AGG_MONITOR_METRIC:-}" ]]; then
    base_cmd+=(--monitor-metric "$AGG_MONITOR_METRIC")
fi
if [[ -n "${AGG_COMBINED_MONITOR_ALPHA:-}" ]]; then
    base_cmd+=(--combined-monitor-alpha "$AGG_COMBINED_MONITOR_ALPHA")
fi
if [[ -n "${AGG_MSE_LOSS_WEIGHT:-}" ]]; then
    base_cmd+=(--mse-loss-weight "$AGG_MSE_LOSS_WEIGHT")
fi
if [[ -n "${AGG_FINE_MONITOR_VIEW:-}" ]]; then
    base_cmd+=(--fine-monitor-view "$AGG_FINE_MONITOR_VIEW")
fi
if [[ -n "${AGG_RESOLVED_CONFIG_OUTPUT:-}" ]]; then
    base_cmd+=(--resolved-config-output "$AGG_RESOLVED_CONFIG_OUTPUT")
fi
if [[ -n "${AGG_DROPOUT:-}" ]]; then
    base_cmd+=(--dropout "$AGG_DROPOUT")
fi
if [[ -n "${FI_TRAIN:-}" ]]; then
    base_cmd+=(--fi-train "$FI_TRAIN")
fi
if [[ -n "${FI_VAL:-}" ]]; then
    base_cmd+=(--fi-val "$FI_VAL")
fi
if [[ -n "${FI_TEST:-}" ]]; then
    base_cmd+=(--fi-test "$FI_TEST")
fi
if [[ -n "${RULE_TRAIN:-}" ]]; then
    base_cmd+=(--rule-train "$RULE_TRAIN")
fi
if [[ -n "${RULE_VAL:-}" ]]; then
    base_cmd+=(--rule-val "$RULE_VAL")
fi
if [[ -n "${RULE_TEST:-}" ]]; then
    base_cmd+=(--rule-test "$RULE_TEST")
fi
if [[ -n "${RULE_EMBED_AGG:-}" ]]; then
    base_cmd+=(--rule-embed-agg "$RULE_EMBED_AGG")
fi
if [[ -n "${RULE_TOPN:-}" ]]; then
    base_cmd+=(--rule-topn "$RULE_TOPN")
fi
if is_enabled "${RULE_INCLUDE_SYMBOLS:-0}"; then
    base_cmd+=(--rule-include-symbols)
fi
if [[ -n "${STACKING_RULE_ITEM_AGGS:-}" ]]; then
    read -r -a _stacking_rule_aggs <<< "${STACKING_RULE_ITEM_AGGS//,/ }"
    if [[ ${#_stacking_rule_aggs[@]} -gt 0 ]]; then
        base_cmd+=(--stacking-rule-item-aggs "${_stacking_rule_aggs[@]}")
    fi
fi

# Allow CLI --stacking-strategy to override STACKING_STRATEGIES.
passthrough_args=()
cli_strategy=""
expect_strategy_value=0
for arg in "$@"; do
    if [[ "$expect_strategy_value" -eq 1 ]]; then
        cli_strategy="$arg"
        expect_strategy_value=0
        continue
    fi
    case "$arg" in
        --stacking-strategy)
            expect_strategy_value=1
            ;;
        --stacking-strategy=*)
            cli_strategy="${arg#*=}"
            ;;
        *)
            passthrough_args+=("$arg")
            ;;
    esac
done

if [[ -n "$cli_strategy" ]]; then
    strategies=("$cli_strategy")
else
    strategies_raw="${STACKING_STRATEGIES:-tabm}"
    strategies_raw="${strategies_raw//,/ }"
    read -r -a strategies <<< "$strategies_raw"
fi

if [[ ${#strategies[@]} -eq 0 ]]; then
    echo "No stacking strategies configured (STACKING_STRATEGIES)." >&2
    exit 1
fi

stacking_log_dir="${STACKING_LOG_DIR:-$SCRIPTS_DIR/logs}"
mkdir -p "$stacking_log_dir"

sanitize_alloc_conf() {
    local conf="${1:-}"
    local out=""
    local token=""

    if [[ -z "$conf" ]]; then
        printf '%s\n' "max_split_size_mb:128,garbage_collection_threshold:0.8"
        return
    fi

    IFS=',' read -r -a _tokens <<< "$conf"
    for token in "${_tokens[@]}"; do
        token="${token#${token%%[![:space:]]*}}"
        token="${token%${token##*[![:space:]]}}"
        if [[ -z "$token" ]]; then
            continue
        fi
        if [[ "$token" == expandable_segments:* ]]; then
            token="expandable_segments:False"
        fi
        if [[ -z "$out" ]]; then
            out="$token"
        else
            out+=" ,$token"
        fi
    done

    out="${out// ,/,}"
    if [[ "$out" != *"max_split_size_mb:"* ]]; then
        out+=",max_split_size_mb:128"
    fi
    if [[ "$out" != *"garbage_collection_threshold:"* ]]; then
        out+=",garbage_collection_threshold:0.8"
    fi
    printf '%s\n' "$out"
}

for strategy in "${strategies[@]}"; do
    strategy_log_file="$stacking_log_dir/item_voting_mlp_${strategy}.log"
    cmd=("${base_cmd[@]}" "${passthrough_args[@]}" --stacking-strategy "$strategy")
    cmd+=(--log-file "$strategy_log_file")

    if [[ "$strategy" == "tabm" ]]; then
        if [[ -n "${AGG_TABM_LR:-}" ]]; then
            cmd+=(--lr "$AGG_TABM_LR")
        fi
        if [[ -n "${STACKING_TABM_ARCH_TYPE:-}" ]]; then
            cmd+=(--stacking-tabm-arch-type "$STACKING_TABM_ARCH_TYPE")
        fi
        if [[ -n "${STACKING_TABM_K:-}" ]]; then
            cmd+=(--stacking-tabm-k "$STACKING_TABM_K")
        fi
        if [[ -n "${STACKING_TABM_N_BLOCKS:-}" ]]; then
            cmd+=(--stacking-tabm-n-blocks "$STACKING_TABM_N_BLOCKS")
        fi
        if [[ -n "${STACKING_TABM_D_BLOCK:-}" ]]; then
            cmd+=(--stacking-tabm-d-block "$STACKING_TABM_D_BLOCK")
        fi
        if [[ -n "${STACKING_TABM_DROPOUT:-}" ]]; then
            cmd+=(--stacking-tabm-dropout "$STACKING_TABM_DROPOUT")
        fi
    fi

    if [[ -n "${STACKING_OUTPUT:-}" ]]; then
        if [[ "$STACKING_OUTPUT" == *.* ]]; then
            strategy_output="${STACKING_OUTPUT%.*}_${strategy}.${STACKING_OUTPUT##*.}"
        else
            strategy_output="${STACKING_OUTPUT}_${strategy}"
        fi
        cmd+=(--output "$strategy_output")
    fi

    echo "Running stacking strategy: $strategy"
    if run_cmd "${cmd[@]}"; then
        continue
    fi

    if [[ "$strategy" != "tabm" ]]; then
        exit 1
    fi

    original_alloc_conf="${PYTORCH_CUDA_ALLOC_CONF:-}"
    safe_alloc_conf="$(sanitize_alloc_conf "$original_alloc_conf")"

    log_step "[stacking][tabm] Initial run failed; retrying with safe allocator config: $safe_alloc_conf"
    export PYTORCH_CUDA_ALLOC_CONF="$safe_alloc_conf"
    if run_cmd "${cmd[@]}"; then
        export PYTORCH_CUDA_ALLOC_CONF="$original_alloc_conf"
        continue
    fi

    cpu_cmd=("${cmd[@]}" --device cpu)
    log_step "[stacking][tabm] Retry failed; attempting CPU fallback"
    if run_cmd "${cpu_cmd[@]}"; then
        export PYTORCH_CUDA_ALLOC_CONF="$original_alloc_conf"
        continue
    fi

    export PYTORCH_CUDA_ALLOC_CONF="$original_alloc_conf"
    exit 1
done