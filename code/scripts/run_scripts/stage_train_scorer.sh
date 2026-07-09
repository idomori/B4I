#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
setup_python_runtime
source "$SCRIPT_DIR/pipeline_config.sh"

require_dir "$DATA_DIR"

main_args=(
    --dataset "$DATASET"
    --model_type "$MODEL_TYPE"
    --loss_type "$LOSS_TYPE"
    --neg_scope "$NEG_SCOPE"
    --epoch "$SCORER_EPOCHS"
    --lr "$SCORER_LR"
    --batch_size "$SCORER_BATCH_SIZE"
    --emb_size "$SCORER_EMB_SIZE"
    --layers "$SCORER_LAYERS"
    --patience "$SCORER_PATIENCE"
)

append_feature_flags main_args
append_flag_if_enabled "$FORCE_SIMPLE_NEGATIVES" "--force_simple_negatives" main_args
append_flag_if_enabled "$TRAIN_NEGATIVES_FROM_TRAIN_ONLY" "--train_negatives_from_train_only" main_args
append_flag_if_enabled "$SELECT_BEST_BY_AUC" "--select_best_by_auc" main_args
append_flag_if_enabled "$SCORER_USE_LAST_EPOCH" "--use_last_epoch_checkpoint" main_args
append_flag_if_enabled "$USE_SKLEARN_AUC" "--use_sklearn_auc" main_args
append_flag_if_enabled "$REPORT_BOTH_AUC" "--report_both_auc" main_args
append_flag_if_enabled "$SKIP_OUTPUT_SAVING" "--skip_output_saving" main_args
append_flag_if_enabled "$SKIP_PRE_EVAL" "--skip_pre_eval" main_args

if [[ -n "${R_LOGIC:-}" ]]; then
    main_args+=(--r_logic "$R_LOGIC")
fi
if [[ -n "${SCORER_CHECKPOINT_INIT:-}" ]]; then
    require_file "$SCORER_CHECKPOINT_INIT"
    main_args+=(--checkpoint "$SCORER_CHECKPOINT_INIT")
fi

run_cmd "$PYTHON_BIN" "$SCRIPTS_DIR/main.py" "${main_args[@]}" "$@"