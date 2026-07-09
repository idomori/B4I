#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_CONDA_ENV="${HOME}/miniconda3/envs/franklin_env"

PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_CONDA_ENV}/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    PYTHON_BIN="$(command -v python)"
  fi
fi

if [[ -d "${DEFAULT_CONDA_ENV}/lib" ]]; then
  export LD_LIBRARY_PATH="${DEFAULT_CONDA_ENV}/lib:${LD_LIBRARY_PATH:-}"
fi

DATASET="bytedance_1_month_ug"
DATA_DIR="$ROOT_DIR/../data/$DATASET"
TABM_MSE_LOSS_WEIGHT="${TABM_MSE_LOSS_WEIGHT:-${DL_MSE_LOSS_WEIGHT:-0.0}}"

"$PYTHON_BIN" "$SCRIPT_DIR/run_baseline.py" \
  --data-dir "$DATA_DIR" \
  --train-file "$DATA_DIR/train_agg.csv" \
  --dev-file "$DATA_DIR/dev.csv" \
  --test-file "$DATA_DIR/test.csv" \
  --min-freq 1 \
  --seed 42 \
  --tabm-mse-loss-weight "$TABM_MSE_LOSS_WEIGHT" \
  --output-dir "$ROOT_DIR/baseline_results" \
  "$@"
