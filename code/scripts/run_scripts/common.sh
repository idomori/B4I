#!/usr/bin/env bash

RUN_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$RUN_SCRIPTS_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$SCRIPTS_DIR/.." && pwd)"
WORKSPACE_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"

DEFAULT_CONDA_ENV="${HOME}/miniconda3/envs/franklin_env"
PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_CONDA_ENV}/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3)"
    else
        PYTHON_BIN="$(command -v python)"
    fi
fi

setup_python_runtime() {
    if [[ -d "${DEFAULT_CONDA_ENV}/lib" ]]; then
        export LD_LIBRARY_PATH="${DEFAULT_CONDA_ENV}/lib:${LD_LIBRARY_PATH:-}"
    fi
}

log_step() {
    printf '[pipeline] %s\n' "$*"
}

log_section() {
    printf '\n[pipeline] ==== %s ====\n' "$*"
}

log_kv() {
    local key="$1"
    local value="$2"
    printf '[pipeline] %-26s %s\n' "${key}:" "$value"
}

log_cmd() {
    local quoted=""
    local first=1
    printf '[pipeline] command:\n'
    for arg in "$@"; do
        printf -v quoted '%q' "$arg"
        if [[ "$first" -eq 1 ]]; then
            printf '  %s' "$quoted"
            first=0
        else
                printf ' \\\n  %s' "$quoted"
        fi
    done
    printf '\n'
}

die() {
    printf '[pipeline][error] %s\n' "$*" >&2
    exit 1
}

require_file() {
    local path="$1"
    [[ -f "$path" ]] || die "Required file not found: $path"
}

require_dir() {
    local path="$1"
    [[ -d "$path" ]] || die "Required directory not found: $path"
}

is_enabled() {
    case "${1:-0}" in
        1|true|TRUE|yes|YES|on|ON) return 0 ;;
        *) return 1 ;;
    esac
}

append_flag_if_enabled() {
    local value="$1"
    local flag="$2"
    local array_name="$3"
    if is_enabled "$value"; then
        eval "$array_name+=(\"$flag\")"
    fi
}

append_feature_flags() {
    local array_name="$1"
    append_flag_if_enabled "${USE_INSIGHTS:-0}" "--use_insights" "$array_name"
    append_flag_if_enabled "${USE_PACKING:-0}" "--use_packing" "$array_name"
    append_flag_if_enabled "${USE_ID:-0}" "--use_id" "$array_name"
    if ! is_enabled "${USE_ITEM_FEATURES:-1}"; then
        eval "$array_name+=(\"--no_item_features\")"
    fi
    if ! is_enabled "${USE_USER_FEATURES:-1}"; then
        eval "$array_name+=(\"--no_user_features\")"
    fi
}

refresh_pipeline_paths() {
    local feature_suffix=""
    if is_enabled "${USE_INSIGHTS:-0}"; then
        feature_suffix+="_insights"
    fi
    if is_enabled "${USE_PACKING:-0}"; then
        feature_suffix+="_packing"
    fi
    PIPELINE_VARIANT="${DATASET}${feature_suffix}"
    ARTIFACT_DIR="${ARTIFACT_DIR:-$SCRIPTS_DIR/artifacts}"
    SCORE_LOG_DIR="${SCORE_LOG_DIR:-$ARTIFACT_DIR/$MODEL_TYPE/$PIPELINE_VARIANT/log}"
    FEATURE_IMPORTANCE_DIR="${FEATURE_IMPORTANCE_DIR:-$PROJECT_ROOT/feature_importance}"
}

resolve_split_item_file() {
    local split="$1"
    case "$split" in
        train) printf '%s\n' "$TRAIN_ITEMS_FILE" ;;
        dev|val) printf '%s\n' "$DEV_ITEMS_FILE" ;;
        test) printf '%s\n' "$TEST_ITEMS_FILE" ;;
        *) printf '%s\n' "$split" ;;
    esac
}

score_output_path_for_item_file() {
    local item_file="$1"
    local stem
    stem="$(basename "$item_file")"
    stem="${stem%.*}"
    printf '%s/pointwise-%s-test-%s-testonly.csv\n' "$SCORE_LOG_DIR" "$MODEL_TYPE" "$stem"
}

latest_score_output_path_for_item_file() {
    local item_file="$1"
    local expected output_dir output_name output_stem latest
    expected="$(score_output_path_for_item_file "$item_file")"
    output_dir="$(dirname "$expected")"
    output_name="$(basename "$expected")"
    output_stem="${output_name%.csv}"

    latest="$(
        find "$output_dir" -maxdepth 1 -type f -name "${output_stem}*.csv" -printf '%T@ %p\n' 2>/dev/null \
        | sort -nr \
        | head -n 1 \
        | cut -d' ' -f2-
    )"

    if [[ -n "$latest" ]]; then
        printf '%s\n' "$latest"
    else
        # Fallback: search any sibling pipeline-variant log dir for the same score stem.
        local fallback
        fallback="$(
            find "${ARTIFACT_DIR}/${MODEL_TYPE}" -mindepth 2 -maxdepth 2 -type d -name log -print 2>/dev/null \
            | while IFS= read -r log_dir; do
                find "$log_dir" -maxdepth 1 -type f -name "${output_stem}*.csv" -printf '%T@ %p\n' 2>/dev/null
            done \
            | sort -nr \
            | head -n 1 \
            | cut -d' ' -f2-
        )"

        if [[ -n "$fallback" ]]; then
            printf '%s\n' "$fallback"
        else
            printf '%s\n' "$expected"
        fi
    fi
}

run_cmd() {
    log_step "$*"
    "$@"
}