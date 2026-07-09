#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
setup_python_runtime
source "$SCRIPT_DIR/pipeline_config.sh"

if [[ $# -lt 1 ]]; then
    die "Usage: $(basename "$0") <train|dev|test|item-file-path> [extra main.py args...]"
fi

target="$1"
shift

item_file="$(resolve_split_item_file "$target")"
require_file "$item_file"
require_file "$CHECKPOINT"

if ! is_enabled "${INFERENCE_ALL_USERS_FROM_META:-0}"; then
    require_file "$USER_FILE"

    # Guard against stale/misleading users_*_<N>.csv filenames.
    user_file_base="$(basename "$USER_FILE")"
    if [[ "$user_file_base" =~ _([0-9]+)\.csv$ ]]; then
        expected_user_count="${BASH_REMATCH[1]}"
        actual_user_count="$($PYTHON_BIN - "$USER_FILE" <<'PY'
import csv
import sys

path = sys.argv[1]
with open(path, newline="") as f:
    sample = f.read(4096)
    f.seek(0)
    first = sample.splitlines()[0] if sample else ""
    delim = "\t" if "\t" in first else ","
    reader = csv.DictReader(f, delimiter=delim)
    fields = reader.fieldnames or []
    if "user_id" not in fields:
        print("__MISSING_USER_ID__")
        sys.exit(0)

    users = set()
    for row in reader:
        v = row.get("user_id")
        if v in (None, ""):
            continue
        try:
            users.add(int(float(v)))
        except ValueError:
            users.add(v)

print(len(users))
PY
)"

        if [[ "$actual_user_count" == "__MISSING_USER_ID__" ]]; then
            die "USER_FILE '$USER_FILE' must include a user_id column"
        fi

        if [[ "$actual_user_count" != "$expected_user_count" ]]; then
            die "USER_FILE count mismatch for '$USER_FILE': filename suffix says $expected_user_count users, but file contains $actual_user_count unique user_id values"
        fi
    fi
fi

main_args=(
    --inference_only
    --model_type "$MODEL_TYPE"
    --dataset "$DATASET"
    --loss_type "$LOSS_TYPE"
    --checkpoint "$CHECKPOINT"
    --neg_scope "$NEG_SCOPE"
    --batch_size "$SCORER_BATCH_SIZE"
    --emb_size "$SCORER_EMB_SIZE"
    --layers "$SCORER_LAYERS"
    --test_output "$TEST_OUTPUT"
    --rank_output "$RANK_OUTPUT"
    --rank_encoding "$RANK_ENCODING"
    --inference_item_file "$item_file"
    --inference_item_chunk_size "$INFERENCE_ITEM_CHUNK_SIZE"
)

if is_enabled "${PRESERVE_RAW_SCORE:-1}"; then
    main_args+=(--preserve_raw_score)
else
    main_args+=(--no-preserve_raw_score)
fi

if is_enabled "${INFERENCE_ALL_USERS_FROM_META:-0}"; then
    main_args+=(--inference_all_users_from_meta)
else
    main_args+=(--inference_user_file "$USER_FILE")
fi

if [[ -n "${INFERENCE_USER_CHUNK_SIZE:-}" ]]; then
    main_args+=(--inference_user_chunk_size "$INFERENCE_USER_CHUNK_SIZE")
fi
if is_enabled "${INFERENCE_EXCLUDE_TRAIN_PAIRS:-1}"; then
    main_args+=(--inference_exclude_train_pairs)
else
    main_args+=(--no-inference_exclude_train_pairs)
fi
if [[ -n "${R_LOGIC:-}" ]]; then
    main_args+=(--r_logic "$R_LOGIC")
fi

append_feature_flags main_args

pushd "$SCRIPTS_DIR" >/dev/null
run_cmd "$PYTHON_BIN" "$SCRIPTS_DIR/main.py" "${main_args[@]}" "$@"
popd >/dev/null
expected_output="$(score_output_path_for_item_file "$item_file")"
output_dir="$(dirname "$expected_output")"
output_name="$(basename "$expected_output")"
output_stem="${output_name%.csv}"

actual_output="$(
    find "$output_dir" -maxdepth 1 -type f -name "${output_stem}*.csv" -printf '%T@ %p\n' 2>/dev/null \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-
)"

if [[ -n "$actual_output" ]]; then
    log_step "Score output: $actual_output"
else
    log_step "Expected score output: $expected_output"
fi