#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

stages=("$@")
if [[ ${#stages[@]} -eq 0 ]]; then
    stages=(score attention)
fi

expanded=()
for stage in "${stages[@]}"; do
    if [[ "$stage" == "all" ]]; then
        expanded+=(train-scorer score attention)
    else
        expanded+=("$stage")
    fi
done

for stage in "${expanded[@]}"; do
    case "$stage" in
        train|train-scorer)
            "$SCRIPT_DIR/stage_train_scorer.sh"
            ;;
        prep)
            "$SCRIPT_DIR/stage_prepare_entities.sh"
            ;;
        validate-splits)
            "$SCRIPT_DIR/stage_validate_item_splits.sh"
            ;;
        score)
            "$SCRIPT_DIR/stage_score_all.sh"
            ;;
        score-train)
            "$SCRIPT_DIR/stage_score_split.sh" train
            ;;
        score-dev|score-val)
            "$SCRIPT_DIR/stage_score_split.sh" dev
            ;;
        score-test)
            "$SCRIPT_DIR/stage_score_split.sh" test
            ;;
        attention)
            "$SCRIPT_DIR/stage_aggregate_attention.sh"
            ;;
        stacking)
            "$SCRIPT_DIR/stage_aggregate_stacking.sh"
            ;;
        vote)
            "$SCRIPT_DIR/stage_vote_wm.sh"
            ;;
        *)
            printf 'Unknown stage: %s\n' "$stage" >&2
            printf 'Supported stages: train-scorer prep validate-splits score score-train score-dev score-test attention stacking vote all\n' >&2
            exit 1
            ;;
    esac
done