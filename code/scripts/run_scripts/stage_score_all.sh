#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

splits=(train dev test)
if [[ $# -gt 0 ]]; then
    splits=("$@")
fi

for split in "${splits[@]}"; do
    "$SCRIPT_DIR/stage_score_split.sh" "$split" --export_rule_outputs
done