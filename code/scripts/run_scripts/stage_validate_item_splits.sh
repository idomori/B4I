#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
setup_python_runtime
source "$SCRIPT_DIR/pipeline_config.sh"

export TRAIN_ITEMS_FILE DEV_ITEMS_FILE TEST_ITEMS_FILE

run_cmd "$PYTHON_BIN" - <<'PY'
from pathlib import Path
import os
import sys

files = {
    "train": Path(os.environ["TRAIN_ITEMS_FILE"]),
    "dev": Path(os.environ["DEV_ITEMS_FILE"]),
    "test": Path(os.environ["TEST_ITEMS_FILE"]),
}
items = {}
for name, path in files.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    with path.open() as handle:
        header = handle.readline()
        _ = header
        values = {line.strip() for line in handle if line.strip()}
    items[name] = values

overlaps = {
    ("train", "dev"): items["train"] & items["dev"],
    ("train", "test"): items["train"] & items["test"],
    ("dev", "test"): items["dev"] & items["test"],
}
bad = {pair: vals for pair, vals in overlaps.items() if vals}
if bad:
    for (left, right), vals in bad.items():
        sample = sorted(list(vals))[:10]
        print(f"[split-check] Overlap {left}-{right}: {len(vals)} items (sample: {sample})")
    sys.exit(1)
print("[split-check] train/dev/test item files are disjoint.")
PY