#!/usr/bin/env bash
# Shared runtime environment exports for B4I scripts.
# Source this file after activating your Python environment:
#   source scripts/run_scripts/env.runtime.sh

# Point this to your active environment prefix if you want explicit control.
# Example: export B4I_ENV_PREFIX="$PWD/.venv"
B4I_ENV_PREFIX="${B4I_ENV_PREFIX:-${VIRTUAL_ENV:-${CONDA_PREFIX:-}}}"

if [[ -n "${B4I_ENV_PREFIX}" && -d "${B4I_ENV_PREFIX}/lib" ]]; then
    export LD_LIBRARY_PATH="${B4I_ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

if [[ -n "${B4I_ENV_PREFIX}" && -x "${B4I_ENV_PREFIX}/bin/python" ]]; then
    export PYTHON_BIN="${PYTHON_BIN:-${B4I_ENV_PREFIX}/bin/python}"
fi

# Optional defaults; override before sourcing if needed.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
