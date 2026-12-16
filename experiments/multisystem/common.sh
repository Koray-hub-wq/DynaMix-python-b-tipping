#!/usr/bin/env bash
# Source this file from a launcher; DATA_ROOT is the copied local bundle.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$REPO_ROOT/.venv314/bin/python" ]]; then
    PYTHON="$REPO_ROOT/.venv314/bin/python"
  elif [[ -x "$REPO_ROOT/venv/bin/python" ]]; then
    PYTHON="$REPO_ROOT/venv/bin/python"
  else
    PYTHON="$REPO_ROOT/.venv/bin/python"
  fi
fi
export PYTHON
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
DATA_ROOT="${DATA_ROOT:-$HOME/training_data/multisystem/dadras_halvorsen_15e_50m_5p}"
GPU_ID="${GPU_ID:-0}"
gpu_args=()
if [[ -n "${GPUS:-}" ]]; then
  read -r -a gpu_pool <<< "${GPUS//,/ }"
  gpu_args=(--gpu-ids "${gpu_pool[@]}")
fi
run_args=()
if [[ -n "${RUN_ROOT:-}" ]]; then run_args=(--run-root "$RUN_ROOT"); fi
if [[ ! -f "$DATA_ROOT/manifest.json" ]]; then
  echo "Missing $DATA_ROOT/manifest.json. Prepare locally and copy the complete bundle." >&2
  exit 1
fi
