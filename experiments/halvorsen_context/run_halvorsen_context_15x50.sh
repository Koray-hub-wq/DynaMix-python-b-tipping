#!/usr/bin/env bash
# Copy this file and train_halvorsen_context_sized.sh together to the server.
# GPUS="0,1" GPU_ID=0 bash run_halvorsen_context_15x50.sh
# DRY_RUN=1 bash run_halvorsen_context_15x50.sh
set -euo pipefail

launcher_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="${REPO_ROOT:-/export/home/klenkeit/DynaMix-python-b-tipping}"
export EXPERTS="${EXPERTS:-15}"
export LATENT_DIM="${LATENT_DIM:-50}"
export PWL_UNITS="${PWL_UNITS:-5}"
export SEED="${SEED:-8}"
export REFERENCE_PHI="${REFERENCE_PHI:--0.75}"
export GPU_ID="${GPU_ID:-0}"

for setting in EXPERTS LATENT_DIM PWL_UNITS SEED; do
  if [[ ! "${!setting}" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "$setting must be a non-negative integer." >&2
    exit 1
  fi
done
if (( EXPERTS < 1 || LATENT_DIM < 3 || PWL_UNITS > LATENT_DIM )); then
  echo "Require EXPERTS >= 1, LATENT_DIM >= 3, 0 <= PWL_UNITS <= LATENT_DIM." >&2
  exit 1
fi

# Reuse the original windows, fixed contexts and held-out test tails unchanged.
export DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/results/halvorsen_context_phi_${REFERENCE_PHI}/seed_${SEED}/datasets}"
export EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-$REPO_ROOT/results/halvorsen_context_phi_${REFERENCE_PHI}_e${EXPERTS}_m${LATENT_DIM}_p${PWL_UNITS}/seed_${SEED}}"
export RUN_ROOT="${RUN_ROOT:-$EXPERIMENT_ROOT/models}"

# N=3, one Cphi input, deterministic AL-RNN experts; frozen MLP biases excluded.
trainable=$((EXPERTS * (LATENT_DIM * LATENT_DIM + 4 * LATENT_DIM + 3) + EXPERTS * EXPERTS + 6 * LATENT_DIM + 26))
total=$((trainable + 2 * EXPERTS))
printf 'DynaMix: %s experts, M=%s, P=%s, phi_dim=1\n' "$EXPERTS" "$LATENT_DIM" "$PWL_UNITS"
printf 'Parameters: %s trainable, %s including frozen biases\n' "$trainable" "$total"
printf 'Reuse datasets: %s\nModels: %s\nResults: %s\n' "$DATA_ROOT" "$RUN_ROOT" "$EXPERIMENT_ROOT"
printf 'Training: epochs=%s, batch=%s, batches/epoch=%s, seed=%s\n' "${EPOCHS:-500}" "${BATCH_SIZE:-8}" "${BATCHES_PER_EPOCH:-20}" "$SEED"
printf 'Training GPUs: pool=%s; fixed=%s; matched=%s; parallel=%s\n' "${GPUS:-paired mode}" "${GPU_FIXED:-$GPU_ID}" "${GPU_MATCHED:-$GPU_ID}" "${PARALLEL:-1}"
printf 'Trajectory GPU: %s; bifurcation GPU pool: %s\n' "$GPU_ID" "${BIFURCATION_GPUS-${GPUS:-serial on GPU_ID}}"

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'Plan: train negative3, interleaved3, spanning5, each with fixed and matched context; then evaluate trajectories and bifurcations.\n'
  exit 0
elif [[ "${DRY_RUN:-0}" != 0 ]]; then
  echo "DRY_RUN must be 0 or 1." >&2
  exit 1
fi

if [[ ! -f "$DATA_ROOT/manifest.json" ]]; then
  echo "Original datasets not found. Set DATA_ROOT to their server location." >&2
  exit 1
fi
if [[ ! -f "$REPO_ROOT/experiments/halvorsen_context/common.sh" ]]; then
  echo "Missing context experiment in REPO_ROOT=$REPO_ROOT." >&2
  exit 1
fi

bash "$launcher_dir/train_halvorsen_context_sized.sh"
bash "$REPO_ROOT/experiments/halvorsen_context/trajectories.sh"
bash "$REPO_ROOT/experiments/halvorsen_context/bifurcations.sh"
