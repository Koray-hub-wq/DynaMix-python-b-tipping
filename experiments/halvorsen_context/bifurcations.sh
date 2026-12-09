#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
# BIFURCATION_GPUS overrides the training pool; an explicit empty value is serial.
bifurcation_gpus="${BIFURCATION_GPUS-${GPUS:-}}"
gpu_args=()
if [[ -n "$bifurcation_gpus" ]]; then
  read -r -a gpu_pool <<< "${bifurcation_gpus//,/ }"
  if (( ${#gpu_pool[@]} < 1 || ${#gpu_pool[@]} > 6 )); then
    echo "Use one to six GPU IDs for bifurcations." >&2
    exit 1
  fi
  seen_gpus=' '
  for gpu in "${gpu_pool[@]}"; do
    if [[ ! "$gpu" =~ ^(0|[1-9][0-9]*)$ || "$seen_gpus" == *" $gpu "* ]]; then
      echo "Bifurcation GPUs must be unique non-negative integer IDs." >&2
      exit 1
    fi
    seen_gpus+="$gpu "
  done
  check_runtime "${gpu_pool[@]}"
  gpu_args=(--gpu-ids "${gpu_pool[@]}")
else
  check_runtime "$GPU_ID"
fi
"$PYTHON" "$SCRIPT_DIR/evaluate.py" bifurcations \
  --data-root "$DATA_ROOT" --run-root "$RUN_ROOT" \
  --analysis-dir "$ANALYSIS_DIR" --output "${EXPERIMENT_ROOT}/bifurcations_${EVAL_CONTEXT:-trained}" \
  --device "$DEVICE" --gpu-id "$GPU_ID" --threads "$THREADS" --seed "$SEED" \
  --eval-context "${EVAL_CONTEXT:-trained}" --forecast-steps "${BIFURCATION_STEPS:-15000}" \
  --num-parameters "${NUM_PARAMETERS:-320}" --rollouts "${ROLLOUTS:-1}" \
  --burn-in-steps "${BURN_IN_STEPS:-5000}" --discard-steps "${DISCARD_STEPS:-1000}" \
  --components "${COMPONENT:-z}" "${gpu_args[@]}" "$@"
