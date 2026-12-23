#!/usr/bin/env bash
set -euo pipefail
# All four trainings share one GPU pool; analyses start after the training barrier.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-all}"
if (( $# > 0 )); then shift; fi
case "$mode" in
  multi|single) modes=("$mode") ;;
  all) modes=(multi single) ;;
  *) echo "Usage: bash run_four_systems.sh [multi|single|all] [--dry-run]" >&2; exit 2 ;;
esac
if [[ "$mode" == all && -n "${RUN_ROOT:-}" ]]; then
  echo "For RUN_ROOT overrides, select multi or single separately." >&2
  exit 2
fi
if [[ "$mode" == all ]]; then
  data_base="${FOUR_SYSTEM_DATA_ROOT:-$HOME/training_data/multisystem}"
  export DATA_ROOT="$data_base/four_systems_15e_50m_5p_multi"
  source "$script_dir/common.sh"
  exec "$PYTHON" "$SCRIPT_DIR/four_systems.py" --data-base "$data_base" \
    --gpu-id "$GPU_ID" "${gpu_args[@]}" "$@"
fi
for experiment_mode in "${modes[@]}"; do
  export DATA_ROOT="${FOUR_SYSTEM_DATA_ROOT:-$HOME/training_data/multisystem}/four_systems_15e_50m_5p_${experiment_mode}"
  bash "$script_dir/run_all.sh" "$@"
done
