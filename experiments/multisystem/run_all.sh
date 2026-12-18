#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if (( $# > 0 )) && [[ "$*" != "--dry-run" ]]; then
  echo "run_all.sh accepts only --dry-run. For individual options use train.sh and bifurcations.sh." >&2
  exit 2
fi
if [[ "${1:-}" != "--dry-run" ]]; then
  bash "$script_dir/trajectories.sh" --check-assets
fi
bash "$script_dir/train.sh" "$@"
if [[ "${1:-}" != "--dry-run" ]]; then
  bash "$script_dir/bifurcations.sh"
  bash "$script_dir/trajectories.sh"
fi
