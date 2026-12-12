#!/usr/bin/env bash
# Reuse matched checkpoints; replace only the inference context with phi=-0.75.
set -euo pipefail

task="${1:-all}"
if (( $# > 0 )); then shift; fi
case "$task" in
  all|trajectories|bifurcations) ;;
  -h|--help)
    echo 'Usage: bash experiments/halvorsen_context/evaluate_matched_fixed.sh [all|trajectories|bifurcations] [evaluation options]'
    echo 'Set DATA_ROOT, RUN_ROOT and EXPERIMENT_ROOT to the existing experiment. No training is started.'
    exit 0 ;;
  *) echo "Unknown task: $task. Use all, trajectories or bifurcations." >&2; exit 2 ;;
esac

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

# Verify the actual saved pool, which may differ from environment defaults.
"$PYTHON" -c '
import json, sys
from pathlib import Path
data, models = map(Path, sys.argv[1:])
manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
if manifest["reference_phi"] != -0.75:
    raise ValueError("This evaluation requires a saved reference pool at phi=-0.75")
for split in manifest["splits"]:
    directory = models / split / "matched"
    for path in (directory / "config.json", directory / "checkpoints/final_model.safetensors"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing trained matched model: {path}. Set RUN_ROOT to the existing models.")
' "$DATA_ROOT" "$RUN_ROOT"

echo "Evaluating matched checkpoints from: $RUN_ROOT"
echo "Inference context: phi=-0.75; initial state and phi input: actual target; no training."

if [[ "$task" == all || "$task" == trajectories ]]; then
  bash "$SCRIPT_DIR/trajectories.sh" "$@" \
    --trained-context matched --eval-context fixed \
    --output "$EXPERIMENT_ROOT/trajectories_matched_to_fixed"
fi
if [[ "$task" == all || "$task" == bifurcations ]]; then
  bash "$SCRIPT_DIR/bifurcations.sh" "$@" \
    --trained-context matched --eval-context fixed \
    --output "$EXPERIMENT_ROOT/bifurcations_matched_to_fixed"
fi
