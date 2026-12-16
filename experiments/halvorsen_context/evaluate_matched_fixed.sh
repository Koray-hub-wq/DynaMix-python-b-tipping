#!/usr/bin/env bash
# Reuse the large (15 experts, M=50, P=5) matched checkpoints with phi=-0.75 context.
set -euo pipefail

task="${1:-all}"
if (( $# > 0 )); then shift; fi
case "$task" in
  all|trajectories|bifurcations) ;;
  -h|--help)
    echo 'Usage: bash experiments/halvorsen_context/evaluate_matched_fixed.sh [all|trajectories|bifurcations] [evaluation options]'
    echo 'Defaults: existing e15_m50_p5 models and original shared datasets. No training is started.'
    echo 'DATA_ROOT, RUN_ROOT and EXPERIMENT_ROOT can explicitly select another experiment.'
    exit 0 ;;
  *) echo "Unknown task: $task. Use all, trajectories or bifurcations." >&2; exit 2 ;;
esac

launcher_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="${REPO_ROOT:-$(cd -- "$launcher_dir/../.." && pwd)}"
# The larger models reuse the original datasets; export both roots to child scripts.
export EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-$REPO_ROOT/results/halvorsen_context_phi_-0.75_e15_m50_p5/seed_${SEED:-8}}"
export RUN_ROOT="${RUN_ROOT:-$EXPERIMENT_ROOT/models}"
export DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/results/halvorsen_context_phi_-0.75/seed_${SEED:-8}/datasets}"
source "$launcher_dir/common.sh"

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
    config = json.loads((directory / "config.json").read_text(encoding="utf-8-sig"))
    print("{}/matched: experts={}, M={}, P={}".format(
        split, config["experts"], config["latent_dim"], config["pwl_units"]), flush=True)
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
