"""Train both four-system experiments in one GPU pool, then run their analyses."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from gpu_pool import check_devices, resolve_gpu_ids
from run import REPO, plan_training_jobs, run_training_jobs, selected_jobs
from systems import read_json
import pretrained


def evaluate(bundles, gpu_ids, device, pretrained_root):
    """No evaluation may occupy a GPU while a training in the shared pool runs."""
    bifurcation_ids = os.environ.get("BIFURCATION_GPUS")
    bifurcation_ids = (resolve_gpu_ids([int(v) for v in bifurcation_ids.replace(",", " ").split()])
                       if bifurcation_ids else gpu_ids)
    for root, manifest, runs in bundles:
        stages = []
        if manifest["experiment"].get("bifurcation_groups", manifest["experiment"]["phases"]):
            stages.append(("bifurcations.py", bifurcation_ids,
                           Path(os.environ.get("OUTPUT_ROOT", runs.parent / "bifurcations"))))
        stages.append(("evaluate_trajectories.py", gpu_ids,
                       Path(os.environ.get("TRAJECTORY_OUTPUT_ROOT", runs.parent / "trajectories"))))
        for script, slots, output in stages:
            command = [sys.executable, str(Path(__file__).with_name(script)), "--data-root", str(root),
                "--run-root", str(runs), "--output-root", str(output), "--device", device,
                "--pretrained-repo-root", str(pretrained_root), "--gpu-ids", *map(str, slots)]
            print(f"Starting {script} for {manifest['name']}", flush=True)
            subprocess.run(command, cwd=REPO, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-base", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=REPO / "results")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--gpu-ids", type=int, nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--train-only", action="store_true", help="Stop after all four trainings have completed")
    pretrained.add_arguments(parser)
    args = parser.parse_args(argv)
    gpu_ids = resolve_gpu_ids(args.gpu_ids, args.gpu_id)
    bundles, pending, offset, names = [], [], 0, []
    for phase in ("multi", "single"):
        root = (args.data_base / f"four_systems_15e_50m_5p_{phase}").resolve()
        manifest = read_json(root / "manifest.json")
        runs = (args.results_root / manifest["name"] / "models").resolve()
        pending.extend(plan_training_jobs(root, manifest, runs, [phase], ["vanilla", "cphi"],
            gpu_ids, args.device, gpu_offset=offset, dry_run=args.dry_run))
        offset += len(selected_jobs([phase], ["vanilla", "cphi"], manifest))
        bundles.append((root, manifest, runs))
        names.extend(manifest.get("experiment", {}).get("pretrained_models", []))
    if args.dry_run:
        return  # Neither CUDA nor HF assets nor output directories are needed.
    check_devices(args.device, gpu_ids)
    pretrained.information(list(dict.fromkeys(names)), args.pretrained_repo_root)
    if names:
        print("Original pretrained assets ready: " + ", ".join(dict.fromkeys(names)), flush=True)
    run_training_jobs(pending)
    if not args.train_only:
        evaluate(bundles, gpu_ids, args.device, args.pretrained_repo_root)


if __name__ == "__main__":
    main()
