"""Run the manifest's trajectory comparisons for local and original pretrained models."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import sys

from gpu_pool import check_devices, resolve_gpu_ids, run_jobs
from run import REPO, selected_jobs
from systems import read_json, write_json
import pretrained


def write_comparisons(output, phases, names, settings):
    """Use saved arrays: every row compares precisely the same ground truth/context."""
    import numpy as np
    from trajectories import plt
    from bifurcations import LABELS
    figures = []
    for phase in phases:
        variants = settings.get("variants", {})
        jobs = selected_jobs([phase], ["vanilla", "cphi"], {"experiment": {"variants": variants}})
        labels = [*[f"{p}_{v}" for p, v in jobs], *[pretrained.LABELS[name] for name in names]]
        records = {label: read_json(output / label / "metrics.json")["results"] for label in labels}
        for system, parameters in settings["parameters"].items():
            for parameter in parameters:
                trajectories, captions, truth, context = [], [], None, None
                for label in labels:
                    row = next(r for r in records[label] if r["system"] == system and r["parameter"] == parameter)
                    with np.load(row.get("arrays") or Path(row["figure"]).with_suffix(".npz"), allow_pickle=False) as arrays:
                        if truth is not None and (not np.array_equal(truth, arrays["truth"])
                                                  or not np.array_equal(context, arrays["context"])):
                            raise ValueError("Cannot compare trajectories with different truth/context")
                        truth, context = arrays["truth"].copy(), arrays["context"].copy()
                        end = row["first_divergence_step"]
                        trajectories.append(arrays["prediction"][:end-1].copy() if end is not None else arrays["prediction"].copy())
                    values = " | ".join(f"{key}={row[key]:.4g}" if row[key] is not None else f"{key}=n/a"
                                        for key in ("dh", "dstsp", f"mse_{settings['mse_steps']}"))
                    captions.append(LABELS[label] + "\n" + values + (f"\nDIVERGED at step {end}" if end else ""))
                combined = np.concatenate([truth, *trajectories]).astype(float)
                low, high = combined.min(0), combined.max(0)
                padding = np.maximum((high-low)*.03, 1e-3)
                limits = {name: (low[i]-padding[i], high[i]+padding[i])
                          for i, name in enumerate(("xlim", "ylim", "zlim"))}
                fig = plt.figure(figsize=(18, 11))
                for index, (values, caption) in enumerate(zip([truth, *trajectories], ["Ground truth", *captions]), 1):
                    ax = fig.add_subplot(2, 3, index, projection="3d")
                    ax.plot(*values.T, lw=.5, color="black" if index == 1 else f"C{index-2}")
                    ax.set(title=caption, xlabel="x (standardized)", ylabel="y (standardized)",
                           zlabel="z (standardized)", **limits)
                    ax.set_box_aspect((1, 1, 1))
                fig.suptitle(f"{phase}: {system}, parameter={parameter:g}; "
                             f"{settings['context_steps']} context + {settings['forecast_steps']} forecast steps")
                fig.tight_layout(rect=(.015, .045, .985, .95), h_pad=4.5, w_pad=2.)
                path = output / "comparisons" / phase / system / (str(parameter).replace(".", "p") + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(path, dpi=160)
                plt.close(fig)
                figures.append(str(path))
    write_json(output / "comparisons" / "summary.json", {"figures": figures})
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--gpu-ids", nargs="+", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-assets", action="store_true", help="Resolve original pretrained assets before training")
    pretrained.add_arguments(parser)
    args = parser.parse_args()
    manifest = read_json(args.data_root / "manifest.json")
    experiment = manifest.get("experiment", {})
    settings = experiment.get("trajectories")
    if not settings:
        return  # Original five-training recipe has no automatic trajectory stage.
    gpu_ids = resolve_gpu_ids(args.gpu_ids, args.gpu_id)
    root = args.run_root or REPO / "results" / manifest["name"] / "models"
    output = args.output_root or REPO / "results" / manifest["name"] / "trajectories"
    local_jobs = selected_jobs(experiment["phases"], ["vanilla", "cphi"], manifest)
    selections = [(f"{phase}_{variant}", ["--model-dir", str(root / f"{phase}_{variant}")])
                  for phase, variant in local_jobs]
    names = experiment.get("pretrained_models", [])
    if args.check_assets:
        pretrained.information(names, args.pretrained_repo_root)
        print("Original pretrained assets ready: " + ", ".join(names), flush=True)
        return
    selections += [(pretrained.LABELS[name], ["--pretrained-model", name,
                    "--pretrained-repo-root", str(args.pretrained_repo_root)]) for name in names]
    env = os.environ.copy() | {"PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"}
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(manifest["training"]["threads"])
    if not args.dry_run:
        check_devices(args.device, gpu_ids)
        from bifurcations import checkpoint_info
        checkpoint_info(root, local_jobs, manifest)
        pretrained.information(names, args.pretrained_repo_root)  # Resolve assets before expensive jobs.
        if names:
            env["HF_HUB_OFFLINE"] = "1"  # All assets now cached; workers do not need network access.
    jobs = []
    for index, (label, selection) in enumerate(selections):
        command = [sys.executable, str(Path(__file__).with_name("trajectories.py")),
                   "--data-root", str(args.data_root.resolve()), *selection,
                   "--output-root", str((output / label).resolve()), "--device", args.device,
                   "--gpu-id", str(gpu_ids[index % len(gpu_ids)])]
        for key in ("context_steps", "forecast_steps", "mse_steps"):
            command.extend(["--" + key.replace("_", "-"), str(settings[key])])
        if not settings.get("individual_plots", True):
            command.append("--no-individual-plots")
        for identifier, values in settings["parameters"].items():
            command.extend(["--system", identifier, *map(str, values)])
        if args.dry_run:
            print(shlex.join(command), flush=True)
        else:
            jobs.append({"label": label, "gpu": gpu_ids[index % len(gpu_ids)], "command": command,
                         "cwd": REPO, "env": env, "log": output / label / "evaluation.log"})
    if not args.dry_run:
        run_jobs(jobs)
        figures = write_comparisons(output.resolve(), experiment["phases"], names,
                                    settings | {"variants": experiment.get("variants", {})})
        print(f"Created {len(figures)} grouped trajectory comparisons under {output / 'comparisons'}", flush=True)


if __name__ == "__main__":
    main()
