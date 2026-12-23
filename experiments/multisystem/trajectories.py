"""Compare a DynaMix checkpoint with freshly simulated 3D ground truth."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from bifurcations import REPO, load_models, plt
from gpu_pool import check_devices
from systems import file_hash, fingerprint, read_json, simulate, write_json, normalize_observations
import pretrained

sys.path.insert(0, str(REPO / "src"))
from dynamix.metrics.metrics import geometrical_misalignment, temporal_misalignment


def measure(prediction, truth, mse_steps=500, n_bins=30, smoothing=20):
    """Long-term metrics use the whole forecast; MSE uses its first mse_steps."""
    pred, target = np.asarray(prediction, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2 or not 1 <= mse_steps <= len(pred):
        raise ValueError("Matching (steps, dimensions) arrays and a valid MSE horizon are required")
    bad = np.flatnonzero(~np.isfinite(pred).all(axis=1) | (np.abs(pred) > 1e6).any(axis=1))
    end = int(bad[0]) if len(bad) else len(pred)
    row = {"dh": None, "dstsp": None, f"mse_{mse_steps}": None,
           "first_divergence_step": end + 1 if len(bad) else None}
    if end >= mse_steps:
        row[f"mse_{mse_steps}"] = float(np.mean((pred[:mse_steps] - target[:mse_steps]) ** 2))
    if not len(bad):
        row["dstsp"] = geometrical_misalignment(torch.from_numpy(pred), torch.from_numpy(target), n_bins=n_bins)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            row["dh"] = float(temporal_misalignment(pred, target, smoothing=smoothing))
    for key in ("dh", "dstsp", f"mse_{mse_steps}"):
        if row[key] is not None and not np.isfinite(row[key]):
            row[key] = None
    return row


def forecast_case(system, forecaster, phi_dim, args, device, seed, *, original=False):
    physical, initial_state = simulate(
        system["definition"], args.parameter, args.context_steps + args.forecast_steps,
        system["dt"], np.random.default_rng(seed), burn_in=args.burn_in_steps, reject_clipped=True)
    # Saved training coordinates, or context-only statistics; one transform for truth and model.
    trajectory, mean, std = normalize_observations(physical, system, context_steps=args.context_steps)
    context = torch.tensor(trajectory[:args.context_steps, None], device=device)
    kwargs = {}
    if phi_dim:
        phi = float((args.parameter - system["phi_intercept"]) / system["phi_slope"])
        kwargs["phi_future"] = torch.full((args.forecast_steps, 1, 1), phi, device=device)
    torch.manual_seed(seed)  # Reproducible gating noise, also across separate model comparisons.
    with torch.no_grad():
        prediction = forecaster.forecast(context, args.forecast_steps, standardize=original, **kwargs)
    arrays = {"context": trajectory[:args.context_steps], "truth": trajectory[args.context_steps:],
              "prediction": prediction[:, 0].cpu().numpy(), "normalization_mean": mean,
              "normalization_std": std, "initial_state": np.asarray(initial_state)}
    return arrays


def plot_comparison(path, arrays, row, model_name, mse_steps):
    truth, prediction = arrays["truth"], arrays["prediction"]
    end = row["first_divergence_step"]
    displayed = prediction[:end - 1] if end is not None else prediction
    combined = np.concatenate((truth, displayed)).astype(np.float64)
    low, high = combined.min(axis=0), combined.max(axis=0)
    padding = np.maximum((high - low) * .03, 1e-3)
    limits = {name: (low[i] - padding[i], high[i] + padding[i])
              for i, name in enumerate(("xlim", "ylim", "zlim"))}
    fig = plt.figure(figsize=(12, 6))
    for index, (values, title, color) in enumerate(((truth, "Ground truth", "black"),
                                                  (displayed, model_name, "tab:red")), 1):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        ax.plot(*values.T, color=color, lw=.5)
        ax.set(title=title, xlabel="x (standardized)", ylabel="y (standardized)",
               zlabel="z (standardized)", **limits)
        ax.set_box_aspect((1, 1, 1))
    metric_text = " | ".join(f"{name} = {row[key]:.5g}" if row[key] is not None else f"{name} = n/a"
                             for name, key in (("DH", "dh"), ("D_STSP", "dstsp"),
                                               (f"MSE ({mse_steps} steps)", f"mse_{mse_steps}")))
    fig.suptitle(f"{row['system']}: {row['parameter_name']} = {row['parameter']:.9g}\n"
                 f"{len(arrays['context'])} context + {len(truth)} forecast steps\n{metric_text}")
    note = (f"DIVERGED at forecast step {end}; showing valid prefix; full arrays saved."
            if end is not None else "DH / D_STSP: whole forecast; MSE: first forecast steps. n/a = undefined metric.")
    fig.text(.5, .015, note, ha="center", fontsize=9, color="crimson" if end else "black")
    fig.tight_layout(rect=(0, .04, 1, .84))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Prepared bundle containing manifest.json")
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model-dir", type=Path, help="Run directory containing config.json and checkpoints/")
    model_group.add_argument("--pretrained-model", choices=pretrained.NAMES)
    pretrained.add_arguments(parser)
    parser.add_argument("--system", action="append", nargs="+", required=True, metavar="ID_OR_VALUE",
                        help="Repeat for each system, e.g. --system dadras 5.2 6.185714 --system halvorsen 1.4 1.8")
    parser.add_argument("--output-root", type=Path, help="Default: results/<bundle-name>/trajectories/<model-name>")
    parser.add_argument("--no-individual-plots", action="store_true", help="Save arrays and metrics for grouped figures only")
    parser.add_argument("--context-steps", type=int, default=2000)
    parser.add_argument("--forecast-steps", type=int, default=10000)
    parser.add_argument("--mse-steps", type=int, default=500)
    parser.add_argument("--burn-in-steps", type=int, help="Default: manifest bifurcation burn-in; use 0 for no burn-in")
    parser.add_argument("--seed", type=int, help="Default: manifest seed")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args(argv)
    manifest = read_json(args.data_root / "manifest.json")
    if args.burn_in_steps is None:
        args.burn_in_steps = manifest["bifurcations"]["burn_in_steps"]
    if (args.context_steps < 2 or args.forecast_steps < 2 or args.burn_in_steps < 0
            or not 1 <= args.mse_steps <= args.forecast_steps or args.gpu_id < 0):
        parser.error("Invalid context, forecast, MSE horizon, burn-in or GPU ID")
    systems = {s["id"]: s for s in manifest["systems"]}
    cases = []
    for selection in args.system:
        identifier, *values = selection
        if identifier not in systems or not values:
            parser.error(f"Specify a system from {list(systems)} followed by parameter values")
        try:
            parameters = [float(value) for value in values]
        except ValueError:
            parser.error(f"Non-numeric parameter for {identifier}")
        if not np.isfinite(parameters).all():
            parser.error("Parameters must be finite")
        cases.extend((identifier, value) for value in parameters)
    if args.pretrained_model:
        item = pretrained.information([args.pretrained_model], args.pretrained_repo_root)[0]
        label, phi_dim = item["label"], 0
        model_reference = args.pretrained_model
    else:
        directory = args.model_dir.resolve()
        config = read_json(directory / "config.json")
        phi_dim = int(config["phi_dim"])
        item = {"config": config, "checkpoint": directory / "checkpoints" / "final_model.safetensors"}
        label, model_reference = directory.name, str(directory)
    if phi_dim not in (0, 1) or manifest["window_layout"]["observation_dim"] != 3:
        parser.error("This evaluator supports 3D models with phi_dim 0 or 1")
    checkpoint = item["checkpoint"]
    check_devices(args.device, [args.gpu_id])
    device = torch.device(f"cuda:{args.gpu_id}" if args.device == "cuda" else "cpu")
    torch.set_num_threads(manifest["training"]["threads"])
    _, model, forecaster = load_models([item], device)[0]
    if model.N != 3 and not args.pretrained_model:
        parser.error("The checkpoint must have three observation dimensions")
    output = (args.output_root or REPO / "results" / manifest["name"] / "trajectories" / label).resolve()
    summary = {"model": model_reference, "checkpoint_sha256": file_hash(checkpoint),
               "bundle_identity": manifest["identity"], "settings": {"context_steps": args.context_steps,
               "forecast_steps": args.forecast_steps, "mse_steps": args.mse_steps,
               "burn_in_steps": args.burn_in_steps, "normalization": "manifest_training_or_context",
               "device": str(device)}, "results": []}
    seed = manifest["seed"] if args.seed is None else args.seed
    if args.pretrained_model:
        summary["pretrained"] = {key: item[key] for key in ("model_name", "repo_root", "source_hashes", "config_sha256")}
    cases = list(dict.fromkeys(cases))
    for index, (identifier, parameter) in enumerate(cases, 1):
        print(f"{label} on {device}: trajectory {index}/{len(cases)}, {identifier}={parameter:g}; "
              f"simulating and forecasting {args.forecast_steps} steps", flush=True)
        args.parameter = parameter
        system = systems[identifier]
        case_seed = int(fingerprint([seed, identifier, parameter])[:8], 16)
        arrays = forecast_case(system, forecaster, phi_dim, args, device, case_seed, original=bool(args.pretrained_model))
        row = {"system": identifier, "parameter_name": system["definition"]["parameter"],
               "parameter": parameter, "seed": case_seed, "dt": system["dt"],
               **measure(arrays["prediction"], arrays["truth"], args.mse_steps,
                         manifest["training"]["n_bins"], manifest["training"]["ps_smoothing"])}
        prefix = output / identifier / str(parameter).replace(".", "p")
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(prefix) + ".npz", **arrays)
        row["arrays"] = str(prefix) + ".npz"
        row["normalization"] = "fixed_training" if system.get("state_normalization") else "context_only"
        if not args.no_individual_plots:
            plot_comparison(str(prefix) + ".png", arrays, row, label, args.mse_steps)
            row["figure"] = str(prefix) + ".png"
        summary["results"].append(row)
        write_json(output / "metrics.json", summary)
        print(f"{identifier} {parameter:g}: DH={row['dh']}, D_STSP={row['dstsp']}, "
              f"MSE_{args.mse_steps}={row[f'mse_{args.mse_steps}']}; {row.get('figure', row['arrays'])}", flush=True)


if __name__ == "__main__":
    main()
