"""Self-contained server sweeps and three grouped multi-system comparisons.

Each parameter/rollout supplies exactly the same simulated context and truth to
all selected models. Cached points are reused for every figure and replot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from systems import file_hash, fingerprint, read_json, rhs_identity, simulate, write_json, normalize_observations
from run import REPO, validate_bundle, selected_jobs
from gpu_pool import check_devices, resolve_gpu_ids
from parallel_bifurcations import compute_parallel, save_points
import pretrained

sys.path.insert(0, str(REPO))

LABELS = {"single_vanilla": "Vanilla, one parameter per system",
          "single_cphi": "Cphi, one parameter per system",
          "multi_vanilla": "Vanilla, all training parameters", "multi_cphi": "Cphi, all training parameters",
          "transients_vanilla": "Vanilla, attractors + transients", "transients_cphi": "Cphi, attractors + transients",
          "pretrained_3d": "Pretrained DynaMix 3D", "pretrained_6d": "Pretrained DynaMix 6D"}


def peaks(values):
    values = np.asarray(values)
    # Lorenz includes stable equilibria: a stationary branch has no strict
    # local maximum, but must still appear in the bifurcation diagram.
    if len(values) >= 3 and np.ptp(values) <= 1e-6*max(1., abs(float(np.median(values)))):
        return np.array([np.median(values)])
    return values[1:-1][(values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])]


def checkpoint_info(run_root, jobs, manifest):
    result = []
    for phase, variant in jobs:
        label = f"{phase}_{variant}"
        directory = run_root / label
        completion = read_json(directory / "completed.json")
        spec = read_json(directory / "run_spec.json")
        checkpoint = directory / "checkpoints" / "final_model.safetensors"
        digest = file_hash(checkpoint)
        if (digest != completion["checkpoint_sha256"] or spec["identity"] != completion["identity"]
                or fingerprint(spec["spec"]) != spec["identity"]
                or file_hash(directory / "config.json") != completion.get("config_sha256")):
            raise ValueError(f"Incomplete or modified checkpoint: {label}")
        if spec["spec"]["dataset"] != manifest["datasets"][phase]["file_hashes"]:
            raise ValueError(f"{label} was trained on a different dataset")
        if spec["spec"]["evaluation"] != manifest["evaluation_hashes"]:
            raise ValueError(f"{label} used different evaluation data")
        config = read_json(directory / "config.json")
        if int(config["phi_dim"]) != (1 if variant == "cphi" else 0):
            raise ValueError(f"Unexpected phi input in {label}")
        result.append({"label": label, "phase": phase, "variant": variant, "checkpoint": checkpoint,
                       "sha256": digest, "config": config})
    return result


def load_models(information, device):
    import torch
    pretrained.activate_repo(REPO)
    sys.path.insert(0, str(REPO / "src"))
    from dynamix.model.dynamix import DynaMix
    from dynamix.model.forecaster import DynaMixForecaster
    from safetensors.torch import load_file
    loaded = []
    for item in information:
        if item.get("kind") == "pretrained":
            model, forecaster = pretrained.load_original(item, device)
            loaded.append((item, model, forecaster))
            continue
        config = item["config"]
        state = load_file(str(item["checkpoint"]), device=str(device))
        model = DynaMix(M=config["latent_dim"], N=int(state["B"].shape[0]), P=config["pwl_units"],
                        Experts=config["experts"], phi_dim=config["phi_dim"],
                        expert_type=config["expert_type"], hidden_dim=config.get("hidden_dim", 50),
                        probabilistic_expert=config.get("probabilistic_expert", False)).to(device)
        model.load_state_dict(state)
        model.eval()
        loaded.append((item, model, DynaMixForecaster(model)))
    return loaded


def cache_identity(manifest, system, information, settings):
    source_files = [Path(__file__), Path(__file__).with_name("systems.py"),
                    Path(__file__).with_name("parallel_bifurcations.py"), Path(__file__).with_name("gpu_pool.py"),
                    Path(pretrained.__file__)]
    source_files += sorted((REPO / "src" / "dynamix" / "model").glob("*.py"))
    return {"bundle": manifest["identity"], "system": system, "settings": settings,
            "checkpoints": {item["label"]: item["sha256"] for item in information},
            "configs": {item["label"]: item["config"] for item in information},
            "pretrained": {item["label"]: {key: item[key] for key in ("model_name", "source_hashes", "config_sha256")}
                           for item in information if item.get("kind") == "pretrained"},
            "rhs": rhs_identity(system["definition"]),
            "code": {path.name: file_hash(path) for path in source_files}}


def compute_points(system, loaded, settings, seed, device, system_index, parameter_indices=None):
    import torch
    parameters = np.linspace(system["parameter_min"], system["parameter_max"], settings["num_parameters"])
    components = settings["components"]
    names = ["truth", *[item["label"] for item, _, _ in loaded]]
    chunks = {f"{name}_{component}": [] for name in names for component in components}
    diagnostics = []
    context_steps, forecast_steps = settings["context_steps"], settings["forecast_steps"]
    indices = range(len(parameters)) if parameter_indices is None else parameter_indices
    for index in indices:
        parameter = parameters[index]
        for rollout in range(settings["rollouts"]):
            rng = np.random.default_rng(np.random.SeedSequence([seed, system_index, index, rollout]))
            trajectory, _ = simulate(system["definition"], float(parameter), context_steps+forecast_steps,
                                     settings["dt"], rng, burn_in=settings["burn_in_steps"])
            # Original ALRNN training coordinates, or the legacy per-trajectory transform.
            trajectory, _, _ = normalize_observations(trajectory, system)
            truth = trajectory[context_steps+settings["discard_steps"]:]
            for component in components:
                values = peaks(truth[:, component])
                chunks[f"truth_{component}"].append(np.array([np.full(len(values), parameter), values]))
            context = torch.tensor(trajectory[:context_steps, None], dtype=torch.float32, device=device)
            phi = float((parameter-system["phi_intercept"])/system["phi_slope"])
            for item, model, forecaster in loaded:
                torch.manual_seed(seed+index*settings["rollouts"]+rollout)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed+index*settings["rollouts"]+rollout)
                kwargs = {}
                if item["variant"] == "cphi":
                    kwargs["phi_future"] = torch.full((forecast_steps, 1, 1), phi, device=device)
                prediction = forecaster.forecast(context, forecast_steps,
                    standardize=item.get("kind") == "pretrained", **kwargs)
                prediction = prediction[:, 0].cpu().numpy()
                finite = bool(np.isfinite(prediction).all())
                bounded = finite and bool(np.max(np.abs(prediction)) <= settings["max_abs_state"])
                diagnostics.append({"model": item["label"], "raw_parameter": float(parameter),
                                    "rollout": rollout, "finite": finite, "bounded": bounded})
                if not bounded:
                    print(f"WARNING: invalid rollout {item['label']} at {parameter:g}", flush=True)
                for component in components:
                    values = peaks(prediction[settings["discard_steps"]:, component]) if bounded else np.empty(0)
                    chunks[f"{item['label']}_{component}"].append(np.array([np.full(len(values), parameter), values]))
        print(f"{system['id']}: parameter {index+1}/{len(parameters)} = {parameter:.7g}", flush=True)
    return {key: np.concatenate(parts, axis=1) for key, parts in chunks.items()}, diagnostics


def draw_axis(ax, points, system, component, title, markers=None, invalid=0):
    ax.scatter(points[0], points[1], s=0.5, color="black", alpha=.6, linewidths=0, rasterized=True)
    for low, high in system.get("training_exclusions", []):
        ax.axvspan(low, high, color="tab:orange", alpha=.12, zorder=-1)
    if markers is not None:
        for index, value in enumerate(markers):
            ax.axvline(value, color="tab:blue", alpha=.4, linewidth=1.1, zorder=0,
                       label="Training parameters" if index == 0 else "_nolegend_")
        if len(markers):
            ax.legend(loc="upper right", fontsize=7)
    if invalid:
        ax.text(.02, .04, f"{invalid} invalid rollouts (see diagnostics)", transform=ax.transAxes, color="crimson", fontsize=8)
    ax.set_title(title, fontsize=11)
    ax.set_xlim(system["parameter_min"], system["parameter_max"])
    ax.set_xlabel(f"{system['definition']['family']}: {system['definition']['parameter']}")
    component_name = "xyz"[component] if component < 3 else str(component)
    ax.set_ylabel(f"maxima / equilibrium, {component_name} (standardized)")
    ax.grid(alpha=.12)


def write_figures(output, manifest, selected_systems, points, diagnostics, groups, components):
    experiment = manifest.get("experiment", {})
    if experiment.get("bifurcations_per_system") and len(selected_systems) > 1:
        return [path for system in selected_systems for path in write_figures(
            output / "systems" / system["id"], manifest, [system], points, diagnostics, groups, components)]
    all_written = []
    for component in components:
        baselines = [name for name in ("pretrained_3d", "pretrained_6d")
                     if f"{name}_{component}" in points[selected_systems[0]["id"]]]
        for group in groups:
            variants = [f"{phase}_{variant}" for phase, variant in
                        selected_jobs([group], ["vanilla", "cphi"], manifest)]
            row_names = ["truth", *variants, *baselines]
            fig, axes = plt.subplots(len(row_names), len(selected_systems),
                                     figsize=(8*len(selected_systems), 3.2*len(row_names)),
                                     squeeze=False, sharey="col", sharex="col")
            for col, system in enumerate(selected_systems):
                for row, name in enumerate(row_names):
                    markers = (None if name == "truth" or name in baselines else
                               manifest["datasets"][group]["training_parameters"][system["id"]])
                    invalid = sum(not d["bounded"] for d in diagnostics[system["id"]] if d["model"] == name)
                    draw_axis(axes[row, col], points[system["id"]][f"{name}_{component}"], system, component,
                              "Ground Truth" if name == "truth" else LABELS[name], markers, invalid)
            fig.suptitle(f"{manifest['name']} — {group}", fontsize=13)
            fig.tight_layout()
            target = output / f"comparison_{group}_component_{component}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(target, dpi=160)
            plt.close(fig)
            all_written.append(str(target))
            if experiment.get("comparison_plots_only"):
                continue
            # Separate comparisons for each system, plus each model's own diagram.
            for system in selected_systems:
                directory = output / "systems" / system["id"]
                directory.mkdir(parents=True, exist_ok=True)
                for name in [*variants, *(baselines if group == groups[0] else [])]:
                    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, sharey=True)
                    draw_axis(axes[0], points[system["id"]][f"truth_{component}"], system, component, "Ground Truth")
                    invalid = sum(not d["bounded"] for d in diagnostics[system["id"]] if d["model"] == name)
                    draw_axis(axes[1], points[system["id"]][f"{name}_{component}"], system, component,
                              LABELS[name], None if name in baselines else
                              manifest["datasets"][group]["training_parameters"][system["id"]], invalid)
                    fig.tight_layout()
                    target = directory / f"{name}_component_{component}.png"
                    fig.savefig(target, dpi=160)
                    plt.close(fig)
                    all_written.append(str(target))
    return all_written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--groups", nargs="+", choices=("single", "multi", "transients"))
    parser.add_argument("--pretrained-models", nargs="*", choices=pretrained.NAMES)
    pretrained.add_arguments(parser)
    parser.add_argument("--systems", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--gpu-ids", type=int, nargs="+", help="Split parameter points across independent GPU workers")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--force-recompute", action="store_true")
    for flag in ("num-parameters", "context-steps", "forecast-steps", "discard-steps", "burn-in-steps", "rollouts"):
        parser.add_argument(f"--{flag}", type=int)
    parser.add_argument("--components", type=int, nargs="+")
    parser.add_argument("--max-abs-state", type=float, default=1e6)
    args = parser.parse_args()
    gpu_ids = resolve_gpu_ids(args.gpu_ids, args.gpu_id)
    if args.plot_only and args.force_recompute:
        raise ValueError("Choose plot-only or force-recompute")
    root = args.data_root.resolve()
    manifest = read_json(root / "manifest.json")
    experiment = manifest.get("experiment", {})
    args.groups = args.groups or experiment.get("bifurcation_groups", experiment.get("phases", ["single", "multi", "transients"]))
    if not args.groups:
        print("Bifurcation sweeps disabled for this experiment", flush=True)
        return
    names = args.pretrained_models if args.pretrained_models is not None else experiment.get("pretrained_models", [])
    validate_bundle(root, manifest, args.groups)
    run_root = (args.run_root or REPO / "results" / manifest["name"] / "models").resolve()
    output = (args.output_root or run_root.parent / "bifurcations").resolve()
    jobs = selected_jobs(args.groups, ["vanilla", "cphi"], manifest)
    information = checkpoint_info(run_root, jobs, manifest)
    information += pretrained.information(names, args.pretrained_repo_root)
    settings = manifest["bifurcations"].copy()
    settings["threads"] = manifest["training"]["threads"]
    for key in ("num_parameters", "context_steps", "forecast_steps", "discard_steps", "burn_in_steps", "rollouts", "components"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    settings["max_abs_state"] = args.max_abs_state
    if (settings["num_parameters"] < 2 or settings["context_steps"] <= 0 or settings["rollouts"] < 1
            or settings["discard_steps"] < 0 or settings["burn_in_steps"] < 0
            or settings["forecast_steps"] <= settings["discard_steps"]+2 or args.max_abs_state <= 0):
        raise ValueError("Invalid bifurcation settings")
    if settings["context_steps"] != manifest["window_layout"]["context_steps"]:
        raise ValueError("Evaluation context length must match training")
    if not settings["components"] or any(c < 0 or c >= manifest["window_layout"]["observation_dim"] for c in settings["components"]):
        raise ValueError("Invalid observation component")
    selected_systems = [s for s in manifest["systems"] if args.systems is None or s["id"] in args.systems]
    if not selected_systems or (args.systems and set(args.systems) != {s["id"] for s in selected_systems}):
        raise ValueError("Unknown or empty system selection")
    loaded, device = None, None
    points, diagnostics, identities = {}, {}, {}
    for system in selected_systems:
        identity = cache_identity(manifest, system, information, settings)
        identity["device"] = args.device
        key = system["id"] + "_" + "_".join(args.groups)
        cache = output / "cache" / f"{key}.npz"
        if cache.exists() and not args.force_recompute:
            with np.load(cache, allow_pickle=False) as saved:
                if json.loads(str(saved["identity"])) != identity:
                    raise ValueError(f"Cache settings/checkpoints changed: {cache}; use --force-recompute or a new output directory")
                points[system["id"]] = {name: saved[name] for name in saved.files if name not in ("identity", "diagnostics")}
                diagnostics[system["id"]] = json.loads(str(saved["diagnostics"]))
            print(f"Using cached points: {cache}", flush=True)
        else:
            if args.plot_only:
                raise FileNotFoundError(f"Matching cache required for --plot-only: {cache}")
            system_index = next(i for i, s in enumerate(manifest["systems"]) if s["id"] == system["id"])
            check_devices(args.device, gpu_ids)
            if len(gpu_ids) > 1:
                values, records = compute_parallel(system, information, settings, manifest["seed"], args.device,
                    system_index, gpu_ids, output / "workers" / key, identity, force_recompute=args.force_recompute)
            else:
                if loaded is None:
                    import torch
                    device = torch.device(f"cuda:{gpu_ids[0]}" if args.device == "cuda" else "cpu")
                    if device.type == "cuda":
                        torch.cuda.set_device(device)
                    torch.set_num_threads(manifest["training"]["threads"])
                    loaded = load_models(information, device)
                values, records = compute_points(system, loaded, settings, manifest["seed"], device, system_index)
            points[system["id"]], diagnostics[system["id"]] = values, records
            save_points(cache, identity, values, records)
        identities[system["id"]] = fingerprint(identity)
    figures = write_figures(output, manifest, selected_systems, points, diagnostics, args.groups, settings["components"])
    write_json(output / "bifurcation_summary.json", {"cache_identities": identities, "figures": figures,
                "diagnostics": diagnostics, "settings": settings, "bundle_identity": manifest["identity"]})
    print(f"Bifurcation figures written to {output}", flush=True)


if __name__ == "__main__":
    with __import__("torch").no_grad():
        main()
