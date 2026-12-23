"""Train selected multi-system conditions from a locally prepared data bundle."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import sys

from systems import file_hash, fingerprint, read_json, write_json
from gpu_pool import check_devices, resolve_gpu_ids, run_jobs

REPO = Path(__file__).resolve().parents[2]
JOBS = (("single", "vanilla"), ("single", "cphi"), ("multi", "vanilla"), ("multi", "cphi"),
        ("transients", "vanilla"), ("transients", "cphi"))


def selected_jobs(phases, models, manifest=None):
    # Older recipes deliberately have only a vanilla single-parameter baseline.
    variants = (manifest or {}).get("experiment", {}).get("variants", {})
    return [(phase, model) for phase, model in JOBS if phase in phases and model in models
            and model in variants.get(phase, ["vanilla"] if phase == "single" else ["vanilla", "cphi"])]


def validate_bundle(root, manifest, phases):
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported bundle format")
    for phase in set(phases):
        metadata = manifest["datasets"].get(phase)
        if metadata is None:
            raise FileNotFoundError(f"Dataset {phase!r} is not prepared; run local preparation for this phase")
        if metadata["identity"] != manifest["identity"]:
            raise ValueError("Dataset/manifest identities differ")
        for name, digest in metadata["file_hashes"].items():
            if file_hash(root / phase / name) != digest:
                raise ValueError(f"Dataset checksum mismatch: {phase}/{name}")
    for name, digest in manifest["evaluation_hashes"].items():
        if file_hash(root / manifest["evaluation"] / name) != digest:
            raise ValueError(f"Evaluation checksum mismatch: {name}")


def training_command(data_root, manifest, phase, variant, run_dir, gpu, device, overrides=None):
    settings = manifest["training"] | (overrides or {})
    data = data_root / phase
    evaluation = data_root / manifest["evaluation"]
    command = [sys.executable, "-m", "dynamix.training.training_setup",
               "--data_path", str(data / "data.npy"), "--context_path", str(data / "context.npy"),
               "--test_path", str(evaluation / "test.npy"), "--save_path", str(run_dir),
               "--device", device, "--gpu_id", str(gpu), "--seed", str(manifest["seed"]),
               "--expert_type", "almost_linear_rnn", "--phi_dim", "1" if variant == "cphi" else "0",
               "--context_phi_path", "", "--phi_path", "", "--test_phi_path", "",
               "--no_eval_standardize"]
    for name, value in settings.items():
        command.extend([f"--{name}", str(value)])
    if variant == "cphi":
        command.extend(["--phi_path", str(data / "phi.npy"),
                        "--test_phi_path", str(evaluation / "test_phi.npy")])
    return command


def plan_training_jobs(root, manifest, runs, phases, models, gpu_ids, device,
                       overrides=None, *, gpu_offset=0, dry_run=False):
    """Validate and plan without creating outputs; multiple bundles can share one pool."""
    root, runs = Path(root).resolve(), Path(runs).resolve()
    gpu_ids = resolve_gpu_ids(gpu_ids)
    jobs = selected_jobs(phases, models, manifest)
    if not jobs:
        raise ValueError("No requested job is enabled in this experiment")
    validate_bundle(root, manifest, [phase for phase, _ in jobs])
    overrides = overrides or {}
    if any(value <= 0 for value in overrides.values()):
        raise ValueError("Training overrides must be positive")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(manifest["training"]["threads"])
    code = {str(path.relative_to(REPO)): file_hash(path) for directory in
            (REPO / "src" / "dynamix" / "training", REPO / "src" / "dynamix" / "model",
             REPO / "src" / "dynamix" / "utilities") for path in sorted(directory.rglob("*.py"))}
    pending = []
    for index, (phase, variant) in enumerate(jobs):
        directory = runs / f"{phase}_{variant}"
        gpu = gpu_ids[(gpu_offset+index) % len(gpu_ids)]
        command = training_command(root, manifest, phase, variant, directory, gpu, device, overrides)
        spec = {"dataset": manifest["datasets"][phase]["file_hashes"],
                "evaluation": manifest["evaluation_hashes"], "variant": variant,
                "training": manifest["training"] | overrides, "seed": manifest["seed"], "code": code}
        identity = fingerprint(spec)
        if dry_run:
            print(shlex.join(command), flush=True)
            continue
        if directory.exists():
            complete = directory / "completed.json"
            if complete.is_file():
                saved = read_json(complete)
                checkpoint = directory / "checkpoints" / "final_model.safetensors"
                if (saved.get("identity") == identity and checkpoint.is_file()
                        and file_hash(checkpoint) == saved["checkpoint_sha256"]
                        and file_hash(directory / "config.json") == saved.get("config_sha256")):
                    print(f"Already complete: {phase}_{variant}", flush=True)
                    continue
            raise FileExistsError(f"Incomplete or differently configured run: {directory}; choose another --run-root")
        pending.append({"label": f"{phase}_{variant}", "gpu": gpu, "command": command,
                        "cwd": REPO, "env": env, "log": directory / "training.log",
                        "directory": directory, "identity": identity, "spec": spec})
    return pending


def run_training_jobs(pending):
    """Create validated runs, execute them in one pool and record completion."""
    for job in pending:
        job["directory"].mkdir(parents=True)
        write_json(job["directory"] / "run_spec.json",
                   {"identity": job["identity"], "spec": job["spec"], "command": job["command"]})

    def finalize(job):
        directory = job["directory"]
        checkpoint = directory / "checkpoints" / "final_model.safetensors"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Training returned without final checkpoint: {checkpoint}")
        write_json(directory / "completed.json", {"identity": job["identity"], "checkpoint_sha256": file_hash(checkpoint),
                    "config_sha256": file_hash(directory / "config.json")})
    run_jobs(pending, on_complete=finalize)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--phases", nargs="+", choices=("single", "multi", "transients"))
    parser.add_argument("--models", nargs="+", choices=("vanilla", "cphi"), default=["vanilla", "cphi"])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--gpu-ids", nargs="+", type=int, help="One independent training at a time per GPU")
    parser.add_argument("--dry-run", action="store_true", help="Validate bundle and print commands without training")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batches-per-epoch", type=int)
    parser.add_argument("--ssi", type=int)
    args = parser.parse_args()
    gpu_ids = resolve_gpu_ids(args.gpu_ids, args.gpu_id)
    root = args.data_root.resolve()
    manifest = read_json(root / "manifest.json")
    phases = args.phases or manifest.get("experiment", {}).get("phases", ["single", "multi", "transients"])
    runs = (args.run_root or REPO / "results" / manifest["name"] / "models").resolve()
    overrides = {name: getattr(args, name) for name in ("epochs", "batches_per_epoch", "ssi")
                 if getattr(args, name) is not None}
    pending = plan_training_jobs(root, manifest, runs, phases, args.models, gpu_ids, args.device,
                                 overrides, dry_run=args.dry_run)
    if not args.dry_run:
        check_devices(args.device, gpu_ids)
        run_training_jobs(pending)


if __name__ == "__main__":
    main()
