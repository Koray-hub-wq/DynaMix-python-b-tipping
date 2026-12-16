"""Split each system's parameter sweep into reproducible GPU-owned chunks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from gpu_pool import check_devices, run_jobs
from systems import file_hash, read_json, write_json

REPO = Path(__file__).resolve().parents[2]


def load_points(path, identity):
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(str(saved["identity"])) != identity:
            raise ValueError(f"Different sweep settings in {path}; use --force-recompute or a new output directory")
        points = {key: saved[key] for key in saved.files if key not in ("identity", "diagnostics")}
        rows = json.loads(str(saved["diagnostics"]))
    return points, rows


def save_points(path, identity, points, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, identity=np.array(json.dumps(identity)),
                            diagnostics=np.array(json.dumps(rows)), **points)
    temporary.replace(path)


def compute_parallel(system, information, settings, seed, device, system_index, gpu_ids,
                     directory, identity, *, force_recompute=False):
    chunks = [indices.tolist() for indices in np.array_split(np.arange(settings["num_parameters"]),
              min(len(gpu_ids), settings["num_parameters"]))]
    directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src")+os.pathsep+str(REPO)+os.pathsep+env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(settings["threads"])
    shards, jobs, plan = [], [], []
    for gpu, indices in zip(gpu_ids, chunks):
        label = f"{system['id']}_{indices[0]:06d}_{indices[-1]+1:06d}"
        path = directory / f"{label}.npz"
        shard_identity = identity | {"parameter_indices": indices}
        shards.append((path, shard_identity, indices))
        cached = path.is_file() and not force_recompute
        if cached:
            load_points(path, shard_identity)
        plan.append({"label": label, "gpu": gpu, "parameter_indices": indices, "cached": cached})
        if not cached:
            request = directory / f"{label}.json"
            write_json(request, {"identity": shard_identity, "output": str(path),
                "system": system, "settings": settings, "seed": seed, "device": device,
                "system_index": system_index, "gpu": gpu, "parameter_indices": indices,
                "information": [item | {"checkpoint": str(item["checkpoint"])} for item in information]})
            jobs.append({"label": label, "gpu": gpu,
                         "command": [sys.executable, str(Path(__file__).resolve()), "--request", str(request)],
                         "cwd": REPO, "env": env, "log": directory / f"{label}.log"})
    write_json(directory / "execution_plan.json", plan)
    run_jobs(jobs)
    all_points, all_rows = [], []
    expected_keys = {f"{name}_{component}" for name in ["truth", *[i["label"] for i in information]]
                     for component in settings["components"]}
    for path, shard_identity, indices in shards:
        points, rows = load_points(path, shard_identity)
        expected_rows = len(indices)*settings["rollouts"]*len(information)
        if set(points) != expected_keys or len(rows) != expected_rows:
            raise ValueError(f"Incomplete GPU sweep: {path}")
        if any(array.ndim != 2 or array.shape[0] != 2 for array in points.values()):
            raise ValueError(f"Invalid point shapes in GPU sweep: {path}")
        all_points.append(points)
        all_rows.extend(rows)
    # Contiguous chunks in global parameter order reproduce the serial cache layout.
    return {key: np.concatenate([points[key] for points in all_points], axis=1)
            for key in sorted(expected_keys)}, all_rows


def worker(request_path):
    import torch
    from bifurcations import compute_points, load_models
    request = read_json(request_path)
    check_devices(request["device"], [request["gpu"]])
    device = torch.device(f"cuda:{request['gpu']}" if request["device"] == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(request["settings"]["threads"])
    for item in request["information"]:
        if file_hash(item["checkpoint"]) != item["sha256"]:
            raise ValueError(f"Checkpoint changed while starting sweep: {item['label']}")
    loaded = load_models(request["information"], device)
    with torch.no_grad():
        points, rows = compute_points(request["system"], loaded, request["settings"], request["seed"],
                                      device, request["system_index"], request["parameter_indices"])
    save_points(Path(request["output"]), request["identity"], points, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    worker(parser.parse_args().request)
