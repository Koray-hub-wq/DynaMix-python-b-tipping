"""Reuse the original HF loader/forecaster used by pretrained_vs_phi_median_slides_server.py."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

from systems import file_hash, read_json

DEFAULT_REPO = Path(__file__).resolve().parents[3] / "Dynamix_original"
NAMES = ("dynamix-3d-alrnn-v1.0", "dynamix-6d-alrnn-v1.0")
LABELS = dict(zip(NAMES, ("pretrained_3d", "pretrained_6d"), strict=True))


def activate_repo(directory):
    """Keep the old explicit module isolation between original and Cphi repositories."""
    src = Path(directory).resolve() / "src"
    if not (src / "dynamix").is_dir():
        raise FileNotFoundError(f"Expected original DynaMix checkout at {directory}; set PRETRAINED_REPO_ROOT")
    for name in list(sys.modules):
        if name == "dynamix" or name.startswith("dynamix."):
            del sys.modules[name]
    while str(src) in sys.path:
        sys.path.remove(str(src))
    sys.path.insert(0, str(src))


def source_hashes(directory):
    root = Path(directory).resolve()
    return {str(path.relative_to(root)): file_hash(path) for path in sorted((root / "src" / "dynamix").rglob("*.py"))}


def add_arguments(parser):
    parser.add_argument("--pretrained-repo-root", type=Path,
                        default=Path(os.environ.get("PRETRAINED_REPO_ROOT", DEFAULT_REPO)),
                        help="Original DynaMix checkout, as in the earlier pretrained comparison")


def information(names, directory):
    if not names:
        return []
    if set(names) - set(NAMES):
        raise ValueError(f"Supported original baselines: {NAMES}")
    root = Path(directory).resolve()
    if not (root / "src" / "dynamix" / "utilities" / "utilities.py").is_file():
        raise FileNotFoundError(f"Original DynaMix checkout is missing: {root}; set PRETRAINED_REPO_ROOT")
    from huggingface_hub import hf_hub_download
    code = source_hashes(root)
    result = []
    for name in dict.fromkeys(names):
        config_name = "config_" + name.replace("dynamix-", "") + ".json"
        config = Path(hf_hub_download(repo_id="DurstewitzLab/dynamix", filename=config_name))
        weights = Path(hf_hub_download(repo_id="DurstewitzLab/dynamix", filename=name + ".safetensors"))
        result.append({"kind": "pretrained", "variant": "pretrained", "label": LABELS[name],
            "model_name": name, "repo_root": str(root), "source_hashes": code,
            "checkpoint": weights, "sha256": file_hash(weights), "config": read_json(config),
            "config_path": str(config), "config_sha256": file_hash(config)})
    return result


def load_original(item, device):
    if source_hashes(item["repo_root"]) != item["source_hashes"]:
        raise ValueError("Original DynaMix source changed after evaluation planning")
    activate_repo(item["repo_root"])
    utility = importlib.import_module("dynamix.utilities.utilities")
    forecaster_class = importlib.import_module("dynamix.model.forecaster").DynaMixForecaster
    # Pin the already resolved, hashed assets while still calling the historical loader.
    config_name = "config_" + item["model_name"].replace("dynamix-", "") + ".json"
    assets = {config_name: (item["config_path"], item["config_sha256"]),
              item["model_name"] + ".safetensors": (item["checkpoint"], item["sha256"])}

    def pinned_download(*, repo_id, filename, **kwargs):
        path, digest = assets[filename]
        if repo_id != "DurstewitzLab/dynamix" or file_hash(path) != digest:
            raise ValueError(f"Pretrained asset changed: {filename}")
        return str(path)

    download = utility.hf_hub_download
    utility.hf_hub_download = pinned_download
    try:
        model = utility.load_hf_model(item["model_name"]).to(device)
    finally:
        utility.hf_hub_download = download
    model.eval()
    return model, forecaster_class(model)
