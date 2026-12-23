"""Exercise the historical original-repository loader with offline 3D/6D test weights."""
import importlib
import shutil
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrained
from bifurcations import REPO, cache_identity, compute_points, load_models, write_figures
from parallel_bifurcations import compute_parallel
from systems import file_hash, write_json


class PretrainedTest(unittest.TestCase):
    def test_original_3d_6d_local_cphi_and_parallel_sweep(self):
        original = REPO.parent / "Dynamix_original"
        if not (original / "src" / "dynamix").is_dir():
            self.skipTest("Original DynaMix checkout is required to exercise its historical loader")
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix="original dynamix baselines ") as temporary:
            root = Path(temporary)
            assets = {}
            pretrained.activate_repo(original)
            original_class = importlib.import_module("dynamix.model.dynamix").DynaMix
            for name, dimensions in zip(pretrained.NAMES, (3, 6), strict=True):
                config_name = "config_" + name.replace("dynamix-", "") + ".json"
                architecture = {"M": 8, "N": dimensions, "Experts": 2, "P": 1,
                                "hidden_dim": 5, "expert_type": "almost_linear_rnn", "probabilistic_expert": False}
                write_json(root / config_name, {"architecture": architecture})
                model = original_class(**architecture)
                save_file(model.state_dict(), str(root / (name + ".safetensors")))
                assets[config_name] = str(root / config_name)
                assets[name + ".safetensors"] = str(root / (name + ".safetensors"))
            with patch("huggingface_hub.hf_hub_download", side_effect=lambda **kw: assets[kw["filename"]]):
                info = pretrained.information(pretrained.NAMES, original)
            pretrained.activate_repo(REPO)
            local_class = importlib.import_module("dynamix.model.dynamix").DynaMix
            local = []
            for variant, phi_dim in (("vanilla", 0), ("cphi", 1)):
                path = root / "models" / f"multi_{variant}" / "checkpoints" / "final_model.safetensors"
                path.parent.mkdir(parents=True)
                config = {"latent_dim": 8, "experts": 2, "pwl_units": 1,
                          "expert_type": "almost_linear_rnn", "phi_dim": phi_dim}
                model = local_class(M=8, N=3, Experts=2, P=1, phi_dim=phi_dim)
                save_file(model.state_dict(), str(path))
                write_json(path.parent.parent / "config.json", config)
                local.append({"label": f"multi_{variant}", "variant": variant,
                              "checkpoint": path, "sha256": file_hash(path), "config": config})
            # Locals follow originals deliberately: their class bindings must remain isolated.
            information = [*info, *local]
            loaded = load_models(information, torch.device("cpu"))
            context = torch.tensor(np.random.default_rng(8).normal(size=(16, 1, 3)), dtype=torch.float32)
            for item, model, forecaster in loaded:
                kwargs = {"phi_future": torch.zeros(24, 1, 1)} if item["variant"] == "cphi" else {}
                with torch.no_grad():
                    torch.manual_seed(8)
                    values = forecaster.forecast(context, 24, standardize=item.get("kind") == "pretrained", **kwargs)
                self.assertEqual(tuple(values.shape), (24, 1, 3))
                self.assertTrue(torch.isfinite(values).all())
                if item.get("kind") == "pretrained":
                    _, historical_forecaster = pretrained.load_original(item, torch.device("cpu"))
                    with torch.no_grad():
                        torch.manual_seed(8)
                        historical = historical_forecaster.forecast(context, 24)
                    torch.testing.assert_close(values, historical, rtol=0, atol=0)
            system = {"id": "dadras", "dt": .01, "parameter_min": 4.9, "parameter_max": 6.4,
                      "phi_slope": .75, "phi_intercept": 5.65, "training_exclusions": [[6.2, 6.4]],
                      "definition": {"parameter": "e", "family": "Dadras", "rhs_key": "dadras",
                          "params": {"a": 2.6, "b": 2.7, "c": 2.8, "d": 3.},
                          "init_center": [1., 1., 1.], "init_scale": [.4, .4, .4]}}
            settings = {"num_parameters": 2, "context_steps": 16, "forecast_steps": 32,
                        "discard_steps": 2, "components": [2], "rollouts": 1,
                        "dt": .01, "burn_in_steps": 5, "max_abs_state": 1e6, "threads": 1}
            manifest = {"identity": "fixture", "name": "fixture", "datasets": {
                "multi": {"training_parameters": {"dadras": [4.9, 6.]}}},
                "systems": [system], "seed": 8, "window_layout": {"observation_dim": 3},
                "training": {"threads": 1, "n_bins": 5, "ps_smoothing": 3},
                "bifurcations": {"burn_in_steps": 5}}
            identity = cache_identity(manifest, system, information, settings)
            with torch.no_grad():
                points, rows = compute_points(system, loaded, settings, 8, torch.device("cpu"), 0)
            parallel, parallel_rows = compute_parallel(system, information, settings, 8, "cpu", 0,
                [0, 1], root / "workers", identity)
            self.assertEqual(rows, parallel_rows)
            for key in points:
                np.testing.assert_array_equal(points[key], parallel[key])
            figures = write_figures(root / "figures", manifest, [system], {"dadras": points},
                                     {"dadras": rows}, ["multi"], [2])
            self.assertEqual(len(figures), 5)  # grouped comparison plus four model-vs-truth plots
            self.assertTrue(all(Path(path).stat().st_size > 1000 for path in figures))
            self.assertTrue(any("pretrained_6d" in path for path in figures))
            import trajectories
            from evaluate_trajectories import write_comparisons
            write_json(root / "manifest.json", manifest)
            for item in information:
                selection = (["--pretrained-model", item["model_name"], "--pretrained-repo-root", str(original)]
                             if item.get("kind") == "pretrained" else ["--model-dir", str(item["checkpoint"].parent.parent)])
                with patch.object(trajectories, "REPO", root), patch("huggingface_hub.hf_hub_download",
                        side_effect=lambda **kw: assets[kw["filename"]]):
                    trajectories.main(["--data-root", str(root), *selection, "--system", "dadras", "6.39",
                        "--device", "cpu", "--context-steps", "16", "--forecast-steps", "32", "--mse-steps", "8"])
                result_root = root / "results" / "fixture" / "trajectories" / item["label"]
                self.assertTrue((result_root / "metrics.json").is_file())
                with np.load(result_root / "dadras" / "6p39.npz") as saved:
                    self.assertEqual(saved["prediction"].shape, (32, 3))
            comparisons = write_comparisons(root / "results" / "fixture" / "trajectories", ["multi"],
                pretrained.NAMES, {"parameters": {"dadras": [6.39]}, "context_steps": 16, "forecast_steps": 32, "mse_steps": 8})
            self.assertEqual(len(comparisons), 1)
            self.assertGreater(Path(comparisons[0]).stat().st_size, 1000)
            # The new single-parameter protocol saves ONLY four grouped images,
            # with both native variants and both historical pretrained models.
            single_output = root / "single_analysis"
            native_single = []
            for item in local:
                directory = root / "models" / item["label"].replace("multi_", "single_")
                shutil.copytree(item["checkpoint"].parent.parent, directory)
                native_single.append(item | {"label": directory.name,
                    "checkpoint": directory / "checkpoints" / "final_model.safetensors"})
            systems = [system | {"id": f"system{i}", "state_normalization": {"mean": [1., 2., 3.], "std": [2., 3., 4.]}}
                       for i in range(4)]
            manifest["systems"] = systems
            manifest["experiment"] = {"variants": {"single": ["vanilla", "cphi"]},
                                       "bifurcations_per_system": True, "comparison_plots_only": True}
            write_json(root / "manifest.json", manifest)
            for item in [*info, *native_single]:
                selection = (["--pretrained-model", item["model_name"], "--pretrained-repo-root", str(original)]
                             if item.get("kind") == "pretrained" else ["--model-dir", str(item["checkpoint"].parent.parent)])
                cases = [word for s in systems for word in ("--system", s["id"], "6.39")]
                with patch("huggingface_hub.hf_hub_download", side_effect=lambda **kw: assets[kw["filename"]]):
                    trajectories.main(["--data-root", str(root), *selection, *cases,
                        "--output-root", str(single_output / item["label"]), "--no-individual-plots",
                        "--device", "cpu", "--context-steps", "16", "--forecast-steps", "32", "--mse-steps", "8"])
                self.assertEqual(len(list((single_output / item["label"]).rglob("*.png"))), 0)
                with np.load(single_output / item["label"] / "system0" / "6p39.npz") as saved:
                    np.testing.assert_array_equal(saved["normalization_mean"], [1., 2., 3.])
                    np.testing.assert_array_equal(saved["normalization_std"], [2., 3., 4.])
            images = write_comparisons(single_output, ["single"], pretrained.NAMES,
                {"parameters": {s["id"]: [6.39] for s in systems}, "context_steps": 16,
                 "forecast_steps": 32, "mse_steps": 8, "variants": {"single": ["vanilla", "cphi"]}})
            self.assertEqual(len(images), 4)
            self.assertEqual(len(list(single_output.rglob("*.png"))), 4)
            manifest["datasets"]["multi"]["training_parameters"] = {s["id"]: [4.9, 6.] for s in systems}
            images = write_figures(root / "four_system_bifurcations", manifest, systems,
                {s["id"]: points for s in systems}, {s["id"]: rows for s in systems}, ["multi"], [2])
            self.assertEqual(len(images), 4)
            bad = info[0] | {"config_sha256": "modified"}
            with self.assertRaises(ValueError):
                pretrained.load_original(bad, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
