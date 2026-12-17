"""Check forecast alignment, metric horizons and real 12k vanilla/Cphi CLI runs."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trajectories as evaluation
from dynamix.model.dynamix import DynaMix
from safetensors.torch import save_file


class TrajectoryTest(unittest.TestCase):
    def test_context_only_scaling_alignment_and_cphi(self):
        physical = np.arange(36, dtype=np.float32).reshape(12, 3)
        args = SimpleNamespace(parameter=6., context_steps=4, forecast_steps=8, burn_in_steps=0)
        system = {"definition": {}, "dt": .01, "phi_slope": 2., "phi_intercept": 5.}
        forecaster = Mock()
        forecaster.forecast.return_value = torch.zeros(8, 1, 3)
        with patch.object(evaluation, "simulate", return_value=(physical, physical[0].tolist())):
            arrays = evaluation.forecast_case(system, forecaster, 1, args, torch.device("cpu"), 8)
        mean, std = physical[:4].mean(0), physical[:4].std(0)
        np.testing.assert_allclose(arrays["truth"], (physical[4:] - mean) / std, rtol=1e-6)
        np.testing.assert_allclose(arrays["normalization_mean"], mean)
        context, horizon = forecaster.forecast.call_args.args
        np.testing.assert_allclose(context[:, 0], (physical[:4] - mean) / std, rtol=1e-6)
        self.assertEqual(horizon, 8)
        kwargs = forecaster.forecast.call_args.kwargs
        self.assertEqual(set(kwargs), {"standardize", "phi_future"})
        self.assertFalse(kwargs["standardize"])
        np.testing.assert_array_equal(kwargs["phi_future"], np.full((8, 1, 1), .5))
        with patch.object(evaluation, "simulate", return_value=(physical, physical[0].tolist())):
            evaluation.forecast_case(system, forecaster, 0, args, torch.device("cpu"), 8)
        self.assertNotIn("phi_future", forecaster.forecast.call_args.kwargs)

    def test_long_metrics_and_mse_500_with_late_divergence(self):
        truth = np.random.default_rng(8).normal(size=(1000, 3)).astype(np.float32)
        prediction = truth.copy()
        prediction[500:] = 4.
        row = evaluation.measure(prediction, truth)
        self.assertEqual(row["mse_500"], 0.)
        self.assertGreater(row["dstsp"], 0.)
        self.assertGreater(row["dh"], 0.)
        prediction[800, 0] = np.nan
        row = evaluation.measure(prediction, truth)
        self.assertEqual(row["first_divergence_step"], 801)
        self.assertEqual(row["mse_500"], 0.)
        self.assertIsNone(row["dh"])
        self.assertIsNone(row["dstsp"])

    def test_real_12k_simulations_and_both_checkpoint_variants(self):
        with tempfile.TemporaryDirectory(prefix="multisystem trajectories ") as temporary:
            root = Path(temporary)
            systems = [
                {"id": "dadras", "dt": .01, "phi_slope": .75, "phi_intercept": 5.65,
                 "definition": {"parameter": "e", "rhs_key": "dadras", "params": {
                     "a": 2.6, "b": 2.7, "c": 2.8, "d": 3.}, "init_center": [1., 1., 1.],
                     "init_scale": [.4, .4, .4]}},
                {"id": "halvorsen", "dt": .01, "phi_slope": .35, "phi_intercept": 1.75,
                 "definition": {"parameter": "a", "rhs_key": "halvorsen",
                     "init_center": [-4., 0., 0.], "init_scale": [.8, .8, .8]}}]
            manifest = {"name": "fixture", "identity": "fixture", "seed": 8, "systems": systems,
                        "window_layout": {"observation_dim": 3}, "bifurcations": {"burn_in_steps": 20},
                        "training": {"threads": 1, "n_bins": 5, "ps_smoothing": 3}}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            previous = {}
            for phi_dim in (0, 1):
                run = root / f"model_{phi_dim}"
                (run / "checkpoints").mkdir(parents=True)
                config = {"latent_dim": 3, "experts": 1, "pwl_units": 1,
                          "expert_type": "almost_linear_rnn", "phi_dim": phi_dim}
                (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
                np.random.seed(8)
                torch.manual_seed(8)
                model = DynaMix(M=3, N=3, Experts=1, P=1, phi_dim=phi_dim)
                save_file(model.state_dict(), str(run / "checkpoints" / "final_model.safetensors"))
                cases = (["--system", "dadras", "6.185714285714286", "--system", "halvorsen", "1.4"]
                         if phi_dim == 0 else ["--system", "halvorsen", "1.4", "--system", "dadras", "6.185714285714286"])
                # Exercise the default repository output tree inside the temporary workspace.
                with patch.object(evaluation, "REPO", root):
                    evaluation.main(["--data-root", str(root), "--model-dir", str(run), "--device", "cpu", *cases])
                output = root / "results" / "fixture" / "trajectories" / run.name
                summary = json.loads((output / "metrics.json").read_text())
                self.assertEqual(len(summary["results"]), 2)
                for row in summary["results"]:
                    self.assertEqual(Path(row["figure"]).parent, output / row["system"])
                    self.assertGreater(Path(row["figure"]).stat().st_size, 1000)
                    with np.load(Path(row["figure"]).with_suffix(".npz")) as arrays:
                        self.assertEqual(arrays["context"].shape, (2000, 3))
                        self.assertEqual(arrays["truth"].shape, (10000, 3))
                        self.assertEqual(arrays["prediction"].shape, (10000, 3))
                        expected = np.mean((arrays["prediction"][:500].astype(float) - arrays["truth"][:500]) ** 2)
                        self.assertAlmostEqual(row["mse_500"], expected)
                        if phi_dim == 0:
                            previous[row["system"]] = arrays["truth"].copy()
                        else:
                            np.testing.assert_array_equal(arrays["truth"], previous[row["system"]])


if __name__ == "__main__":
    unittest.main()
