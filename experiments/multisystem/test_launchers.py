"""Exercise the Bash entry point, including paths containing spaces."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from systems import file_hash
from run import REPO


class LauncherTest(unittest.TestCase):
    def test_run_all_dry_run_never_starts_training_or_bifurcations(self):
        bash = shutil.which("bash")
        if os.name == "nt" and Path("C:/Program Files/Git/bin/bash.exe").is_file():
            bash = "C:/Program Files/Git/bin/bash.exe"
        if not bash:
            self.skipTest("Bash is not installed")
        with tempfile.TemporaryDirectory(prefix="multisystem launchers ") as temporary:
            root = Path(temporary).resolve()
            self.assertEqual(root.parent, Path(tempfile.gettempdir()).resolve())
            datasets = {}
            for phase in ("single", "multi", "transients"):
                path = root / phase
                path.mkdir()
                for name in ("data", "context", "phi"):
                    np.save(path / f"{name}.npy", np.zeros((4, 2, 1 if name == "phi" else 3), dtype=np.float32))
                datasets[phase] = {"identity": "fixture", "file_hashes": {p.name: file_hash(p) for p in path.glob("*.npy")}}
            evaluation = root / "evaluation"
            evaluation.mkdir()
            for name in ("test", "test_phi"):
                np.save(evaluation / f"{name}.npy", np.zeros((8, 2, 1 if name == "test_phi" else 3), dtype=np.float32))
            manifest = {"format_version": 1, "identity": "fixture", "name": "fixture", "seed": 8,
                        "datasets": datasets, "evaluation": "evaluation",
                        "evaluation_hashes": {p.name: file_hash(p) for p in evaluation.glob("*.npy")},
                        "training": {"threads": 1, "experts": 2, "latent_dim": 5, "pwl_units": 1}}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            env = os.environ | {"PYTHON": Path(sys.executable).as_posix(), "DATA_ROOT": root.as_posix(),
                                "RUN_ROOT": (root / "runs").as_posix()}
            result = subprocess.run([bash, "experiments/multisystem/run_all.sh", "--dry-run"],
                                    cwd=REPO, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertEqual(result.stdout.count("dynamix.training.training_setup"), 5)
            self.assertFalse((root / "runs").exists())
            env["GPUS"] = "0,1,2,3,4"
            result = subprocess.run([bash, "experiments/multisystem/run_all.sh", "--dry-run"],
                                    cwd=REPO, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            commands = result.stdout.splitlines()
            self.assertEqual(len(commands), 5)
            for gpu, command in enumerate(commands):
                self.assertIn(f"--gpu_id {gpu}", command)
            self.assertFalse((root / "runs").exists())
            manifest["experiment"] = {"phases": ["multi", "transients"],
                "pretrained_models": ["dynamix-3d-alrnn-v1.0", "dynamix-6d-alrnn-v1.0"],
                "trajectories": {"parameters": {"dadras": [6.39], "halvorsen": [1.93]},
                                 "context_steps": 2, "forecast_steps": 4, "mse_steps": 2}}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = subprocess.run([bash, "experiments/multisystem/run_holdout.sh", "--dry-run"],
                                    cwd=REPO, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertEqual(result.stdout.count("dynamix.training.training_setup"), 4)
            self.assertNotIn("single_vanilla", result.stdout)
            result = subprocess.run([bash, "experiments/multisystem/trajectories.sh", "--dry-run"],
                                    cwd=REPO, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertEqual(len(result.stdout.splitlines()), 6)
            self.assertIn("--pretrained-model dynamix-3d-alrnn-v1.0", result.stdout)
            self.assertIn("--pretrained-model dynamix-6d-alrnn-v1.0", result.stdout)
            self.assertFalse((root / "runs").exists())
            manifest["experiment"].update(phases=["single"], variants={"single": ["vanilla", "cphi"]}, bifurcation_groups=[])
            manifest["experiment"]["trajectories"]["individual_plots"] = False
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = subprocess.run([bash, "experiments/multisystem/run_all.sh", "--dry-run"],
                                    cwd=REPO, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertEqual(result.stdout.count("dynamix.training.training_setup"), 2)
            self.assertIn("single_cphi", result.stdout)
            result = subprocess.run([bash, "experiments/multisystem/trajectories.sh", "--dry-run"],
                                    cwd=REPO, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertEqual(len(result.stdout.splitlines()), 4)
            self.assertEqual(result.stdout.count("--no-individual-plots"), 4)
            result = subprocess.run([sys.executable, "experiments/multisystem/bifurcations.py", "--data-root", str(root)],
                                    cwd=REPO, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertIn("disabled", result.stdout)
            self.assertFalse((root / "runs").exists())


if __name__ == "__main__":
    unittest.main()
