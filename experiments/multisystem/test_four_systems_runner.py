"""One shared pool for four trainings, with a barrier before every analysis."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import four_systems
from run import REPO, selected_jobs
from systems import file_hash, read_json, write_json


def bundles(base):
    rng = np.random.default_rng(8)
    for phase in ("multi", "single"):
        root = base / f"four_systems_15e_50m_5p_{phase}"
        data, evaluation = root / phase, root / "evaluation"
        data.mkdir(parents=True)
        evaluation.mkdir()
        for directory, name, shape in ((data, "data", (12, 4, 3)), (data, "context", (16, 4, 3)),
                                        (evaluation, "test", (48, 4, 3))):
            np.save(directory / f"{name}.npy", rng.normal(size=shape).astype(np.float32))
        phi = np.broadcast_to(np.linspace(-1., 1., 12)[:, None, None], (12, 4, 1)).copy()
        if phase == "single":
            phi[:] = .4
        np.save(data / "phi.npy", phi.astype(np.float32))
        np.save(evaluation / "test_phi.npy", np.full((48, 4, 1), .4, dtype=np.float32))
        manifest = {"format_version": 1, "identity": phase, "name": f"fixture_{phase}", "seed": 8,
            "datasets": {phase: {"identity": phase, "file_hashes": {p.name: file_hash(p) for p in data.glob("*.npy")}}},
            "evaluation": "evaluation", "evaluation_hashes": {p.name: file_hash(p) for p in evaluation.glob("*.npy")},
            "training": {"threads": 1, "epochs": 1, "batches_per_epoch": 1, "batch_size": 2,
                "experts": 2, "latent_dim": 5, "pwl_units": 1, "ssi": 1, "noise_level": 0.,
                "n_bins": 4, "ps_smoothing": 3, "mase_steps": 3, "alpha": 1., "n_interleave": 2,
                "start_lr": .001, "end_lr": .0001, "reg_strength": .01},
            "experiment": {"phases": [phase], "variants": {phase: ["vanilla", "cphi"]},
                "pretrained_models": [], "bifurcation_groups": ["multi"] if phase == "multi" else []}}
        write_json(root / "manifest.json", manifest)


class FourSystemsRunnerTest(unittest.TestCase):
    def test_bash_dry_run_uses_all_four_slots_and_queues_with_fewer(self):
        bash = shutil.which("bash")
        if os.name == "nt" and Path("C:/Program Files/Git/bin/bash.exe").is_file():
            bash = "C:/Program Files/Git/bin/bash.exe"
        if not bash:
            self.skipTest("Bash is unavailable")
        with tempfile.TemporaryDirectory(prefix="four system launchers ") as temporary:
            root = Path(temporary)
            bundles(root)
            env = os.environ | {"PYTHON": Path(sys.executable).as_posix(), "FOUR_SYSTEM_DATA_ROOT": root.as_posix()}
            env.pop("RUN_ROOT", None)
            for pool, expected in (("0,1,2,3,4", [0, 1, 2, 3]), ("2,4", [2, 4, 2, 4])):
                env["GPUS"] = pool
                result = subprocess.run([bash, "experiments/multisystem/run_four_systems.sh", "all", "--dry-run"],
                    cwd=REPO, env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                commands = result.stdout.splitlines()
                self.assertEqual(len(commands), 4)
                for command, gpu, label in zip(commands, expected,
                        ("multi_vanilla", "multi_cphi", "single_vanilla", "single_cphi"), strict=True):
                    self.assertIn(f"--gpu_id {gpu}", command)
                    self.assertIn(label, command)
            self.assertFalse(any(root.rglob("run_spec.json")))
            self.assertFalse(any(root.rglob("completed.json")))

    def test_real_four_cpu_trainings_finish_before_analysis_and_can_be_reused(self):
        with tempfile.TemporaryDirectory(prefix="four training barrier ") as temporary:
            root = Path(temporary)
            bundles(root)
            arguments = ["--data-base", str(root), "--results-root", str(root / "results"),
                         "--device", "cpu", "--gpu-ids", "0", "1", "2", "3"]
            evaluate = four_systems.evaluate

            def check_barrier(planned, gpu_ids, device, original):
                from bifurcations import checkpoint_info
                self.assertEqual(len(list((root / "results").rglob("completed.json"))), 4)
                for data_root, manifest, runs in planned:
                    phase, = manifest["experiment"]["phases"]
                    checkpoint_info(runs, selected_jobs([phase], ["vanilla", "cphi"], manifest), manifest)
                with patch.object(four_systems.subprocess, "run") as analysis:
                    evaluate(planned, gpu_ids, device, original)
                scripts = [Path(call.args[0][1]).name for call in analysis.call_args_list]
                self.assertEqual(scripts, ["bifurcations.py", "evaluate_trajectories.py", "evaluate_trajectories.py"])

            with patch.object(four_systems, "evaluate", side_effect=check_barrier) as analysis:
                four_systems.main(arguments)
                analysis.assert_called_once()
            specs = {p: file_hash(p) for p in (root / "results").rglob("run_spec.json")}
            for index, label in enumerate(("multi_vanilla", "multi_cphi", "single_vanilla", "single_cphi")):
                phase = label.split("_")[0]
                spec = read_json(root / "results" / f"fixture_{phase}" / "models" / label / "run_spec.json")
                command = spec["command"]
                self.assertEqual(command[command.index("--gpu_id")+1], str(index))
            with patch.object(four_systems, "evaluate") as analysis:
                four_systems.main([*arguments, "--train-only"])
                analysis.assert_not_called()
            self.assertTrue(all(file_hash(path) == digest for path, digest in specs.items()))

    def test_invalid_second_bundle_or_training_failure_never_starts_analysis(self):
        with tempfile.TemporaryDirectory(prefix="four training preflight ") as temporary:
            root = Path(temporary)
            bundles(root)
            arguments = ["--data-base", str(root), "--results-root", str(root / "results"), "--device", "cpu"]
            with patch.object(four_systems, "run_training_jobs", side_effect=RuntimeError("fixture failure")), \
                 patch.object(four_systems, "evaluate") as analysis:
                with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                    four_systems.main(arguments)
                analysis.assert_not_called()
            (root / "four_systems_15e_50m_5p_single/single/data.npy").write_bytes(b"corrupt")
            with patch.object(four_systems, "run_training_jobs") as train, \
                 patch.object(four_systems, "evaluate") as analysis:
                with self.assertRaisesRegex(ValueError, "checksum"):
                    four_systems.main(arguments)
                train.assert_not_called()
                analysis.assert_not_called()
            self.assertFalse((root / "results").exists())


if __name__ == "__main__":
    unittest.main()
