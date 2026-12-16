"""CPU subprocess checks for scheduling, failure cleanup and pool validation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_pool


class GpuPoolTest(unittest.TestCase):
    def test_gpu_ids(self):
        self.assertEqual(gpu_pool.resolve_gpu_ids(None, 3), [3])
        self.assertEqual(gpu_pool.resolve_gpu_ids([0, 2, 4], 1), [0, 2, 4])
        for invalid in ([], [0, 0], [-1], [True]):
            with self.assertRaises(ValueError):
                gpu_pool.resolve_gpu_ids(invalid)

    def test_one_process_per_slot_and_real_overlap_between_slots(self):
        with tempfile.TemporaryDirectory(prefix="multisystem_pool_") as temporary:
            root = Path(temporary).resolve()
            self.assertEqual(root.parent, Path(tempfile.gettempdir()).resolve())
            script = root / "task.py"
            script.write_text(
                "import json,sys,time\nfrom pathlib import Path\n"
                "root=Path(sys.argv[1]); label=sys.argv[2]\n"
                "(root/(label+'.ready')).touch()\n"
                "deadline=time.monotonic()+10\n"
                "while not all((root/(name+'.ready')).exists() for name in ['a','b']):\n"
                "    if time.monotonic()>deadline: raise RuntimeError('No parallel peer')\n"
                "    time.sleep(.01)\n"
                "start=time.monotonic(); time.sleep(.25)\n"
                "(root/(label+'.json')).write_text(json.dumps([start,time.monotonic()]))\n", encoding="utf-8")
            jobs = [{"label": label, "gpu": gpu, "command": [sys.executable, str(script), str(root), label],
                     "cwd": root, "env": os.environ.copy(), "log": root / f"{label}.log"}
                    for label, gpu in (("a", 0), ("b", 1), ("c", 0))]
            finished = []
            gpu_pool.run_jobs(jobs, on_complete=lambda job: finished.append(job["label"]))
            times = {label: json.loads((root / f"{label}.json").read_text()) for label in ("a", "b", "c")}
            self.assertEqual(set(finished), {"a", "b", "c"})
            self.assertLess(max(times["a"][0], times["b"][0]), min(times["a"][1], times["b"][1]))
            self.assertGreaterEqual(times["c"][0], times["a"][1])

    def test_failure_terminates_other_started_children(self):
        with tempfile.TemporaryDirectory(prefix="multisystem_failure_") as temporary:
            root = Path(temporary).resolve()
            self.assertEqual(root.parent, Path(tempfile.gettempdir()).resolve())
            jobs = [{"label": "long", "gpu": 0, "command": [sys.executable, "-c", "import time; time.sleep(60)"],
                     "cwd": root, "env": os.environ.copy(), "log": root / "long.log"},
                    {"label": "fail", "gpu": 1, "command": [sys.executable, "-c", "raise SystemExit(7)"],
                     "cwd": root, "env": os.environ.copy(), "log": root / "fail.log"}]
            children = []
            original = subprocess.Popen

            def start(*args, **kwargs):
                child = original(*args, **kwargs)
                children.append(child)
                return child

            with mock.patch.object(gpu_pool.subprocess, "Popen", side_effect=start):
                with self.assertRaisesRegex(RuntimeError, "fail failed with exit 7"):
                    gpu_pool.run_jobs(jobs)
            self.assertEqual(len(children), 2)
            self.assertTrue(all(child.poll() is not None for child in children))


if __name__ == "__main__":
    unittest.main()
