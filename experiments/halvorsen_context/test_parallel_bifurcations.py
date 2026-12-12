"""CPU integration checks for parallel model sweeps and cache recovery."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'src'))

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import evaluate
import parallel_bifurcations as parallel
from dynamix.model.dynamix import DynaMix


class ParallelBifurcationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analysis = Path(os.environ.get('HALVORSEN_ANALYSIS_DIR',
            str(HERE.parents[1].parent / 'generate_trainingdata/diffrentbutconst_prams'))).resolve()
        if not (cls.analysis / 'compare_model_bifurcation_diagrams.py').is_file():
            raise unittest.SkipTest('Set HALVORSEN_ANALYSIS_DIR to the existing simulation backend')
        torch.set_num_threads(1)

    def make_experiment(self, root):
        data, models = root / 'datasets', root / 'models'
        (data / 'evaluation').mkdir(parents=True)
        values = np.arange(-1., 1.01, .25)
        manifest = dict(context_length=8, phi_values=values.tolist(),
            raw_values=(1.75 + .35 * values).tolist(),
            splits=dict(negative3=[-1., -.75, -.5], interleaved3=[-.25, .25, .75],
                        spanning5=[-1., -.5, 0., .5, 1.]))
        (data / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        reference = np.arange(48, dtype=np.float32).reshape(8, 2, 3) / 48
        np.save(data / 'evaluation/reference_context_pool.npy', reference)
        index = 0
        for mode in ('fixed', 'matched'):
            for split in manifest['splits']:
                torch.manual_seed(100 + index)
                model = DynaMix(M=4, N=3, Experts=2, P=1, phi_dim=1)
                with torch.no_grad():
                    model.B.zero_()
                    for expert_index, expert in enumerate(model.experts):
                        expert.A.zero_()
                        expert.W.zero_()
                        angle = .4
                        rotation = torch.tensor([[np.cos(angle), -np.sin(angle)],
                                                 [np.sin(angle), np.cos(angle)]], dtype=torch.float32)
                        expert.W[:2, :2] = rotation * (1 - .002 * expert_index)
                        expert.W[2, 0] = 1 + .1 * index + .01 * expert_index
                        expert.h.zero_()
                        expert.h[2] = .1 * index
                        expert.C.fill_(.005)
                directory = models / split / mode
                (directory / 'checkpoints').mkdir(parents=True)
                config = dict(latent_dim=4, experts=2, pwl_units=1, phi_dim=1,
                              expert_type='almost_linear_rnn', probabilistic_expert=False)
                (directory / 'config.json').write_text(json.dumps(config), encoding='utf-8')
                save_file({key: value.contiguous() for key, value in model.state_dict().items()},
                          directory / 'checkpoints/final_model.safetensors')
                index += 1
        return manifest, argparse.Namespace(task='bifurcations', data_root=data, run_root=models,
            analysis_dir=self.analysis, output=root / 'serial', device='cpu', gpu_id=0,
            gpu_ids=[0, 1], threads=1, batch_size=2, seed=8, eval_context='trained',
            forecast_steps=64, discard_steps=8, num_parameters=2, rollouts=2,
            burn_in_steps=5, dt=.01, components=['z'], plot_only=False, force_recompute=False)

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_parallel_matches_serial_and_reuses_unchanged_model_caches(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            manifest, args = self.make_experiment(root)
            args.output.mkdir()
            serial_runs = evaluate.load_runs(args, manifest, torch.device('cpu'))
            base, *_ = evaluate.bifurcation_setup(args, manifest, serial_runs)
            with patch.object(base, 'write_plots') as plots:
                evaluate.bifurcations(args, manifest, serial_runs, torch.device('cpu'))
                self.assertEqual(plots.call_count, 3)
            serial_parameters, serial_points = base.load_points_cache(args.output / 'bifurcation_cache.npz', 6)
            serial_diagnostics = json.loads((args.output / 'diagnostics.json').read_text())
            args.output = root / 'parallel'
            args.output.mkdir()
            runs = evaluate.load_runs(args, manifest, torch.device('cpu'), metadata_only=True)
            self.assertTrue(all('model' not in run for run in runs))
            with patch.object(base, 'write_plots') as plots:
                parallel.parallel_bifurcations(args, manifest, runs)
                self.assertEqual(plots.call_count, 3)
                self.assertEqual(plots.call_args_list[0].kwargs['labels'], [r['label'] for r in runs])
            parameters, points = base.load_points_cache(args.output / 'bifurcation_cache.npz', 6)
            np.testing.assert_array_equal(parameters, serial_parameters)
            for component in base.COMPONENTS:
                for actual, expected in zip(points[component][0], serial_points[component][0]):
                    np.testing.assert_array_equal(actual, expected)
                for actual_model, expected_model in zip(points[component][1], serial_points[component][1]):
                    for actual, expected in zip(actual_model, expected_model):
                        np.testing.assert_array_equal(actual, expected)
                self.assertTrue(all(len(model[0]) > 0 for model in points[component][1]))
            self.assertEqual(json.loads((args.output / 'diagnostics.json').read_text()), serial_diagnostics)
            final_cache = args.output / 'bifurcation_cache.npz'
            old_shards = {r['label']: self.digest(parallel._model_paths(args.output, r['label'])[0]) for r in runs}
            truth_path = args.output / 'shared_sweep_inputs.npz'
            truth_hash = self.digest(truth_path)
            # Recover a missing merged cache entirely from completed model caches.
            final_cache.unlink()
            with patch.object(base, 'write_plots'), patch.object(parallel, '_spawn_workers') as spawn:
                parallel.parallel_bifurcations(args, manifest, runs)
                spawn.assert_not_called()
            # Changing one checkpoint reruns only that model, with the same shared truth.
            changed = runs[0]
            state = {key: value.clone() for key, value in load_file(changed['checkpoint']).items()}
            state['experts.0.h'][2] += .2
            save_file(state, changed['checkpoint'])
            with patch.object(base, 'write_plots'):
                parallel.parallel_bifurcations(args, manifest, runs)
            plan = json.loads((args.output / 'parallel_plan.json').read_text())
            self.assertEqual([job['model'] for job in plan['jobs'] if not job['cached']], [changed['label']])
            self.assertEqual(self.digest(truth_path), truth_hash)
            for run in runs[1:]:
                self.assertEqual(self.digest(parallel._model_paths(args.output, run['label'])[0]), old_shards[run['label']])
            # Plot-only works with a different GPU pool, without starting workers.
            args.plot_only, args.gpu_ids = True, [0, 1, 2, 3, 4, 5]
            with patch.object(base, 'write_plots'), patch.object(parallel, '_spawn_workers') as spawn:
                parallel.parallel_bifurcations(args, manifest, runs)
                spawn.assert_not_called()

    def test_worker_failure_does_not_publish_a_combined_cache(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            manifest, args = self.make_experiment(root)
            args.output.mkdir()
            runs = evaluate.load_runs(args, manifest, torch.device('cpu'), metadata_only=True)
            runs[0]['checkpoint'].write_bytes(b'invalid safetensors checkpoint')
            base, *_ = evaluate.bifurcation_setup(args, manifest, runs)
            with patch.object(base, 'write_plots') as plots:
                with self.assertRaisesRegex(RuntimeError, 'worker on GPU .* failed'):
                    parallel.parallel_bifurcations(args, manifest, runs)
                plots.assert_not_called()
            self.assertFalse((args.output / 'bifurcation_cache.npz').exists())
            self.assertIn('Traceback', (args.output / 'workers/gpu_0.log').read_text())

    def test_matched_only_fixed_context_matches_serial_and_parallel(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            manifest, args = self.make_experiment(root)
            args.trained_context, args.eval_context = 'matched', 'fixed'
            # This evaluation must work without any fixed-training checkpoints.
            for split in manifest['splits']:
                directory = args.run_root / split / 'fixed'
                directory.rename(directory.with_name('unused_fixed'))
            args.output.mkdir()
            runs = evaluate.load_runs(args, manifest, torch.device('cpu'))
            self.assertEqual([run['label'] for run in runs],
                             [f'{split}_matched' for split in manifest['splits']])
            base, *_ = evaluate.bifurcation_setup(args, manifest, runs)
            with patch.object(base, 'write_plots') as plots, \
                 patch.object(evaluate, 'forecast', wraps=evaluate.forecast) as forecasts, \
                 patch.object(base, 'simulate_standardized_constant_parameter',
                              wraps=base.simulate_standardized_constant_parameter) as simulate:
                evaluate.bifurcations(args, manifest, runs, torch.device('cpu'))
                self.assertEqual(plots.call_count, 2)
                for call in plots.call_args_list:
                    self.assertEqual(call.kwargs['labels'], [run['label'] for run in runs])
                self.assertEqual(forecasts.call_count, args.num_parameters * len(runs) * args.rollouts)
                self.assertEqual(simulate.call_count, args.num_parameters)
                reference = np.load(args.data_root / 'evaluation/reference_context_pool.npy')
                for index, call in enumerate(forecasts.call_args_list):
                    run, context, initial, phi, *_ = call.args
                    rollout = index % args.rollouts
                    np.testing.assert_array_equal(context, reference[:, rollout:rollout + 1])
                    self.assertEqual(initial.shape, (1, 3))
                    self.assertEqual(run['mode'], 'matched')
            serial_parameters, serial_points = base.load_points_cache(args.output / 'bifurcation_cache.npz', 3)
            serial_diagnostics = json.loads((args.output / 'diagnostics.json').read_text())
            args.output = root / 'parallel'
            args.output.mkdir()
            args.gpu_ids = [0, 1, 2, 3, 4, 5]
            specs = evaluate.load_runs(args, manifest, torch.device('cpu'), metadata_only=True)
            with patch.object(base, 'write_plots') as plots:
                parallel.parallel_bifurcations(args, manifest, specs)
                self.assertEqual(plots.call_count, 2)
            parameters, points = base.load_points_cache(args.output / 'bifurcation_cache.npz', 3)
            np.testing.assert_array_equal(parameters, serial_parameters)
            for component in base.COMPONENTS:
                for actual, expected in zip(points[component][0], serial_points[component][0]):
                    np.testing.assert_array_equal(actual, expected)
                for actual_model, expected_model in zip(points[component][1], serial_points[component][1]):
                    for actual, expected in zip(actual_model, expected_model):
                        np.testing.assert_array_equal(actual, expected)
            self.assertEqual(json.loads((args.output / 'diagnostics.json').read_text()), serial_diagnostics)
            plan = json.loads((args.output / 'parallel_plan.json').read_text())
            self.assertEqual([job['model'] for job in plan['jobs']], [run['label'] for run in runs])
            with np.load(args.output / 'shared_sweep_inputs.npz') as shared:
                for index, call in enumerate(forecasts.call_args_list):
                    parameter_index = index // (len(runs) * args.rollouts)
                    np.testing.assert_array_equal(call.args[2], shared['initial_x'][parameter_index:parameter_index + 1])
                    np.testing.assert_allclose(call.args[3], shared['phi'][parameter_index:parameter_index + 1])

    def test_cli_selects_metadata_only_and_rejects_duplicate_gpus(self):
        argv = ['evaluate.py', 'bifurcations', '--data-root', 'data', '--run-root', 'models',
                '--output', 'output', '--device', 'cpu', '--gpu-ids', '0', '1']
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'manifest.json').write_text('{}', encoding='utf-8')
            argv[3], argv[7] = str(root), str(root / 'output')
            with patch.object(sys, 'argv', argv), patch.object(evaluate, 'load_runs', return_value=[]) as load:
                with patch.object(parallel, 'parallel_bifurcations') as compute:
                    evaluate.main()
                    self.assertTrue(load.call_args.kwargs['metadata_only'])
                    self.assertEqual(compute.call_args.args[0].gpu_ids, [0, 1])
            with patch.object(sys, 'argv', argv[:-2] + ['0', '0']), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    evaluate.main()
                self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
