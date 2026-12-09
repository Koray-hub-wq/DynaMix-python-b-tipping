"""One independent model sweep per GPU, with shared ground truth and restart caches."""
from __future__ import annotations

import contextlib
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import traceback

import numpy as np
import torch

from evaluate import bifurcation_setup, context_mode, forecast, load_runs, plot_bifurcations


def _write_json(path, value):
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _save_points(base, path, identity, parameters, points):
    temporary = path.with_name(f'.{path.stem}.{os.getpid()}.tmp.npz')
    base.save_points_cache(temporary, identity, parameters, points)
    temporary.replace(path)


def _shared_identity(identity):
    # Ground truth is independent of model checkpoints, contexts, and GPU assignment.
    excluded = {'checkpoints', 'model_configs', 'labels', 'eval_context', 'device'}
    return {key: value for key, value in identity.items() if key not in excluded}


def _model_identity(identity, index):
    selected = dict(identity)
    for key in ('checkpoints', 'model_configs', 'labels'):
        selected[key] = [identity[key][index]]
    return selected


def _model_paths(output, label):
    directory = output / 'workers' / label
    return directory / 'bifurcation_cache.npz', directory / 'diagnostics.json'


def _complete_shard(base, output, label, identity, row_count):
    cache, diagnostics = _model_paths(output, label)
    if not base.cache_matches(cache, identity):
        return False
    try:
        saved = json.loads(diagnostics.read_text(encoding='utf-8'))
        return (saved['metadata'] == identity and len(saved['rows']) == row_count
                and all(row['run'] == label for row in saved['rows']))
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _load_shared(path, identity, parameters, context_length, components):
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(str(saved['metadata'].item())) != identity:
            raise ValueError('Shared sweep inputs have different settings')
        np.testing.assert_array_equal(saved['parameter_values'], parameters)
        contexts, initial, phi = saved['contexts'], saved['initial_x'], saved['phi']
        if contexts.shape != (len(parameters), context_length, 3) or initial.shape != (len(parameters), 3) or phi.shape != parameters.shape:
            raise ValueError('Invalid shared sweep input shapes')
        if not all(np.isfinite(array).all() for array in (contexts, initial, phi)):
            raise ValueError('Non-finite shared sweep inputs')
        truth = {component: (saved[f'{component}_truth_x'], saved[f'{component}_truth_y'])
                 for component in components}
    return contexts, initial, phi, truth


def _prepare_shared(args, manifest, base, regime, parameters, slope, intercept, identity):
    path = args.output / 'shared_sweep_inputs.npz'
    shared_identity = _shared_identity(identity)
    length = manifest['context_length']
    if not args.force_recompute and base.cache_matches(path, shared_identity):
        try:
            _load_shared(path, shared_identity, parameters, length, base.COMPONENTS)
            print(f'Using shared ground truth: {path}', flush=True)
            return path
        except (OSError, KeyError, ValueError, AssertionError):
            pass
    rng = np.random.default_rng(args.seed)
    contexts, initial = [], []
    truth_peaks = {component: [] for component in base.COMPONENTS}
    for index, parameter in enumerate(parameters):
        trajectory = base.simulate_standardized_constant_parameter(
            regime=regime, raw_parameter=float(parameter),
            n_steps=length + args.forecast_steps + 1, dt=args.dt, rng=rng,
            rtol=1e-6, atol=1e-8, max_step_multiplier=5.0, burn_in_steps=args.burn_in_steps)
        contexts.append(trajectory[:length].copy())
        initial.append(trajectory[length].copy())
        truth = trajectory[length + 1 + args.discard_steps:]
        for component, channel in base.COMPONENTS.items():
            truth_peaks[component].append(base.local_maxima(truth[:, channel]))
        print(f'Ground truth {index + 1}/{len(parameters)}: a={parameter:.6g}', flush=True)
    points = base.collect_points_by_component(parameters, truth_peaks,
                                             {component: [] for component in base.COMPONENTS})
    payload = dict(metadata=np.array(json.dumps(shared_identity)), parameter_values=parameters,
                   contexts=np.stack(contexts), initial_x=np.stack(initial),
                   phi=(parameters - intercept) / slope)
    for component, (truth, _models) in points.items():
        payload[f'{component}_truth_x'], payload[f'{component}_truth_y'] = truth
    temporary = path.with_name(f'.{path.stem}.{os.getpid()}.tmp.npz')
    np.savez_compressed(temporary, **payload)
    temporary.replace(path)
    return path


def _worker(args, manifest, specs, gpu, shared_path, identity):
    """A GPU owns at most one loaded model at a time; it may process a queue."""
    log = args.output / 'workers' / f'gpu_{gpu}.log'
    with log.open('w', encoding='utf-8', buffering=1) as stream:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            try:
                _worker_sweeps(args, manifest, specs, gpu, shared_path, identity)
            except BaseException:
                traceback.print_exc()
                raise SystemExit(1) from None


def _worker_sweeps(args, manifest, specs, gpu, shared_path, identity):
    torch.set_num_threads(args.threads)
    if args.device == 'cuda':
        torch.cuda.set_device(gpu)
    device = torch.device(f'cuda:{gpu}' if args.device == 'cuda' else 'cpu')
    base, _regime, parameters, _slope, _intercept, _ = bifurcation_setup(args, manifest, specs)
    contexts, initial, values, truth = _load_shared(
        shared_path, _shared_identity(identity), parameters, manifest['context_length'], base.COMPONENTS)
    reference = np.load(args.data_root / 'evaluation/reference_context_pool.npy')
    all_labels = identity['labels']
    for spec in specs:
        model_index = all_labels.index(spec['label'])
        model_identity = _model_identity(identity, model_index)
        cache, diagnostics_path = _model_paths(args.output, spec['label'])
        if not args.force_recompute and _complete_shard(
                base, args.output, spec['label'], model_identity, len(parameters) * args.rollouts):
            print(f'Using completed model sweep: {spec["label"]}', flush=True)
            continue
        run = load_runs(args, manifest, device, labels=[spec['label']])[0]
        peaks = {component: [] for component in base.COMPONENTS}
        diagnostics = []
        for index, (parameter, value) in enumerate(zip(parameters, values)):
            parameter_peaks = {component: [] for component in base.COMPONENTS}
            for rollout in range(args.rollouts):
                context = (reference[:, rollout % reference.shape[1]:rollout % reference.shape[1] + 1]
                           if context_mode(args, run) == 'fixed' else contexts[index, :, None])
                prediction, weights = forecast(
                    run, context, initial[index:index + 1], [value], args.forecast_steps, device,
                    args.seed + index * args.rollouts + rollout)
                finite = bool(np.isfinite(prediction).all())
                diagnostics.append(dict(run=run['label'], raw_parameter=float(parameter),
                    phi=float(value), rollout=rollout, finite=finite,
                    mean_expert_weights=[float(w) if np.isfinite(w) else None for w in weights[0]]))
                for component, channel in base.COMPONENTS.items():
                    parameter_peaks[component].append(
                        base.local_maxima(prediction[args.discard_steps:, 0, channel]) if finite else np.empty(0))
            for component in base.COMPONENTS:
                peaks[component].append(np.concatenate(parameter_peaks[component]))
            print(f'{run["label"]} on {device}: {index + 1}/{len(parameters)}', flush=True)
        # Use the backend's established flat peak-cache layout for each model.
        model_points = base.collect_points_by_component(
            parameters, {component: [] for component in base.COMPONENTS},
            {component: [peaks[component]] for component in base.COMPONENTS})
        points = {component: (truth[component], model_points[component][1]) for component in base.COMPONENTS}
        cache.parent.mkdir(parents=True, exist_ok=True)
        _save_points(base, cache, model_identity, parameters, points)
        _write_json(diagnostics_path, dict(metadata=model_identity, rows=diagnostics))
        del run
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def _spawn_workers(args, manifest, assignments, shared_path, identity):
    context = mp.get_context('spawn')  # Never fork an initialized CUDA runtime.
    processes = []
    try:
        for gpu, specs in assignments:
            process = context.Process(target=_worker, args=(args, manifest, specs, gpu, shared_path, identity))
            process.start()
            processes.append((process, gpu))
        pending = {process.sentinel: (process, gpu) for process, gpu in processes}
        while pending:
            for sentinel in wait(list(pending)):
                process, gpu = pending.pop(sentinel)
                process.join()
                if process.exitcode != 0:
                    raise RuntimeError(f'Bifurcation worker on GPU {gpu} failed (exit {process.exitcode}); '
                                       f'see {args.output / "workers" / f"gpu_{gpu}.log"}')
    finally:
        for process, _gpu in processes:
            if process.is_alive():
                process.terminate()
        for process, _gpu in processes:
            process.join()


def parallel_bifurcations(args, manifest, runs):
    base, regime, parameters, slope, intercept, identity = bifurcation_setup(args, manifest, runs)
    cache = args.output / 'bifurcation_cache.npz'
    matching = base.cache_matches(cache, identity)
    if args.plot_only and not matching:
        raise ValueError('--plot-only requires a cache matching this experiment and all sweep settings')
    if matching and not args.force_recompute:
        parameters, points = base.load_points_cache(cache, len(runs))
        print(f'Using cache {cache}', flush=True)
    else:
        shared_path = _prepare_shared(args, manifest, base, regime, parameters, slope, intercept, identity)
        (args.output / 'workers').mkdir(exist_ok=True)
        assignments = [[] for _ in args.gpu_ids]
        plan = []
        for index, run in enumerate(runs):
            gpu = args.gpu_ids[index % len(args.gpu_ids)]
            reusable = not args.force_recompute and _complete_shard(
                base, args.output, run['label'], _model_identity(identity, index), len(parameters) * args.rollouts)
            plan.append(dict(model=run['label'], gpu=gpu, cached=reusable))
            if not reusable:
                assignments[index % len(args.gpu_ids)].append(run)
        _write_json(args.output / 'parallel_plan.json', dict(device=args.device, gpu_ids=args.gpu_ids, jobs=plan))
        print('Model sweeps: ' + ', '.join(f'{job["model"]} -> GPU {job["gpu"]}'
              + (' (cached)' if job['cached'] else '') for job in plan), flush=True)
        active = [(gpu, specs) for gpu, specs in zip(args.gpu_ids, assignments) if specs]
        if active:
            _spawn_workers(args, manifest, active, shared_path, identity)
        _contexts, _initial, _phi, truth = _load_shared(
            shared_path, _shared_identity(identity), parameters, manifest['context_length'], base.COMPONENTS)
        points = {component: (truth[component], []) for component in base.COMPONENTS}
        diagnostics = []
        for index, run in enumerate(runs):
            model_identity = _model_identity(identity, index)
            if not _complete_shard(base, args.output, run['label'], model_identity, len(parameters) * args.rollouts):
                raise RuntimeError(f'Missing or inconsistent model sweep: {run["label"]}')
            shard, diagnostics_path = _model_paths(args.output, run['label'])
            shard_parameters, shard_points = base.load_points_cache(shard, 1)
            np.testing.assert_array_equal(shard_parameters, parameters)
            for component in base.COMPONENTS:
                for cached_truth, expected_truth in zip(shard_points[component][0], truth[component]):
                    np.testing.assert_array_equal(cached_truth, expected_truth)
                points[component][1].append(shard_points[component][1][0])
            diagnostics.extend(json.loads(diagnostics_path.read_text(encoding='utf-8'))['rows'])
        # Preserve the serial diagnostic ordering: parameter, model, rollout.
        order = {run['label']: index for index, run in enumerate(runs)}
        diagnostics.sort(key=lambda row: (row['raw_parameter'], order[row['run']], row['rollout']))
        _write_json(args.output / 'diagnostics.json', diagnostics)
        _save_points(base, cache, identity, parameters, points)
    plot_bifurcations(args, manifest, runs, base, regime, parameters, points, slope, intercept)
