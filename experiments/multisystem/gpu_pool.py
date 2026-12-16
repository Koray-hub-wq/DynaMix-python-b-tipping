"""Run independent subprocesses, at most one active process per GPU slot."""
from __future__ import annotations

from collections import deque
import subprocess
import time


def resolve_gpu_ids(values, fallback=0):
    result = list(values) if values is not None else [fallback]
    if not result or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in result):
        raise ValueError("GPU IDs must be non-negative integers")
    if len(set(result)) != len(result):
        raise ValueError("GPU IDs must be unique")
    return result


def check_devices(device, gpu_ids):
    if device == "cuda":
        import torch
        if not torch.cuda.is_available() or any(gpu >= torch.cuda.device_count() for gpu in gpu_ids):
            raise RuntimeError(f"Requested CUDA GPUs are unavailable: {gpu_ids}")


def run_jobs(jobs, *, on_complete=None):
    """Jobs contain label, gpu, command, cwd, env and a Path named log.

    Only child processes started here are terminated on failure/interruption.
    CUDA is initialized inside fresh Python subprocesses, never by forking.
    """
    queues = {}
    for job in jobs:
        queues.setdefault(job["gpu"], deque()).append(job)
    running = {}
    try:
        while running or any(queues.values()):
            for gpu, queue in queues.items():
                if gpu not in running and queue:
                    job = queue.popleft()
                    job["log"].parent.mkdir(parents=True, exist_ok=True)
                    stream = job["log"].open("w", encoding="utf-8")
                    print(f"Starting {job['label']} on GPU slot {gpu}; log: {job['log']}", flush=True)
                    try:
                        process = subprocess.Popen(job["command"], cwd=job["cwd"], env=job["env"],
                                                   stdout=stream, stderr=subprocess.STDOUT)
                    except BaseException:
                        stream.close()
                        raise
                    running[gpu] = (process, stream, job)
            for gpu, (process, stream, job) in list(running.items()):
                status = process.poll()
                if status is None:
                    continue
                stream.close()
                del running[gpu]
                if status:
                    raise RuntimeError(f"{job['label']} failed with exit {status}; see {job['log']}")
                if on_complete is not None:
                    on_complete(job)
                print(f"Completed {job['label']} on GPU slot {gpu}", flush=True)
            if running:
                time.sleep(.1)
    finally:
        for process, _stream, _job in running.values():
            if process.poll() is None:
                process.terminate()
        for process, stream, _job in running.values():
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            stream.close()
