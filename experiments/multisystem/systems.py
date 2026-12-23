"""Portable ODE definitions shared by local preparation and server evaluation.

Built-ins use the equations from generate_dynamic_regime_trajectories.py.
A new system can instead specify rhs="my_module:rhs" in its configuration;
the callable has signature rhs(t, state, raw_parameter, **params).
"""
from __future__ import annotations

import importlib
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.integrate import solve_ivp


def dadras(t, x, p, *, a, b, c, d):
    return np.array([x[1] - a*x[0] + b*x[1]*x[2],
                     c*x[1] - x[0]*x[2] + x[2], d*x[0]*x[1] - p*x[2]])


def halvorsen(t, x, p, *, drive=0., b=4., c=4.):
    return np.array([-p*x[0] - b*x[1] - c*x[2] - x[1]**2 + drive,
                     -p*x[1] - b*x[2] - c*x[0] - x[2]**2 + drive,
                     -p*x[2] - b*x[0] - c*x[1] - x[0]**2 + drive])


def lorenz(t, x, p, *, sigma, beta):
    return np.array([sigma*(x[1]-x[0]), x[0]*(p-x[2])-x[1],
                     x[0]*x[1]-beta*x[2]])


def rossler(t, x, p, *, a, b):
    return np.array([-x[1]-x[2], x[0]+a*x[1], b+x[2]*(x[0]-p)])


def rossler_a(t, x, p, *, b, c):
    return np.array([-x[1]-x[2], x[0]+p*x[1], b+x[2]*(x[0]-c)])


def tsucs1(t, x, p, *, a, b, c, d):
    return np.array([a*(x[1]-x[0])+c*x[0]*x[2], p*x[1]-x[0]*x[2],
                     b*x[2]+x[0]*x[1]-d*x[0]**2])


def thomas(t, x, p):
    return np.sin(np.roll(x, -1))-p*x


def burke_shaw(t, x, p, *, sigma):
    return np.array([-sigma*(x[0]+x[1]), -x[1]-sigma*x[0]*x[2], sigma*x[0]*x[1]+p])


def shimizu_morioka_a(t, x, p, *, b):
    return np.array([x[1], x[0]-p*x[1]-x[0]*x[2], x[0]**2-b*x[2]])


def shimizu_morioka_b(t, x, p, *, a):
    return np.array([x[1], x[0]-a*x[1]-x[0]*x[2], x[0]**2-p*x[2]])


def rikitake(t, x, p, *, a):
    return np.array([-p*x[0]+x[2]*x[1], -p*x[1]+(x[2]-a)*x[0], 1.-x[0]*x[1]])


def forced_duffing(t, x, p, *, damping, alpha, beta, omega):
    return np.array([x[1], -damping*x[1]-alpha*x[0]-beta*x[0]**3+p*np.cos(x[2]), omega])


def forced_vdp(t, x, p, *, mu, omega):
    return np.array([x[1], mu*(1.-x[0]**2)*x[1]-x[0]+p*np.cos(x[2]), omega])


BUILTINS = {fn.__name__: fn for fn in (
    dadras, halvorsen, lorenz, rossler, rossler_a, tsucs1, thomas, burke_shaw,
    shimizu_morioka_a, shimizu_morioka_b, rikitake, forced_duffing, forced_vdp)}


def get_rhs(definition):
    name = definition.get("rhs", definition.get("rhs_key"))
    if name in BUILTINS:
        return BUILTINS[name]
    if not isinstance(name, str) or ":" not in name:
        raise ValueError(f"Unknown RHS {name!r}; use a built-in or 'module:callable'")
    module, attribute = name.split(":", 1)
    fn = getattr(importlib.import_module(module), attribute)
    if not callable(fn):
        raise TypeError(f"{name} is not callable")
    return fn


def rhs_identity(definition):
    fn = get_rhs(definition)
    module = importlib.import_module(fn.__module__)
    path = Path(module.__file__)
    return {"callable": f"{fn.__module__}:{fn.__name__}", "sha256": file_hash(path)}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalize_observations(values, system, *, context_steps=None):
    """Use saved training coordinates when available; preserve legacy scaling otherwise."""
    fixed = system.get("state_normalization")
    if fixed:
        mean = np.asarray(fixed["mean"], dtype=np.float64)
        std = np.asarray(fixed["std"], dtype=np.float64)
        if mean.shape != (values.shape[-1],) or std.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError("Invalid fixed training normalization")
    else:
        observed = values if context_steps is None else values[:context_steps]
        mean, std = observed.astype(np.float64).mean(0), observed.astype(np.float64).std(0)
        std = np.where(std < 1e-6, 1., std)
    return ((values-mean)/std).astype(np.float32), mean, std


def simulate(definition, raw_parameter, steps, dt, rng, *, burn_in=0,
             initial_std_multiplier=1., initial_state=None, rtol=1e-6, atol=1e-8,
             reject_clipped=False):
    """Integrate physical states. No clipping or rescaling of the saved states.

    The derivative limit matches the established generator and is configurable
    per system. Set derivative_clip=null to integrate without that limit.
    """
    if steps < 2 or dt <= 0 or burn_in < 0 or initial_std_multiplier <= 0 or not np.isfinite(raw_parameter):
        raise ValueError("Invalid simulation lengths, dt, initial spread or parameter")
    rhs = get_rhs(definition)
    center = np.asarray(definition["init_center"], dtype=float)
    scale = np.asarray(definition["init_scale"], dtype=float)
    x0 = (rng.normal(center, scale*initial_std_multiplier) if initial_state is None
          else np.asarray(initial_state, dtype=float))
    if definition.get("observation", "identity") == "phase_sine" and initial_state is None:
        x0[2] = rng.uniform(0., 2.*np.pi)
    clip = definition.get("derivative_clip", 1e4)
    clipping_used = False

    def ode(t, state):
        nonlocal clipping_used
        derivative = np.asarray(rhs(t, state, raw_parameter, **definition.get("params", {})))
        if clip is not None and np.any(np.abs(derivative) > float(clip)):
            clipping_used = True
        return derivative if clip is None else np.clip(derivative, -float(clip), float(clip))

    options = dict(method="DOP853", rtol=rtol, atol=atol, max_step=dt*5.)
    if burn_in:
        solution = solve_ivp(ode, (0., burn_in*dt), x0, **options)
        if not solution.success:
            raise RuntimeError(f"Burn-in failed: {solution.message}")
        x0 = solution.y[:, -1]
    times = np.arange(steps)*dt
    solution = solve_ivp(ode, (0., float(times[-1])), x0, t_eval=times, **options)
    if not solution.success or solution.y.shape != (len(center), steps):
        raise RuntimeError(f"Integration failed: {solution.message}")
    if reject_clipped and clipping_used:
        raise RuntimeError("Derivative limit reached; rejected to avoid artificial clipped transients")
    values = solution.y.T
    observation = definition.get("observation", "identity")
    if observation == "phase_sine":
        values[:, 2] = np.sin(values[:, 2])
    elif observation != "identity":
        module, attribute = observation.split(":", 1)
        values = getattr(importlib.import_module(module), attribute)(values)
    if not np.isfinite(values).all():
        raise RuntimeError("Non-finite simulated observations")
    return values.astype(np.float32), x0.tolist()
