# Particle carry state, its configuration schema and the per-step ensemble push.
#
# ParticleState rides NEXT TO SimulationState as a run.py carry tuple; it is fp64 at every
# TARANIS_PRECISION and its positions are UNFOLDED (interp.gather folds them mod L). 2D and
# 3D both run. Distributed 3D carries use padded, slab-local particle slots.
#
# Besides x and v it carries w, the per-field-piece work accumulator the pusher credits
# (boris.push_tracked), so the heating attribution is measured rather than inferred.
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import comms
from . import boris, interp, slabs
from .fields import (EPAR_PROJECT_MASK, FIELD_PIECES, NWORK, WORK_PIECES, assemble_stacked,
                     particle_fields, resolve_mask)
from .reorder import Morton_Z_order_particle_state_2d, Morton_Z_order_particle_state_3d


class ParticleState(NamedTuple):
    # slots counts allocated rows per ensemble, including unused rows (id == -1).
    # For n global particles and S z slabs, each slab has min(n, 32 + 2*ceil(n/S))
    # slots (slabs.slab_capacity). Serial has n. MPI sees one slab per rank,
    # while global JAX arrays span all S slabs and each device holds one slab.
    x: jnp.ndarray   # (n_ens, slots, 3) float64, unfolded positions
    v: jnp.ndarray   # (n_ens, slots, 3) float64
    w: jnp.ndarray   # (n_ens, slots, NWORK) float64, cumulative work per unit mass since init,
                     # split by WORK_PIECES; a piece off in the mask stays exactly 0
    id: jnp.ndarray  # (n_ens, slots) int64, global within each ensemble, -1 for padding
    last: jnp.ndarray # (n_ens,) int64, last push step int(state.t/dt_reorder)


# per-ensemble scan-ys diagnostics, in the order `moments` stacks them
MOMENTS = (("vperp2", "vz2", "vz", "vperpB2", "vparB2", "mu", "mu2")
           + tuple("w_" + p for p in WORK_PIECES))
NMOM = len(MOMENTS)


def moments(pstate, bsample, params=None):
    """Per-ensemble means of v_x^2+v_y^2, v_z^2, v_z, the LOCAL-B perpendicular and
    parallel energies v_perpB^2 and v_parB^2, the magnetic moment per unit mass
    mu = v_perpB^2/(2|B|) and its square, and the per-piece work -> (n_ens, NMOM) float64.
    `bsample` (n_ens, n, 3) is B at each particle: the local-B columns split |v|^2 about
    the sampled field direction, v_parB^2 = (v.B)^2/|B|^2 and v_perpB^2 = |v|^2 - v_parB^2,
    not v_z^2 and v_x^2+v_y^2."""
    v = pstate.v.astype(jnp.float64)
    b = bsample.astype(jnp.float64)
    bsq = jnp.sum(b * b, axis=2)
    vparb2 = jnp.sum(v * b, axis=2) ** 2 / bsq
    vperpb2 = jnp.sum(v * v, axis=2) - vparb2
    mu = vperpb2 / (2.0 * jnp.sqrt(bsq))
    def mean(values):
        if params is None or not slabs.distributed(params):
            return jnp.mean(values, axis=1)
        live = pstate.id >= 0
        return comms.allreduce_sum(jnp.sum(jnp.where(live, values, 0), axis=1), params) / params.particles["n"]
    return jnp.stack([mean(v[:, :, 0] ** 2 + v[:, :, 1] ** 2),
                      mean(v[:, :, 2] ** 2),
                      mean(v[:, :, 2]),
                      mean(vperpb2),
                      mean(vparb2),
                      mean(mu),
                      mean(mu ** 2)]
                     + [mean(pstate.w[:, :, i].astype(jnp.float64))
                        for i in range(NWORK)], axis=1)


########################
# configuration schema #
########################

_TOP_KEYS = ("seed", "n", "substeps", "B0", "init_on_restart", "ensembles")
# init kind -> {key: default}; None marks a required key
_INIT_KEYS = {"maxwellian": {"vth": None}, "ring": {"vperp": None, "vz": 0.0}}


def _int(value, name):
    try:
        ok = not isinstance(value, bool) and int(value) == value
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"particles: {name} must be an int, got {value!r}")
    return int(value)


def _bool(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"particles: {name} must be a bool, got {value!r}")
    return bool(value)


def _float(value, name):
    # every float cast in the schema goes through here, so a bad value names its key
    # instead of surfacing as a bare TypeError from float()
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"particles: {name} must be a float, got {value!r}") from None


def normalize_config(raw):
    """Validate params.particles and return its normalized form: plain python types, all
    defaults filled, each ensemble carrying the FULL resolved field mask under "mask".

    Idempotent: a normalized config is itself valid input (ensembles may carry "mask")."""
    if not isinstance(raw, dict):
        raise ValueError(f"particles must be a dict of particle configuration, got {raw!r}")
    unknown = sorted(k for k in raw if k not in _TOP_KEYS)
    if unknown:
        raise ValueError(f"unknown particles key(s) {unknown}; expected a subset of {list(_TOP_KEYS)}")
    if "n" not in raw:
        raise ValueError("particles['n'] (particles PER ENSEMBLE) is required")
    n = _int(raw["n"], "'n'")
    if n <= 0:
        raise ValueError(f"particles['n'] must be > 0, got {n}")
    substeps = _int(raw.get("substeps", 1), "'substeps'")
    if substeps < 1:
        raise ValueError(f"particles['substeps'] must be >= 1, got {substeps}")
    ensembles = raw.get("ensembles")
    if not isinstance(ensembles, (list, tuple)) or not ensembles:
        raise ValueError(f"particles['ensembles'] must be a non-empty list of ensemble dicts, "
                         f"got {ensembles!r}")
    b0 = _float(raw.get("B0", 1.0), "'B0'")
    return {"seed": _int(raw.get("seed", 0), "'seed'"),
            "n": n,
            "substeps": substeps,
            "B0": b0,
            "init_on_restart": _bool(raw.get("init_on_restart", False), "'init_on_restart'"),
            "ensembles": tuple(_normalize_ensemble(e, i, b0) for i, e in enumerate(ensembles))}


def _normalize_ensemble(ens, i, b0_default):
    where = f"particles['ensembles'][{i}]"
    if not isinstance(ens, dict):
        raise ValueError(f"{where} must be a dict, got {ens!r}")
    allowed = ("qm", "init", "mask", "epar_project", "B0", "dt_reorder") + FIELD_PIECES
    unknown = sorted(k for k in ens if k not in allowed)
    if unknown:
        raise ValueError(f"unknown key(s) {unknown} in {where}; expected a subset of {list(allowed)}")
    if "qm" not in ens:
        raise ValueError(f"{where} needs 'qm' (charge-to-mass ratio)")
    # B0 is per ensemble, defaulting to the top-level value: B0 = 1/epsilon, so ensembles
    # at different amplitudes share one run (docs/numerics.md, "Test particles")
    b0 = _float(ens["B0"], f"{where}['B0']") if "B0" in ens else b0_default
    if b0 <= 0.0:
        raise ValueError(f"{where}['B0'] must be > 0, got {b0}")
    mask = _normalize_mask(ens, where)
    project = _bool(ens.get("epar_project", False), f"{where}['epar_project']")
    if "dt_reorder" not in ens:
        dt_reorder = jnp.inf
    else:
        dt_reorder = ens["dt_reorder"]
    if project and mask != EPAR_PROJECT_MASK:
        raise ValueError(
            f"{where} sets 'epar_project' with mask {mask}; the projection is defined only "
            f"for the ideal-Ohm mask {EPAR_PROJECT_MASK}. It removes the E component along "
            f"B, which is the numerical E_parallel of the ideal field alone -- with "
            f"ez_resistive/ez_forcing on it would delete a real parallel field, and without "
            f"bperp/eperp/ez_ideal there is nothing to project.")
    return {"qm": _float(ens["qm"], f"{where}['qm']"),
            "B0": b0,
            "init": _normalize_init(ens.get("init"), where),
            "mask": mask,
            "epar_project": project,
            "dt_reorder": dt_reorder}


def _normalize_mask(ens, where):
    # a "mask" dict (as normalize_config itself emits) merged with the inline per-piece
    # keys; a piece given both ways must agree. The raw per-piece keys are consumed.
    inline = {k: _bool(ens[k], f"{where}[{k!r}]") for k in FIELD_PIECES if k in ens}
    given = ens.get("mask")
    if given is None:
        return resolve_mask(inline)
    if not isinstance(given, dict):
        raise ValueError(f"{where}['mask'] must be a dict of field-piece flags, got {given!r}")
    merged = {k: _bool(v, f"{where}['mask'][{k!r}]") for k, v in given.items()}
    for k, v in inline.items():
        if merged.get(k, v) != v:
            raise ValueError(f"{where} sets {k!r} to {v} inline but to {merged[k]} in "
                             f"'mask'; they must agree")
        merged[k] = v
    return resolve_mask(merged)


def _normalize_init(init, where):
    if not isinstance(init, dict) or "kind" not in init:
        raise ValueError(f"{where}['init'] must be a dict with a 'kind' "
                         f"({' or '.join(map(repr, _INIT_KEYS))}), got {init!r}")
    kind = init["kind"]
    if kind not in _INIT_KEYS:
        raise ValueError(f"unknown init kind {kind!r} in {where}; expected one of {list(_INIT_KEYS)}")
    spec = _INIT_KEYS[kind]
    unknown = sorted(k for k in init if k != "kind" and k not in spec)
    if unknown:
        raise ValueError(f"unknown key(s) {unknown} in {where}['init'] (kind {kind!r}); "
                         f"expected a subset of {['kind'] + list(spec)}")
    out = {"kind": kind}
    for key, default in spec.items():
        if key in init:
            out[key] = _float(init[key], f"{where}['init'][{key!r}]")
        elif default is None:
            raise ValueError(f"{where}['init'] (kind {kind!r}) needs {key!r}")
        else:
            out[key] = float(default)
    for key in ("vth", "vperp"):
        if key in out and out[key] <= 0:
            raise ValueError(f"{where}['init'][{key!r}] must be > 0, got {out[key]}")
    return out


##############################
# initialization and pushing #
##############################

def _draw_particles(params, init, key, n, slab, nslabs):
    """Draw n live particles uniformly within one z slab."""
    dims = params.spatial_dimensions
    kx, kv = jax.random.split(key)
    # 2D draws two coordinates, not three: the z column is exactly 0 and the stream
    # stays what it was
    u = jax.random.uniform(kx, (n, dims), dtype=jnp.float64)
    z = (u[:, 2] + slab) * (params.Lz / nslabs) if dims == 3 else jnp.zeros((n,), dtype=jnp.float64)
    x = jnp.stack([u[:, 0] * params.Lx, u[:, 1] * params.Ly, z], axis=1)
    if init["kind"] == "maxwellian":
        # vth is the 1-D thermal speed: each component ~ N(0, vth^2)
        v = init["vth"] * jax.random.normal(kv, (n, 3), dtype=jnp.float64)
    else:
        theta = jax.random.uniform(kv, (n,), dtype=jnp.float64, maxval=2.0 * jnp.pi)
        v = jnp.stack([init["vperp"] * jnp.cos(theta),
                       init["vperp"] * jnp.sin(theta),
                       jnp.full((n,), init["vz"], dtype=jnp.float64)], axis=1)
    return x, v


def init_particles(params):
    """Generate only this process's slabs, with globally unique IDs per ensemble."""
    cfg = params.particles
    n = cfg["n"]
    nslabs = slabs.count(params) if slabs.distributed(params) else 1
    capacity = slabs.slab_capacity(params) if nslabs > 1 else n
    local_count = nslabs // params.size
    first = params.rank * local_count
    key = jax.random.key(cfg["seed"])
    xs, vs, ids = [], [], []
    for e, ens in enumerate(cfg["ensembles"]):
        ensemble_key = jax.random.fold_in(key, e)
        # Uniform independent positions imply multinomial slab counts. Reproduce
        # only this small table on every rank so ID ranges need no communication.
        if nslabs > 1:
            rng = np.random.default_rng([cfg["seed"] % (1 << 64), e])
            counts = rng.multinomial(n, np.full(nslabs, 1.0 / nslabs))
            if counts.max() > capacity:
                raise ValueError(f"particle slab capacity {capacity}, required {counts.max()}")
        else:
            counts = [n]
        start = int(sum(counts[:first]))
        local_x, local_v, local_ids = [], [], []
        for slab in range(first, first + local_count):
            live = int(counts[slab])
            # Preserve the original random stream for single-slab runs.
            slab_key = jax.random.fold_in(ensemble_key, slab) if nslabs > 1 else ensemble_key
            x, v = _draw_particles(params, ens["init"], slab_key, live, slab, nslabs)
            pad = capacity - live
            local_x.append(jnp.pad(x, ((0, pad), (0, 0))) if pad else x)
            local_v.append(jnp.pad(v, ((0, pad), (0, 0))) if pad else v)
            indices = jnp.arange(start, start + live, dtype=jnp.int64)
            local_ids.append(jnp.pad(indices, (0, pad), constant_values=-1) if pad else indices)
            start += live
        xs.append(jnp.concatenate(local_x))
        vs.append(jnp.concatenate(local_v))
        ids.append(jnp.concatenate(local_ids))

    work = jnp.zeros((params.n_ens, local_count * capacity, NWORK), dtype=jnp.float64)
    last = jnp.full((params.n_ens,), -1, dtype=jnp.int64)  # reorder on first step
    arrays = (jnp.stack(xs), jnp.stack(vs), work, jnp.stack(ids))
    if params.comm_backend == "jax":
        arrays = tuple(comms.to_global(a, params, 1) for a in arrays)
        last = comms.to_global(last, params)
    return ParticleState(*arrays, last)


def partition_specs():
    """Particle slots follow the z mesh. Reorder counters are replicated."""
    from jax.sharding import PartitionSpec as P
    slots = P(None, comms.Z_AXIS)
    return ParticleState(slots, slots, slots, slots, P())


def template(params, *, capacity=None):
    """Checkpoint shapes for a dense ensemble or a padded slab."""
    n = params.particles["n"] if capacity is None else capacity
    like = jax.ShapeDtypeStruct((params.n_ens, n, 3), jnp.float64)
    return ParticleState(x=like, v=like,
                         w=jax.ShapeDtypeStruct((params.n_ens, n, NWORK), jnp.float64),
                         id=jax.ShapeDtypeStruct((params.n_ens, n), jnp.int64),
                         last=jax.ShapeDtypeStruct((params.n_ens,), jnp.int64))


def push_ensembles(pstate, state, kgrid, params, dt, *, samples=False, initial=False):
    """Advance every ensemble by dt in the fields of `state` (frozen over the step) and
    return (new pstate, moments). One field assembly per ensemble from one shared PFields;
    the mask and work-piece loops are static python."""
    cfg = params.particles
    ensembles = cfg["ensembles"]
    pf = particle_fields(state, kgrid, params,
                         resistive=any(e["mask"]["ez_resistive"] for e in ensembles),
                         forcing=any(e["mask"]["ez_forcing"] for e in ensembles))
    xs, vs, ws, ids, es, bs, currents = [], [], [], [], [], [], []
    if params.spatial_dimensions == 3:
        reorder = Morton_Z_order_particle_state_3d
        lengths = (params.Lx, params.Ly, params.Lz)
    else:
        reorder = Morton_Z_order_particle_state_2d
        lengths = (params.Lx, params.Ly)
    for e, ens in enumerate(ensembles):
        currents.append((state.t/ens["dt_reorder"]).astype(jnp.int64))
        pstate = jax.lax.cond((currents[e] > pstate.last[e]) & (not initial),
                            reorder, lambda pstate, e, *lengths: pstate,
                            pstate, e, *lengths)
        F, ez_on = assemble_stacked(pf, ens["mask"], B0=ens["B0"])
        x, v, w, particle_ids = pstate.x[e], pstate.v[e], pstate.w[e], pstate.id[e]
        distributed = slabs.distributed(params)
        if distributed:
            _, right = comms.halo_exchange(F, params, width=1)
            F = jnp.concatenate((F, right), axis=1)
        gather = slabs.sample if distributed else interp.gather
        nez = len(ez_on)
        if initial:
            sample = gather(F, x, params)
        else:
            if distributed:
                h = dt / cfg["substeps"]
                dw = jnp.zeros((x.shape[0], 1 + nez), dtype=x.dtype)
                sample = gather(F, x, params)
                for _ in range(cfg["substeps"]):
                    v, dw = boris._kick_tracked(v, sample, nez, ens["qm"], h/2, dw,
                                                project=ens["epar_project"])
                    x = boris._drift(x, v, h)
                    x, v, tracked, particle_ids = slabs.migrate((x, v, jnp.concatenate((w, dw), axis=1), particle_ids), params)
                    w, dw = tracked[:, :NWORK], tracked[:, NWORK:]
                    sample = gather(F, x, params)
                    v, dw = boris._kick_tracked(v, sample, nez, ens["qm"], h/2, dw,
                                                project=ens["epar_project"])
            else:
                x, v, dw, sample = boris.push_tracked(
                    x, v, F, nez, ens["qm"], dt, params, substeps=cfg["substeps"],
                    project=ens["epar_project"], return_sample=True)
            for j, name in enumerate(("eperp",) + ez_on):
                w = w.at[:, WORK_PIECES.index(name)].add(dw[:, j])
        electric, magnetic = boris.effective_fields(sample, nez, ens["epar_project"])
        xs.append(x)
        vs.append(v)
        ws.append(w)
        ids.append(particle_ids)
        es.append(electric)
        bs.append(magnetic)
    pstate = ParticleState(jnp.stack(xs), jnp.stack(vs), jnp.stack(ws),
                           jnp.stack(ids), jnp.stack(currents))
    magnetic = jnp.stack(bs)
    result = pstate, moments(pstate, magnetic, params)
    return (*result, jnp.stack(es), magnetic) if samples else result
