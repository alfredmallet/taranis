import os
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
from jax.sharding import PartitionSpec as P
from .timestepping import get_scheme, stage_exp_ops
from .snapshot_io import save_snapshot, get_saved_steps, checkpoint_state
from time import perf_counter
from .physics import equation_registry, construct_rhs
from .physics.shared_physics import ou_update
from .particles.state import MOMENTS, NMOM, push_ensembles
from .types import SimulationState
from .grids import fft, local_z_coords, dealias_mask
from .analysis_io import OutputStream
from .particles import slabs
from .particles.state import partition_specs
from . import comms
from . import _precision

def initialize(func,params):
    # use this to initialize with some known function.
    # func should be a function that sets ALL fields in the problem, in real space.
    @partial(jax.jit,static_argnums=(0,))
    def _init(f):
        x = jnp.linspace(0, params.Lx, params.nx, endpoint=False,
                         dtype=_precision.ftype).reshape(1,-1,1)
        y = jnp.linspace(0, params.Ly, params.ny, endpoint=False,
                         dtype=_precision.ftype).reshape(1,1,-1)
        if params.spatial_dimensions==3:
            z_device = local_z_coords(params).reshape(-1,1,1)
            fields = fft(f(x,y,z_device),params) * dealias_mask(params)
        else:
            fields = fft(f(x,y),params) * dealias_mask(params)
        fields = fields.astype(_precision.ctype)
        nkx, nky = params.nx, params.ny//2 + 1
        forcing_state = jnp.zeros((params.n_ou, 2, nkx, nky), dtype=fields.dtype)
        forcing_key = jax.random.key(params.forcing_seed)
        forcing_scale = jnp.zeros((params.n_ou,), dtype=_precision.ftype)
        # t deliberately float64 at every precision
        return SimulationState(t=jnp.float64(0.0),fields=fields,forcing_state=forcing_state,
                               forcing_key=forcing_key,forcing_scale=forcing_scale)
    state = _init(func)
    if params.comm_backend == "jax":
        state = comms.state_to_global(state, params)  # process-local -> z-sharded global arrays
    return state

def _advance_forcing(new_state, prev_t, kgrid, params):
    # Per-full-step forcing update: OU advance plus (if forcing_norm_per_step) the
    # power-normalization scale reused across all sub-stages of the next step.
    dt = (new_state.t - prev_t).astype(_precision.ftype)
    new_forcing_state, new_forcing_key = ou_update(
        new_state.forcing_state, new_state.forcing_key, dt, params, kgrid
    )
    new_state = new_state._replace(forcing_state=new_forcing_state, forcing_key=new_forcing_key)
    if params.forcing_norm_per_step:
        scale_func = equation_registry[params.eqtype].forcing_scale_func
        new_state = new_state._replace(forcing_scale=scale_func(new_state, kgrid, params, dt))
    return new_state

def _advance_particles(pstate, prev_state, new_state, kgrid, params):
    # One particle push per full step, mirroring _advance_forcing's placement: dt is the
    # step just taken, the fields are assembled from the PRE-step state (frozen at t_n).
    # Returns (pstate, per-ensemble moments).
    dt = (new_state.t - prev_state.t).astype(jnp.float64)
    return push_ensembles(pstate, prev_state, kgrid, params, dt)

def _refresh_forcing_scale(state, kgrid, params):
    # compute the per-step scale at dt = 0 only for a state that carries none -- an
    # all-zero forcing_scale, which is what initialize and a repaired legacy snapshot
    # produce. A nonzero stored scale is the lagged one the next step uses, so it is kept.
    if params.forcing and params.forcing_norm_per_step:
        if not bool(jnp.all(state.forcing_scale == 0)):
            return state
        scale_func = equation_registry[params.eqtype].forcing_scale_func
        if params.comm_backend == "jax":
            # the psum inside needs a shard_map context
            f = comms.shard_call(lambda s,kg: scale_func(s,kg,params,0.0), params, kgrid, out_specs=P())
            state = state._replace(forcing_scale=jax.jit(f)(state, kgrid))
        else:
            state = state._replace(forcing_scale=scale_func(state, kgrid, params, 0.0))
    return state

#this can be used to estimate a good nblock. You can set the minimum higher.
def estimate_good_nblock(state,kgrid,params,t_snap,t_end,t_last_snap=0,nblock_min=10):
    # attribute access (not tuple unpack) so EquationRecipe can grow fields
    recipe = equation_registry[params.eqtype]
    set_timestep, grad = recipe.set_timestep_func, recipe.grad_func
    if params.comm_backend == "jax":
        # the pmax inside set_timestep needs a shard_map context
        f = comms.shard_call(lambda s,kg: set_timestep(grad(s,kg,params),params), params, kgrid, out_specs=P())
        dt = jax.jit(f)(state,kgrid)
    else:
        grads = grad(state,kgrid,params)
        dt = set_timestep(grads,params)
    t_next_snap = min(t_last_snap+t_snap,t_end)
    nblock_estimate = max((t_next_snap-state.t)/dt,nblock_min)
    return int(nblock_estimate)

def _use_cfl_blocks(params):
    # block the CFL reduction only when it can pay: with fixed dt there's no reduction anyway.
    return params.cfl_every > 1 and params.adaptive_timestep

def _block_dt(state,kgrid,params):
    # one global CFL allreduce for a whole block, from the block's starting state
    # (same grad_func + set_timestep_func path as estimate_good_nblock; never rank-local).
    recipe = equation_registry[params.eqtype]
    return recipe.set_timestep_func(recipe.grad_func(state,kgrid,params),params)

def _hoisted_exp_ops(kgrid,params,scheme,stepper,dt):
    # exp(L*tau) per stage, formed ONCE here for every step that shares dt (a fixed-dt block,
    # or one cfl_every block): evaluated outside the step scan, closed over by it. None means
    # the stepper forms them itself (timestepping.stage_exp_ops).
    return stage_exp_ops(kgrid,params,scheme,stepper,dt)

def _fixed_dt(params):
    # the frozen dt of the plain (non-cfl-block) step scan, or None when dt is adaptive
    return None if params.adaptive_timestep else params.dt

def _step(carry,kgrid,params,rhs,set_timestep,scheme,stepper,dt_override=None,exp_ops=None, samples=False):
    # One full timestep on the run carry (state, aux), aux being the ParticleState when
    # particles are on and None off (a leafless pytree: scan/while_loop/donation ignore it).
    # Returns (carry, ys) with ys = (post-step t, per-ensemble moments) on, None off.
    state,aux = carry
    new_state = stepper(state,kgrid,params,rhs,set_timestep,scheme,dt_override,exp_ops)
    # advance the O-U forcing state (and per-step norm scale) once per full timestep
    if params.forcing:
        new_state = _advance_forcing(new_state, state.t, kgrid, params)
    if params.particles is not None:
        if samples:
            aux, mom, electric, magnetic = push_ensembles(
                aux, state, kgrid, params, new_state.t - state.t, samples=True)
            return (new_state, aux), (new_state.t, mom, electric, magnetic)
        aux,mom = _advance_particles(aux, state, new_state, kgrid, params)
        return (new_state,aux), (new_state.t, mom)
    return (new_state,aux), None

def _cfl_block(carry,kgrid,params,rhs,set_timestep,scheme,stepper):
    # params.cfl_every full steps sharing one dt; forcing still advances every step.
    dt = _block_dt(carry[0],kgrid,params)
    exp_ops = _hoisted_exp_ops(kgrid,params,scheme,stepper,dt)
    def stepping(carry,_):
        return _step(carry,kgrid,params,rhs,set_timestep,scheme,stepper,dt,exp_ops)
    return jax.lax.scan(stepping,carry,None,params.cfl_every)

def _advance_block(carry,kgrid,params,nblock,scheme,stepper):
    # nblock full steps on the (state, aux) carry, ys stacked over every step.
    recipe = equation_registry[params.eqtype]
    set_timestep = recipe.set_timestep_func
    rhs = construct_rhs(recipe)
    if _use_cfl_blocks(params):
        # nblock rounded up to a whole multiple of cfl_every: dt frozen per block.
        def block(carry,_):
            return _cfl_block(carry,kgrid,params,rhs,set_timestep,scheme,stepper)
        carry,ys = jax.lax.scan(block,carry,None,-(-nblock//params.cfl_every))
        # (nblocks, cfl_every, ...) -> (nsteps, ...); a no-op on the particles-off None
        return carry, jax.tree.map(lambda y: y.reshape((-1,)+y.shape[2:]), ys)
    # fixed dt: the stage propagators are the same for every step of the block -> hoist
    dt = _fixed_dt(params)
    exp_ops = None if dt is None else _hoisted_exp_ops(kgrid,params,scheme,stepper,dt)
    def stepping(carry,_):
        return _step(carry,kgrid,params,rhs,set_timestep,scheme,stepper,None,exp_ops)
    return jax.lax.scan(stepping,carry,None,nblock)

def _reject_overrides(kgrid):
    # a kgrid from setup_kgrids(params, overrides=...) is the stability harness's: its k and L
    # carry values the rest of the solver (set_timestep's dx/dy, forcing, particles) does not
    # see. Structure only (python), so the graph is untouched
    if getattr(kgrid, "overrides", None) is not None:
        raise ValueError("this kgrid carries overrides (setup_kgrids(params, overrides=...)): "
                         "that seam is for taranis.stability only. Build the solver's kgrid "
                         "with setup_kgrids(params), and a Parameters with the values you want")

def block_of_steps(x,kgrid,params,nblock,scheme,stepper):
    # public driver: particles off, state in -> state out; on, (state, pstate) in ->
    # ((state, pstate), ys) out.
    _reject_overrides(kgrid)
    if params.particles is not None:
        return _advance_block(x,kgrid,params,nblock,scheme,stepper)
    return _advance_block((x,None),kgrid,params,nblock,scheme,stepper)[0][0]

def _write_snapshot(snap,state,params,mngr,save,label="snapshot",pstate=None):
    # one snapshot write, drained before returning; returns the next free index
    if not save:
        return snap
    if params.rank==0:
        print(f"Saving {label} as snapshot {snap} at t = {float(state.t)}")
    save_snapshot(snap,state,mngr,params,pstate)
    mngr.wait_until_finished()
    return snap+1

def _start_snapshots(state,params,mngr,save,pstate=None):
    # next free index, enumerated from disk and broadcast from rank 0, with the initial
    # state written as the first snapshot
    snap=max(get_saved_steps(mngr.directory), default=-1)+1
    if params.size>1:
        snap = params.comm.bcast(snap, root=0)
    return _write_snapshot(snap,state,params,mngr,save,"initial state",pstate)

_MOMENTS_FILE = "particle_moments.txt"

def _append_moments(directory,ys):
    # one row per (step, ensemble) appended to the snapshot dir's sidecar; the header is
    # written when the file is created, so a restart just appends.
    path = os.path.join(str(directory),_MOMENTS_FILE)
    t,mom = np.asarray(ys[0]),np.asarray(ys[1])
    header = not os.path.exists(path)
    with open(path,"a") as f:
        if header:
            f.write("# t ensemble "+" ".join(MOMENTS)+"\n")
        for i in range(t.shape[0]):
            for e in range(mom.shape[1]):
                f.write(" ".join(["%.17g" % t[i],str(e)]+["%.17g" % m for m in mom[i,e]])+"\n")

def _truncate_moments(directory,t):
    # restart housekeeping: drop the rows past the restart time (the run about to start
    # rewrites them), keeping the header. A clean restart's last row has t == state.t, so
    # nothing is dropped there.
    path = os.path.join(str(directory),_MOMENTS_FILE)
    if not os.path.exists(path):
        return
    with open(path) as f:
        lines = f.read().splitlines()
    kept = [ln for ln in lines if not ln.strip() or ln.startswith("#") or float(ln.split()[0]) <= t]
    if len(kept) != len(lines):
        with open(path,"w") as f:
            f.write("".join(ln+"\n" for ln in kept))

def _finish(state,params,t_start):
    mngr_time = perf_counter()-t_start
    if params.rank==0:
        print("Ending simulation at t = "+str(state.t)+". It took "+str(mngr_time)+"s")
    return state

def _check_pstate(params,pstate):
    # a particle carry is required exactly when params.particles is set
    if params.particles is not None and pstate is None:
        raise ValueError("params.particles is set, so this driver needs a particle carry: "
                         "pass pstate=particles.state.init_particles(params) or "
                         "snapshot_io.load_particles(isnap,snap_path,params).")
    if params.particles is None and pstate is not None:
        raise ValueError("pstate was passed but params.particles is None (particles are off).")

def _simulate_outputs(state, kgrid, params, t_snap, t_end, mngr, schemestr, save,
                      print_every, pstate, field_mngr, t_field, particle_mngr,
                      t_particle, last_dt, nblock=None):
    """Step at solver boundaries when independent output or slab ownership is active."""
    from .grids import kgrid_specs
    start = perf_counter()
    _check_pstate(params, pstate)
    _reject_overrides(kgrid)
    streams = []
    roots = {os.path.realpath(mngr.directory)}
    for manager, period in ((field_mngr, t_field), (particle_mngr, t_particle)):
        if (manager is None) != (period is None):
            raise ValueError("each analysis stream requires both a manager and its interval")
        if manager is not None:
            root = os.path.realpath(manager.directory)
            if root in roots:
                raise ValueError("restart, field and particle streams require independent directories")
            roots.add(root)
        streams.append(OutputStream(manager, period, float(state.t), params) if manager is not None and save else None)
    fields, particles = streams
    if particle_mngr is not None and pstate is None:
        raise ValueError("a particle output manager requires particles")
    state = _refresh_forcing_scale(state, kgrid, params)
    recipe = equation_registry[params.eqtype]
    rhs = construct_rhs(recipe)
    stepper, scheme = get_scheme(schemestr)
    freeze = _use_cfl_blocks(params)
    batch_size = nblock if nblock is not None else 32
    if batch_size < 1:
        raise ValueError("nblock must be positive")
    if freeze:
        batch_size = min(batch_size, params.cfl_every)
    record = nblock is not None and pstate is not None and save

    def advance(state, kg, ps, dt, deadline, limit):
        # A batch never crosses a frozen-dt boundary. Keep only the last E/B
        # samples in the carry, regardless of the number of steps in the scan.
        shared_dt = dt if freeze else _fixed_dt(params)
        ops = None if shared_dt is None else _hoisted_exp_ops(kg, params, scheme, stepper, shared_dt)
        samples = (jnp.zeros_like(ps.x), jnp.zeros_like(ps.x)) if particles else None
        empty = (state.t, jnp.zeros((params.n_ens, NMOM), jnp.float64)) if record else None

        def take_step(carry):
            old, aux, _, _, count, _ = carry
            (new, aux), ys = _step((old, aux), kg, params, rhs, recipe.set_timestep_func,
                                   scheme, stepper, dt if freeze else None, ops,
                                   samples=particles is not None)
            valid = jnp.isfinite(new.t) & (new.t > old.t)
            latest = ys[2:] if particles else None
            return (new, aux, latest, old.t, count + 1, valid), ys[:2] if record else None

        def body(carry, _):
            current, _, _, _, count, valid = carry
            active = valid & (count < limit) & ((count == 0) | (current.t < deadline))
            return jax.lax.cond(active, take_step, lambda c: (c, empty), carry)

        initial = (state, ps, samples, state.t, jnp.int32(0), jnp.bool_(True))
        return jax.lax.scan(body, initial, None, batch_size)

    def sample(state, kg, ps):
        return push_ensembles(ps, state, kg, params, 0., samples=True, initial=True)[2:]
    def timestep(state, kg):
        return _block_dt(state, kg, params)
    if params.comm_backend == "jax":
        a = P(None, comms.Z_AXIS)
        ps_spec = None if pstate is None else partition_specs()
        inputs = (comms.state_specs(), kgrid_specs(kgrid), ps_spec)
        result = (comms.state_specs(), ps_spec, (a, a) if particles else None, P(), P(), P())
        outputs = (result, (P(), P()) if record else None)
        advance = comms._shard_map(advance, inputs + (P(), P(), P()), outputs)
        if particles:
            sample = comms._shard_map(sample, inputs, (a, a))
        timestep = comms.shard_call(timestep, params, kgrid, out_specs=P())
    advance = jax.jit(advance, donate_argnums=(0, 2))
    timestep = jax.jit(timestep)
    t = float(state.t)
    field_t = t
    step = 0
    snap = max(get_saved_steps(mngr.directory), default=-1) + 1
    if params.size > 1:
        snap = params.comm.bcast(snap, root=0)
    last_snapshot = t
    electric, magnetic = jax.jit(sample)(state, kgrid, pstate) if particles else (None, None)
    if nblock and pstate is not None and save and (params.comm_backend != "jax" or params.rank == 0):
        _truncate_moments(mngr.directory, t)
    while True:
        # Restarting always computes a fresh CFL timestep.
        boundary = not freeze or step % params.cfl_every == 0
        final = boundary and t >= t_end
        timing = dict(t=t, dt=float(last_dt or 0), dt_valid=last_dt is not None)
        if save and boundary and (step == 0 or final or t >= last_snapshot + t_snap):
            save_snapshot(snap, state, mngr, params, pstate, timing=timing)
            mngr.wait_until_finished()
            snap += 1
            last_snapshot = t
        meta = dict(timing, nx=params.nx, ny=params.ny, nz=params.nz, Lx=params.Lx,
                    Ly=params.Ly, Lz=getattr(params, "Lz", None), spatial_dimensions=params.spatial_dimensions,
                    eqtype=params.eqtype, z_spectral=params.z_spectral)
        if fields and fields.due(t, final):
            fields.write(checkpoint_state(state), meta)
        if particles and particles.due(t, final):
            payload = dict(x=pstate.x, v=pstate.v, w=pstate.w, id=pstate.id, E=electric, B=magnetic)
            particles.write(payload, dict(meta, field_t=field_t, initial_sample=step == 0,
                                          n=params.particles["n"], invalid_id=-1))
        if final:
            break
        if boundary:
            dt = timestep(state, kgrid) if freeze else 0.
        # A restart or end target inside a CFL block becomes due at its end.
        limit = params.cfl_every - step % params.cfl_every if freeze else batch_size
        deadline = min((stream.deadline for stream in streams if stream), default=np.inf)
        if not freeze:
            deadline = min(deadline, t_end, last_snapshot + t_snap if save else np.inf)
        result, ys = advance(state, kgrid, pstate, dt, np.float64(deadline), np.int32(limit))
        state, pstate, samples, previous, count, valid = result
        t, field_t, count, valid = jax.device_get((state.t, previous, count, valid))
        t, field_t, count = float(t), float(field_t), int(count)
        last_dt = t - field_t
        if not valid:
            raise ValueError("simulation time did not advance by a positive finite step")
        if particles:
            electric, magnetic = samples
        if record and (params.comm_backend != "jax" or params.rank == 0):
            _append_moments(mngr.directory, tuple(y[:count] for y in ys))
        step += count
        period = (nblock or 1) * (print_every or 0)
        if params.rank == 0 and period and step // period != (step - count) // period:
            print(t)
    _finish(state, params, start)
    return state if pstate is None else (state, pstate)


def simulate_scan(state,kgrid,params,nblock,t_snap,t_end,mngr,schemestr='lsrk33',save=True,print_every=1,pstate=None, *,
             field_mngr=None, t_field=None, particle_mngr=None, t_particle=None, last_dt=None):
    if any(x is not None for x in (field_mngr, t_field, particle_mngr, t_particle, last_dt)) or slabs.distributed(params):
        return _simulate_outputs(state, kgrid, params, t_snap, t_end, mngr, schemestr, save,
                                 print_every, pstate, field_mngr, t_field, particle_mngr, t_particle, last_dt, nblock)
    # this simulates repeated fixed number of timesteps
    # for automatic differentiation sometime in the future
    # we should set nblock using the helper function estimate_good_nblock
    t_start = perf_counter()
    stepper,scheme = get_scheme(schemestr)
    _check_pstate(params,pstate)
    _reject_overrides(kgrid)
    state = _refresh_forcing_scale(state, kgrid, params)
    # donate_argnums=(0,): caller's input `state` buffer is consumed/reused for the output, since we always reassign `state` from the return value below.
    if params.comm_backend == "jax":
        # same stepper, wrapped in the z-mesh shard_map that the collectives need.
        # shard_call specs the bare state, which is what the carry holds here: particles
        # are rejected on this backend, so aux is always None.
        advance_jit = jax.jit(comms.shard_call(
            lambda s,kg: _advance_block((s,None),kg,params,nblock,scheme,stepper)[0][0],
            params, kgrid), donate_argnums=(0,))
        advance = lambda c: ((advance_jit(c[0],kgrid),None),None)
    else:
        # the jitted block carries (state, aux) and emits per-step ys; the whole carry is donated
        block_jit = jax.jit(_advance_block,static_argnums=(2,3,4,5),donate_argnums=(0,))
        advance = lambda c: block_jit(c,kgrid,params,nblock,scheme,stepper)
    if params.particles is not None and save:
        _truncate_moments(mngr.directory,float(state.t))
    # float(): pull to host so this doesn't alias state.t's buffer, which donate_argnums frees on the next jit call
    t_last_snapshot = float(state.t)
    carry = (state,pstate)
    snap = _start_snapshots(state,params,mngr,save,pstate)
    block_count=0
    saved_current=True
    while state.t<t_end:
        carry,ys = advance(carry)
        if params.particles is not None and save:
            _append_moments(mngr.directory,ys)
        state,pstate = carry
        block_count+=1
        saved_current=False
        if params.rank==0 and block_count%print_every==0:
            print(state.t) #this doesnt affect performance; state.t already on host from while
        if state.t - t_last_snapshot > t_snap:
            snap = _write_snapshot(snap,state,params,mngr,save,"snapshot",pstate)
            t_last_snapshot=float(state.t)
            saved_current=True
    if not saved_current:
        snap = _write_snapshot(snap,state,params,mngr,save,"final state",pstate)
    mngr.wait_until_finished()
    state = _finish(state,params,t_start)
    return state if params.particles is None else (state,pstate)

def simulate(initial_state,kgrid,params,t_snap,t_end,mngr,schemestr='lsrk33',save=True,print_every=1,pstate=None, *,
             field_mngr=None, t_field=None, particle_mngr=None, t_particle=None, last_dt=None):
    if any(x is not None for x in (field_mngr, t_field, particle_mngr, t_particle, last_dt)) or slabs.distributed(params):
        return _simulate_outputs(initial_state, kgrid, params, t_snap, t_end, mngr, schemestr, save,
                                 print_every, pstate, field_mngr, t_field, particle_mngr, t_particle, last_dt)
    t_start = perf_counter()
    stepper,scheme = get_scheme(schemestr)
    _check_pstate(params,pstate)
    _reject_overrides(kgrid)
    set_timestep = equation_registry[params.eqtype].set_timestep_func
    rhs = construct_rhs(equation_registry[params.eqtype])
    # kgrid is an explicit argument (not a closure) so the jax backend can hand it to
    # shard_map with its own in_specs; the mpi4jax branch below re-closes over it unchanged.
    # cfl_every>1: the while_loop iterates over whole blocks, so it can overshoot the
    # snapshot target by up to cfl_every-1 extra steps (on top of the usual one-step
    # overshoot). The while_loop cannot emit ys, so with particles on `simulate` has
    # snapshot-cadence diagnostics only -- _step's/_cfl_block's moments are dropped here.
    if _use_cfl_blocks(params):
        def loop_body(carry,kgrid):
            return _cfl_block(carry,kgrid,params,rhs,set_timestep,scheme,stepper)[0]
    else:
        def loop_body(carry,kgrid):
            return _step(carry,kgrid,params,rhs,set_timestep,scheme,stepper)[0]
    def sim_to_next_snap(carry,kgrid,target_t):
        def snap_cond(carry):
            return carry[0].t<target_t
        return jax.lax.while_loop(snap_cond,lambda c: loop_body(c,kgrid),carry)
    # donate_argnums=(0,): caller's input `state` buffer is consumed/reused for the output, since we always reassign `state` from the return value below.
    if params.comm_backend == "jax":
        # shard_call specs the bare state; particles are rejected on this backend, so the
        # carry's aux is always None
        _jit = jax.jit(comms.shard_call(
            lambda s,kg,target_t: sim_to_next_snap((s,None),kg,target_t)[0],
            params,kgrid,nextra=1),donate_argnums=(0,))
        sim_to_next_snap_jit = lambda c,target_t: (_jit(c[0],kgrid,target_t),None)
    else:
        sim_to_next_snap_jit = jax.jit(lambda carry,target_t: sim_to_next_snap(carry,kgrid,target_t),
                                       donate_argnums=(0,))
    state=_refresh_forcing_scale(initial_state, kgrid, params)
    # float(): pull to host so this doesn't alias state.t's buffer, which donate_argnums frees on the next jit call
    t_last_snapshot = float(state.t)
    carry = (state,pstate)
    snap = _start_snapshots(state,params,mngr,save,pstate)

    while state.t<t_end:
        carry = sim_to_next_snap_jit(carry,min(t_last_snapshot+t_snap,t_end))
        state,pstate = carry
        snap = _write_snapshot(snap,state,params,mngr,save,"snapshot",pstate)
        t_last_snapshot=float(state.t)
    mngr.wait_until_finished()
    state = _finish(state,params,t_start)
    return state if params.particles is None else (state,pstate)

