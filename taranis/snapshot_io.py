import json
from functools import lru_cache
import numpy as np
import jax
import jax.numpy as jnp
import tensorstore as ts
import orbax.checkpoint as ocp
from etils import epath
import os
import shutil
import tempfile
from typing import NamedTuple, Any
from .types import SimulationState
from . import _precision
from .particles.reorder import id_order_particle_state
from .particles import slabs
from .particles.state import ParticleState, partition_specs, template as particle_template
from . import comms

class _LegacyCkptState(NamedTuple):
    # pre-forcing_scale checkpoint tree, used only by old_snapshot_repair to read
    # snapshots written before SimulationState gained forcing_scale.
    t: Any
    fields: Any
    forcing_state: Any
    forcing_key: Any

class _AncientCkptState(NamedTuple):
    # pre-forcing checkpoint tree (t/fields only), the oldest layout old_snapshot_repair
    # understands; forcing_state/forcing_key/forcing_scale are synthesized on repair.
    t: Any
    fields: Any

def get_precision_types():
    return _precision.ftype, _precision.ctype

def get_key_dtype():
    return jax.eval_shape(lambda: jax.random.key(0)).dtype

# orbax's default item subdirectory inside a step dir (snap_path/<step>/default/...)
_ITEM = "default"
# the particle carry rides the same step as a SEPARATE item (snap_path/<step>/particles/...),
# so the state item's on-disk tree is identical with and without particles
PARTICLES_ITEM = "particles"

_array_handler_pinned = False

def _pin_array_handler():
    # comm_backend="jax" only, idempotent: turn OFF orbax's replica-parallel writing.
    global _array_handler_pinned
    if _array_handler_pinned:
        return
    _array_handler_pinned = True
    from orbax.checkpoint import type_handlers as _th
    handler = _th.get_type_handler(jax.Array)
    if hasattr(handler, "_use_replica_parallel"):
        handler._use_replica_parallel = False

# Setting up Orbax stuff
def snapshot_manager_setup(params,snap_path="data",nsnap=1000):
    # comm_backend="jax": ONE shared manager over ONE shared directory driven by every
    # process — orbax's native multihost mode. mpi4jax keeps the per-rank layout unchanged.
    # refuse to write a layout into a directory already holding the other one
    _layout = snapshot_layout(snap_path)
    if _layout=="per_rank" and (params.comm_backend=="jax" or params.size==1):
        raise ValueError(
            f"{snap_path} holds a per-rank (mpi4jax size>1) snapshot tree; this run writes "
            f"a single flat directory and its manager would mistake the rank dirs for steps "
            f"(max_to_keep would prune/DELETE them). Point the run at a new snap_path "
            f"(load_snapshot can still restart from this one).")
    if params.comm_backend!="jax" and params.size>1 and _layout=="flat":
        raise ValueError(
            f"{snap_path} holds a flat snapshot directory (jax-backend or single-process "
            f"layout); mpi4jax with size={params.size} writes per-rank subdirs and the two "
            f"would interleave. Point the run at a new snap_path (load_snapshot can still "
            f"restart from this one).")
    if params.comm_backend=="jax":
        _pin_array_handler()
        checkpoint_path = os.path.abspath(snap_path)
    elif params.size>1:
        checkpoint_path = os.path.abspath(snap_path+f'/{params.rank}')
    else:
        checkpoint_path = os.path.abspath(snap_path)
    return ocp.CheckpointManager(directory=checkpoint_path,
                                 options=ocp.CheckpointManagerOptions(max_to_keep=nsnap))

def checkpoint_state(state):
    """Serialize the forcing RNG as its integer words, leaving the live state typed."""
    return state._replace(forcing_key=jax.random.key_data(state.forcing_key))


def _key_template(handler, directory, state_like):
    """Match integer-word and legacy typed-key checkpoints on the target topology."""
    md = handler.metadata(directory)
    key = getattr(md, "tree", md).get("forcing_key")
    if key is not None and key.dtype == jnp.uint32:
        return state_like._replace(forcing_key=jax.ShapeDtypeStruct(
            key.shape, key.dtype, sharding=state_like.forcing_key.sharding))
    return state_like


def _wrap_key(k):
    if jax.dtypes.issubdtype(k.dtype, jax.dtypes.prng_key):
        return k
    return jax.random.wrap_key_data(jnp.asarray(k))

def _local_sharding():
    # pin process-local restores to this process's device.
    return jax.sharding.SingleDeviceSharding(jax.local_devices()[0])

def _is_global_array(x):
    # true for a z-sharded / multi-process jax.Array (what the "jax" backend's states hold)
    return (hasattr(x, "addressable_shards")
            and (not x.is_fully_addressable or len(x.addressable_shards) > 1))

############################
# on-disk layout detection #
############################

def _numbered_subdirs(path):
    # numeric subdirectory names only: this is what makes the probes below immune to
    # stranded "<step>.orbax-checkpoint-tmp" leftovers (".isdigit()" rejects them).
    if not os.path.isdir(path):
        return []
    return sorted(int(n) for n in os.listdir(path)
                  if n.isdigit() and os.path.isdir(os.path.join(path, n)))

def _is_step_dir(path):
    # an orbax STEP dir carries _CHECKPOINT_METADATA / the item subdir directly; a per-rank
    # dir holds numbered STEP dirs instead. snap_path/0 exists in both layouts, so this
    # marker (not the mere existence of "0") is what tells them apart.
    return (os.path.exists(os.path.join(path, "_CHECKPOINT_METADATA"))
            or os.path.isdir(os.path.join(path, _ITEM)))

def _step_dirs(path):
    # finalized step indices directly under `path`
    return [n for n in _numbered_subdirs(path) if _is_step_dir(os.path.join(path, str(n)))]

def snapshot_layout(snap_path):
    # "flat"     snap_path/<step>/...        — the jax backend's shared global dir, and also
    #                                          a single-process mpi4jax run (both hold the
    #                                          FULL global z range, so readers treat them alike)
    # "per_rank" snap_path/<rank>/<step>/... — mpi4jax with size>1
    # "empty"    nothing saved yet
    snap_path = str(snap_path)
    subs = _numbered_subdirs(snap_path)
    if not subs:
        return "empty"
    if any(_is_step_dir(os.path.join(snap_path, str(n))) for n in subs):
        return "flat"
    return "per_rank"

@lru_cache(maxsize=1)
def _particle_sorter(mesh):
    specs = partition_specs()
    return jax.jit(comms._shard_map(id_order_particle_state, (specs,), specs))


def save_snapshot(isnap,state,mngr,params=None,pstate=None, *, timing=None):
    # saves the full SimulationState
    # snapshots written before forcing_scale existed must use old_snapshot_repair.
    # comm_backend="jax" states: GLOBAL z-sharded jax.Arrays and are handed to orbax as
    # they are — that is orbax's supported multihost path.
    if _is_global_array(state.fields) and (params is None or params.comm_backend != "jax"):
        raise ValueError("save_snapshot(...) got a sharded/multi-process global state but "
                         "no comm_backend='jax' params. Pass the jax-backend params (4th "
                         "argument) and a manager built by snapshot_manager_setup.")
    if state.forcing_scale is None:
        # orbax records None children in its metadata, so letting this through would fork
        # the on-disk tree structure between runs
        raise ValueError("state.forcing_scale is None; checkpoints must always carry a "
                         "concrete (n_ou,) array so all snapshots share one tree structure. "
                         "Build states via run.initialize / load_snapshot, or use "
                         "state._replace(forcing_scale=jnp.zeros((params.n_ou,))).")
    state = checkpoint_state(state)
    options = {} if timing is None else {"custom_metadata": timing}
    if pstate is None:
        return mngr.save(isnap,args=ocp.args.StandardSave(state), **options)
    # Sort within the owning slab. A global ID sort would scatter spatial
    # neighbors across the checkpoint and require migration even on a warm restart.
    if params is not None and params.comm_backend == "jax":
        pstate = _particle_sorter(comms.get_mesh())(pstate)
    else:
        pstate = id_order_particle_state(pstate)
    if params is not None and params.spatial_dimensions == 3:
        options["custom_metadata"] = dict(timing or {}, particle_slabs=int(slabs.count(params)),
                                          particle_Lz=float(params.Lz), particle_nz=int(params.nz))
    # composite write: the state keeps the _ITEM subdir it has without particles
    return mngr.save(isnap,args=ocp.args.Composite(**{_ITEM: ocp.args.StandardSave(state),
                                                      PARTICLES_ITEM: ocp.args.StandardSave(pstate)}), **options)

def get_saved_steps(snap_path, params=None):
    # plain directory scan (params accepted for API compatibility, unused)
    snap_path = str(snap_path)
    if snapshot_layout(snap_path) == "per_rank":
        return _step_dirs(os.path.join(snap_path, "0"))
    return _step_dirs(snap_path)

def _restore_step(snap_path, isnap, state_like, item=_ITEM):
    # PROCESS-LOCAL read: a bare StandardCheckpointHandler, never a CheckpointManager.
    d = os.path.join(os.path.abspath(str(snap_path)), str(isnap), item)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"no snapshot {isnap} under {snap_path} (expected {d})")
    handler = ocp.StandardCheckpointHandler()
    try:
        if isinstance(state_like, SimulationState):
            state_like = _key_template(handler, epath.Path(d), state_like)
        return handler.restore(epath.Path(d), args=ocp.args.StandardRestore(state_like))
    finally:
        getattr(handler, "close", lambda: None)()

T_DTYPE = jnp.float64

def _stored_t_dtype(snap_path, isnap, default=T_DTYPE):
    # dtype the `t` leaf was actually WRITTEN with, read from the checkpoint's own
    # metadata. Old (pre-fp64-t) snapshots say float32, current ones float64; the
    # restore template asks for whatever is on disk and load_snapshot then widens it
    # to float64
    d = os.path.join(os.path.abspath(str(snap_path)), str(isnap), _ITEM)
    handler = ocp.StandardCheckpointHandler()
    try:
        md = handler.metadata(epath.Path(d))
        tree = getattr(md, "tree", md)
        dt = tree["t"].dtype
        return default if dt is None else jnp.dtype(dt)
    except (KeyError, TypeError, ValueError, FileNotFoundError):
        return default
    finally:
        getattr(handler, "close", lambda: None)()


def _state_template(params, nz, sharding=None, fields_sharding=None, t_dtype=T_DTYPE):
    # SimulationState of ShapeDtypeStructs with `nz` z-planes; sharding=None lets orbax
    # follow the checkpoint's own recorded sharding. `t_dtype` is the STORED dtype of t
    # (see _stored_t_dtype): float64 for current snapshots, float32 for pre-A4 ones.
    ftype, ctype = get_precision_types()
    nkx, nky = params.nx, params.ny // 2 + 1
    fs = sharding if fields_sharding is None else fields_sharding
    return SimulationState(
        t=jax.ShapeDtypeStruct((), t_dtype, sharding=sharding),
        fields=jax.ShapeDtypeStruct((params.nfields, nz, nkx, nky), ctype, sharding=fs),
        # forcing_state/key/scale have no z-axis and are identical on every rank
        forcing_state=jax.ShapeDtypeStruct((params.n_ou, 2, nkx, nky), ctype, sharding=sharding),
        forcing_key=jax.ShapeDtypeStruct((), get_key_dtype(), sharding=sharding),
        forcing_scale=jax.ShapeDtypeStruct((params.n_ou,), ftype, sharding=sharding))

def _load_flat_global(isnap, snap_path, params):
    # comm_backend="jax" reading a flat dir: restore straight into the z-sharded GLOBAL
    # arrays
    from . import comms
    from jax.sharding import NamedSharding, PartitionSpec as P
    _pin_array_handler()
    mesh = comms.get_mesh()
    tmpl = _state_template(params, params.nz, sharding=NamedSharding(mesh, P()),
                           fields_sharding=NamedSharding(mesh, P(None, comms.Z_AXIS)),
                           t_dtype=_stored_t_dtype(snap_path, isnap))
    st = _restore_or_advise(snap_path, isnap, tmpl)
    return st._replace(t=jnp.asarray(st.t, dtype=T_DTYPE),
                       forcing_key=_wrap_key(st.forcing_key))

def _saved_roots(snap_path, isnap, layout):
    """Only directories participating in this step, in slab order."""
    if layout != "per_rank":
        return [snap_path]
    roots = [os.path.join(snap_path, str(rank)) for rank in _numbered_subdirs(snap_path)]
    saved = [root for root in roots if _is_step_dir(os.path.join(root, str(isnap)))]
    if not saved:
        raise FileNotFoundError(f"no snapshot {isnap} under {snap_path}")
    if saved != [os.path.join(snap_path, str(rank)) for rank in range(len(saved))]:
        raise ValueError(f"noncontiguous saved ranks for snapshot {isnap} under {snap_path}")
    return saved


def load_snapshot(isnap,snap_path,params):
    snap_path = str(snap_path)
    layout = snapshot_layout(snap_path)
    if params.comm_backend == "jax" and layout != "per_rank":
        return _load_flat_global(isnap, snap_path, params)

    roots = _saved_roots(snap_path, isnap, layout)
    p_save = len(roots)

    ctype = get_precision_types()[1]

    #grid sizes for the current load and the original save
    nz_load = params.nz // params.size if params.spatial_dimensions == 3 else 1
    nz_save = params.nz // p_save if params.spatial_dimensions == 3 else 1
    assert params.nz % params.size == 0, f"Current z-domain {params.nz} not cleanly divisible by params.size {params.size}"
    assert params.nz % p_save == 0, f"Saved z-domain {params.nz} not cleanly divisible by p_save {p_save}"

    #initialize the restored field array for the current rank (r_l)
    restored_fields = jnp.zeros((params.nfields, nz_load, params.nx, params.ny // 2 + 1), dtype=ctype)
    restored_t = 0.0

    #index range for current rank
    z_start_l = params.rank * nz_load
    z_end_l = (params.rank + 1) * nz_load

    # rank 0's dir is read below for the forcing leaves and is present in both layouts;
    path_0 = roots[0]

    # Expected tree for one saved rank's file, pinned to this process's own device.
    state_like_s = _state_template(params, nz_save if params.spatial_dimensions == 3 else 1,
                                   sharding=_local_sharding(),
                                   t_dtype=_stored_t_dtype(path_0, isnap))

    #iterate over saved ranks and extract overlapping z-slices (fields/t only)
    for rank_s in range(p_save):
        z_start_s = rank_s * nz_save
        z_end_s = (rank_s + 1) * nz_save

        #check for overlap
        g_start = max(z_start_l, z_start_s)
        g_end = min(z_end_l, z_end_s)

        if g_start < g_end:
            # overlap exists: read that rank's file (its own dir in a per-rank tree).
            # the subdir choice follows the layout, not p_save>1
            path_s = roots[rank_s]
            state_s = _restore_or_advise(path_s, isnap, state_like_s)

            #slice coordinates
            s_start = g_start - z_start_s
            s_end = g_end - z_start_s
            l_start = g_start - z_start_l
            l_end = g_end - z_start_l

            restored_fields = restored_fields.at[:, l_start:l_end, :, :].set(state_s.fields[:, s_start:s_end, :, :])
            restored_t = state_s.t

    # forcing_state/forcing_key/forcing_scale: no z-axis, identical on all saved ranks by
    # construction -> restore once from rank 0
    state_0 = _restore_or_advise(path_0, isnap, state_like_s)
    restored = SimulationState(t=jnp.asarray(restored_t, dtype=T_DTYPE), fields=restored_fields,
                               forcing_state=jnp.asarray(state_0.forcing_state),
                               forcing_key=_wrap_key(state_0.forcing_key),
                               forcing_scale=jnp.asarray(state_0.forcing_scale))
    if params.comm_backend == "jax":
        from . import comms
        restored = comms.state_to_global(restored, params)  # local shards -> global z-sharded arrays
    return restored

def load_particles(isnap,snap_path,params):
    from .particles.state import init_particles
    if params.particles is None:
        raise ValueError("load_particles needs params.particles set (this run has particles "
                         "off, so there is nothing to restore into).")
    snap_path = str(snap_path)
    roots = _saved_roots(snap_path, isnap, snapshot_layout(snap_path))
    root = roots[0]
    state_d = os.path.join(os.path.abspath(root), str(isnap), _ITEM)
    if not os.path.isdir(state_d):
        # the step itself is absent: init_on_restart covers a missing particles ITEM only,
        # never a missing snapshot (which load_snapshot would refuse too)
        raise FileNotFoundError(f"no snapshot {isnap} under {snap_path} (expected {state_d})")
    d = os.path.join(os.path.abspath(root), str(isnap), PARTICLES_ITEM)
    if not os.path.isdir(d):
        if params.particles["init_on_restart"]:
            print(f"snapshot {isnap} under {snap_path} has no {PARTICLES_ITEM!r} item: "
                  f"initializing a fresh ensemble from the seed (init_on_restart)")
            return init_particles(params)
        raise FileNotFoundError(
            f"snapshot {isnap} under {snap_path} has no {PARTICLES_ITEM!r} item (expected "
            f"{d}); it was written by a run without particles. Set "
            f"particles['init_on_restart']=True to start a fresh ensemble from the seed "
            f"instead of continuing trajectories.")
    metadata = _step_metadata(root, isnap)
    saved = metadata.get("particle_slabs")
    same_grid = (saved and metadata.get("particle_Lz") == getattr(params, "Lz", None)
                 and metadata.get("particle_nz") == params.nz)
    flat = snapshot_layout(snap_path) == "flat"
    mesh = params.comm_backend == "jax"
    direct = same_grid and saved == slabs.count(params) and (flat == mesh or saved == 1)
    if direct:
        source = roots[0] if flat else roots[params.rank]
        expected = _particle_shapes(source, isnap, params)
        width = slabs.slab_capacity(params) * (saved if flat else 1)
        if expected.x.shape[1] == width:
            if mesh:
                _pin_array_handler()
                def target(spec, axes):
                    sharding = jax.sharding.NamedSharding(comms.get_mesh(), axes)
                    return jax.ShapeDtypeStruct(spec.shape, spec.dtype, sharding=sharding)
                like = jax.tree.map(target, expected, partition_specs())
            else:
                like = jax.tree.map(lambda spec: jax.ShapeDtypeStruct(
                    spec.shape, spec.dtype, sharding=_local_sharding()), expected)
            result = _restore_step(source, isnap, like, item=PARTICLES_ITEM)
            counts = np.asarray((result.id >= 0).sum(axis=1))
            _check_particle_counts(counts, params, global_counts=mesh)
            return result
    return _reshard_particles(roots, isnap, params, saved if same_grid else None)


def _step_metadata(root, isnap):
    path = epath.Path(os.path.abspath(str(root))) / str(isnap) / "_CHECKPOINT_METADATA"
    if not path.exists():
        return {}
    metadata = json.loads(path.read_text())
    return metadata.get("custom_metadata") or metadata.get("custom") or {}


def _particle_shapes(source, isnap, params):
    directory = epath.Path(os.path.abspath(source)) / str(isnap) / PARTICLES_ITEM
    handler = ocp.StandardCheckpointHandler()
    try:
        md = handler.metadata(directory)
        tree = getattr(md, "tree", md)
        if len(tree["x"].shape) != 3:
            raise ValueError(f"invalid saved particle x shape {tree['x'].shape}")
        expected = particle_template(params, capacity=tree["x"].shape[1])
        for name, spec in expected._asdict().items():
            if name not in tree:
                raise ValueError(f"missing particle checkpoint field {name!r}")
            if tree[name].shape != spec.shape:
                raise ValueError(f"saved particle {name} shape {tree[name].shape} "
                                 f"does not match expected {spec.shape}")
        return expected
    finally:
        handler.close()


def _check_particle_counts(counts, params, *, global_counts=False):
    if params.size > 1 and not global_counts:
        counts = params.comm.allreduce(counts)
    if not np.all(counts == params.particles["n"]):
        raise ValueError("saved particle count differs from particles['n']")


def _open_array(directory, name):
    store = {"driver": "ocdbt", "base": {"driver": "file", "path": str(directory)}}
    return ts.open({"driver": "zarr", "kvstore": store, "path": name}, open=True).result()


def _particle_chunks(roots, isnap, params, saved):
    # For spatial checkpoints, only read slabs intersecting this process.
    # For a changed grid, stripe the reads across MPI
    # processes, then exchange live rows in bounded rounds.
    first = params.rank * saved // params.size if saved else 0
    stop = ((params.rank + 1) * saved + params.size - 1) // params.size if saved else len(roots)
    per_file = saved if saved and len(roots) == 1 else 1
    for index in range(first // per_file, (stop - 1) // per_file + 1):
        root = roots[index]
        expected = _particle_shapes(root, isnap, params)
        width = expected.x.shape[1]
        if width % per_file:
            raise ValueError("saved particle slots do not divide evenly across slabs")
        directory = os.path.join(root, str(isnap), PARTICLES_ITEM)
        arrays = [_open_array(directory, name) for name in ("x", "v", "w", "id")]
        begin = max(0, first - index * per_file) * (width // per_file)
        end = min(per_file, stop - index * per_file) * (width // per_file)
        readers = 1 if saved else params.size
        chunk = min(65536, (width + readers - 1) // readers)
        for offset in range(begin, end, chunk * readers):
            start = min(end, offset + (0 if saved else params.rank * chunk))
            reads = [a[:, start:min(end, start + chunk)].read() for a in arrays]
            yield tuple(f.result() for f in reads)


def _reshard_particles(roots, isnap, params, saved):
    total = slabs.count(params)
    local = total // params.size
    capacity = slabs.slab_capacity(params)
    shapes = particle_template(params, capacity=local * capacity)
    buffers = [np.full(spec.shape, -1 if name == "id" else 0, dtype=spec.dtype)
               for name, spec in shapes._asdict().items() if name != "last"]
    used = np.zeros((params.n_ens, local), dtype=np.int64)
    for rows in _particle_chunks(roots, isnap, params, saved):
        live = rows[-1] >= 0
        owners = np.asarray(slabs.owners(rows[0][..., 2], params)) if total > 1 else np.zeros_like(live, dtype=int)
        for ensemble in range(params.n_ens):
            def packet(rank):
                mask = live[ensemble] & (owners[ensemble] // local == rank)
                return (owners[ensemble, mask] % local, *(a[ensemble, mask] for a in rows))

            if saved or params.size == 1:
                incoming = [packet(params.rank)]
            else:
                incoming = params.comm.alltoall([packet(rank) for rank in range(params.size)])
            for destinations, *records in incoming:
                for slab in range(local):
                    mask = destinations == slab
                    start = used[ensemble, slab]
                    used[ensemble, slab] += mask.sum()
                    if used[ensemble, slab] > capacity:
                        continue  # report overflow collectively after the last exchange
                    offset = slab * capacity
                    for buf, record in zip(buffers, records):
                        buf[ensemble, offset + start:offset + used[ensemble, slab]] = record[mask]
    required = int(used.max())
    if params.size > 1:
        required = max(params.comm.allgather(required))
    slabs._check_capacity(required, capacity)
    _check_particle_counts(used.sum(axis=1), params)
    directory = os.path.join(roots[0], str(isnap), PARTICLES_ITEM)
    last = _open_array(directory, "last").read().result()
    if params.comm_backend == "jax":
        return ParticleState(*(comms.to_global(a, params, 1) for a in buffers),
                             comms.to_global(last, params))
    return ParticleState(*map(jnp.asarray, buffers), jnp.asarray(last))


def load_snapshot_dt(isnap, snap_path):
    """Last completed dt to pass to a restarted driver, or None for legacy snapshots."""
    path = epath.Path(os.path.abspath(str(snap_path)))
    if snapshot_layout(str(path)) == "per_rank":
        path = path / "0"
    timing = _step_metadata(path, isnap)
    return timing.get("dt") if timing.get("dt_valid") else None


def _restore_or_advise(snap_path, isnap, state_like):
    try:
        return _restore_step(snap_path, isnap, state_like)
    except ValueError as e:
        if any(k in str(e) for k in ("forcing_scale", "forcing_state", "forcing_key")):
            raise ValueError(
                "This snapshot predates the current SimulationState layout. Upgrade the "
                "snapshot directory once with snapshot_io.old_snapshot_repair(snap_path, params), "
                "then retry."
            ) from e
        raise

def _recover_interrupted_repair(path_r):
    # Self-heal leftovers of a previously interrupted old_snapshot_repair run in path_r
    for name in sorted(os.listdir(path_r)):
        full = os.path.join(path_r, name)
        if name.startswith(".repair_old_"):
            step_name = name[len(".repair_old_"):]
            dest = os.path.join(path_r, step_name)
            if not os.path.exists(dest):
                os.rename(full, dest)
                print(f"recovered step {step_name} from an interrupted repair (will re-repair)")
            else:
                shutil.rmtree(full)
        elif name.startswith(".repair_tmp_"):
            shutil.rmtree(full, ignore_errors=True)

def old_snapshot_repair(snap_path, params, ranks=None):
    # One-time, in-place upgrade of an old snapshot directory to the current tree
    # structure. Understands two legacy layouts:
    #   pre-forcing_scale (t/fields/forcing_state/forcing_key): forcing_scale is added as
    #     zeros — it's a per-step derived quantity recomputed by simulate on start, so
    #     zeros loses nothing;
    #   pre-forcing (t/fields only): forcing_state (zeros), forcing_key (from
    #     params.forcing_seed) and forcing_scale (zeros) are all synthesized.
    # run this from a single process; pass ranks=[...] to restrict.
    snap_path = str(snap_path)
    ftype, ctype = get_precision_types()
    nkx, nky = params.nx, params.ny // 2 + 1

    # one shared layout detector with get_saved_steps/load_snapshot
    per_rank = snapshot_layout(snap_path) == "per_rank"
    p_save = 1
    if per_rank:
        while os.path.isdir(os.path.join(snap_path, str(p_save))):
            p_save += 1
    nz_save = params.nz // p_save if params.spatial_dimensions == 3 else 1

    # t_like's dtype is replaced per step by the stored one (_stored_t_dtype): legacy
    # snapshots hold an fp32 or fp64 t depending on the precision they were written at,
    # and the repaired copy is written with the current float64 t (T_DTYPE) below.
    t_like = jax.ShapeDtypeStruct((), T_DTYPE)
    fields_like = jax.ShapeDtypeStruct((params.nfields, nz_save, nkx, nky), ctype)
    forcing_state_like = jax.ShapeDtypeStruct((params.n_ou, 2, nkx, nky), ctype)
    forcing_key_like = jax.ShapeDtypeStruct((), get_key_dtype())
    legacy_like = _LegacyCkptState(t=t_like, fields=fields_like,
                                   forcing_state=forcing_state_like, forcing_key=forcing_key_like)
    ancient_like = _AncientCkptState(t=t_like, fields=fields_like)
    current_like = SimulationState(t=t_like, fields=fields_like,
                                   forcing_state=forcing_state_like, forcing_key=forcing_key_like,
                                   forcing_scale=jax.ShapeDtypeStruct((params.n_ou,), ftype))
    options = ocp.CheckpointManagerOptions()

    for rank_s in (ranks if ranks is not None else range(p_save)):
        path_r = os.path.abspath(os.path.join(snap_path, str(rank_s))) if per_rank else os.path.abspath(snap_path)
        _recover_interrupted_repair(path_r)
        mngr = ocp.CheckpointManager(path_r, options=options)
        for step in mngr.all_steps():
            t_like_s = jax.ShapeDtypeStruct((), _stored_t_dtype(path_r, step))
            legacy_s = legacy_like._replace(t=t_like_s)
            ancient_s = ancient_like._replace(t=t_like_s)
            current_s = current_like._replace(t=t_like_s)
            handler = ocp.StandardCheckpointHandler()
            try:
                current_s = _key_template(handler, epath.Path(path_r) / str(step) / _ITEM, current_s)
                legacy_s = legacy_s._replace(forcing_key=current_s.forcing_key)
            finally:
                handler.close()
            try:
                old = mngr.restore(step, args=ocp.args.StandardRestore(legacy_s))
                # widen t to float64 on the way out: the repaired step is a CURRENT
                # snapshot and current snapshots carry an fp64 t (PRECISION_PLAN.md A4)
                new = SimulationState(t=jnp.asarray(old.t, dtype=T_DTYPE), fields=old.fields,
                                      forcing_state=old.forcing_state,
                                      forcing_key=old.forcing_key,
                                      forcing_scale=jnp.zeros((params.n_ou,), dtype=ftype))
            except ValueError:
                try:
                    mngr.restore(step, args=ocp.args.StandardRestore(current_s))
                    print(f"rank {rank_s} step {step}: already current, skipping")
                    continue
                except ValueError:
                    try:
                        old = mngr.restore(step, args=ocp.args.StandardRestore(ancient_s))
                        new = SimulationState(t=jnp.asarray(old.t, dtype=T_DTYPE),
                                              fields=old.fields,
                                              forcing_state=jnp.zeros((params.n_ou, 2, nkx, nky), dtype=ctype),
                                              forcing_key=jax.random.key(params.forcing_seed),
                                              forcing_scale=jnp.zeros((params.n_ou,), dtype=ftype))
                    except ValueError:
                        print(f"rank {rank_s} step {step}: structure matches neither the "
                              f"current nor a known legacy layout (corrupt, or shapes "
                              f"don't match params?) — skipping")
                        continue
            # stage the repaired step fully BEFORE touching the original; then swap via
            # two same-filesystem renames (tmp_root lives inside path_r). If interrupted
            # between them, _recover_interrupted_repair on the next run restores the
            # original from .repair_old_<step> automatically.
            tmp_root = tempfile.mkdtemp(prefix=".repair_tmp_", dir=path_r)
            tmp_mngr = ocp.CheckpointManager(tmp_root, options=ocp.CheckpointManagerOptions())
            tmp_mngr.save(step, args=ocp.args.StandardSave(checkpoint_state(new)))
            tmp_mngr.wait_until_finished()
            tmp_mngr.close()
            old_backup = os.path.join(path_r, f".repair_old_{step}")
            os.rename(os.path.join(path_r, str(step)), old_backup)
            os.rename(os.path.join(tmp_root, str(step)), os.path.join(path_r, str(step)))
            shutil.rmtree(old_backup)
            shutil.rmtree(tmp_root, ignore_errors=True)
            print(f"rank {rank_s} step {step}: repaired")


def find_items(isnap,snap_path):
    db_path=os.path.join(snap_path, str(isnap), "default")

    kv_spec = {
        'driver': 'ocdbt',
        'base': {'driver': 'file', 'path': db_path}
    }
    kvs = ts.KvStore.open(kv_spec).result()

    print("Found these keys in the database:")
    for key in kvs.list().result():
        print(f"  {key.decode()}")

def load_slice(isnap,iz,nzslice,snap_path,item='fields'):
    # this loads a slice of a snapshot into memory: useful for laptop diagnostics
    # use find_items to check what to put as item here.
    db_path = os.path.join(snap_path, str(isnap), "default")
    f = _open_array(db_path, item)
    return f[:, iz:iz+nzslice].read().result()
