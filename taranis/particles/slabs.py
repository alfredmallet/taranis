"""Particle ownership on the solver's periodic z decomposition."""
import jax
import jax.numpy as jnp

from .. import comms
from . import interp


def count(params):
    return comms.get_mesh().size if params.comm_backend == "jax" else params.size


def distributed(params):
    return params.particles is not None and (params.comm_backend == "jax" or params.size > 1)


def rank(params):
    if params.comm_backend == "jax":
        return jax.lax.axis_index(comms.Z_AXIS)
    return params.rank


def owners(z, params):
    cell, _, _ = interp._cell(z, params.Lz, params.dz, params.nz)
    return cell // (params.nz // count(params))


def slab_capacity(params):
    n = params.particles["n"]
    return min(n, 32 + 2 * ((n + count(params) - 1) // count(params)))


def sample(grid, x, params):
    # The owning slab contains the lower plane. The appended plane is its right halo.
    i, ii, wx = interp._cell(x[:, 0], params.Lx, params.dx, params.nx)
    j, jj, wy = interp._cell(x[:, 1], params.Ly, params.dy, params.ny)
    k, _, wz = interp._cell(x[:, 2], params.Lz, params.dz, params.nz)
    k = k % (grid.shape[1] - 1)
    lower = interp._bilinear(grid, k, i, ii, j, jj, wx, wy)
    upper = interp._bilinear(grid, k + 1, i, ii, j, jj, wx, wy)
    return ((1 - wz) * lower + wz * upper).T


def _check_capacity(required, capacity):
    if required > capacity:
        raise ValueError(f"particle slab capacity {capacity}, required {required}")


def migrate(records, params):
    """Pack live rows by destination. Transfer in bounded batches directly to each owner."""
    x, v, work, ids = records
    capacity = x.shape[0]
    here = rank(params)
    slabs = count(params)
    dest = owners(x[:, 2], params)
    live = ids >= 0
    counts = comms.allreduce_sum(jnp.bincount(dest, weights=live.astype(jnp.int32),
                                              length=slabs), params)
    required = counts.max()
    def overflow(_):
        jax.debug.callback(_check_capacity, required, capacity)
    jax.lax.cond(required > capacity, overflow, lambda _: None, None)
    staying = live & (dest == here)
    indices = jnp.nonzero(staying, size=capacity, fill_value=0)[0]
    used = jnp.sum(staying, dtype=jnp.int32)
    result = tuple(a[indices] for a in records)
    batch = min(64, capacity)
    for distance in range(1, slabs):
        outgoing = live & (dest == (here + distance) % slabs)
        slots = jnp.nonzero(outgoing, size=capacity, fill_value=0)[0]
        nsend = outgoing.sum(dtype=jnp.int32)
        rounds = (comms.allreduce_max(nsend, params) + batch - 1) // batch
        def transfer(b, carry):
            result, used = carry
            offsets = b * batch + jnp.arange(batch)
            idx = slots[jnp.minimum(offsets, capacity - 1)]
            packet = (x[idx], v[idx], work[idx], jnp.where(offsets < nsend, ids[idx], -1))
            if params.comm_backend == "jax":
                perm = [(r, (r + distance) % slabs) for r in range(slabs)]
                received = tuple(jax.lax.ppermute(a, comms.Z_AXIS, perm) for a in packet)
            else:
                received = tuple(comms.mpi4jax.sendrecv(
                    a, a, dest=(here + distance) % slabs, source=(here-distance) % slabs,
                    comm=params.runtime.cart_comm, sendtag=200+i, recvtag=200+i)
                    for i, a in enumerate(packet))
            valid = received[-1] >= 0
            target = jnp.where(valid, used + jnp.arange(batch), capacity)
            result = tuple(a.at[target].set(new, mode="drop") for a, new in zip(result, received))
            return result, used + valid.sum(dtype=jnp.int32)
        result, used = jax.lax.fori_loop(0, rounds, transfer, (result, used))
    x, v, work, ids = result
    return x, v, work, jnp.where(jnp.arange(capacity) < used, ids, -1)
